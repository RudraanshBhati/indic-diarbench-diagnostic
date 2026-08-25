"""WhisperX robustness system (Stage 5, §9 limitation 1).

Answers one question: **do the propagation findings survive swapping the
baseline?** If DER->WDER stays strong and speaker confusion still dominates on a
completely different ASR and a completely different word-timing mechanism, the
conclusions describe diarization-to-ASR propagation rather than IndicConformer's
particular weaknesses.

This module **must be imported only from the dedicated `.venv-whisperx`
interpreter**, never the main one. `faster-whisper` depends on plain
`onnxruntime`, which occupies the same import path as `onnxruntime-gpu` and
shadows it. When that happens IndicConformer silently drops to
CPUExecutionProvider and Stage 1 goes from hours to days with no error raised.
See `scripts/setup_whisperx.ps1`.

Architecture, and how it differs from the baseline
--------------------------------------------------
Both are cascades over the *same* pyannote 3.1 checkpoint, so diarization is held
constant and only the recognition half changes:

======================  =============================  ==========================
                        baseline                       whisperx
======================  =============================  ==========================
diarization             pyannote 3.1                   pyannote 3.1 (same)
ASR                     IndicConformer-600m CTC        Whisper large-v3
word timestamps         CTC greedy, own emissions      wav2vec2 forced alignment
ASR input               per diarization turn           whole clip, then assigned
======================  =============================  ==========================

The last row matters and is why this is a *baseline swap* rather than a controlled
ASR experiment. Whisper is a whole-file model: transcribing it per diarization
turn would discard the long-context conditioning that makes it good and would not
resemble how anyone deploys it. So it transcribes the clip once, wav2vec2 aligns
the words, and each word is assigned to the diarization turn containing its
midpoint — the standard WhisperX arrangement.

Consequence to state in the paper: unlike the baseline, a WhisperX word does
**not** inherit a speaker by construction. It can land in a turn belonging to the
wrong speaker, which is exactly the failure mode the eight published joint systems
exhibit. That makes this system architecturally closer to their rows than our
baseline is.

Language coverage
-----------------
Only **4 of 22** languages, and the binding constraint is alignment, not
transcription. Whisper transcribes ~14 of our languages, but WDER needs word
timestamps, and WhisperX's `DEFAULT_ALIGN_MODELS_HF` ships wav2vec2 aligners for
just ``hi``, ``ur``, ``te``, ``ml``. Without an aligner there are no reliable word
times, and Whisper's native DTW timestamps are too coarse (CLAUDE.md).

Those four still span both major families and our full ASR-quality range (Urdu is
our best language at WER 31.5, Malayalam our worst at 64.5), so family-level
claims can be checked. **Urdu is 30 clips from only 2 recordings** — report it,
never lean on it.
"""

from __future__ import annotations

import time
from contextlib import contextmanager

import numpy as np

from rttm import Segment
from score import Word

SAMPLE_RATE = 16000

#: WhisperX ships wav2vec2 aligners for exactly these of our 22 languages.
#: Verified against `whisperx.alignment.DEFAULT_ALIGN_MODELS_HF`, not assumed.
WHISPERX_LANG = {
    "Hindi": "hi",
    "Urdu": "ur",
    "Telugu": "te",
    "Malayalam": "ml",
}

#: Whisper's own name. large-v3 is the strongest openly available checkpoint and
#: the one its Indic scores are usually quoted for.
WHISPER_MODEL = "large-v3"

#: float16 fits the 4070 (~3.1 GB weights); batch 8 keeps peak near 6-7 GB of the
#: 12.3 GB card. Raise only after watching `nvidia-smi` — an OOM mid-corpus costs
#: a re-run, and WhisperX's batching is what makes it fast at all.
COMPUTE_TYPE = "float16"
BATCH_SIZE = 8


class WhisperXCascade:
    """pyannote 3.1 -> Whisper large-v3 -> wav2vec2 forced alignment.

    Loads the alignment model **once per language** rather than once per clip:
    it is a full wav2vec2 checkpoint and reloading it for each of ~90 clips would
    dominate runtime. Callers must therefore process one language at a time, which
    `run_inference.py` already does.
    """

    name = "whisperx"

    def __init__(self, device: str = "cuda"):
        import whisperx

        self._whisperx = whisperx
        self.device = device
        with _relaxed_torch_load():
            self.model = whisperx.load_model(
                WHISPER_MODEL, device, compute_type=COMPUTE_TYPE)
        self._align = None
        self._align_meta = None
        self._align_lang: str | None = None
        self.diarizer = _load_pyannote(device)

    def _alignment_model(self, code: str):
        """Cached per language — see the class docstring."""
        if self._align_lang != code:
            self._align, self._align_meta = self._whisperx.load_align_model(
                language_code=code, device=self.device)
            self._align_lang = code
        return self._align, self._align_meta

    def run(self, wav: np.ndarray, language: str):
        from asr_diarize import Hypothesis

        code = WHISPERX_LANG.get(language)
        if code is None:
            raise ValueError(
                f"{language} has no WhisperX alignment model; supported: "
                f"{sorted(WHISPERX_LANG)}")

        audio = wav.astype(np.float32)

        t0 = time.perf_counter()
        turns = self.diarizer(audio)
        t1 = time.perf_counter()

        # Whisper is given the language, never asked to infer it — matching the
        # baseline, which receives the same oracle language information. Stated
        # in §3.7 as a shared assumption of both systems.
        result = self.model.transcribe(audio, batch_size=BATCH_SIZE, language=code)

        model_a, meta = self._alignment_model(code)
        aligned = self._whisperx.align(
            result["segments"], model_a, meta, audio, self.device,
            return_char_alignments=False)

        words = _words_from_alignment(aligned, turns)
        segments = _texts_onto_turns(turns, words)
        t2 = time.perf_counter()

        return Hypothesis(
            segments=segments,
            words=words,
            word_time_source="wav2vec2_forced_alignment",
            diar_seconds=t1 - t0,
            asr_seconds=t2 - t1,
        )


@contextmanager
def _relaxed_torch_load():
    """Temporarily restore ``weights_only=False`` for WhisperX's VAD checkpoint.

    torch 2.6 flipped `torch.load`'s default to `weights_only=True`. WhisperX's
    VAD checkpoint pickles a deep omegaconf config — `ListConfig`, `DictConfig`,
    `ContainerMetadata`, `collections.defaultdict`, and more underneath. WhisperX
    calls `torch.load` internally, so there is no argument to thread through, and
    allowlisting is unbounded whack-a-mole: each class admitted reveals the next.

    Scope is the point. The relaxation lasts for exactly the WhisperX model load
    and is restored in a `finally`, so every other checkpoint this process
    loads — pyannote speaker-diarization-3.1 and the wav2vec2 aligner — keeps the
    safe unpickler. The blunt alternative, flipping the default process-wide,
    would disable that protection for all of them at once.

    The checkpoint itself is the standard pyannote segmentation model from the HF
    hub, the same provenance as the one the frozen baseline already loads, so this
    accepts no risk the pipeline was not already accepting.
    """
    import torch

    original = torch.load

    def patched(*args, **kwargs):
        kwargs["weights_only"] = False
        return original(*args, **kwargs)

    torch.load = patched
    try:
        yield
    finally:
        torch.load = original


def _load_pyannote(device: str):
    """The same frozen diarizer the baseline uses, loaded without importing
    `asr_diarize` wholesale — that module pulls in IndicConformer's ONNX runtime,
    which has no business in this environment."""
    from asr_diarize import PyannoteDiarizer

    return PyannoteDiarizer(device)


def _assign_turn(mid: float, turns: list) -> int | None:
    """Index of the diarization turn containing ``mid``, else the nearest one.

    Nearest rather than dropped: a word falling in a gap between turns is real
    recognised speech, and discarding it would silently delete content from the
    hypothesis and flatter WER.
    """
    if not turns:
        return None
    for i, t in enumerate(turns):
        if t.start <= mid < t.end:
            return i
    return min(range(len(turns)),
               key=lambda i: max(turns[i].start - mid, mid - turns[i].end, 0.0))


def _words_from_alignment(aligned: dict, turns: list) -> list[Word]:
    """Flatten WhisperX word alignments, attaching each to a diarization turn.

    Words the aligner could not place (no ``start``/``end``) are kept with
    inherited times from their segment rather than dropped, for the same reason as
    above: they are recognised content, and WDER must see them.
    """
    out: list[Word] = []
    for seg in aligned.get("segments", []):
        seg_start = seg.get("start")
        seg_end = seg.get("end")
        for w in seg.get("words", []):
            text = (w.get("word") or "").strip()
            if not text:
                continue
            start = w.get("start", seg_start)
            end = w.get("end", seg_end)
            if start is None or end is None:
                continue
            mid = 0.5 * (float(start) + float(end))
            idx = _assign_turn(mid, turns)
            speaker = turns[idx].speaker if idx is not None else "SPEAKER_00"
            out.append(Word(text, speaker, float(start), float(end)))
    return out


def _texts_onto_turns(turns: list, words: list[Word]) -> list[Segment]:
    """Rebuild the per-turn transcript from assigned words.

    The timeline stays exactly as pyannote emitted it, so DER measures the
    diarizer alone and is directly comparable with the baseline's DER — the two
    systems share this checkpoint, so their DER should agree to within the
    stochasticity of the pipeline.
    """
    texts: dict[int, list[str]] = {i: [] for i in range(len(turns))}
    for w in words:
        idx = _assign_turn(0.5 * (w.start + w.end), turns)
        if idx is not None:
            texts[idx].append(w.text)
    return [Segment(t.speaker, t.start, t.end, " ".join(texts[i]))
            for i, t in enumerate(turns)]
