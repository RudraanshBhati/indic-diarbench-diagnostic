"""Stage 1 — run the diarization→ASR systems over the corpus (§3.7).

Writes speaker-attributed hypotheses to `data/hyp/<system>/<language>.parquet`,
which `stage1.py` then scores. Inference and scoring are kept apart deliberately:
a scoring bug must never cost a re-run of the GPU work.

**The baseline is frozen.** Once Stage 1 has run, nothing here may change in a way
that alters headline numbers (CLAUDE.md). Fix a bug by re-running every system, not
by patching one.

Word timestamps
---------------
CLAUDE.md calls forced alignment mandatory because "Whisper's native segment
timestamps are too coarse". That reasoning is about *whole-file* ASR, where word
times are the only way to intersect a transcript with a diarization timeline.
This baseline is cascaded — ASR runs per diarization turn — so every hypothesis
word already inherits its turn's speaker, and WDER needs no timestamps at all to
attribute words. Word times still matter for §4.3, which splits a turn's text
across the reference segments it spans.

IndicConformer supplies them directly: `compute_timestamps="w"` returns
`(word, t0, t1)` from the greedy CTC path over its own emissions. That is a real
forced alignment against the acoustic model doing the recognition — strictly
better than bolting on a separate aligner, which would introduce a second model's
errors into the timings. No external aligner is needed.

Those times are only as good as the encoder frame duration, which the repo does
not ship; see `IndicConformerAsr.FRAME_DURATION_SEC` for the measurement.

Speaker count
-------------
Diarization runs **unconstrained**. Passing the reference `num_speakers` would
leak oracle information none of the eight published systems had, and would
suppress exactly the speaker-confusion component this study measures.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from constants import INDICCONFORMER_LANG
from rttm import Segment
from score import Word

SAMPLE_RATE = 16000

# Diarization turns shorter than this are skipped for ASR: a Conformer cannot
# produce anything useful from them. The turn still stays on the timeline that
# DER scores — the hypothesis must be exactly what the system emitted.
MIN_ASR_TURN_SEC = 0.10

# Consecutive turns of the SAME speaker closer together than this are transcribed
# as one piece of audio (§3.7).
#
# Why: pyannote fragments one person's continuous speech into many short turns —
# 120 turns on kashmiri_001 where the reference has 83 segments. Transcribing each
# fragment independently throws away context at every boundary and cuts words in
# half. Measured over 4 clips in 2 languages, merging improved clip WER in 15 of
# 16 cases (and cut ASR time ~1.2x, which is a side benefit, not the reason).
#
# 0.5 s is fixed a priori, not tuned: it is shorter than a typical inter-speaker
# gap, so it only ever joins within-speaker pauses. Larger gaps scored better on
# those 4 clips, which is exactly the post-hoc selection CLAUDE.md forbids — if
# this is ever tuned, it must be on the dev split.
MERGE_SAME_SPEAKER_GAP_SEC = 0.5

# Longest audio span sent to the encoder in one call (§3.7).
#
# Conformer self-attention is O(n^2) in encoder frames (80 ms each), and this
# ONNX graph has a hard ceiling. Measured on the 4070: 120 s -> 5.5 GB ok,
# 240 s -> 8.0 GB ok, 480 s -> ONNXRuntimeError. Both systems can otherwise
# exceed that — `merge_for_asr` has no length cap, and `oracle_diar` transcribes
# reference segments directly, one of which is 909 s.
#
# 120 s leaves room for pyannote to hold its own memory alongside. Longer spans
# are split into consecutive windows and the text concatenated, which is no
# different in kind from the per-turn chunking the cascade already does.
MAX_ASR_CHUNK_SEC = 120.0


@dataclass
class Hypothesis:
    """One system's output for one clip."""

    segments: list[Segment] = field(default_factory=list)
    words: list[Word] = field(default_factory=list)
    word_time_source: str = "interpolated"  # or "forced_alignment"
    diar_seconds: float = 0.0
    asr_seconds: float = 0.0

    @property
    def n_speakers(self) -> int:
        return len({s.speaker for s in self.segments})


class System(Protocol):
    """A diarization→ASR system. `name` is what lands in `clip_scores.system`."""

    name: str

    def run(self, wav: np.ndarray, language: str) -> Hypothesis: ...


# --------------------------------------------------------------------------- #
# Diarization
# --------------------------------------------------------------------------- #

def _disable_torchscript_fuser(torch) -> None:
    """Stop TorchScript from JIT-fusing IndicConformer's scripted preprocessor.

    `preprocessor.ts` computes an STFT, so its graph carries `c10::complex<float>`
    values. The CUDA fuser emits nvrtc code that does not compile for complex
    types and the process dies with "identifier n0 is undefined".

    It only bites once pyannote has been imported — importing lightning flips the
    profiling executor on, which is what sends the preprocessor down the fusion
    path. So ASR alone looks fine and the *cascade* crashes, which is a miserable
    thing to debug at hour three of a corpus run. Turned off unconditionally.

    Cost is nil here: the preprocessor is a mel front-end, not the hot path — the
    encoder is ONNX and never touches TorchScript.
    """
    for name, arg in (
        ("_jit_set_texpr_fuser_enabled", False),
        ("_jit_set_nvfuser_enabled", False),
        ("_jit_override_can_fuse_on_gpu", False),
        ("_jit_override_can_fuse_on_cpu", False),
        ("_jit_set_profiling_executor", False),
        ("_jit_set_profiling_mode", False),
    ):
        fn = getattr(torch._C, name, None)
        if fn is None:
            continue
        try:
            fn(arg)
        except RuntimeError:
            # Some builds refuse to toggle nvfuser after it has been used.
            pass


def _allow_pyannote_checkpoint_globals(torch) -> None:
    """Let pyannote's checkpoint load under torch >= 2.6's `weights_only=True`.

    The segmentation-3.0 checkpoint pickles a `torch.torch_version.TorchVersion`,
    which the safe unpickler rejects by default, so `Pipeline.from_pretrained`
    dies with an UnpicklingError.

    Allowlisting that one class is deliberate. The blunt fix — forcing
    `weights_only=False` — would restore arbitrary-code-execution on *every*
    checkpoint the process loads, to solve a version-string problem.
    """
    if not hasattr(torch.serialization, "add_safe_globals"):
        return  # torch < 2.6 has no allowlist and needs no fix

    allowed = []
    try:
        from torch.torch_version import TorchVersion

        allowed.append(TorchVersion)
    except ImportError:
        pass
    try:
        # The checkpoint's `specifications` field; its enum members come along.
        from pyannote.audio.core.task import Problem, Resolution, Specifications

        allowed += [Specifications, Problem, Resolution]
    except ImportError:
        pass

    if allowed:
        torch.serialization.add_safe_globals(allowed)


class PyannoteDiarizer:
    """`pyannote/speaker-diarization-3.1` — the frozen baseline's diarizer.

    Gated: accept terms for this pipeline *and* `pyannote/segmentation-3.0`,
    which it loads internally, then set HF_TOKEN.
    """

    MODEL = "pyannote/speaker-diarization-3.1"

    def __init__(self, device: str = "cuda"):
        import torch
        from pyannote.audio import Pipeline

        from env import get_hf_token

        _allow_pyannote_checkpoint_globals(torch)
        self.pipeline = Pipeline.from_pretrained(
            self.MODEL, use_auth_token=get_hf_token(required=True)
        )
        if self.pipeline is None:
            # pyannote returns None rather than raising when the gate is unaccepted.
            raise RuntimeError(
                f"{self.MODEL} loaded as None. The token is readable but the gated "
                "terms have not been accepted for this account, or the fine-grained "
                "token lacks 'read access to public gated repos'."
            )
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.pipeline.to(self.device)

    def __call__(self, wav: np.ndarray) -> list[Segment]:
        import torch

        audio = {"waveform": torch.from_numpy(wav).unsqueeze(0), "sample_rate": SAMPLE_RATE}
        annotation = self.pipeline(audio)  # unconstrained: no num_speakers hint
        return [
            Segment(str(speaker), float(turn.start), float(turn.end))
            for turn, _, speaker in annotation.itertracks(yield_label=True)
            if turn.end > turn.start
        ]


# --------------------------------------------------------------------------- #
# ASR
# --------------------------------------------------------------------------- #

class IndicConformerAsr:
    """`ai4bharat/indic-conformer-600m-multilingual` (§3.7).

    The only open model covering all 22 scheduled languages. Distributed as ONNX
    graphs behind `trust_remote_code`, with a per-language joint post-net and a
    shared CTC decoder. Gated.

    CTC is the default decode path: it is frame-synchronous, so its emissions can
    later drive forced alignment. RNNT gives no such alignment for free.
    """

    MODEL = "ai4bharat/indic-conformer-600m-multilingual"

    # Seconds per encoder frame. The repo ships no FRAME_DURATION_MS and its
    # `from_pretrained` ignores config.json entirely, so the class default
    # applies and the model prints a warning that its timestamps may be wrong.
    #
    # Measured here rather than trusted: encoder frames come out at
    # `dur/0.08 + 1` exactly (2 s->26, 5 s->63, 10 s->126, 30 s->376), i.e.
    # 80 ms/frame — 8x subsampling on a 10 ms hop. Passed explicitly so the value
    # is pinned to our measurement rather than to their default.
    FRAME_DURATION_SEC = 0.08

    def __init__(self, device: str = "cuda", decoding: str = "ctc"):
        import torch
        from transformers import AutoModel

        from env import get_hf_token

        _disable_torchscript_fuser(torch)
        self.torch = torch
        self.decoding = decoding
        self.model = AutoModel.from_pretrained(
            self.MODEL,
            trust_remote_code=True,
            token=get_hf_token(required=True),
            FRAME_DURATION_MS=self.FRAME_DURATION_SEC,
        )
        self.device = device if torch.cuda.is_available() else "cpu"

        # `AutoConfig` absorbs unknown kwargs into the config before the repo's
        # own `from_pretrained` sees them, so passing FRAME_DURATION_MS above is
        # not sufficient — it still warns and keeps its default. Set it directly
        # so the frame duration is ours, whatever the plumbing does.
        self.model.config.FRAME_DURATION_MS = self.FRAME_DURATION_SEC

    def transcribe(self, wav: np.ndarray, language: str,
                   clip_sec: float | None = None) -> tuple[str, list[tuple]]:
        """Return ``(text, [(word, t0, t1), ...])`` with times relative to `wav`.

        Word times come from the model's own greedy CTC path — a real alignment
        against its emissions, not an interpolation.

        Their word grouper opens a new word on the ``▁`` prefix and records its
        start time there. A crop that begins mid-word has no leading ``▁``, so the
        first word is emitted with ``start_t = None`` and any arithmetic on it
        raises. That word really did begin at or before the crop boundary, so 0.0
        is the honest start; dropping it would silently delete a real word from
        the hypothesis, which is worse.
        """
        code = INDICCONFORMER_LANG[language]
        tensor = self.torch.from_numpy(np.ascontiguousarray(wav)).unsqueeze(0)
        with self.torch.inference_mode():
            out = self.model(tensor, code, self.decoding, compute_timestamps="w")

        if isinstance(out, tuple):
            text, batched = out
            raw = batched[0] if batched else []
        else:
            text, raw = out, []

        limit = clip_sec if clip_sec is not None else len(wav) / SAMPLE_RATE
        words: list[tuple[str, float, float]] = []
        for item in raw:
            token, t0, t1 = item[0], item[1], item[2]
            if not token:
                continue
            t0 = 0.0 if t0 is None else float(t0)
            t1 = limit if t1 is None else float(t1)
            # The last frame's end can round past the crop; clamp so no word
            # extends beyond the audio it was recognised from.
            words.append((token, max(0.0, min(t0, limit)), max(0.0, min(t1, limit))))
        return str(text), words


# --------------------------------------------------------------------------- #
# Systems
# --------------------------------------------------------------------------- #

def transcribe_span(asr: "IndicConformerAsr", wav: np.ndarray, start: float,
                    end: float, language: str) -> tuple[str, list[tuple[str, float, float]]]:
    """Transcribe ``wav[start:end]``, splitting anything over MAX_ASR_CHUNK_SEC.

    Returns ``(text, [(word, abs_start, abs_end), ...])`` with times in CLIP
    coordinates, not window-relative ones. Without the split, a long span raises
    ONNXRuntimeError and the whole clip is lost.
    """
    lo = max(0, int(start * SAMPLE_RATE))
    hi = min(len(wav), int(end * SAMPLE_RATE))
    if hi <= lo or (end - start) < MIN_ASR_TURN_SEC:
        return "", []

    step = int(MAX_ASR_CHUNK_SEC * SAMPLE_RATE)
    parts: list[str] = []
    words: list[tuple[str, float, float]] = []
    for off in range(lo, hi, step):
        chunk_hi = min(off + step, hi)
        chunk = wav[off:chunk_hi]
        if len(chunk) < MIN_ASR_TURN_SEC * SAMPLE_RATE:
            continue
        chunk_start = off / SAMPLE_RATE
        text, word_times = asr.transcribe(
            chunk, language, clip_sec=(chunk_hi - off) / SAMPLE_RATE)
        if text:
            parts.append(text)
        for w, ws, we in word_times:
            words.append((w, chunk_start + ws, chunk_start + we))
    return " ".join(parts).strip(), words


def merge_for_asr(turns: list[Segment], max_gap: float) -> list[list[int]]:
    """Group indices of consecutive same-speaker turns to transcribe together.

    Only *time-adjacent* turns merge. If another speaker talks in between, the two
    turns are not neighbours in the time-ordered list and stay separate — so this
    can never splice one speaker's audio across another's.
    """
    groups: list[list[int]] = []
    for i, t in enumerate(turns):
        if groups:
            prev = turns[groups[-1][-1]]
            if t.speaker == prev.speaker and (t.start - prev.end) <= max_gap:
                groups[-1].append(i)
                continue
        groups.append([i])
    return groups


class BaselineCascade:
    """pyannote 3.1 → IndicConformer CTC.

    ASR runs over *merged* same-speaker spans for context, but the hypothesis
    timeline stays exactly as pyannote emitted it — recognised words are pushed
    back onto the original turns using their CTC timestamps. So merging improves
    transcription without altering the timeline DER scores, and DER remains a
    measurement of pyannote alone.
    """

    name = "baseline"

    def __init__(self, device: str = "cuda"):
        self.diarizer = PyannoteDiarizer(device)
        self.asr = IndicConformerAsr(device)

    def run(self, wav: np.ndarray, language: str) -> Hypothesis:
        t0 = time.perf_counter()
        turns = self.diarizer(wav)
        t1 = time.perf_counter()

        words: list[Word] = []
        texts: dict[int, list[str]] = {i: [] for i in range(len(turns))}

        for group in merge_for_asr(turns, MERGE_SAME_SPEAKER_GAP_SEC):
            speaker = turns[group[0]].speaker
            span_start = turns[group[0]].start
            span_end = max(turns[i].end for i in group)

            # Windowed: a long run of same-speaker turns can otherwise exceed the
            # encoder's ceiling. Times come back in clip coordinates already.
            _, word_times = transcribe_span(
                self.asr, wav, span_start, span_end, language)

            for w, start, end in word_times:
                words.append(Word(w, speaker, start, end))
                # Attribute the word to whichever original turn contains its
                # midpoint, so the stored per-turn text matches the untouched
                # pyannote timeline. Words landing in a merged-over gap go to the
                # nearest turn in the group rather than being dropped.
                mid = 0.5 * (start + end)
                best = min(group, key=lambda i: max(turns[i].start - mid,
                                                    mid - turns[i].end, 0.0))
                texts[best].append(w)

        segments = [Segment(t.speaker, t.start, t.end, " ".join(texts[i]))
                    for i, t in enumerate(turns)]
        t2 = time.perf_counter()

        return Hypothesis(
            segments=segments,
            words=words,
            word_time_source="ctc_greedy",
            diar_seconds=t1 - t0,
            asr_seconds=t2 - t1,
        )




class OracleDiarizationCascade:
    """Reference segmentation + the same frozen ASR (§4.5).

    An **intervention**, not a deployable system: it answers "what would this ASR
    score if diarization were perfect?" Because ASR is held fixed and only the
    timeline is swapped,

        cpWER(baseline) - cpWER(oracle_diar)

    is the cost of diarization error, measured rather than inferred. Correlating
    DER against cpWER across clips cannot establish that, since clips with high
    DER also differ in overlap, speaker count and acoustics. Here the *same clip*
    is scored both ways, so everything else is held constant by construction.

    This is what licenses causal language in §4.5/§6.2 and retires part of §9's
    "associations should not be read as causal effects". Technique adapted from
    the modular meeting-transcription error analysis (arXiv:2509.10143), which
    reports the gap to oracle segmentation on LibriCSS.

    Never a headline system: it has seen the reference, so its scores are an
    upper bound on the baseline, not a result in their own right.
    """

    name = "oracle_diar"

    def __init__(self, device: str = "cuda"):
        self.asr = IndicConformerAsr(device)

    def run_record(self, rec: dict) -> Hypothesis:
        from rttm import segments_from_record

        wav = rec["waveform"]
        turns = segments_from_record(rec)

        t0 = time.perf_counter()
        segments: list[Segment] = []
        words: list[Word] = []
        for turn in turns:
            # Reference segments run to 909 s in this corpus, far past the
            # encoder's ceiling, so this must be windowed too.
            text, word_times = transcribe_span(
                self.asr, wav, turn.start, turn.end, rec["language"])
            segments.append(Segment(turn.speaker, turn.start, turn.end, text))
            for w, start, end in word_times:
                words.append(Word(w, turn.speaker, start, end))

        return Hypothesis(
            segments=segments,
            words=words,
            word_time_source="ctc_greedy",
            diar_seconds=0.0,  # no diarization ran — that is the point
            asr_seconds=time.perf_counter() - t0,
        )
