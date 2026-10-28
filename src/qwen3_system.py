"""Qwen3-ASR robustness system — the strong-ASR case (§9 limitation 4).

Answers the one question every robustness test so far has left open. WhisperX
swapped the recognizer but turned out *weaker* than the baseline (Hindi WER 65.80
vs 42.94), so the tested range is WER 32-66 — "bad to worse". A reviewer's first
question is whether propagation survives when recognition is actually good. This
system supplies that end of the range: Qwen3-ASR-1.7B is state of the art among
open ASR models (mean WER 5.59 on the Open ASR Leaderboard), Apache-2.0, covers
Hindi, and its 1.7B weights fit the 4070 alongside nothing else.

Success is **not** a better number. It is whether DER->WDER stays near +0.75 and
speaker confusion still dominates the components.

Diarization is identical by construction, not by verification
-------------------------------------------------------------
WhisperX re-ran pyannote and we then checked the timeline came out bit-identical.
That check passed, but it was a check — and `pyannote.audio` 4.x silently swaps
both the checkpoint and the clustering algorithm, which is precisely the failure
it was guarding against.

This system removes the possibility instead. It reads the **stored** pyannote
turns from `data/hyp/baseline/<Language>.parquet` and re-transcribes them. The
hypothesis timeline is therefore the same object the baseline was scored on, so
DER, miss, false alarm and confusion are equal by identity and the only thing
that changed is the recognizer. It also keeps pyannote, torchaudio and
onnxruntime out of this interpreter entirely, so none of the shadowing traps in
CLAUDE.md's environment section can fire here.

Consequence: this system cannot be run for a clip the baseline has not already
processed. That is the intended coupling, not a limitation to work around.

Environment
-----------
Its own interpreter, `.venv-qwen3`, because Qwen3-ASR needs `transformers>=5.13`
while IndicConformer's `trust_remote_code` is written against the 4.x API. Never
install this into the main venv.

    uv venv .venv-qwen3 --python 3.11
    uv pip install --python .venv-qwen3 --index-url https://download.pytorch.org/whl/cu128 torch
    uv pip install --python .venv-qwen3 "transformers>=5.13" accelerate soundfile \
        librosa numpy pandas pyarrow tqdm jiwer python-dotenv

The torch install must use the CUDA index **alone**. Adding PyPI as an extra
index resolves the win_amd64 CPU-only wheel (118 MiB against 2.6 GiB) and the run
silently falls to CPU — the same trap `pyproject.toml` pins around for the main
environment.

    .venv-qwen3/Scripts/python.exe scripts/run_inference.py --system qwen3 --languages Hindi

Word timestamps: what this system cannot do
--------------------------------------------
CLAUDE.md's plan recorded that Qwen3-ASR "predicts timestamps natively, so no
separate forced aligner is needed". That is wrong, and it was checked against the
model cards rather than assumed. Qwen3-ASR emits `language <NAME><asr_text>...` —
text only. Timestamps come from a *separate* checkpoint,
`Qwen3-ForcedAligner-0.6B`, which covers 11 languages (Chinese, English,
Cantonese, French, German, Italian, Japanese, Korean, Portuguese, Russian,
Spanish). **Hindi is not among them.** So the same aligner wall that held
WhisperX to 2 of 22 languages stands here too.

It does not block the experiment, because of the cascade's shape. ASR runs per
diarization turn, so every hypothesis word inherits its turn's speaker by
construction and WDER — which needs word *order* and *speaker*, never word
*times* (`score.word_diarization_error_rate`) — is exact. What degrades is §4.3,
which splits a turn's text across the reference segments it spans and does need
times. Those are interpolated here (see `_words_for_group`), so for this system
the E1-E4 taxonomy is **secondary and approximate**; the headline correlations
are not affected. `word_time_source` records this as `interpolated_in_turn` so no
downstream consumer can mistake it for the baseline's CTC alignment.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from asr_diarize import (
    MAX_ASR_CHUNK_SEC,
    MERGE_SAME_SPEAKER_GAP_SEC,
    MIN_ASR_TURN_SEC,
    Hypothesis,
    merge_for_asr,
)
from constants import DATA_DIR
from rttm import Segment
from score import Word

SAMPLE_RATE = 16000

#: Transformers-native checkpoint. The non-`-hf` repo needs the separate
#: `qwen-asr` toolkit; this one loads straight from `transformers`.
MODEL_ID = "Qwen/Qwen3-ASR-1.7B-hf"

#: bfloat16 is the checkpoint's own dtype (`config.json: "dtype": "bfloat16"`),
#: so this casts nothing. ~3.8 GiB resident on the 4070, measured.
DTYPE = "bfloat16"

#: Qwen3-ASR takes ISO codes or full names. Hindi is one of its 30 languages;
#: it is given the code rather than asked to infer it, matching the oracle
#: language information the baseline and WhisperX both receive (§3.7).
QWEN3_LANG = {"Hindi": "hi"}

#: Decode budget, scaled with span length. Hindi runs ~2.5 words/s at roughly 3
#: tokens a word, so ~8 tokens/s; 12/s leaves generous headroom, and the constant
#: covers the shortest spans where the floor matters more than the slope. Capped
#: because a degenerate repetition loop must terminate rather than run to the
#: context limit — the failure WhisperX exhibited on Malayalam.
def _token_budget(seconds: float) -> int:
    return int(min(1536, 64 + 12 * seconds))


class Qwen3Cascade:
    """Stored pyannote 3.1 turns -> Qwen3-ASR-1.7B.

    Mirrors `BaselineCascade` exactly in everything but the recognizer: the same
    same-speaker merge for context, the same 120 s windowing, and the same rule
    that recognised text is pushed back onto the *untouched* pyannote timeline.
    Only the ASR model differs, which is what makes this a controlled swap rather
    than a different pipeline.

    Turns are cached per language, so callers must process one language at a
    time. `run_inference.py` already does.
    """

    name = "qwen3"

    def __init__(self, device: str = "cuda", diar_system: str = "baseline"):
        import torch
        from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

        self.torch = torch
        self.device = device if torch.cuda.is_available() else "cpu"
        self.diar_system = diar_system

        self.processor = AutoProcessor.from_pretrained(MODEL_ID)
        self.model = Qwen3ASRForConditionalGeneration.from_pretrained(
            MODEL_ID, dtype=getattr(torch, DTYPE)).to(self.device).eval()

        self._turns: dict[str, list[Segment]] = {}
        self._turns_lang: str | None = None

    # ------------------------------------------------------------------ #
    # Diarization: read, never recompute
    # ------------------------------------------------------------------ #

    def _stored_turns(self, language: str) -> dict[str, list[Segment]]:
        """Load `<diar_system>`'s pyannote timeline for one language.

        Text is dropped deliberately — only speaker and boundaries carry over.
        Keeping the baseline's transcript anywhere near this path would invite a
        row that silently mixes the two recognizers.
        """
        if self._turns_lang == language:
            return self._turns

        import pyarrow.parquet as pq

        path = DATA_DIR / "hyp" / self.diar_system / f"{language}.parquet"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. This system re-transcribes the "
                f"'{self.diar_system}' system's stored diarization, so that "
                "system must have run this language first."
            )
        table = pq.read_table(path, columns=["sample_id", "hyp_segments"])
        self._turns = {
            sid: [Segment(s["speaker"], float(s["start"]), float(s["end"]))
                  for s in segs]
            for sid, segs in zip(table["sample_id"].to_pylist(),
                                 table["hyp_segments"].to_pylist())
        }
        self._turns_lang = language
        return self._turns

    # ------------------------------------------------------------------ #
    # ASR
    # ------------------------------------------------------------------ #

    def _transcribe(self, chunk: np.ndarray, code: str) -> str:
        """One audio chunk -> text. Greedy, batch of one.

        Unbatched on purpose. CLAUDE.md's measurement on the baseline found that
        batch size alone shifts 13-22% of decoded transcripts, because padded
        frames are not masked properly and kernel selection varies with the batch
        dimension. That is tolerable for a corpus average and not tolerable here,
        where §4.3 classifies individual segments. The cost is wall time, which
        is recoverable; transcript instability is not.
        """
        inputs = self.processor.apply_transcription_request(
            audio=[chunk], language=code,
            # Pinned rather than inherited: the feature extractor happens to
            # default to 16 kHz, but the corpus's rate is a fact about our data
            # and should not depend on someone else's default staying put.
            audio_kwargs={"sampling_rate": SAMPLE_RATE},
        ).to(self.model.device, self.model.dtype)

        seconds = len(chunk) / SAMPLE_RATE
        with self.torch.inference_mode():
            out = self.model.generate(
                **inputs, max_new_tokens=_token_budget(seconds), do_sample=False)

        generated = out[:, inputs["input_ids"].shape[1]:]
        text = self.processor.decode(generated, return_format="transcription_only")[0]
        return (text or "").strip()

    def _transcribe_span(self, wav: np.ndarray, start: float, end: float,
                         code: str) -> str:
        """Transcribe `wav[start:end]`, windowed at MAX_ASR_CHUNK_SEC.

        The window matches the baseline's so both systems see the same unit of
        audio. Its original reason was IndicConformer's ONNX ceiling, which does
        not apply to Qwen3 — but changing the chunking would change what is being
        compared, and comparability is the whole point of this system.
        """
        lo = max(0, int(start * SAMPLE_RATE))
        hi = min(len(wav), int(end * SAMPLE_RATE))
        if hi <= lo or (end - start) < MIN_ASR_TURN_SEC:
            return ""

        step = int(MAX_ASR_CHUNK_SEC * SAMPLE_RATE)
        parts: list[str] = []
        for off in range(lo, hi, step):
            chunk_hi = min(off + step, hi)
            if chunk_hi - off < MIN_ASR_TURN_SEC * SAMPLE_RATE:
                continue
            text = self._transcribe(wav[off:chunk_hi], code)
            if text:
                parts.append(text)
        return " ".join(parts).strip()

    # ------------------------------------------------------------------ #
    # Placing text back on the timeline
    # ------------------------------------------------------------------ #

    @staticmethod
    def _words_for_group(turns: list[Segment], group: list[int],
                         text: str) -> dict[int, list[Word]]:
        """Split a merged span's transcript across the turns it covers.

        The baseline does this with real CTC word times. Qwen3 gives none and
        Hindi has no forced aligner (see the module docstring), so words are
        apportioned across the group's turns **in proportion to turn duration**
        and then spaced uniformly inside each turn.

        For the great majority of spans this is exact rather than approximate:
        merging leaves 10,278 spans from 12,501 turns on Hindi, so most groups
        hold a single turn and the only assumption is uniform word spacing within
        it. Speaker attribution — all WDER needs — is unaffected either way,
        since every turn in a group carries the same speaker by construction.
        """
        tokens = text.split()
        out: dict[int, list[Word]] = {i: [] for i in group}
        if not tokens:
            return out

        spans = [(i, max(turns[i].end - turns[i].start, 0.0)) for i in group]
        total = sum(d for _, d in spans)
        if total <= 0:
            spans = [(i, 1.0) for i in group]
            total = float(len(spans))

        # Largest-remainder apportionment: proportional counts that still sum to
        # len(tokens), so no recognised word is dropped or duplicated.
        exact = [len(tokens) * d / total for _, d in spans]
        counts = [int(x) for x in exact]
        for k in sorted(range(len(spans)), key=lambda j: exact[j] - counts[j],
                        reverse=True)[:len(tokens) - sum(counts)]:
            counts[k] += 1

        pos = 0
        for (i, _), n in zip(spans, counts):
            if n == 0:
                continue
            turn = turns[i]
            step = (turn.end - turn.start) / n if turn.end > turn.start else 0.0
            for k in range(n):
                out[i].append(Word(tokens[pos + k], turn.speaker,
                                   turn.start + k * step,
                                   turn.start + (k + 1) * step))
            pos += n
        return out

    # ------------------------------------------------------------------ #

    def run_record(self, rec: dict) -> Hypothesis:
        language = rec["language"]
        code = QWEN3_LANG.get(language)
        if code is None:
            raise ValueError(
                f"{language} is not configured for Qwen3-ASR; supported here: "
                f"{sorted(QWEN3_LANG)}")

        turns = self._stored_turns(language).get(rec["sample_id"])
        if turns is None:
            raise KeyError(
                f"{rec['sample_id']} has no stored '{self.diar_system}' "
                "diarization to re-transcribe")

        wav = rec["waveform"]
        texts: dict[int, list[str]] = {i: [] for i in range(len(turns))}
        words: list[Word] = []

        t0 = time.perf_counter()
        for group in merge_for_asr(turns, MERGE_SAME_SPEAKER_GAP_SEC):
            span_start = turns[group[0]].start
            span_end = max(turns[i].end for i in group)
            text = self._transcribe_span(wav, span_start, span_end, code)
            for i, ws in self._words_for_group(turns, group, text).items():
                words.extend(ws)
                texts[i].extend(w.text for w in ws)
        asr_seconds = time.perf_counter() - t0

        segments = [Segment(t.speaker, t.start, t.end, " ".join(texts[i]))
                    for i, t in enumerate(turns)]

        return Hypothesis(
            segments=segments,
            words=sorted(words, key=lambda w: (w.start, w.end)),
            word_time_source="interpolated_in_turn",
            diar_seconds=0.0,  # read from disk, not recomputed — that is the design
            asr_seconds=asr_seconds,
        )


class Qwen3OracleCascade(Qwen3Cascade):
    """Reference segmentation + Qwen3-ASR — this system's own WDER floor.

    Needed because the floor is **not** a property of the corpus alone. It is
    word-alignment slippage across segment boundaries, so it scales with how many
    words the recognizer emits inside each segment and how well they match the
    reference (CLAUDE.md measures r = +0.680 against WER). The IndicConformer
    oracle's floor therefore cannot be reused to correct a Qwen3 run, and
    `stats.wder_floor_correction` subtracts each clip's *own* oracle score.

    Without this, the Qwen3 DER->WDER correlation could only be reported raw, and
    so could not be set beside the baseline's floor-corrected +0.755 — which is
    the comparison the robustness claim rests on.

    Unlike `Qwen3Cascade` this reads no stored diarization: the reference
    timeline *is* the hypothesis timeline, so DER is 0 by construction and there
    is nothing to hold constant.
    """

    name = "qwen3_oracle"

    def run_record(self, rec: dict) -> Hypothesis:
        from rttm import segments_from_record

        language = rec["language"]
        code = QWEN3_LANG.get(language)
        if code is None:
            raise ValueError(f"{language} is not configured for Qwen3-ASR")

        wav = rec["waveform"]
        turns = segments_from_record(rec)

        t0 = time.perf_counter()
        segments: list[Segment] = []
        words: list[Word] = []
        for turn in turns:
            text = self._transcribe_span(wav, turn.start, turn.end, code)
            segments.append(Segment(turn.speaker, turn.start, turn.end, text))
            # Single-turn group: apportionment is trivial and the only assumption
            # is uniform word spacing within this reference segment.
            words.extend(self._words_for_group([turn], [0], text)[0])

        return Hypothesis(
            segments=segments,
            words=sorted(words, key=lambda w: (w.start, w.end)),
            word_time_source="interpolated_in_turn",
            diar_seconds=0.0,  # no diarization ran — that is the point
            asr_seconds=time.perf_counter() - t0,
        )


def stored_turn_digest(language: str, diar_system: str = "baseline") -> str:
    """Hash of a stored timeline, for asserting two systems share diarization.

    `scripts/check_qwen3_diarization.py` compares this against the timeline the
    scored `qwen3` rows carry. Equal digests mean DER and its components are
    identical by identity, which is the claim §5/§9 rests on.
    """
    import hashlib

    import pyarrow.parquet as pq

    path = DATA_DIR / "hyp" / diar_system / f"{language}.parquet"
    table = pq.read_table(path, columns=["sample_id", "hyp_segments"])
    h = hashlib.sha256()
    for sid, segs in sorted(zip(table["sample_id"].to_pylist(),
                                table["hyp_segments"].to_pylist())):
        h.update(sid.encode())
        for s in segs:
            h.update(f"{s['speaker']}|{s['start']:.6f}|{s['end']:.6f};".encode())
    return h.hexdigest()


__all__ = ["Qwen3Cascade", "Qwen3OracleCascade", "MODEL_ID", "QWEN3_LANG",
           "stored_turn_digest"]
