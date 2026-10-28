"""A cascade whose diarization was computed elsewhere: stored turns -> frozen ASR.

Used for the second diarizer (DiariZen), which lives in its own interpreter and
cannot be loaded beside IndicConformer. `scripts/run_diarizen.py` writes the
turns; this reads them and transcribes.

**The ASR half is the baseline's, by inheritance and not by imitation.**
`StoredDiarizationCascade` subclasses `BaselineCascade` and replaces only the
callable that produces turns, so span merging, windowing, word timing and the
mapping of words back onto turns are the same code path, not a copy that could
drift. The oracle run is therefore a valid floor for this system too: it holds
the recognizer fixed, and the recognizer here is identical.
"""

from __future__ import annotations

import json
from pathlib import Path

from asr_diarize import BaselineCascade, Hypothesis, IndicConformerAsr
from constants import DATA_DIR
from rttm import Segment

DIAR_DIR = DATA_DIR / "diar"


def load_turns(source: str, language: str) -> dict[str, list[Segment]]:
    """Stored turns for one language, keyed by `sample_id`, in time order."""
    path = DIAR_DIR / source / f"{language}.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"no stored {source} turns for {language} at {path} — "
            f"run scripts/run_{source}.py in its own interpreter first")
    turns: dict[str, list[Segment]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            segs = [Segment(t["speaker"], float(t["start"]), float(t["end"]))
                    for t in rec["turns"] if t["end"] > t["start"]]
            # pyannote emits turns sorted by start; the baseline's merging of
            # same-speaker neighbours assumes that order.
            turns[rec["sample_id"]] = sorted(segs, key=lambda s: (s.start, s.end))
    return turns


class StoredDiarizationCascade(BaselineCascade):
    """Stored turns from ``source`` -> IndicConformer CTC, via the baseline's own run()."""

    source = "diarizen"
    name = "diarizen"

    def __init__(self, device: str = "cuda"):
        # Deliberately not calling BaselineCascade.__init__: it would load
        # pyannote, which this system never uses.
        self.asr = IndicConformerAsr(device)
        self._turns: dict[str, dict[str, list[Segment]]] = {}

    def run_record(self, rec: dict) -> Hypothesis:
        lang = rec["language"]
        if lang not in self._turns:
            self._turns[lang] = load_turns(self.source, lang)
        turns = self._turns[lang].get(rec["sample_id"])
        if turns is None:
            raise KeyError(f"no stored {self.source} turns for {rec['sample_id']}")
        self.diarizer = lambda wav: turns
        return self.run(rec["waveform"], lang)
