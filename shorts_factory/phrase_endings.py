"""Find an audible release in the source, independently of the loop score."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .analysis import Timeline


@dataclass(frozen=True)
class PhraseEnd:
    time: float
    drop_db: float


class PhraseEndings:
    """Conservative detector of phrase releases, not a transcription model.

    A note can be quiet even when it continues. Require both a recent decay and
    a short, quieter period *after* the proposed cut. Evaluate the unmastered
    source, so digital fades, loop scores and social ranking cannot fake it.
    """

    def __init__(self, timeline: Timeline):
        self.interval = max(0.025, float(timeline.pulse_interval))
        self.level = 20.0 * np.log10(np.maximum(1e-7, timeline.audio_rms))
        self.attacks = np.asarray(timeline.pulse, dtype=np.float64)
        self.lookback = round(1.10 / self.interval)
        self.lookahead = math.ceil(0.30 / self.interval)
        # Don't mistake values padded past the end of the audio for a pause.
        self.size = min(self.level.size, math.floor(timeline.duration / self.interval + 1e-6))

    def can_assess(self, end: float) -> bool:
        index = round(end / self.interval)
        return self.interval <= 0.10 and self.lookback <= index <= self.size - self.lookahead

    def at(self, end: float) -> PhraseEnd | None:
        if not self.can_assess(end):
            return None
        i = round(end / self.interval)
        dt = self.interval
        edge = max(1, round(0.15 / dt))
        recent = self.level[i - self.lookback : i - round(0.25 / dt)]
        decay = self.level[i - round(0.45 / dt) : i - round(0.20 / dt)]
        playing = float(np.percentile(recent, 80))
        release = float(np.percentile(self.level[i - edge : i], 65))
        after = float(np.percentile(self.level[i : i + self.lookahead], 80))
        drop = playing - max(release, after)
        if not (playing > -60.0 and drop >= 14.0 and float(np.median(decay)) - release >= 4.0):
            return None
        if self.attacks.size >= i + self.lookahead and drop < 20.0:
            attacks = self.attacks[i - edge : i + self.lookahead]
            if float(np.percentile(attacks, 80)) > 0.48:
                return None
        return PhraseEnd(round(end, 3), drop)

    def near(self, minimum: float, maximum: float, preferred: float) -> list[PhraseEnd]:
        """One candidate per release; don't linger well into a long pause."""
        first = max(self.lookback, math.ceil(minimum / self.interval - 1e-6))
        last = min(self.size - self.lookahead, math.floor(maximum / self.interval + 1e-6))
        groups: list[list[PhraseEnd]] = []
        group: list[PhraseEnd] = []
        for index in range(first, last + 1):
            cue = self.at(index * self.interval)
            if cue:
                group.append(cue)
            elif group:
                groups.append(group)
                group = []
        if group:
            groups.append(group)
        # Keep about 100 ms of real decay after the first safe point, if the
        # next attack hasn't started. One or two bins of margin is enough.
        margin = round(0.10 / self.interval)
        choices = [group[min(margin, len(group) - 1)] for group in groups]
        return sorted(choices, key=lambda cue: (abs(cue.time - preferred), -cue.drop_db))


def mark_natural_ending(social: dict, cue: PhraseEnd, original_end: float) -> dict:
    """Keep the final music and image intact rather than bridging to frame one."""
    return {
        **social,
        "ending_plan": {
            "kind": "release",
            "shift_seconds": round(cue.time - original_end, 3),
        },
        "loop_plan": {
            **(social.get("loop_plan") or {}),
            "renderable": False,
            "natural_ending_fallback": True,
        },
    }
