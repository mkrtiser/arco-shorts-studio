from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from shorts_factory.analysis import Timeline, _audio_rms_envelope, slice_timeline
from shorts_factory.config import AnalysisConfig
from shorts_factory.library import LibraryStore
from shorts_factory.phrase_endings import PhraseEndings
from shorts_factory.pipeline import _complete_musical_ending, _social_moment_priority


def _example():
    t = np.arange(0.0, 32.0, 0.05)
    # Stable playing, final note with a .55 s decay, then a genuine rest.
    db = np.interp(t, [0, 22.10, 22.65, 24.0, 24.05, 32], [-18, -18, -50, -50, -18, -18])
    playing = np.full(64, 0.12).tolist()
    visible = np.ones(160).tolist()
    return Timeline(
        0.5, 32.0, playing, playing, playing, playing, playing, [0.35] * 160, [0.4] * 160,
        focus_interval=0.2, subject_detected=visible, portrait_safe=visible,
        portrait_fit=visible, performance_fit=visible, subject_selection="test",
        audio_rms=np.power(10, db / 20).tolist(), pulse=np.zeros(len(t)).tolist(),
    )


def _social(loop=False):
    return {"overall": 80, "loop_plan": {"renderable": loop},
            "factors": {"first_second": 80, "hook": 82, "retention": 72}}


class PhraseEndingTests(unittest.TestCase):
    def test_rms_samples_at_pulse_resolution_follow_the_tail(self):
        samples = np.repeat([0.2, -0.1, 0.025], [800, 800, 400])
        np.testing.assert_allclose(_audio_rms_envelope(samples, 16000, 0.05), [0.2, 0.1, 0.025])
        window = slice_timeline(_example(), 20, 24)
        self.assertEqual(len(window.audio_rms), 80)
        self.assertTrue(PhraseEndings(window).near(2.0, 3.8, 2.0))

    def test_held_note_and_short_between_note_gap_are_not_endings(self):
        timeline = _example()
        timeline.audio_rms = [0.13] * len(timeline.audio_rms)
        timeline.audio_rms[440:442] = [0.002, 0.002]
        self.assertEqual(PhraseEndings(timeline).near(19.0, 24.0, 20.0), [])

    def test_completes_phrase_even_if_the_old_loop_scored_well(self):
        timeline = _example()
        with patch("shorts_factory.pipeline.score_social_candidate", return_value=_social(loop=True)) as score:
            end, social = _complete_musical_ending(
                timeline, 1.0, 20.0, _social(loop=True), AnalysisConfig(),
                latest_end=29.0, is_duplicate_end=lambda _: False,
            )
        self.assertTrue(22.45 <= end <= 22.80)
        score.assert_called_once_with(timeline, 1.0, end, None)
        self.assertEqual(social["ending_plan"]["kind"], "release")
        self.assertFalse(social["loop_plan"]["renderable"])
        self.assertGreater(_social_moment_priority(social), _social_moment_priority(_social()))

    def test_respects_max_length_and_skips_unsafe_extension(self):
        timeline = _example()
        for config, source_limit, duplicate in (
            (AnalysisConfig(max_clip_length_seconds=20.0), 32.0, False),
            (AnalysisConfig(adaptive_duration=False), 32.0, False),
            (AnalysisConfig(), 22.0, False),
            (AnalysisConfig(), 32.0, True),
        ):
            with self.subTest(config=config, source_limit=source_limit, duplicate=duplicate):
                end, social = _complete_musical_ending(
                    timeline, 1.0, 20.0, _social(), config,
                    latest_end=source_limit, is_duplicate_end=lambda _: duplicate,
                )
                self.assertEqual(end, 20.0)
                self.assertEqual(social["ending_plan"]["kind"], "unconfirmed")
        timeline.subject_detected[101:] = [0.] * 59  # Soloist disappears from the tail.
        timeline.shot_changes = [0.] * 160
        timeline.shot_changes[101] = 1.0
        end, _ = _complete_musical_ending(
            timeline, 1.0, 20.0, _social(), AnalysisConfig(),
            latest_end=29.0, is_duplicate_end=lambda _: False,
        )
        self.assertEqual(end, 20.0)

    def test_existing_release_and_no_audio_are_left_in_place(self):
        timeline = _example()
        initial = _social(loop=True)
        at_release = PhraseEndings(timeline).near(22, 24, 22)[0]
        end, social = _complete_musical_ending(
            timeline, 1.0, at_release.time, initial, AnalysisConfig(),
            latest_end=29.0, is_duplicate_end=lambda _: False,
        )
        self.assertEqual(end, at_release.time)
        self.assertFalse(social["loop_plan"]["renderable"])
        timeline.audio_rms = []
        end, social = _complete_musical_ending(
            timeline, 1.0, 20.0, initial, AnalysisConfig(),
            latest_end=29.0, is_duplicate_end=lambda _: False,
        )
        self.assertEqual(end, 20.0)
        self.assertIs(social, initial)

    def test_replaced_master_keeps_the_same_card_and_extends_trim_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = LibraryStore(root)
            old = root / "old.mp4"
            edited = root / "trim.mp4"
            new = root / "new.mp4"
            for file in (old, edited, new):
                file.write_bytes(b"x" * 2048)
            store._data["clips"].append({
                "clip_id": "same", "start": 259.65, "end": 279.9,
                "base_start": 259.65, "base_end": 279.90,
                "path": str(old), "trimmed_path": str(edited), "decision": "accepted",
            })
            record = store.register_reframed_video(
                "same", new, _social(), extension=(259.65, 279.9, 282.9),
                audio_fingerprint=[0.1, 0.2],
            )
            self.assertEqual((record["clip_id"], record["decision"]), ("same", "accepted"))
            self.assertEqual((record["start"], record["end"], record["base_end"]), (259.65, 282.9, 282.9))
            self.assertEqual((record["trim_start_seconds"], record["trim_end_seconds"]), (0.0, 23.25))
            self.assertEqual(store.media_path("same"), new)
            self.assertTrue(edited.is_file() and old.is_file())
            self.assertEqual(record["audio_fingerprint"], [0.1, 0.2])
            with self.assertRaises(ValueError):
                store.register_reframed_video("same", old, _social(), extension=(259.65, 279.9, 284.0))
            self.assertEqual(store.get_clip("same")["end"], 282.9)
