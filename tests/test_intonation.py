from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from shorts_factory.config import RenderConfig
from shorts_factory.intonation import IntonationSettings, PitchTrack, StableNote, correct_intonation, plan_corrections
from shorts_factory.intonation_media import (
    PCM_RATE, decode_intonation_audio, find_intonation_context, render_intonation_variant, source_revision,
)
from shorts_factory.library import LibraryStore
from shorts_factory.media import ffmpeg_executable
from shorts_factory.web_app import Dashboard


def _sample_phrase(*, mixed=False, vibrato=False, slide=False, stereo=True):
    rate = PCM_RATE
    t = np.arange(round(rate * .174)) / rate
    parts = []
    pitch = [60, 62, 64, 65, 67, 69, 71, 72, 74, 76, 77, 79]
    for i, midi in enumerate(pitch):
        error = 30 if i == 5 else -25 if i == 8 else [0, 2, -2][i % 3]
        f0 = 442.0 * 2 ** ((midi - 69 + error / 100) / 12)
        modulation = 28 * np.sin(2 * np.pi * 7 * t) if vibrato else 65 * np.linspace(-1, 1, len(t)) if slide else 0
        phase = np.cumsum(np.broadcast_to(f0 * 2 ** (modulation / 1200), t.shape)) * 2 * np.pi / rate
        fade = np.minimum(1, np.minimum(t, len(t) / rate - t) / .007)
        waveform = sum(level * np.sin(k * phase + .37 * k)
                       for k, level in enumerate((0., .22, .16, .10, .06, .04)))
        if mixed:
            waveform += .16 * np.sin(2 * np.pi * 143.3 * t) + .16 * np.sin(2 * np.pi * 332.3 * t)
        parts.append(waveform * fade)
    result = np.concatenate(parts).astype(np.float32)
    return np.column_stack((result, result * .81)) if stereo else result[:, None]


def _repetition_track(cents, gaps=None):
    values = np.asarray([frame for i, center in enumerate(cents)
                         for frame in [center] * 22 + [np.nan] * (gaps[i] if gaps else 32)])
    length = len(values)
    return PitchTrack(np.arange(length) * .008 + .02, values, np.full(length, .94),
                      np.ones(length), np.zeros(length, dtype=bool), np.ones(length, dtype=bool))


class IntonationTests(unittest.TestCase):
    def test_shift_is_measured_non_destructive_and_improves_the_note(self):
        source = _sample_phrase()
        original = source.copy()
        adjusted, report = correct_intonation(source, PCM_RATE, IntonationSettings())
        self.assertEqual(report["status"], "ready")
        self.assertAlmostEqual(report["reference_hz"], 442, delta=.7)
        self.assertTrue(1 <= report["applied_count"] <= 2)
        np.testing.assert_array_equal(source, original)
        self.assertEqual(adjusted.shape, source.shape)
        untouched = np.ones(len(source), dtype=bool)
        for edit in report["edits"]:
            a = round((edit["start"] - .001) * PCM_RATE)
            b = round((edit["end"] + .001) * PCM_RATE)
            untouched[a:b] = False
            middle = adjusted[a + 720:b - 720, 0]
            old = source[a + 720:b - 720, 0]
            hz = 442.0 * 2 ** ((edit["midi"] - 69) / 12)
            # Independent frequency check, not the YIN estimate in the report.
            bins = np.fft.rfftfreq(2**17, 1 / PCM_RATE)
            band = (bins > .96 * hz) & (bins < 1.04 * hz)
            def peak(x):
                spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x)), 2**17))
                return bins[band][int(np.argmax(spectrum[band]))]
            self.assertLess(abs(peak(middle) - hz), abs(peak(old) - hz))
            self.assertLessEqual(abs(edit["shift_cents"]), 10.0)
            self.assertLess(abs(edit["after_cents"]), abs(edit["before_cents"]))
        np.testing.assert_array_equal(adjusted[untouched], source[untouched])
        np.testing.assert_allclose(adjusted[:, 1], .81 * adjusted[:, 0], atol=1e-6)

    def test_chords_vibrato_slides_and_silence_stay_untouched(self):
        for expected, source in (
            ("mixed", _sample_phrase(mixed=True)),
            (None, _sample_phrase(vibrato=True)),
            (None, _sample_phrase(slide=True)),
            ("quiet", np.zeros((PCM_RATE, 2), dtype=np.float32)),
        ):
            with self.subTest(expected=expected, signal=source.shape):
                adjusted, report = correct_intonation(
                    source, PCM_RATE, IntonationSettings("short_notes", "moderate", 442.0),
                )
                self.assertEqual(report["applied_count"], 0)
                if expected:
                    self.assertEqual(report["reason"], expected)
                np.testing.assert_array_equal(adjusted, source)

    def test_repeated_note_retains_its_intentional_offset(self):
        # Three repetitions have the same deliberate +20 cent placement;
        # the fourth sits below them. A tempered snap would edit all three.
        centers = []
        for n, cents in enumerate((6920, 7100, 6920, 7300, 6890, 7400, 6920)):
            centers.extend([cents] * 22)
            centers.extend([np.nan, np.nan])
        values = np.asarray(centers)
        length = len(values)
        track = PitchTrack(np.arange(length) * .008 + .02, values, np.full(length, .98),
                           np.ones(length), np.zeros(length, dtype=bool), np.ones(length, dtype=bool))
        edits, _ = plan_corrections(track, IntonationSettings("short_notes", "gentle", 440.0))
        self.assertEqual(len(edits), 1)
        self.assertEqual(edits[0].reference, "context")
        self.assertEqual(edits[0].target_cents, 6920.0)
        self.assertGreater(edits[0].shift_cents, 0)

    def test_long_notes_are_not_corrected_and_weak_auto_reference_abstains(self):
        t = np.arange(PCM_RATE) / PCM_RATE
        mono = (.2 * np.sin(2 * np.pi * 448.5 * t)).astype(np.float32)[:, None]
        for settings in (IntonationSettings(), IntonationSettings("short_notes", "moderate", 440.0)):
            result, report = correct_intonation(mono, PCM_RATE, settings)
            np.testing.assert_array_equal(result, mono)
            self.assertEqual(report["applied_count"], 0)
            if settings.reference_hz is None:
                self.assertEqual(report["reason"], "uncertain_tuning")

    def test_auto_can_correct_by_matching_repetitions_without_a_global_a4(self):
        track = _repetition_track((5525., 6482., 5508., 5527.))
        edits, report = plan_corrections(track, IntonationSettings("short_notes", "moderate"))
        self.assertIsNone(report["reference_hz"])
        self.assertEqual(len(edits), 1)
        self.assertEqual(edits[0].target_cents, 5526.)
        self.assertEqual(edits[0].reference, "context")
        self.assertGreater(edits[0].shift_cents, 0)
        self.assertLessEqual(edits[0].shift_cents, 6.)

    def test_auto_does_not_count_adjacent_parts_of_one_note_or_conflicting_pitches(self):
        for track in (_repetition_track((5525., 5527., 6482., 5508.), (4, 32, 32, 32)),
                      _repetition_track((5525., 6482., 5508., 5536.))):
            edits, report = plan_corrections(track, IntonationSettings("short_notes"))
            self.assertFalse(edits)
            self.assertEqual(report["reason"], "uncertain_tuning")

    def test_cached_recording_adds_evidence_but_needs_a_repeat_close_by(self):
        settings = IntonationSettings("short_notes")
        distant = StableNote(0, 0, -32., -31.8, 5529., .91)
        track = _repetition_track((5508., 6482., 5525.))
        self.assertFalse(plan_corrections(track, settings)[0])
        edits, report = plan_corrections(track, settings, reference_notes=[distant])
        self.assertEqual(len(edits), 1)
        self.assertEqual(edits[0].target_cents, 5527.)
        self.assertIsNone(report["reference_hz"])
        far = StableNote(0, 0, -20., -19.8, 5527., .94)
        self.assertFalse(plan_corrections(_repetition_track((5508.,)), settings, reference_notes=[distant, far])[0])

    def test_cached_overview_must_match_recording_and_time_range(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clip = {"source": "https://youtu.be/id", "start": 20., "end": 30.}
            key = hashlib.sha256(b"youtube:id").hexdigest()[:20]
            cache = root / "output" / ".analysis_cache" / key
            cache.mkdir(parents=True)
            path = cache / "overview.mp4"
            path.write_bytes(b"x" * 2048)
            info = {"source": "https://www.youtube.com/watch?v=id", "file": path.name,
                    "info": {"id": "id", "duration": 60}}
            manifest = cache / "overview.json"
            manifest.write_text(json.dumps(info), encoding="utf-8")
            self.assertEqual(find_intonation_context(root, clip).path, path)
            self.assertIsNone(find_intonation_context(root, dict(clip, end=70)))
            info["info"]["id"] = "other"
            manifest.write_text(json.dumps(info), encoding="utf-8")
            self.assertIsNone(find_intonation_context(root, clip))

    def test_library_and_export_only_use_correction_after_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old, tuned, trimmed = root / "original.mp4", root / "tuned.mp4", root / "trimmed.mp4"
            for p in (old, tuned, trimmed):
                p.write_bytes(b"x" * 2048)
            dashboard = Dashboard(root)
            store = dashboard.library
            store._data["clips"] = [{"clip_id": "solo", "path": str(old),
                                     "audio_version": "original", "decision": "accepted",
                                     "overlay_position": "top", "start": 0.0, "end": 23.0}]
            rev = source_revision(old)
            store.register_intonation_result("solo", rev, tuned, {"status": "ready", "applied_count": 1})
            self.assertEqual(Path(store.accepted_clips()[0]["path"]), old)
            self.assertEqual(store.media_path("solo", "intonation"), tuned)
            store.update_clip("solo", {"audio_version": "intonation"})
            with patch("shorts_factory.web_app.create_violin_plus") as enhance:
                dashboard._ensure_accepted_violin_plus_versions()
                enhance.assert_not_called()
            self.assertEqual(Path(store.accepted_clips()[0]["path"]), tuned)
            self.assertEqual(dashboard.state()["library"]["clips"][0]["audio_version"], "intonation")
            store.register_trimmed_video("solo", trimmed, 0.0, 20.0)
            self.assertIsNone(store.media_path("solo", "intonation"))
            self.assertEqual(store.media_path("solo"), trimmed)
            with self.assertRaises(RuntimeError):
                store.register_intonation_result("solo", rev, tuned, {"status": "ready"})

    def test_dashboard_confirmation_and_known_accompaniment(self):
        with tempfile.TemporaryDirectory() as tmp:
            dashboard = Dashboard(Path(tmp))
            record = {"clip_id": "mixed", "source_title": "Violin and piano"}
            with patch.object(dashboard.library, "get_clip", return_value=record):
                with self.assertRaises(ValueError):
                    dashboard.start_intonation({"clip_id": "mixed", "solo_confirmed": True})
            with patch.object(dashboard.library, "get_clip", return_value={"clip_id": "solo"}):
                with self.assertRaises(ValueError):
                    dashboard.start_intonation({"clip_id": "solo", "solo_confirmed": "true"})

    def test_mp4_roundtrip_copies_encoded_video_exactly(self):
        ffmpeg = ffmpeg_executable()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source, target = folder / "source.mp4", folder / "tuned.mp4"
            signal = _sample_phrase(stereo=False)
            subprocess.run([
                ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                "-i", f"color=black:s=160x96:r=60:d={len(signal) / PCM_RATE}", "-f", "f32le", "-ar", str(PCM_RATE),
                "-ac", "1", "-i", "-", "-c:v", "libx264", "-c:a", "aac",
                "-y", str(source),
            ], input=signal.tobytes(), capture_output=True, check=True, timeout=30)
            original_hash = hashlib.sha256(source.read_bytes()).hexdigest()
            path, report = render_intonation_variant(
                source, target, IntonationSettings(), RenderConfig(), lambda msg: None,
            )
            self.assertEqual(path, target, report)
            self.assertEqual(report["settings"], asdict(IntonationSettings()))
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), original_hash)
            def video_hash(p):
                return subprocess.check_output([
                    ffmpeg, "-v", "error", "-i", str(p), "-map", "0:v:0",
                    "-c:v", "copy", "-f", "hash", "-",
                ])
            self.assertEqual(video_hash(path), video_hash(source))
            self.assertEqual(decode_intonation_audio(source).shape, decode_intonation_audio(target).shape)
