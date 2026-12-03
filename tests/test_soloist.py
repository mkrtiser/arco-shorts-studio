from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from shorts_factory.analysis import Candidate, Timeline, _visual_features, slice_timeline
from shorts_factory.config import AppConfig, RenderConfig
from shorts_factory.performer import pose_evidence
from shorts_factory.library import LibraryStore
from shorts_factory.pipeline import _confirmed_performer, _process_remote_economy
from shorts_factory.render import _apply_shot_color, _encode_visual_native


def timeline(length=20):
    return Timeline(interval=0.5, duration=length / 2, energy=list(range(length)),
                    flux=[1.] * length, motion=[1.] * length, sharpness=[1.] * length,
                    face_presence=[.1] * length, focus_x=[.36] * length,
                    focus_y=[.4] * length, focus_interval=.5,
                    subject_detected=[1.] * length, portrait_fit=[1.] * length,
                    performance_fit=[1.] * length, face_edge_risk=[0.] * length,
                    shot_changes=[0.] * length, soloist_evidence=[.5] * length,
                    subject_selection='reference_or_standing_violinist_v1')


class SoloistTests(unittest.TestCase):
    def test_slice_keeps_fractional_source_time_and_tracking(self):
        source = timeline()
        result = slice_timeline(source, 2.25, 5.25)
        self.assertEqual(result.duration, 3.)
        self.assertEqual(result.energy[0], 4.5)
        self.assertEqual(len(result.soloist_evidence), 6)
        self.assertEqual(result.subject_selection, source.subject_selection)
        self.assertTrue(_confirmed_performer(result, 0., 3.))

    def test_fallback_does_not_accept_an_unconfirmed_performer(self):
        source = timeline()
        source.subject_detected = [0.] * 20
        self.assertFalse(_confirmed_performer(source, 0, 9))

    def test_lut_color_is_equivalent_to_float_color(self):
        frame = np.random.default_rng(42).integers(0, 256, (40, 80, 3), dtype=np.uint8)
        gains = np.array([.97, 1.03, 1.08], dtype=np.float32)
        expected = np.clip(frame.astype(np.float32) * gains.reshape(1, 1, 3), 0, 255).astype(np.uint8)
        self.assertLessEqual(np.max(np.abs(_apply_shot_color(frame, gains).astype(int) - expected.astype(int))), 1)

    def test_standing_alone_does_not_make_a_conductor_a_violinist(self):
        points = np.zeros((39, 5))
        points[:, 3:] = 1.
        points[0, :2] = [100, 40]
        points[[2, 5], :2] = [[98, 39], [102, 39]]
        points[[11, 12], :2] = [[80, 70], [120, 70]]
        points[[23, 24], :2] = [[85, 130], [115, 130]]
        points[[25, 26], :2] = [[85, 190], [115, 190]]
        points[[27, 28], :2] = [[85, 250], [115, 250]]
        points[[15, 16], :2] = [[90, 105], [140, 63]]
        violin = pose_evidence(points)
        points[[15, 16], :2] = [[50, 155], [150, 160]]
        conductor = pose_evidence(points)
        self.assertGreater(violin['standing'], .8)
        self.assertGreater(violin['soloist'], conductor['soloist'] * 3)

    def test_body_identity_beats_seated_players_and_conductor(self):
        main = dict(x=.31, y=.34, width=.03, area=.002, confidence=.98,
                    standing=.9, violin=.8, soloist=.72, torso=.2,
                    hands=[[.35, .48], [.40, .42]])
        conductor = {**main, 'x': .58, 'violin': .01, 'soloist': .009}
        seated = {**main, 'x': .84, 'standing': .1, 'soloist': .08}
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / 'source.mp4'
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 5, (640, 360))
            for _ in range(10):
                writer.write(np.full((360, 640, 3), 120, dtype=np.uint8))
            writer.release()
            with patch('shorts_factory.analysis._create_proxy', return_value=video), \
                 patch('shorts_factory.performer.BodyDetector') as detector:
                detector.return_value.detect.return_value = [seated, conductor, main]
                result = _visual_features(video, Path(tmp), .2, lambda _: None, [])
            self.assertTrue(np.all((result[3] > .30) & (result[3] < .45)))
            self.assertTrue(np.all(np.asarray(result[6]) > .5))

    def test_native_dynamic_crop_retains_color_and_60fps(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'source.mp4'
            target = Path(tmp) / 'target.mp4'
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'mp4v'), 30, (640, 360))
            for _ in range(12):
                writer.write(np.full((360, 640, 3), (110, 125, 140), dtype=np.uint8))
            writer.release()
            track = timeline()
            track.focus_x = [.3779359] * 20  # Deliberately fractional pixel offset.
            _encode_visual_native(source, target, Candidate(1, 0, .3, 70, [], {}), track,
                                  RenderConfig(width=180, height=320, encoder_preset='ultrafast'), lambda _: None)
            capture = cv2.VideoCapture(str(target))
            ok, frame = capture.read()
            self.assertTrue(ok)
            self.assertAlmostEqual(capture.get(cv2.CAP_PROP_FPS), 60., places=1)
            self.assertEqual(frame.shape[:2], (320, 180))
            means = np.mean(frame, axis=(0, 1))
            self.assertLess(float(np.max(means) - np.min(means)), 55., 'Chroma corrupted by odd crop offset')
            capture.release()

    def test_remote_candidates_share_one_visual_analysis_and_keep_requested_count(self):
        source = timeline(180)
        candidates = [Candidate(index + 1, start, start + 19., 70., [], {})
                      for index, start in enumerate((5., 32., 60.))]
        def social(*_args, **_kwargs):
            return {'overall': 65, 'factors': {'first_second': 60, 'hook': 75,
                    'retention': 65, 'loop': 40}, 'loop_plan': {'pulse_score': 20}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = AppConfig()
            config.analysis.clips_per_video = 3
            with patch('shorts_factory.pipeline.download_scout_video', return_value=(root / 'preview.mp4', {'duration': 90, 'title': 'Concert'})), \
                 patch('shorts_factory.pipeline.analyze_audio_only', return_value=(source, candidates)), \
                 patch('shorts_factory.analysis.select_candidates', return_value=candidates), \
                 patch('shorts_factory.pipeline.analyze_video', return_value=(source, candidates)) as visual, \
                 patch('shorts_factory.pipeline.score_social_candidate', side_effect=social), \
                 patch('shorts_factory.pipeline._optimize_social_window', side_effect=lambda _t, _a, _b, left, right, *_args: (left, right, social())), \
                 patch('shorts_factory.pipeline.download_source_section') as download, \
                 patch('shorts_factory.pipeline._render_remote_prepared', side_effect=lambda item, **kw: {'rank': kw['accepted_rank']}) as render:
                result = _process_remote_economy('https://www.youtube.com/watch?v=abcdefghijk',
                                                 root / 'output/run/source_01', config, lambda _: None, [])
            self.assertEqual(len(result), 3)
            self.assertEqual(visual.call_count, 1)
            download.assert_not_called()  # No per-candidate preview downloads.
            self.assertEqual(render.call_count, 3)

    def test_reframing_preserves_choices_and_invalidates_old_render_variants(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = LibraryStore(root)
            old, new = root / 'old.mp4', root / 'new.mp4'
            old.write_bytes(b'old' * 400)
            new.write_bytes(b'new' * 400)
            store._data['clips'].append({'clip_id': 'chosen', 'path': str(old),
                'decision': 'accepted', 'title': 'Chosen title', 'start': 10, 'end': 29,
                'enhanced_path': 'old_enhanced.mp4', 'mastered_path': 'old_master.mp4',
                'creative': {'language': 'en', 'selected_id': 'custom', 'text': 'Chosen text',
                             'enabled': True, 'render_path': 'old_overlay.mp4'}})
            record = store.register_reframed_video('chosen', new, {'overall': 72})
            self.assertEqual(record['clip_id'], 'chosen')
            self.assertEqual(record['decision'], 'accepted')
            self.assertEqual(record['title'], 'Chosen title')
            self.assertEqual(record['creative']['text'], 'Chosen text')
            self.assertEqual(record['creative']['language'], 'en')
            self.assertFalse(record['creative']['render_path'])
            self.assertFalse(record['enhanced_path'])
            self.assertEqual(record['framing_previous_path'], str(old))
            self.assertTrue(old.is_file())


if __name__ == '__main__':
    unittest.main()
