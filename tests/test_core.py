from __future__ import annotations

import tempfile
import unittest
import csv
import json
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

import numpy as np

from shorts_factory.analysis import (
    Candidate,
    Timeline,
    _estimate_intonation_quality,
    _performer_focus_track,
    _stable_track,
    _violinist_composition_x,
    audio_fingerprint,
    audio_fingerprints_match,
    robust_normalize,
    select_candidates,
)
from shorts_factory.config import AnalysisConfig, AppConfig, RenderConfig, SearchConfig
from shorts_factory.creative import creative_pack_for_clip
from shorts_factory.report import posting_slots, write_schedule
from shorts_factory.social_platforms import (
    begin_tiktok_oauth,
    integration_status,
    save_platform_credentials,
    save_tiktok_client,
)
from shorts_factory.youtube_upload import _parse_publish_at
from shorts_factory.youtube_search import SearchResult, _build_search_queries, rank_search_results
from shorts_factory.web_app import Dashboard, _acquire_server_lock
from shorts_factory.library import youtube_id_from_url
from shorts_factory.instagram_assistant import build_instagram_caption
from shorts_factory.tiktok_studio_assistant import (
    match_tiktok_posts_to_clips,
    parse_tiktok_studio_overview,
)
from shorts_factory.library import LibraryStore
from shorts_factory.media import (
    YOUTUBE_CLIENT_PROFILES,
    YouTubeNetworkBlockedError,
    _retryable_youtube_media_error,
    _section_download_profiles,
    youtube_network_access_denied,
    ytdlp_media_options,
)
from shorts_factory.pipeline import (
    PipelineResult,
    _allowed_cut_count,
    _allowed_identity_gap,
    _optimize_social_window,
    _process_full_source,
    _range_is_duplicate,
    _refine_to_confirmed_shots,
    _social_quality_tier,
    process_sources,
)
from shorts_factory.render import (
    _compose_vertical,
    _focus_at,
    _mastering_filter,
    _overlay_lines,
    _parse_loudnorm_measurement,
    _loop_bridge_frame,
    _renderable_loop_plan,
    _shot_color_parameters,
    detect_mastering_profile,
    violin_plus_path,
)
from shorts_factory.social_score import (
    PLATFORM_CRITICAL_FLOORS,
    PLATFORM_WEIGHTS,
    _importance_weighted_score,
    score_social_candidate,
    tracking_window_metrics,
)


def _metronome_pulse(
    duration: float,
    period: float = 0.5,
    interval: float = 0.05,
    phase: float = 0.0,
) -> list[float]:
    pulse = np.zeros(int(round(duration / interval)), dtype=np.float64)
    for time_value in np.arange(phase, duration, period):
        index = int(round(time_value / interval))
        if 0 <= index < pulse.size:
            pulse[index] = 1.0
    return pulse.tolist()


class AnalysisTests(unittest.TestCase):
    def test_windows_socket_access_denial_is_recognized(self) -> None:
        error = RuntimeError(
            "HTTPSConnection(host='www.youtube.com', port=443): "
            "Failed to establish a new connection: [WinError 10013] access denied"
        )
        self.assertTrue(youtube_network_access_denied(error))

    def test_network_policy_failure_does_not_try_fallback_sources(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch(
                "shorts_factory.pipeline._process_remote_economy",
                side_effect=YouTubeNetworkBlockedError("blocked"),
            ) as process_remote:
                with self.assertRaises(YouTubeNetworkBlockedError):
                    process_sources(
                        ["https://www.youtube.com/watch?v=selected"],
                        Path(temp_dir),
                        AppConfig(),
                        rights_confirmed=True,
                        fallback_sources=[
                            "https://www.youtube.com/watch?v=fallback-one",
                            "https://www.youtube.com/watch?v=fallback-two",
                        ],
                        progress=lambda _message: None,
                    )

        self.assertEqual(process_remote.call_count, 1)

    def test_unavailable_selected_source_is_replaced_automatically(self) -> None:
        replacement_clip = {
            "start": 10.0,
            "end": 29.0,
            "score": 72.0,
            "social": {"overall": 72},
            "source": "https://www.youtube.com/watch?v=working",
            "source_url": "https://www.youtube.com/watch?v=working",
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            output_root = Path(temp_dir)
            report_path = output_root / "review.html"
            schedule_path = output_root / "schedule.csv"
            with (
                patch(
                    "shorts_factory.pipeline._process_remote_economy",
                    side_effect=[
                        RuntimeError("This video is not available"),
                        [replacement_clip],
                    ],
                ) as process_remote,
                patch(
                    "shorts_factory.pipeline.write_report",
                    return_value=(report_path, schedule_path),
                ),
            ):
                result = process_sources(
                    ["https://www.youtube.com/watch?v=missing"],
                    output_root,
                    AppConfig(),
                    rights_confirmed=True,
                    fallback_sources=[
                        "https://www.youtube.com/watch?v=working",
                        "https://www.youtube.com/watch?v=unused",
                    ],
                    progress=lambda _message: None,
                )

        self.assertEqual(process_remote.call_count, 2)
        self.assertEqual(len(result.clips), 1)
        self.assertIn("недоступна", result.errors[0])

    def test_full_source_fallback_fills_requested_clip_count(self) -> None:
        timeline = Timeline(
            interval=1.0,
            duration=90.0,
            energy=np.ones(90).tolist(),
            flux=np.ones(90).tolist(),
            motion=np.ones(90).tolist(),
            sharpness=np.ones(90).tolist(),
            face_presence=np.ones(90).tolist(),
            focus_x=np.full(450, 0.5).tolist(),
            focus_y=np.full(450, 0.45).tolist(),
            shot_changes=np.zeros(450).tolist(),
            focus_interval=0.2,
            subject_detected=np.ones(450).tolist(),
        )
        candidates = [
            Candidate(rank=index, start=float(index * 20), end=float(index * 20 + 19),
                      score=70.0 - index, reasons=[], components={})
            for index in range(1, 4)
        ]

        def weak_social_window(_timeline, start, end, *_args):
            return start, end, {
                "overall": 60,
                "factors": {
                    "first_second": 50,
                    "hook": 70,
                    "retention": 50,
                    "loop": 45,
                },
                "loop_plan": {"pulse_score": 20},
            }

        with tempfile.TemporaryDirectory() as temp_dir:
            output_root = Path(temp_dir)
            with (
                patch(
                    "shorts_factory.pipeline.download_source",
                    return_value=(output_root / "source.mp4", {"title": "Test"}),
                ),
                patch(
                    "shorts_factory.pipeline.analyze_video",
                    return_value=(timeline, candidates),
                ),
                patch(
                    "shorts_factory.pipeline._optimize_social_window",
                    side_effect=weak_social_window,
                ),
                patch(
                    "shorts_factory.pipeline.render_clip",
                    side_effect=lambda _video, clip_dir, candidate, *_args, **_kwargs:
                        clip_dir / f"clip_{candidate.rank}.mp4",
                ),
            ):
                records = _process_full_source(
                    "source.mp4",
                    output_root / "run",
                    AppConfig(analysis=AnalysisConfig(clips_per_video=3)),
                    lambda _message: None,
                    [],
                )

        self.assertEqual(len(records), 3)
        self.assertTrue(all(
            record["social"]["selection_mode"] == "best_available"
            for record in records
        ))

    def test_identity_gap_allows_only_a_brief_intentional_cutaway(self) -> None:
        self.assertEqual(_allowed_identity_gap(10.0), 0.8)
        self.assertAlmostEqual(_allowed_identity_gap(23.0), 1.2)
        self.assertEqual(_allowed_identity_gap(33.0), 1.2)

    def test_rubato_fallback_never_relaxes_the_80_percent_hook(self) -> None:
        fallback = {
            "factors": {
                "first_second": 91, "hook": 100, "retention": 57, "loop": 62,
            },
            "loop_plan": {"pulse_score": 43},
        }
        strict = {
            "factors": {
                "first_second": 91, "hook": 100, "retention": 61, "loop": 62,
            },
            "loop_plan": {"pulse_score": 55},
        }
        weak_hook = {
            "factors": {
                "first_second": 91, "hook": 79, "retention": 70, "loop": 70,
            },
            "loop_plan": {"pulse_score": 70},
        }
        self.assertEqual(_social_quality_tier(fallback), 1)
        self.assertEqual(_social_quality_tier(strict), 2)
        self.assertEqual(_social_quality_tier(weak_hook), 0)

    def test_platform_score_contains_only_content_signals(self) -> None:
        self.assertTrue(all(
            not {"duration", "framing", "continuity", "technical", "intonation"}
            & set(weights)
            for weights in PLATFORM_WEIGHTS.values()
        ))

    def test_loop_is_a_bonus_and_never_vetoes_release_ready_content(self) -> None:
        social = {
            "factors": {
                "first_second": 88, "hook": 86, "retention": 68,
                "payoff": 72, "loop": 5,
            },
            "loop_plan": {"pulse_score": 0},
            "eligibility": {"passed": True},
        }
        self.assertEqual(_social_quality_tier(social), 2)

    def test_critical_hook_failure_hurts_more_than_secondary_sharpness(self) -> None:
        common = {key: 0.82 for key in PLATFORM_WEIGHTS["youtube"]}
        weak_hook = {**common, "hook": 0.25}
        weak_technical = {**common, "technical": 0.25}
        hook_score, _ = _importance_weighted_score(
            weak_hook, PLATFORM_WEIGHTS["youtube"], PLATFORM_CRITICAL_FLOORS["youtube"]
        )
        technical_score, _ = _importance_weighted_score(
            weak_technical, PLATFORM_WEIGHTS["youtube"], PLATFORM_CRITICAL_FLOORS["youtube"]
        )
        self.assertLess(hook_score, technical_score - 0.12)

    def test_secondary_strengths_cannot_hide_critical_failure(self) -> None:
        excellent_except_hook = {key: 0.95 for key in PLATFORM_WEIGHTS["tiktok"]}
        excellent_except_hook["hook"] = 0.12
        balanced = {key: 0.70 for key in PLATFORM_WEIGHTS["tiktok"]}
        uneven_score, details = _importance_weighted_score(
            excellent_except_hook,
            PLATFORM_WEIGHTS["tiktok"],
            PLATFORM_CRITICAL_FLOORS["tiktok"],
        )
        balanced_score, _ = _importance_weighted_score(
            balanced, PLATFORM_WEIGHTS["tiktok"], PLATFORM_CRITICAL_FLOORS["tiktok"]
        )
        self.assertLess(uneven_score, balanced_score)
        self.assertIn("hook", details["failing_critical"])

    def test_social_score_rewards_hook_framing_and_continuity(self) -> None:
        length = 30
        good_energy = np.linspace(0.20, 0.65, length)
        good_energy[:3] = [0.82, 0.76, 0.70]
        common = dict(
            interval=1.0, duration=30.0,
            flux=np.linspace(0.15, 0.55, length).tolist(),
            focus_x=np.full(length, 0.5).tolist(),
            focus_y=np.full(length, 0.45).tolist(),
        )
        good = Timeline(
            **common,
            energy=good_energy.tolist(), motion=np.linspace(0.2, 0.6, length).tolist(),
            sharpness=np.full(length, 180.0).tolist(), face_presence=np.ones(length).tolist(),
            shot_changes=np.zeros(length).tolist(), subject_visibility=0.92,
            partial_face_ratio=0.0, portrait_safe_ratio=0.98,
        )
        poor = Timeline(
            **common,
            energy=np.linspace(0.30, 0.20, length).tolist(), motion=np.zeros(length).tolist(),
            sharpness=np.full(length, 8.0).tolist(), face_presence=np.full(length, 0.2).tolist(),
            shot_changes=([0.0, 1.0] * 15), subject_visibility=0.25,
            partial_face_ratio=0.18, portrait_safe_ratio=0.35,
        )
        good_score = score_social_candidate(good, 0.0, 27.0)
        poor_score = score_social_candidate(poor, 0.0, 27.0)
        self.assertGreater(good_score["overall"], poor_score["overall"])
        self.assertEqual(set(good_score["platforms"]), {"youtube", "tiktok", "instagram", "facebook"})
        self.assertEqual(good_score["model_version"], 11)
        self.assertEqual(sum(good_score["factor_importance"].values()), 100)
        self.assertEqual(good_score["factor_importance"], {
            "first_second": 28,
            "hook": 22,
            "retention": 20,
            "visual_focus": 15,
            "payoff": 10,
            "loop": 5,
        })
        self.assertGreater(good_score["factor_importance"]["retention"], good_score["factor_importance"]["loop"])
        self.assertNotIn("technical", good_score["factor_importance"])
        self.assertIn("technical", good_score["eligibility"]["checks"])
        self.assertEqual(good_score["meaning"], "потенциал до публикации, не вероятность просмотров")

    def test_sustained_classical_phrase_counts_as_hook_and_retention(self) -> None:
        length = 20
        common = dict(
            interval=1.0, duration=20.0,
            flux=np.linspace(0.05, 0.30, length).tolist(),
            motion=np.linspace(0.20, 0.55, length).tolist(),
            sharpness=np.full(length, 140.0).tolist(),
            face_presence=np.ones(length).tolist(),
            focus_x=np.full(length, 0.5).tolist(),
            focus_y=np.full(length, 0.45).tolist(),
            shot_changes=np.zeros(length).tolist(),
            subject_visibility=0.92, portrait_safe_ratio=0.96,
        )
        audible = Timeline(**common, energy=np.linspace(0.12, 0.20, length).tolist())
        nearly_silent = Timeline(
            **common, energy=np.linspace(0.000012, 0.000020, length).tolist()
        )
        audible_score = score_social_candidate(audible, 0.0, 20.0)["factors"]
        quiet_score = score_social_candidate(nearly_silent, 0.0, 20.0)["factors"]
        self.assertGreater(audible_score["hook"], quiet_score["hook"] + 10)
        self.assertGreater(audible_score["retention"], quiet_score["retention"] + 10)

    def test_first_second_cannot_be_rescued_by_a_later_accent(self) -> None:
        length = 20
        strong_energy = np.full(length, 0.34)
        strong_flux = np.full(length, 0.28)
        strong_motion = np.full(length, 0.30)
        strong_energy[0], strong_flux[0], strong_motion[0] = 0.90, 0.92, 0.88
        delayed_energy = strong_energy.copy()
        delayed_flux = strong_flux.copy()
        delayed_motion = strong_motion.copy()
        delayed_energy[0], delayed_flux[0], delayed_motion[0] = 0.12, 0.08, 0.05
        delayed_energy[1], delayed_flux[1], delayed_motion[1] = 0.90, 0.92, 0.88
        common = dict(
            interval=1.0, duration=20.0,
            sharpness=np.full(length, 150.0).tolist(),
            face_presence=np.ones(length).tolist(),
            focus_x=np.full(length, 0.5).tolist(),
            focus_y=np.full(length, 0.45).tolist(),
            shot_changes=np.zeros(length).tolist(), subject_visibility=0.95,
            portrait_safe_ratio=0.98,
        )
        immediate = Timeline(
            **common, energy=strong_energy.tolist(), flux=strong_flux.tolist(),
            motion=strong_motion.tolist(),
        )
        delayed = Timeline(
            **common, energy=delayed_energy.tolist(), flux=delayed_flux.tolist(),
            motion=delayed_motion.tolist(),
        )
        immediate_score = score_social_candidate(immediate, 0.0, 20.0)
        delayed_score = score_social_candidate(delayed, 0.0, 20.0)
        self.assertGreater(
            immediate_score["factors"]["first_second"],
            delayed_score["factors"]["first_second"] + 20,
        )
        self.assertGreater(immediate_score["overall"], delayed_score["overall"])

    def test_loop_compares_musical_and_visual_boundaries(self) -> None:
        length = 20
        energy = np.asarray([0.2, 0.3, *np.linspace(0.35, 0.65, 16), 0.2, 0.3])
        flux = np.asarray([0.15, 0.25, *np.linspace(0.3, 0.6, 16), 0.15, 0.25])
        motion = np.asarray([0.25, 0.35, *np.linspace(0.4, 0.7, 16), 0.25, 0.35])
        common = dict(
            interval=1.0, duration=20.0, energy=energy.tolist(), flux=flux.tolist(),
            sharpness=np.full(length, 150.0).tolist(),
            focus_x=np.full(length, 0.5).tolist(), focus_y=np.full(length, 0.45).tolist(),
            shot_changes=np.zeros(length).tolist(), subject_visibility=0.9,
            portrait_safe_ratio=0.96,
            pulse_interval=0.05, pulse=_metronome_pulse(20.0),
        )
        matched = Timeline(
            **common, motion=motion.tolist(), face_presence=np.ones(length).tolist()
        )
        mismatched_motion = motion.copy()
        mismatched_motion[-2:] = 0.95
        mismatched_faces = np.ones(length)
        mismatched_faces[-2:] = 0.0
        mismatched = Timeline(
            **common,
            motion=mismatched_motion.tolist(),
            face_presence=mismatched_faces.tolist(),
        )
        good_loop = score_social_candidate(matched, 0.0, 20.0)["factors"]["loop"]
        poor_loop = score_social_candidate(mismatched, 0.0, 20.0)["factors"]["loop"]
        self.assertGreater(good_loop, poor_loop + 8)

    def test_loop_plan_recognizes_same_pitch_class(self) -> None:
        length = 20
        chroma = np.zeros((length, 12))
        chroma[:, 4] = 0.25
        chroma[:3] = 0.0
        chroma[-3:] = 0.0
        chroma[:3, 0] = 1.0
        chroma[-3:, 0] = 1.0
        timeline = Timeline(
            interval=1.0, duration=20.0,
            energy=np.linspace(0.2, 0.4, length).tolist(),
            flux=np.linspace(0.2, 0.5, length).tolist(),
            motion=np.linspace(0.2, 0.5, length).tolist(),
            sharpness=np.full(length, 150.0).tolist(),
            face_presence=np.ones(length).tolist(),
            focus_x=np.full(length, 0.5).tolist(), focus_y=np.full(length, 0.45).tolist(),
            shot_changes=np.zeros(length).tolist(), subject_visibility=0.95,
            portrait_safe_ratio=0.98, chroma=chroma.tolist(),
            pulse_interval=0.05, pulse=_metronome_pulse(20.0),
        )
        score = score_social_candidate(timeline, 0.0, 20.0)
        self.assertEqual(score["loop_plan"]["style"], "same_note")
        self.assertGreaterEqual(score["loop_plan"]["same_note"], 55)

    def test_loop_plan_recognizes_dominant_resolution(self) -> None:
        length = 20
        chroma = np.zeros((length, 12))
        chroma[:, 2] = 0.5
        chroma[:3] = 0.0
        chroma[-3:] = 0.0
        chroma[:3, 0] = 1.0
        chroma[-3:, 7] = 1.0
        timeline = Timeline(
            interval=1.0, duration=20.0,
            energy=np.full(length, 0.30).tolist(),
            flux=np.full(length, 0.40).tolist(),
            motion=np.full(length, 0.40).tolist(),
            sharpness=np.full(length, 150.0).tolist(),
            face_presence=np.ones(length).tolist(),
            focus_x=np.full(length, 0.5).tolist(), focus_y=np.full(length, 0.45).tolist(),
            shot_changes=np.zeros(length).tolist(), subject_visibility=0.95,
            portrait_safe_ratio=0.98, chroma=chroma.tolist(),
            pulse_interval=0.05, pulse=_metronome_pulse(20.0),
        )
        plan = score_social_candidate(timeline, 0.0, 20.0)["loop_plan"]
        self.assertEqual(plan["style"], "dominant_resolution")
        self.assertGreaterEqual(plan["dominant_resolution"], 70)

    def test_loop_pulse_keeps_metronome_running_across_boundary(self) -> None:
        length = 20
        good_pulse = np.asarray(_metronome_pulse(20.0))
        bad_pulse = good_pulse.copy()
        bad_pulse[300:] = 0.0
        for time_value in np.arange(15.2, 20.0, 0.5):
            bad_pulse[int(round(time_value / 0.05))] = 1.0
        common = dict(
            interval=1.0, duration=20.0,
            energy=np.full(length, 0.35).tolist(),
            flux=np.full(length, 0.45).tolist(),
            motion=np.full(length, 0.45).tolist(),
            sharpness=np.full(length, 150.0).tolist(),
            face_presence=np.ones(length).tolist(),
            focus_x=np.full(length, 0.5).tolist(),
            focus_y=np.full(length, 0.45).tolist(),
            shot_changes=np.zeros(length).tolist(), subject_visibility=0.95,
            portrait_safe_ratio=0.98, pulse_interval=0.05,
        )
        good = Timeline(**common, pulse=good_pulse.tolist())
        bad = Timeline(**common, pulse=bad_pulse.tolist())
        good_plan = score_social_candidate(good, 0.0, 20.0)["loop_plan"]
        bad_plan = score_social_candidate(bad, 0.0, 20.0)["loop_plan"]
        self.assertGreater(good_plan["pulse_score"], bad_plan["pulse_score"] + 20)
        self.assertAlmostEqual(good_plan["tempo_bpm"], 120, delta=2)
        self.assertGreaterEqual(good_plan["beat_alignment"], 90)

    def test_missing_performer_in_first_three_seconds_lowers_hook(self) -> None:
        seconds = 20
        focus_frames = seconds * 5
        detected_late = np.ones(focus_frames)
        detected_late[:15] = 0.0
        common = dict(
            interval=1.0, duration=float(seconds),
            energy=np.linspace(0.2, 0.5, seconds).tolist(),
            flux=np.linspace(0.2, 0.6, seconds).tolist(),
            motion=np.linspace(0.2, 0.6, seconds).tolist(),
            sharpness=np.full(seconds, 140.0).tolist(),
            face_presence=np.ones(seconds).tolist(),
            focus_x=np.full(focus_frames, 0.5).tolist(),
            focus_y=np.full(focus_frames, 0.45).tolist(),
            shot_changes=np.zeros(focus_frames).tolist(), focus_interval=0.2,
            face_edge_risk=np.zeros(focus_frames).tolist(),
            portrait_safe=np.ones(focus_frames).tolist(),
            portrait_fit=np.ones(focus_frames).tolist(),
        )
        visible = Timeline(**common, subject_detected=np.ones(focus_frames).tolist())
        late = Timeline(**common, subject_detected=detected_late.tolist())
        visible_hook = score_social_candidate(visible, 0.0, 20.0)["factors"]["hook"]
        late_hook = score_social_candidate(late, 0.0, 20.0)["factors"]["hook"]
        self.assertGreater(visible_hook, late_hook + 10)

    def test_social_boundary_optimizer_improves_weak_opening(self) -> None:
        seconds = 24
        focus_frames = seconds * 5
        energy = np.asarray([0.00002] * 4 + np.linspace(0.12, 0.32, seconds - 4).tolist())
        timeline = Timeline(
            interval=1.0, duration=float(seconds), energy=energy.tolist(),
            flux=np.linspace(0.05, 0.45, seconds).tolist(),
            motion=np.linspace(0.10, 0.65, seconds).tolist(),
            sharpness=np.full(seconds, 150.0).tolist(),
            face_presence=np.ones(seconds).tolist(),
            focus_x=np.full(focus_frames, 0.5).tolist(),
            focus_y=np.full(focus_frames, 0.45).tolist(),
            shot_changes=np.zeros(focus_frames).tolist(), focus_interval=0.2,
            subject_detected=np.ones(focus_frames).tolist(),
            face_edge_risk=np.zeros(focus_frames).tolist(),
            portrait_safe=np.ones(focus_frames).tolist(),
            portrait_fit=np.ones(focus_frames).tolist(),
            intonation=np.full(seconds, 0.8).tolist(),
        )
        baseline = score_social_candidate(timeline, 0.0, 20.0)
        start, end, optimized = _optimize_social_window(
            timeline, 0.0, 20.0, 0.0, 20.0, 15.0
        )
        self.assertGreaterEqual(start, 2.0)
        self.assertGreaterEqual(end - start, 15.0)
        self.assertGreater(optimized["factors"]["hook"], baseline["factors"]["hook"])

    def test_social_score_uses_high_rate_cut_timeline(self) -> None:
        length = 30
        timeline = Timeline(
            interval=1.0, duration=30.0,
            energy=np.linspace(0.2, 0.8, length).tolist(),
            flux=np.linspace(0.1, 0.7, length).tolist(),
            motion=np.linspace(0.1, 0.5, length).tolist(),
            sharpness=np.full(length, 120.0).tolist(),
            face_presence=np.ones(length).tolist(),
            focus_x=np.full(150, 0.5).tolist(), focus_y=np.full(150, 0.45).tolist(),
            shot_changes=([0.0] * 5 + [1.0] + [0.0] * 144),
            focus_interval=0.2, subject_visibility=0.9,
            portrait_safe_ratio=0.95,
        )
        score = score_social_candidate(timeline, 0.0, 10.0)
        self.assertEqual(score["cut_count"], 1)

    def test_tracking_metrics_ignore_download_padding(self) -> None:
        detected = np.ones(31)
        edge = np.zeros(31)
        safe = np.ones(31)
        edge[:2] = 1.0
        edge[-2:] = 1.0
        safe[:2] = 0.0
        safe[-2:] = 0.0
        timeline = Timeline(
            interval=1.0, duration=31.0,
            energy=np.ones(31).tolist(), flux=np.ones(31).tolist(),
            motion=np.ones(31).tolist(), sharpness=np.ones(31).tolist(),
            face_presence=np.ones(31).tolist(), focus_x=np.full(31, 0.5).tolist(),
            focus_y=np.full(31, 0.45).tolist(), shot_changes=np.zeros(31).tolist(),
            focus_interval=1.0, subject_detected=detected.tolist(),
            face_edge_risk=edge.tolist(), portrait_safe=safe.tolist(),
            partial_face_ratio=4 / 31, portrait_safe_ratio=27 / 31,
        )
        metrics = tracking_window_metrics(timeline, 2.0, 29.0)
        self.assertEqual(metrics["partial_face_ratio"], 0.0)
        self.assertEqual(metrics["portrait_safe_ratio"], 1.0)
        self.assertEqual(metrics["visibility"], 1.0)

    def test_tracking_metrics_detect_long_identity_cutaway(self) -> None:
        detected = np.asarray([1.0] * 12 + [0.0] * 23 + [1.0] * 15)
        timeline = Timeline(
            interval=1.0, duration=10.0,
            energy=np.ones(10).tolist(), flux=np.ones(10).tolist(),
            motion=np.ones(10).tolist(), sharpness=np.ones(10).tolist(),
            face_presence=np.ones(10).tolist(), focus_x=np.full(50, 0.5).tolist(),
            focus_y=np.full(50, 0.45).tolist(), shot_changes=np.zeros(50).tolist(),
            focus_interval=0.2, subject_detected=detected.tolist(),
            face_edge_risk=np.zeros(50).tolist(), portrait_safe=np.ones(50).tolist(),
            portrait_fit=np.ones(50).tolist(),
        )
        metrics = tracking_window_metrics(timeline, 0.0, 10.0)
        self.assertAlmostEqual(metrics["max_identity_gap_seconds"], 4.6)
        self.assertEqual(metrics["max_unconfirmed_shot_seconds"], 0.0)

    def test_tracking_metrics_reject_wholly_unconfirmed_camera_shot(self) -> None:
        detected = np.asarray([1.0] * 10 + [0.0] * 10 + [1.0] * 10)
        cuts = np.zeros(30)
        cuts[10] = 1.0
        cuts[20] = 1.0
        timeline = Timeline(
            interval=1.0, duration=6.0,
            energy=np.ones(6).tolist(), flux=np.ones(6).tolist(),
            motion=np.ones(6).tolist(), sharpness=np.ones(6).tolist(),
            face_presence=np.ones(6).tolist(), focus_x=np.full(30, 0.5).tolist(),
            focus_y=np.full(30, 0.45).tolist(), shot_changes=cuts.tolist(),
            focus_interval=0.2, subject_detected=detected.tolist(),
            face_edge_risk=np.zeros(30).tolist(), portrait_safe=np.ones(30).tolist(),
            portrait_fit=np.ones(30).tolist(),
        )
        metrics = tracking_window_metrics(timeline, 0.0, 6.0)
        self.assertAlmostEqual(metrics["max_unconfirmed_shot_seconds"], 2.0)
        self.assertAlmostEqual(metrics["confirmed_shot_ratio"], 2.0 / 3.0)

    def test_candidate_edges_move_to_continuous_confirmed_shots(self) -> None:
        detected = np.ones(150)
        detected[50:75] = 0.0
        cuts = np.zeros(150)
        cuts[50] = 1.0
        cuts[75] = 1.0
        timeline = Timeline(
            interval=1.0, duration=30.0,
            energy=np.ones(30).tolist(), flux=np.ones(30).tolist(),
            motion=np.ones(30).tolist(), sharpness=np.ones(30).tolist(),
            face_presence=np.ones(30).tolist(), focus_x=np.full(150, 0.5).tolist(),
            focus_y=np.full(150, 0.45).tolist(), shot_changes=cuts.tolist(),
            focus_interval=0.2, subject_detected=detected.tolist(),
        )
        self.assertEqual(
            _refine_to_confirmed_shots(timeline, 8.0, 25.0, 15.0),
            (15.0, 30.0),
        )

    def test_literal_portrait_fit_is_separate_from_comfortable_margin(self) -> None:
        timeline = Timeline(
            interval=1.0, duration=10.0,
            energy=np.ones(10).tolist(), flux=np.ones(10).tolist(),
            motion=np.ones(10).tolist(), sharpness=np.ones(10).tolist(),
            face_presence=np.ones(10).tolist(), focus_x=np.full(10, 0.5).tolist(),
            focus_y=np.full(10, 0.45).tolist(), shot_changes=np.zeros(10).tolist(),
            focus_interval=1.0, subject_detected=np.ones(10).tolist(),
            face_edge_risk=np.zeros(10).tolist(),
            portrait_safe=([1.0] * 8 + [0.0] * 2),
            portrait_fit=np.ones(10).tolist(),
        )
        metrics = tracking_window_metrics(timeline, 0.0, 10.0)
        self.assertEqual(metrics["portrait_safe_ratio"], 0.8)
        self.assertEqual(metrics["portrait_fit_ratio"], 1.0)

    def test_cut_limit_accepts_three_broadcast_edits_in_seventeen_seconds(self) -> None:
        self.assertEqual(_allowed_cut_count(17.0), 3)
        self.assertEqual(_allowed_cut_count(27.0), 4)

    def test_portrait_render_fills_every_edge_without_letterbox(self) -> None:
        source = np.full((180, 320, 3), 180, dtype=np.uint8)
        portrait = _compose_vertical(source, 0.5, 0.45, 1.0, 108, 192)
        self.assertEqual(portrait.shape, (192, 108, 3))
        self.assertGreater(int(portrait[0, 0].min()), 170)
        self.assertGreater(int(portrait[-1, -1].min()), 170)

    def test_loop_visual_ends_on_exact_opening_frame(self) -> None:
        first = np.full((12, 8, 3), 35, dtype=np.uint8)
        current = np.full((12, 8, 3), 220, dtype=np.uint8)
        final = _loop_bridge_frame(current, first, remaining=1, bridge_frames=8)
        middle = _loop_bridge_frame(current, first, remaining=4, bridge_frames=8)
        self.assertTrue(np.array_equal(final, first))
        self.assertGreater(int(middle.mean()), int(first.mean()))
        self.assertLess(int(middle.mean()), int(current.mean()))

    def test_only_a_musically_proven_loop_is_rendered(self) -> None:
        strong = {
            "style": "same_note", "score": 78, "pulse_score": 74,
            "renderable": True,
        }
        weak = {
            "style": "same_note", "score": 78, "pulse_score": 42,
            "renderable": False, "natural_ending_fallback": True,
        }
        generic = {
            "style": "boundary_match", "score": 70, "pulse_score": 70,
            "renderable": True,
        }
        self.assertIs(_renderable_loop_plan(strong), strong)
        self.assertIsNone(_renderable_loop_plan(weak))
        self.assertIsNone(_renderable_loop_plan(generic))

    def test_static_wide_shot_gets_a_restrained_zoom_and_text_recommendation(self) -> None:
        length = 20
        timeline = Timeline(
            interval=1.0, duration=20.0,
            energy=np.full(length, 0.2).tolist(),
            flux=np.full(length, 0.2).tolist(),
            motion=np.full(length, 0.2).tolist(),
            sharpness=np.full(length, 150.0).tolist(),
            face_presence=np.full(length, 0.08).tolist(),
            focus_x=np.full(length, 0.5).tolist(),
            focus_y=np.full(length, 0.45).tolist(),
            focus_interval=1.0,
            focus_presence=np.full(length, 0.01).tolist(),
            subject_detected=np.ones(length).tolist(),
            portrait_safe=np.ones(length).tolist(),
            portrait_fit=np.ones(length).tolist(),
            performance_fit=np.ones(length).tolist(),
            shot_changes=np.zeros(length).tolist(),
        )
        score = score_social_candidate(timeline, 0.0, 20.0)
        self.assertEqual(score["framing_plan"]["mode"], "static_wide")
        self.assertGreater(score["framing_plan"]["zoom_start"], 1.2)
        self.assertTrue(score["framing_plan"]["text_recommended"])

    def test_tracking_holds_small_detector_movements_still(self) -> None:
        tracked = _stable_track(
            np.asarray([0.50, 0.52, 0.49, 0.51, 0.50]),
            np.ones(5),
            np.zeros(5),
            0.5,
        )
        self.assertLess(float(np.max(tracked) - np.min(tracked)), 0.02)

    def test_render_uses_high_rate_focus_and_safe_layout_at_cut(self) -> None:
        timeline = Timeline(
            interval=1.0,
            duration=1.0,
            energy=[0.0], flux=[0.0], motion=[0.0], sharpness=[0.0],
            face_presence=[1.0],
            focus_x=[0.2, 0.8], focus_y=[0.4, 0.5],
            shot_changes=[0.0, 1.0],
            focus_interval=0.2,
            focus_presence=[1.0, 1.0],
        )
        before_x, _, before_confidence = _focus_at(timeline, 0.15)
        after_x, _, after_confidence = _focus_at(timeline, 0.20)
        self.assertLess(before_x, 0.3)
        self.assertGreater(after_x, 0.7)
        self.assertEqual(before_confidence, 0.0)
        self.assertEqual(after_confidence, 0.0)

    def test_tracking_resets_immediately_at_camera_cut(self) -> None:
        tracked = _stable_track(
            np.asarray([0.20, 0.22, 0.80, 0.79]),
            np.ones(4),
            np.asarray([0.0, 0.0, 1.0, 0.0]),
            0.5,
        )
        self.assertLess(tracked[1], 0.3)
        self.assertGreater(tracked[2], 0.7)

    def test_missing_face_wide_shot_uses_stable_performer_motion(self) -> None:
        face_x = np.asarray([np.nan] * 5 + [0.52, 0.53, 0.51])
        face_y = np.asarray([np.nan] * 5 + [0.38, 0.39, 0.38])
        presence = np.asarray([0.0] * 5 + [1.0, 1.0, 1.0])
        motion_x = np.asarray([np.nan, 0.64, 0.62, 0.65, 0.63, 0.20, 0.55, 0.52])
        motion_y = np.asarray([np.nan, 0.46, 0.48, 0.47, 0.46, 0.80, 0.42, 0.40])
        motion_presence = np.asarray([0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        cuts = np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        tracked_x, _ = _performer_focus_track(
            face_x, face_y, presence, motion_x, motion_y, motion_presence, cuts
        )
        self.assertTrue(np.allclose(tracked_x[:5], 0.635, atol=0.025))
        self.assertLess(tracked_x[5], 0.58)

    def test_violin_crop_reserves_image_right_for_the_soloists_hands(self) -> None:
        without_motion = _violinist_composition_x(
            0.40, 0.34, 0.08, 320, 180,
        )
        own_hands = _violinist_composition_x(
            0.40, 0.34, 0.08, 320, 180,
            motion_x=0.57, motion_y=0.49, motion_presence=1.0,
        )
        foreign_left_motion = _violinist_composition_x(
            0.40, 0.34, 0.08, 320, 180,
            motion_x=0.18, motion_y=0.49, motion_presence=1.0,
        )
        self.assertGreater(without_motion, 0.45)
        self.assertGreater(own_hands, without_motion + 0.015)
        self.assertAlmostEqual(foreign_left_motion, without_motion, places=4)

    def test_creative_pack_has_curated_russian_english_and_italian_copy(self) -> None:
        clip = {
            "clip_id": "creative-test", "source_title": "Violin Concerto",
            "start": 10.0, "end": 31.0,
            "overlay_position": "bottom",
            "social": {"factors": {"hook": 62, "loop": 44}},
        }
        russian = creative_pack_for_clip(clip, "ru")
        english = creative_pack_for_clip(clip, "en")
        italian = creative_pack_for_clip(clip, "it")
        self.assertEqual(len(russian["variants"]), 7)
        self.assertEqual(russian["position"], "bottom")
        self.assertEqual({russian["language"], english["language"], italian["language"]}, {"ru", "en", "it"})
        self.assertNotEqual(russian["variants"][1]["text"], english["variants"][1]["text"])
        self.assertNotEqual(english["variants"][2]["text"], italian["variants"][2]["text"])
        self.assertLessEqual(len(_overlay_lines(italian["variants"][1]["text"])), 2)

    def test_duplicate_range_catches_shifted_and_extended_versions(self) -> None:
        existing = [(316.0, 333.0)]
        self.assertTrue(_range_is_duplicate(314.0, 335.0, existing))
        self.assertTrue(_range_is_duplicate(320.0, 337.0, existing))
        self.assertFalse(_range_is_duplicate(350.0, 370.0, existing))

    def test_audio_fingerprint_catches_the_same_excerpt_across_uploads(self) -> None:
        length = 20
        chroma = np.zeros((length, 12), dtype=np.float64)
        chroma[:5, 0] = 1.0
        chroma[5:10, 4] = 1.0
        chroma[10:15, 7] = 1.0
        chroma[15:, 0] = 1.0
        common = dict(
            interval=1.0, duration=20.0,
            energy=np.linspace(0.1, 0.8, length).tolist(),
            flux=np.linspace(0.8, 0.1, length).tolist(),
            motion=np.zeros(length).tolist(), sharpness=np.ones(length).tolist(),
            face_presence=np.ones(length).tolist(),
            focus_x=np.full(length, 0.5).tolist(),
            focus_y=np.full(length, 0.45).tolist(),
        )
        first = Timeline(**common, chroma=chroma.tolist())
        encoded_copy = Timeline(
            **{**common, "energy": (np.linspace(0.1, 0.8, length) * 0.7).tolist()},
            chroma=chroma.tolist(),
        )
        different_chroma = np.roll(chroma, 3, axis=1)
        different = Timeline(**common, chroma=different_chroma.tolist())
        first_fp = audio_fingerprint(first, 0.0, 20.0)
        self.assertTrue(audio_fingerprints_match(
            first_fp, audio_fingerprint(encoded_copy, 0.0, 20.0)
        ))
        self.assertFalse(audio_fingerprints_match(
            first_fp, audio_fingerprint(different, 0.0, 20.0)
        ))

    def test_intonation_signal_rewards_stable_pitch_centres(self) -> None:
        rate = 16000
        seconds = 4.0
        time = np.arange(int(rate * seconds), dtype=np.float64) / rate
        stable_frequency = 440.0 * (2.0 ** (12.0 * np.sin(2.0 * np.pi * 5.2 * time) / 1200.0))
        unstable_frequency = 440.0 * (2.0 ** (
            (48.0 * np.sin(2.0 * np.pi * 3.1 * time) + 22.0 * np.sin(2.0 * np.pi * 7.7 * time))
            / 1200.0
        ))
        stable = 0.35 * np.sin(2.0 * np.pi * np.cumsum(stable_frequency) / rate)
        unstable = 0.35 * np.sin(2.0 * np.pi * np.cumsum(unstable_frequency) / rate)
        bin_size = rate // 2
        bins = int(seconds * 2)
        stable_score = _estimate_intonation_quality(stable, rate, bin_size, bins)
        unstable_score = _estimate_intonation_quality(unstable, rate, bin_size, bins)
        self.assertGreater(float(np.mean(stable_score)), float(np.mean(unstable_score)) + 0.12)

    def test_robust_normalize_handles_flat_input(self) -> None:
        normalized = robust_normalize(np.ones(20))
        np.testing.assert_array_equal(normalized, np.zeros(20))

    def test_candidate_selection_prefers_separated_peaks(self) -> None:
        interval = 0.5
        length = 360
        energy = np.full(length, 0.08)
        flux = np.full(length, 0.03)
        motion = np.full(length, 0.03)
        for center in (70, 175, 285):
            energy[center - 20 : center + 25] = np.linspace(0.25, 1.0, 45)
            flux[center - 20 : center + 25] = 0.7
            motion[center - 20 : center + 25] = 0.5
        timeline = Timeline(
            interval=interval,
            duration=length * interval,
            energy=energy.tolist(),
            flux=flux.tolist(),
            motion=motion.tolist(),
            sharpness=np.full(length, 0.7).tolist(),
            face_presence=np.full(length, 0.6).tolist(),
            focus_x=np.full(length, 0.5).tolist(),
            focus_y=np.full(length, 0.45).tolist(),
        )
        config = AnalysisConfig(
            clip_length_seconds=20, adaptive_duration=False,
            clips_per_video=3, minimum_gap_seconds=4,
        )
        candidates = select_candidates(timeline, config)
        self.assertEqual(len(candidates), 3)
        starts = sorted(candidate.start for candidate in candidates)
        self.assertTrue(all(b - a >= 20 for a, b in zip(starts, starts[1:])))
        self.assertTrue(all(candidate.reasons for candidate in candidates))

    def test_adaptive_duration_uses_range_and_prefers_a_natural_release(self) -> None:
        interval = 1.0
        length = 100
        energy = np.full(length, 0.05)
        energy[18:48] = np.linspace(0.42, 1.0, 30)
        flux = np.full(length, 0.04)
        flux[18:48] = 0.55
        flux[48] = 0.0
        timeline = Timeline(
            interval=interval, duration=float(length),
            energy=energy.tolist(), flux=flux.tolist(),
            motion=np.zeros(length).tolist(), sharpness=np.ones(length).tolist(),
            face_presence=np.ones(length).tolist(), focus_x=np.full(length, 0.5).tolist(),
            focus_y=np.full(length, 0.45).tolist(),
        )
        candidates = select_candidates(
            timeline,
            AnalysisConfig(
                clip_length_seconds=17, adaptive_duration=True,
                min_clip_length_seconds=19, max_clip_length_seconds=45,
                clips_per_video=1, skip_intro_seconds=0, skip_outro_seconds=0,
            ),
        )
        self.assertEqual(len(candidates), 1)
        self.assertGreaterEqual(candidates[0].duration, 19.0)
        self.assertLessEqual(candidates[0].duration, 45.0)
        self.assertNotEqual(candidates[0].duration, 17.0)
        self.assertLessEqual(abs(candidates[0].end - 48.0), 3.0)


class SearchTests(unittest.TestCase):
    def test_real_analytics_calibrate_factor_weights_after_three_clips(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = LibraryStore(root)
            for index in range(3):
                media = root / f"clip_{index}.mp4"
                media.write_bytes(b"video")
                result = PipelineResult(
                    run_dir=root / f"run_{index}",
                    report_path=root / f"report_{index}.html",
                    schedule_path=root / f"schedule_{index}.csv",
                    clips=[{
                        "path": str(media), "source": f"source-{index}",
                        "source_title": "Concert", "score": 70 + index,
                        "start": 0.0, "end": 20.0, "reasons": [],
                        "social": {"overall": 70 + index, "factors": {
                            "first_second": 50 + index * 20,
                            "hook": 55 + index * 15,
                            "retention": 45 + index * 22,
                            "visual_focus": 80 - index * 5,
                            "payoff": 60 + index * 10,
                            "loop": 50 + index * 8,
                        }},
                    }],
                    errors=[],
                )
                clip_id = store.add_pipeline_result(result)[0]["clip_id"]
                store.update_clip(clip_id, {"analytics": {
                    "platform": "youtube", "views": 1000 * (index + 1),
                    "likes": 20 * (index + 1), "shares": 2 * index,
                    "average_watch_seconds": 8 + index * 5,
                    "completion_rate": 40 + index * 20,
                }})
            profile = store.scoring_profile()
            self.assertTrue(profile["active"])
            self.assertEqual(profile["sample_size"], 3)
            self.assertGreater(profile["factor_multipliers"]["retention"], 1.0)

    def test_experiment_variant_is_an_independent_text_or_clean_version(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            media = root / "clip.mp4"
            media.write_bytes(b"video")
            store = LibraryStore(root)
            clip_id = store.add_pipeline_result(PipelineResult(
                run_dir=root / "run", report_path=root / "report.html",
                schedule_path=root / "schedule.csv", clips=[{
                    "path": str(media), "source": "source", "source_title": "Concert",
                    "score": 80, "start": 0.0, "end": 20.0, "reasons": [],
                }], errors=[],
            ))[0]["clip_id"]
            variant = store.create_experiment_variant(clip_id)
            self.assertEqual(variant["experiment_parent"], clip_id)
            self.assertNotEqual(variant["clip_id"], clip_id)
            self.assertTrue(Path(variant["path"]).is_file())
            self.assertEqual(len(store.snapshot()["clips"]), 2)

    def test_custom_youtube_url_is_added_to_library(self) -> None:
        result = SearchResult(
            video_id="custom123",
            url="https://www.youtube.com/watch?v=custom123",
            title="My concert",
            channel="Archive",
            duration=900.0,
            view_count=100,
            upload_date="20250101",
            thumbnail="https://i.ytimg.com/vi/custom123/hqdefault.jpg",
            confidence=100.0,
            reasons=["добавлено по вашей ссылке"],
            search_rank=0,
        )
        with tempfile.TemporaryDirectory() as temporary:
            dashboard = Dashboard(Path(temporary))
            with patch(
                "shorts_factory.web_app.inspect_youtube_url",
                return_value=result,
            ) as inspect:
                added = dashboard.register_youtube_url({
                    "url": "https://youtu.be/custom123",
                })
            self.assertEqual(added["video_id"], "custom123")
            self.assertEqual(
                dashboard.library.snapshot()["search_results"][0]["video_id"],
                "custom123",
            )
            inspect.assert_called_once()

    def test_local_site_allows_only_one_server_process(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = _acquire_server_lock(root)
            self.assertIsNotNone(first)
            try:
                self.assertIsNone(_acquire_server_lock(root))
            finally:
                first.close()
            replacement = _acquire_server_lock(root)
            self.assertIsNotNone(replacement)
            replacement.close()

    def test_deep_search_builds_transliterations_reversed_names_and_music_queries(self) -> None:
        queries = _build_search_queries(
            "Sergei Demoftichian",
            ["Сергей Демофтичян", "Сергей Демофтчян"],
            SearchConfig(),
        )
        self.assertGreaterEqual(len(queries), 30)
        self.assertIn('"Sergey Demoftchyan"', queries)
        self.assertIn('"Демофтичян Сергей"', queries)
        self.assertIn('"Sergei Demoftichian" violin', queries)
        self.assertIn("Sergei Demoftichian", queries)

    def test_media_download_avoids_po_token_blocked_android_sdkless_client(self) -> None:
        options = ytdlp_media_options()
        self.assertEqual(
            options["extractor_args"]["youtube"]["player_client"],
            ["default", "-android_sdkless"],
        )
        self.assertIn(("android_vr",), YOUTUBE_CLIENT_PROFILES)
        self.assertTrue(_retryable_youtube_media_error(
            RuntimeError("unable to download video data: HTTP Error 403: Forbidden")
        ))

    def test_analysis_sections_are_light_but_final_sections_prefer_real_60fps(self) -> None:
        analysis_selector = _section_download_profiles(True)[0][0]
        final_selector = _section_download_profiles(False)[0][0]
        self.assertIn("height<=480", analysis_selector)
        self.assertIn("fps<=30", analysis_selector)
        self.assertIn("fps>=50", final_selector)
        self.assertIn("bv*+ba", final_selector)

    def test_name_and_music_context_rank_above_partial_match(self) -> None:
        entries = [
            {
                "id": "strong",
                "title": "Anna Petrova — Violin Concerto live",
                "channel": "Festival Archive",
                "duration": 1200,
                "view_count": 5000,
            },
            {
                "id": "weak",
                "title": "Interview with Anna about painting",
                "channel": "Petrova Media",
                "duration": 90,
                "view_count": 100000,
            },
        ]
        ranked = rank_search_results(entries, ["Anna Petrova"])
        self.assertEqual(ranked[0].video_id, "strong")
        self.assertGreater(ranked[0].confidence, ranked[1].confidence)

    def test_youtube_id_parsing(self) -> None:
        self.assertEqual(youtube_id_from_url("https://youtu.be/abc123"), "abc123")
        self.assertEqual(
            youtube_id_from_url("https://www.youtube.com/watch?v=xyz987&t=10"), "xyz987"
        )

    def test_library_persists_clip_decisions(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            media = root / "clip.mp4"
            enhanced = violin_plus_path(media)
            media.touch()
            enhanced.touch()
            store = LibraryStore(root)
            result = PipelineResult(
                run_dir=root / "run",
                report_path=root / "review.html",
                schedule_path=root / "schedule.csv",
                clips=[{
                    "path": str(media),
                    "enhanced_path": str(enhanced),
                    "audio_version": "original",
                    "source": "https://youtu.be/source123",
                    "source_url": "https://www.youtube.com/watch?v=source123",
                    "source_title": "Concert",
                    "score": 91,
                    "start": 10.0,
                    "end": 37.0,
                    "reasons": ["музыкальная кульминация"],
                }],
                errors=[],
            )
            added = store.add_pipeline_result(result)
            self.assertEqual(len(added), 1)
            clip_id = added[0]["clip_id"]
            store.update_clip(clip_id, {
                "decision": "accepted",
                "title": "Final title",
                "audio_version": "enhanced",
                "creative_language": "it",
                "creative_variant_id": "intrigue",
            })
            reloaded = LibraryStore(root)
            accepted = reloaded.accepted_clips()
            self.assertEqual(accepted[0]["title"], "Final title")
            self.assertEqual(Path(accepted[0]["path"]), enhanced.resolve())
            self.assertEqual(accepted[0]["creative"]["language"], "it")
            self.assertTrue(accepted[0]["creative"]["enabled"])
            self.assertTrue(accepted[0]["creative"]["text"])
            self.assertEqual(reloaded.media_path(clip_id, "enhanced"), enhanced)
            reloaded.register_enhanced_audio(clip_id, enhanced)
            self.assertEqual(reloaded.processed_video_ids(), {"source123"})
            ranges = reloaded.existing_clip_ranges()
            self.assertEqual(ranges["youtube:source123"], [(10.0, 37.0)])
            self.assertEqual(
                ranges["https://www.youtube.com/watch?v=source123"],
                [(10.0, 37.0)],
            )

    def test_empty_enhanced_path_is_not_a_media_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            store = LibraryStore(Path(temporary))
            self.assertIsNone(store.media_path("missing", "enhanced"))

    def test_mastering_profile_detects_solo_piano_and_orchestra(self) -> None:
        self.assertEqual(
            detect_mastering_profile("Bach BWV 1001 Sonata for solo violin"),
            "solo",
        )
        self.assertEqual(
            detect_mastering_profile("Khachaturian Dance for violin and piano"),
            "piano",
        )
        self.assertEqual(
            detect_mastering_profile("Tchaikovsky Violin Concerto with orchestra"),
            "orchestra",
        )

    def test_existing_clip_can_be_trimmed_without_losing_full_master(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            media = root / "clip.mp4"
            enhanced = root / "clip_violin_plus.mp4"
            mastered = root / "clip_pro_solo.mp4"
            overlay = root / "clip_text.mp4"
            trimmed = root / "clip_trimmed.mp4"
            for path in (media, enhanced, mastered, overlay, trimmed):
                path.write_bytes(path.name.encode("utf-8"))
            store = LibraryStore(root)
            result = PipelineResult(
                run_dir=root / "run",
                report_path=root / "review.html",
                schedule_path=root / "schedule.csv",
                clips=[{
                    "path": str(media), "enhanced_path": str(enhanced),
                    "audio_version": "enhanced", "source": "local",
                    "source_title": "Bach solo violin", "score": 80,
                    "start": 10.0, "end": 35.0, "reasons": [],
                }],
                errors=[],
            )
            clip_id = store.add_pipeline_result(result)[0]["clip_id"]
            store.register_mastered_audio(clip_id, mastered, "solo")
            store.register_creative_render(clip_id, overlay, "old-signature", "mastered")
            updated = store.register_trimmed_video(clip_id, trimmed, 2.0, 20.0)

            self.assertEqual(store.base_media_path(clip_id), media)
            self.assertEqual(store.media_path(clip_id, "original"), trimmed)
            self.assertEqual(updated["start"], 12.0)
            self.assertEqual(updated["end"], 30.0)
            self.assertEqual(updated["audio_version"], "original")
            self.assertFalse(enhanced.exists())
            self.assertFalse(mastered.exists())
            self.assertFalse(overlay.exists())

    def test_violin_plus_choice_can_be_saved_before_file_is_created(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            media = root / "clip.mp4"
            media.write_bytes(b"original")
            store = LibraryStore(root)
            result = PipelineResult(
                run_dir=root / "run",
                report_path=root / "review.html",
                schedule_path=root / "schedule.csv",
                clips=[{
                    "path": str(media), "enhanced_path": "",
                    "audio_version": "original", "source": "local",
                    "source_title": "Concert", "score": 80,
                    "start": 0.0, "end": 20.0, "reasons": [],
                }],
                errors=[],
            )
            clip_id = store.add_pipeline_result(result)[0]["clip_id"]
            updated = store.update_clip(clip_id, {"audio_version": "enhanced"})
            self.assertEqual(updated["audio_version"], "enhanced")
            self.assertIsNone(store.media_path(clip_id, "enhanced"))

    def test_dashboard_creates_violin_plus_lazily_for_accepted_export(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            media = root / "clip.mp4"
            media.write_bytes(b"original")
            store = LibraryStore(root)
            result = PipelineResult(
                run_dir=root / "run",
                report_path=root / "review.html",
                schedule_path=root / "schedule.csv",
                clips=[{
                    "path": str(media), "enhanced_path": "",
                    "audio_version": "original", "source": "local",
                    "source_title": "Concert", "score": 80,
                    "start": 0.0, "end": 20.0, "reasons": [],
                }],
                errors=[],
            )
            clip_id = store.add_pipeline_result(result)[0]["clip_id"]
            store.update_clip(clip_id, {"decision": "accepted"})
            dashboard = Dashboard(root)

            def fake_violin_plus(source: Path, _config: RenderConfig) -> Path:
                target = violin_plus_path(source)
                target.write_bytes(b"enhanced")
                return target

            with patch("shorts_factory.web_app.create_violin_plus", side_effect=fake_violin_plus) as mocked:
                dashboard._ensure_accepted_violin_plus_versions()
                dashboard._ensure_accepted_violin_plus_versions()

            saved = dashboard.library.get_clip(clip_id)
            self.assertEqual(mocked.call_count, 1)
            self.assertEqual(saved["audio_version"], "enhanced")
            self.assertEqual(
                dashboard.library.media_path(clip_id, "enhanced"),
                violin_plus_path(media),
            )

    def test_delete_clip_removes_library_record_and_generated_media(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            media = root / "clip.mp4"
            enhanced = violin_plus_path(media)
            media.write_bytes(b"video")
            enhanced.write_bytes(b"enhanced")
            store = LibraryStore(root)
            result = PipelineResult(
                run_dir=root / "run",
                report_path=root / "review.html",
                schedule_path=root / "schedule.csv",
                clips=[{
                    "path": str(media), "enhanced_path": str(enhanced),
                    "source": "https://youtu.be/delete123",
                    "source_url": "https://www.youtube.com/watch?v=delete123",
                    "source_title": "Concert", "score": 80,
                    "start": 5.0, "end": 22.0, "reasons": [],
                }],
                errors=[],
            )
            clip_id = store.add_pipeline_result(result)[0]["clip_id"]
            deleted = store.delete_clip(clip_id)
            self.assertEqual(deleted["clip_id"], clip_id)
            self.assertFalse(media.exists())
            self.assertFalse(enhanced.exists())
            self.assertEqual(store.snapshot()["clips"], [])

    def test_new_search_keeps_older_discoveries(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            store = LibraryStore(Path(temporary))
            store.save_search_results([{"video_id": "old", "title": "Old recording"}])
            store.save_search_results([{"video_id": "new", "title": "New recording"}])
            video_ids = {
                item["video_id"] for item in store.snapshot()["search_results"]
            }
            self.assertEqual(video_ids, {"old", "new"})


class ScheduleTests(unittest.TestCase):
    def test_instagram_assistant_builds_one_bounded_caption(self) -> None:
        caption = build_instagram_caption("Сильное начало", "Музыкальный момент\n\n#violin")
        self.assertEqual(caption, "Сильное начало\n\nМузыкальный момент\n\n#violin")
        self.assertEqual(
            build_instagram_caption("Сильное начало", "Сильное начало\n\n#violin"),
            "Сильное начало\n\n#violin",
        )
        self.assertEqual(len(build_instagram_caption("Заголовок", "x" * 3000)), 2200)

    def test_default_render_is_vertical_60_fps(self) -> None:
        config = AppConfig()
        self.assertEqual((config.render.width, config.render.height), (1080, 1920))
        self.assertEqual(config.render.fps, 60.0)
        self.assertEqual(config.render.video_crf, 17)
        self.assertEqual(config.render.encoder_preset, "slow")
        self.assertEqual(config.render.audio_bitrate, "320k")
        self.assertEqual(config.render.target_lufs, -13.0)
        self.assertEqual(config.render.true_peak_db, -1.0)

    def test_social_mastering_uses_measured_loudness_and_safe_peak_limit(self) -> None:
        measurement = _parse_loudnorm_measurement("""
        [Parsed_loudnorm_0] {
          "input_i" : "-21.40",
          "input_tp" : "-3.10",
          "input_lra" : "8.20",
          "input_thresh" : "-31.50",
          "target_offset" : "0.10"
        }
        """)
        self.assertIsNotNone(measurement)
        filters = _mastering_filter(["highpass=f=35"], RenderConfig(), measurement)
        self.assertIn("loudnorm=I=-13.00:LRA=9.00:TP=-1.00", filters)
        self.assertIn("measured_I=-21.4000", filters)
        self.assertIn("alimiter=limit=0.891251", filters)
        self.assertIn("level=false", filters)

    def test_slots_are_future_and_on_configured_weekdays(self) -> None:
        config = AppConfig()
        slots = posting_slots(8, config)
        self.assertEqual(len(slots), 8)
        self.assertTrue(all(slot.date() > datetime.now().date() for slot in slots))
        self.assertTrue(all(slot.weekday() in {1, 3, 6} for slot in slots))

    def test_schedule_has_one_row_per_platform(self) -> None:
        config = AppConfig()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fake_clip = root / "clip.mp4"
            fake_clip.touch()
            schedule = write_schedule(
                root,
                [{"path": str(fake_clip), "source_title": "Test"}],
                config,
            )
            with schedule.open("r", encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), len(config.schedule.platforms))

    def test_schedule_preserves_upload_status_and_custom_copy(self) -> None:
        config = AppConfig()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fake_clip = root / "clip.mp4"
            fake_clip.touch()
            clip = {
                "clip_id": "stable-id",
                "path": str(fake_clip),
                "source_title": "Source",
                "title": "My title",
                "description": "My description",
            }
            schedule = write_schedule(root, [clip], config)
            with schedule.open("r", encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            rows[0]["status"] = "scheduled"
            rows[0]["youtube_video_id"] = "video-id"
            with schedule.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            write_schedule(root, [clip], config)
            with schedule.open("r", encoding="utf-8-sig", newline="") as handle:
                refreshed = list(csv.DictReader(handle))
            self.assertEqual(refreshed[0]["status"], "scheduled")
            self.assertEqual(refreshed[0]["youtube_video_id"], "video-id")
            self.assertEqual(refreshed[0]["title"], "My title")

    def test_youtube_publish_time_is_converted_to_utc(self) -> None:
        converted = _parse_publish_at("2099-02-10T18:30:00+01:00")
        self.assertEqual(converted, "2099-02-10T17:30:00Z")

    def test_platform_connection_state_never_returns_saved_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            save_platform_credentials(root, "instagram", {
                "access_token": "secret-meta-token",
                "user_id": "17840000000000000",
            })
            save_platform_credentials(root, "tiktok", {
                "access_token": "secret-tiktok-token",
                "privacy_level": "SELF_ONLY",
            })
            status = integration_status(root)
            self.assertTrue(status["instagram"]["configured"])
            self.assertTrue(status["tiktok"]["configured"])
            self.assertNotIn("secret-meta-token", repr(status))
            self.assertNotIn("secret-tiktok-token", repr(status))

    def test_tiktok_desktop_oauth_uses_pkce_and_never_exposes_secret(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            save_tiktok_client(
                root,
                client_key="client-key",
                client_secret="private-client-secret",
                privacy_level="SELF_ONLY",
            )
            redirect = "http://127.0.0.1:8765/oauth/tiktok/callback"
            authorization_url = begin_tiktok_oauth(root, redirect)
            query = parse_qs(urlparse(authorization_url).query)
            self.assertEqual(query["client_key"], ["client-key"])
            self.assertEqual(query["redirect_uri"], [redirect])
            self.assertEqual(
                set(query["scope"][0].split(",")),
                {"user.info.basic", "video.list", "video.publish"},
            )
            self.assertEqual(query["code_challenge_method"], ["S256"])
            self.assertEqual(len(query["code_challenge"][0]), 64)
            self.assertNotIn("private-client-secret", authorization_url)
            stored = json.loads(
                (root / "state" / "platform_credentials.json").read_text(encoding="utf-8")
            )
            self.assertTrue(stored["tiktok"]["oauth"]["code_verifier"])
            self.assertNotEqual(
                stored["tiktok"]["oauth"]["code_verifier"],
                query["code_challenge"][0],
            )
            self.assertTrue(integration_status(root)["tiktok"]["configured"])

    def test_library_keeps_statistics_separately_for_each_platform(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            media = root / "clip.mp4"
            media.touch()
            store = LibraryStore(root)
            added = store.add_pipeline_result(PipelineResult(
                run_dir=root,
                report_path=root / "report.html",
                schedule_path=root / "schedule.csv",
                clips=[{
                    "path": str(media), "start": 1.0, "end": 21.0,
                    "source_url": "https://youtu.be/source", "source_title": "Source",
                    "score": 80,
                }],
                errors=[],
            ))
            clip_id = added[0]["clip_id"]
            store.register_publication(clip_id, "instagram", {
                "remote_id": "ig-media", "status": "published",
            })
            store.register_publication(clip_id, "tiktok", {
                "remote_id": "tt-video", "status": "published",
            })
            store.update_platform_statistics(
                clip_id, "instagram", {"views": 1000, "likes": 90, "saves": 12}
            )
            store.update_platform_statistics(
                clip_id, "tiktok", {"views": 2400, "likes": 180, "shares": 20}
            )
            clip = store.get_clip(clip_id)
            self.assertEqual(clip["publications"]["instagram"]["stats"]["views"], 1000)
            self.assertEqual(clip["publications"]["tiktok"]["stats"]["views"], 2400)
            self.assertEqual(clip["analytics"]["platform"], "tiktok")

    def test_tiktok_studio_parser_keeps_retention_and_traffic(self) -> None:
        post = {
            "post_id": "1234567890123456789",
            "remote_url": "https://www.tiktok.com/@arco_example/video/1234567890123456789",
            "caption": "Demo encore",
            "duration_text": "00:29",
            "views": "318", "likes": "16", "comments": "2",
        }
        overview = {
            "counters": "318 16 2 0 1",
            "metrics": [
                "Просмотры видео 318",
                "Общая продолжительность просмотра 0h:14m:08s",
                "Среднее время просмотра 2.7s",
                "Просмотрели видео полностью 3.1%",
                "Новые подписчики 1",
            ],
            "text": (
                "Опубликовано 02.04.2026\nБольшинство зрителей перестали смотреть "
                "это видео в 0:02.\nИсточник трафика\nДля вас\n94.8%\n"
                "Личный профиль\n1.5%\nПоиск\n0.4%"
            ),
        }
        stats = parse_tiktok_studio_overview(post, overview)
        self.assertEqual(stats["views"], 318)
        self.assertEqual(stats["saves"], 1)
        self.assertEqual(stats["total_watch_seconds"], 848.0)
        self.assertEqual(stats["average_watch_seconds"], 2.7)
        self.assertEqual(stats["completion_rate"], 3.1)
        self.assertEqual(stats["drop_off_seconds"], 2.0)
        self.assertEqual(stats["for_you_percent"], 94.8)
        self.assertEqual(stats["published_date"], "2026-04-02")

    def test_tiktok_studio_match_uses_date_and_exact_duration(self) -> None:
        clips = [
            {
                "clip_id": "older", "start": 0, "end": 29.7,
                "title": "Khachaturian violin concerto", "decision": "pending",
                "created_at": "2026-08-08T10:00:00", "publications": {},
            },
            {
                "clip_id": "published", "start": 10, "end": 39.75,
                "title": "Khachaturian violin concerto", "decision": "accepted",
                "created_at": "2026-08-15T15:25:00", "publications": {},
            },
        ]
        posts = [{
            "post_id": "123", "caption": "Khachaturian sul palco",
            "duration_seconds": 29, "published_date": "2026-08-15",
        }]
        matched = match_tiktok_posts_to_clips(posts, clips)
        self.assertEqual(len(matched), 1)
        self.assertEqual(matched[0]["clip_id"], "published")


if __name__ == "__main__":
    unittest.main()
