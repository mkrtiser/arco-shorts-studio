from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
import hashlib
import json
from typing import Callable

import numpy as np

from .config import AnalysisConfig, AppConfig
from .media import (
    YouTubeNetworkBlockedError,
    download_scout_audio,
    download_scout_video,
    download_source,
    download_source_section,
    raise_if_youtube_network_blocked,
    safe_slug,
)
from .render import render_clip
from .report import write_report
from .analysis import (
    Candidate,
    Timeline,
    analyze_audio_only,
    analyze_video,
    audio_fingerprint,
    audio_fingerprints_match,
    cached_audio_rms,
    slice_timeline,
)
from .phrase_endings import PhraseEndings, mark_natural_ending
from .social_score import score_social_candidate, tracking_window_metrics
from .source_ids import source_keys


Progress = Callable[[str], None]

STRICT_FIRST_SECOND = 68
STRICT_HOOK = 80
STRICT_RETENTION = 60
FALLBACK_RETENTION = 55


def _allowed_cut_count(duration: float) -> int:
    """Allow deliberate broadcast edits, but reject restless cutting."""
    return max(3, int(max(0.0, float(duration)) // 5.5))


def _allowed_identity_gap(duration: float) -> float:
    """Keep a context cutaway brief enough to remain an intentional accent."""
    return min(1.2, max(0.8, float(duration) * 0.055))


def _confirmed_performer(timeline: Timeline, start: float, end: float) -> bool:
    """Social-score fallback must never relax the performer's identity.

    Old timelines without the new selector retain their existing behaviour;
    new timelines require a verified reference face or a standing violinist.
    """
    if not timeline.subject_selection:
        return True
    metrics = tracking_window_metrics(timeline, start, end)
    return bool(float(metrics["visibility"]) >= 0.65
                and float(metrics["max_unconfirmed_shot_seconds"]) <= 2.0
                and float(metrics["partial_face_ratio"]) <= 0.20)


def _shot_confirms_target(
    timeline: Timeline,
    left: int,
    right: int,
) -> bool:
    """Require repeat identity evidence, not one accidental face detection."""
    if right <= left:
        return False
    detected = np.asarray(timeline.subject_detected, dtype=np.float64)[left:right] > 0.5
    if not detected.size or not np.any(detected):
        return False
    interval = max(0.05, float(timeline.focus_interval or timeline.interval or 0.2))
    shot_seconds = detected.size * interval
    detection_ratio = float(np.mean(detected))
    # A sub-second insert may only contain a few analysis frames. Longer shots
    # need identity confirmation across the shot so an orchestral face cannot
    # make an irrelevant cutaway look safe.
    return bool(shot_seconds <= 1.2 or detection_ratio >= 0.18)


def _confirmed_shot_blocks(timeline: Timeline) -> list[tuple[float, float]]:
    """Return continuous camera runs in which the target is confirmed."""
    interval = max(0.05, float(timeline.focus_interval or timeline.interval or 0.2))
    detected = np.asarray(timeline.subject_detected, dtype=np.float64) > 0.5
    if not detected.size:
        return []
    cuts = np.asarray(timeline.shot_changes, dtype=np.float64) > 0.5
    boundaries = sorted(set([0, *np.flatnonzero(cuts).tolist(), detected.size]))
    confirmed: list[tuple[float, float]] = []
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        if right <= left or not _shot_confirms_target(timeline, left, right):
            continue
        shot = (left * interval, min(float(timeline.duration), right * interval))
        if confirmed and abs(confirmed[-1][1] - shot[0]) <= interval * 1.1:
            confirmed[-1] = (confirmed[-1][0], shot[1])
        else:
            confirmed.append(shot)
    return confirmed


def _refine_to_confirmed_shots(
    timeline: Timeline,
    start: float,
    end: float,
    minimum_duration: float,
) -> tuple[float, float] | None:
    """Move clip edges onto a continuous run of shots containing the target.

    Remote sections include padding around each musical candidate. This uses
    that room to drop a leading or trailing cutaway without downloading the
    full source. A shot is confirmed from all its frames, so occasional missed
    detections in a wide but unchanged shot do not cause artificial trimming.
    """
    confirmed = _confirmed_shot_blocks(timeline)

    requested_duration = max(0.1, float(end) - float(start))
    minimum_duration = max(8.0, float(minimum_duration))
    choices: list[tuple[float, float, float, float]] = []
    for block_start, block_end in confirmed:
        block_duration = block_end - block_start
        if block_duration + 1e-6 < minimum_duration:
            continue
        duration = max(minimum_duration, min(requested_duration, block_duration))
        left = float(np.clip(start, block_start, block_end - duration))
        right = left + duration
        overlap = max(0.0, min(right, end) - max(left, start))
        overlap_ratio = overlap / max(0.1, min(duration, requested_duration))
        if overlap_ratio < 0.55:
            continue
        centre_distance = abs((left + right) / 2.0 - (start + end) / 2.0)
        choices.append((overlap_ratio, -centre_distance, left, right))
    if not choices:
        return None
    _, _, refined_start, refined_end = max(choices)
    return round(refined_start, 3), round(refined_end, 3)


def _social_moment_priority(social: dict) -> float:
    """Rank editorial potential without letting delivery quality inflate it."""
    factors = social.get("factors") or {}
    first_second = float(factors.get("first_second", 0)) / 100.0
    hook = float(factors.get("hook", 0)) / 100.0
    retention = float(factors.get("retention", 0)) / 100.0
    visual_focus = float(
        factors.get(
            "visual_focus",
            (social.get("diagnostics") or {}).get("framing", 0),
        )
    ) / 100.0
    payoff = float(factors.get("payoff", factors.get("audio", 0))) / 100.0
    loop = float(factors.get("loop", 0)) / 100.0
    weakest = min(first_second, hook, retention)
    importance = social.get("factor_importance") or {}
    defaults = {
        "first_second": 28.0, "hook": 22.0, "retention": 20.0,
        "visual_focus": 15.0, "payoff": 10.0, "loop": 5.0,
    }
    values = {
        "first_second": first_second, "hook": hook, "retention": retention,
        "visual_focus": visual_focus, "payoff": payoff, "loop": loop,
    }
    total = max(1.0, sum(float(importance.get(key, defaults[key])) for key in values))
    weighted = sum(
        values[key] * float(importance.get(key, defaults[key])) / total
        for key in values
    )
    # Use the weakest opening signal only as a tie-breaker; it must not let a
    # technically neat clip outrank a genuinely immediate musical moment.
    ending = (social.get("ending_plan") or {}).get("kind")
    ending_adjustment = 0.065 if ending == "release" else -0.025 if ending == "unconfirmed" else 0.0
    return weighted + 0.01 * weakest + ending_adjustment


def _social_quality_tier(social: dict) -> int:
    """Return 2 for release-ready, 1 for strong reserve, else 0.

    Loop quality is intentionally a bonus. Expressive rubato or an imperfect
    repeat must never veto a compelling, well-framed musical phrase.
    """
    factors = social.get("factors") or {}
    first_second = int(factors.get("first_second", 0))
    hook = int(factors.get("hook", 0))
    retention = int(factors.get("retention", 0))
    payoff = int(factors.get("payoff", 100))
    eligible = bool((social.get("eligibility") or {}).get("passed", True))
    if first_second < STRICT_FIRST_SECOND or hook < STRICT_HOOK:
        return 0
    if (
        retention >= STRICT_RETENTION
        and payoff >= 50
        and eligible
    ):
        return 2
    if retention >= FALLBACK_RETENTION and payoff >= 42 and eligible:
        return 1
    return 0


def _optimize_social_window(
    timeline: Timeline,
    requested_start: float,
    requested_end: float,
    safe_start: float,
    safe_end: float,
    minimum_duration: float,
    factor_adjustments: dict[str, float] | None = None,
) -> tuple[float, float, dict]:
    """Tune clip boundaries inside confirmed shots for three social factors.

    The musical scout still defines the moment. A coarse search finds the
    useful phrase, then a 0.1-second pass locks its edges to the musical pulse.
    Framing and intonation are protected so a higher hook cannot trade away
    the improvements already made to performer tracking.
    """
    minimum_duration = max(8.0, float(minimum_duration))
    baseline = score_social_candidate(
        timeline, safe_start, safe_end, factor_adjustments
    )
    baseline_priority = _social_moment_priority(baseline)
    baseline_factors = baseline.get("factors") or {}
    baseline_diagnostics = baseline.get("diagnostics") or {}
    requested_duration = max(minimum_duration, requested_end - requested_start)
    best = (float(safe_start), float(safe_end), baseline)
    best_priority = baseline_priority

    def consider(left: float, right: float) -> None:
        nonlocal best, best_priority
        duration = right - left
        overlap = max(
            0.0,
            min(right, requested_end) - max(left, requested_start),
        )
        if overlap / max(0.1, min(duration, requested_duration)) < 0.55:
            return
        tracking = tracking_window_metrics(timeline, left, right)
        hook_tracking = tracking_window_metrics(
            timeline, left, min(right, left + 3.0)
        )
        if (
            float(tracking["partial_face_ratio"]) > 0.12
            or float(tracking["portrait_fit_ratio"]) < 0.90
            or float(tracking["performance_fit_ratio"]) < 0.86
            or float(tracking["visibility"]) < 0.30
            or float(tracking["max_unconfirmed_shot_seconds"])
            > _allowed_identity_gap(duration)
            or float(hook_tracking["visibility"]) < 0.45
            or float(hook_tracking["partial_face_ratio"]) > 0.03
            or float(hook_tracking["portrait_fit_ratio"]) < 0.96
            or float(hook_tracking["performance_fit_ratio"]) < 0.90
            or float(hook_tracking["subject_prominence"]) < 0.18
            or (
                bool(timeline.action_x)
                and float(hook_tracking["action_coverage_ratio"]) < 0.65
            )
            or (
                bool(timeline.action_x)
                and float(tracking["action_coverage_ratio"]) < 0.72
            )
        ):
            return
        social = score_social_candidate(timeline, left, right, factor_adjustments)
        factors = social.get("factors") or {}
        diagnostics = social.get("diagnostics") or {}
        if (
            float(diagnostics.get("framing", 0))
            < float(baseline_diagnostics.get("framing", 0)) - 5.0
            or float(diagnostics.get("intonation", 0))
            < float(baseline_diagnostics.get("intonation", 0)) - 8.0
            or (
                bool((baseline.get("eligibility") or {}).get("passed", False))
                and not bool((social.get("eligibility") or {}).get("passed", False))
            )
        ):
            return
        priority = _social_moment_priority(social)
        if priority > best_priority + 1e-9:
            best = (float(left), float(right), social)
            best_priority = priority

    # Whole-source analysis may contain a ten-minute uncut shot. Only the
    # neighbourhood of this musical phrase belongs in this boundary search.
    confirmed_blocks = [
        (max(left, requested_start - 6.0), min(right, requested_end + 6.0))
        for left, right in _confirmed_shot_blocks(timeline)
        if right > requested_start - 6.0 and left < requested_end + 6.0
    ]
    for block_start, block_end in confirmed_blocks:
        block_duration = block_end - block_start
        if block_duration + 1e-6 < minimum_duration:
            continue
        maximum_duration = min(block_duration, requested_duration)
        durations = list(np.arange(minimum_duration, maximum_duration + 0.01, 1.0))
        if not durations or maximum_duration - durations[-1] > 0.20:
            durations.append(maximum_duration)
        for duration in durations:
            starts = list(np.arange(block_start, block_end - duration + 0.01, 0.5))
            last_start = block_end - duration
            if not starts or last_start - starts[-1] > 0.20:
                starts.append(last_start)
            for left in starts:
                consider(float(left), float(left + duration))

    # The coarse grid is too wide for tempo phase. Refine only around its best
    # result so runtime stays small while the final cut gains 100 ms precision.
    coarse_start, coarse_end, _ = best
    coarse_duration = coarse_end - coarse_start
    for block_start, block_end in confirmed_blocks:
        if not (block_start <= coarse_start < block_end):
            continue
        duration_low = max(minimum_duration, coarse_duration - 0.75)
        duration_high = min(block_end - block_start, requested_duration, coarse_duration + 0.75)
        for duration in np.arange(duration_low, duration_high + 0.001, 0.1):
            left_low = max(block_start, coarse_start - 0.75)
            left_high = min(block_end - duration, coarse_start + 0.75)
            if left_high + 1e-6 < left_low:
                continue
            for left in np.arange(left_low, left_high + 0.001, 0.1):
                consider(float(left), float(left + duration))

    best_factors = best[2].get("factors") or {}
    baseline_weakest = min(
        float(baseline_factors.get(key, 0))
        for key in ("first_second", "hook", "retention", "payoff")
    )
    best_weakest = min(
        float(best_factors.get(key, 0))
        for key in ("first_second", "hook", "retention", "payoff")
    )
    if (
        best_priority < baseline_priority + 0.012
        and best_weakest < baseline_weakest + 4.0
    ):
        return round(safe_start, 3), round(safe_end, 3), baseline
    return round(best[0], 3), round(best[1], 3), best[2]


def _complete_musical_ending(
    timeline: Timeline, start: float, end: float, social: dict,
    config: AnalysisConfig, factor_adjustments: dict[str, float] | None = None,
    *, latest_end: float, is_duplicate_end: Callable[[float], bool],
) -> tuple[float, dict]:
    """After optimising the hook, give the music the last word on the cut."""
    endings = PhraseEndings(timeline)
    here = endings.at(end)
    if here:
        return end, mark_natural_ending(social, here, end)
    if not endings.can_assess(end):
        return end, social

    if config.adaptive_duration:
        minimum = max(19.0, float(config.min_clip_length_seconds))
        maximum = max(minimum, float(config.max_clip_length_seconds))
        left = max(start + minimum, end - 0.9)
        right = min(latest_end, start + maximum, end + 4.0)
        baseline_tracking = tracking_window_metrics(timeline, start, end)
        for cue in endings.near(left, right, end):
            if is_duplicate_end(cue.time) or not _confirmed_performer(timeline, start, cue.time):
                continue
            if cue.time > end and timeline.subject_detected:
                # A better musical ending must not append a conductor cutaway,
                # half a face, or off-frame hands, even in the reserve pool.
                tail = tracking_window_metrics(timeline, end, cue.time)
                if (
                    float(tail["visibility"]) < min(0.65, float(baseline_tracking["visibility"]))
                    or float(tail["max_unconfirmed_shot_seconds"]) > 0.25
                    or float(tail["partial_face_ratio"]) > 0.16
                    or float(tail["portrait_fit_ratio"]) < min(0.90, float(baseline_tracking["portrait_fit_ratio"]))
                    or float(tail["performance_fit_ratio"]) < min(0.82, float(baseline_tracking["performance_fit_ratio"]))
                ):
                    continue
            rescored = score_social_candidate(timeline, start, cue.time, factor_adjustments)
            return cue.time, mark_natural_ending(rescored, cue, end)

    # Rubato and continuous accompaniment need not have a detectable break.
    # Keep proven loops and the best available clips, but flag uncertain cuts.
    if (social.get("loop_plan") or {}).get("renderable") is not True:
        return end, {**social, "ending_plan": {"kind": "unconfirmed", "shift_seconds": 0.0}}
    return end, social


def _log_ending_change(social: dict, rank: int, progress: Progress) -> None:
    shift = float((social.get("ending_plan") or {}).get("shift_seconds", 0))
    if abs(shift) >= 0.10:
        progress(f"Фрагмент {rank}: конец фразы сдвинут на {shift:+.2f} сек, по затуханию ноты")


@dataclass
class PipelineResult:
    run_dir: Path
    report_path: Path
    schedule_path: Path
    clips: list[dict]
    errors: list[str]


def _range_is_duplicate(
    start: float,
    end: float,
    existing_ranges: list[tuple[float, float]],
    threshold: float = 0.60,
) -> bool:
    """Treat shifted or differently sized versions of the same moment as repeats.

    The shorter-clip overlap catches a short excerpt hidden inside a longer
    one; temporal IoU catches similarly sized edits whose boundaries moved.
    """
    duration = max(0.0, float(end) - float(start))
    if duration <= 0:
        return False
    for old_start, old_end in existing_ranges:
        old_duration = max(0.0, float(old_end) - float(old_start))
        if old_duration <= 0:
            continue
        overlap = max(0.0, min(float(end), old_end) - max(float(start), old_start))
        union = duration + old_duration - overlap
        shorter_overlap = overlap / min(duration, old_duration)
        temporal_iou = overlap / max(1e-9, union)
        if shorter_overlap >= threshold or temporal_iou >= 0.45:
            return True
    return False


def _exclude_existing_candidates(
    candidates: list[Candidate],
    existing_ranges: list[tuple[float, float]],
    progress: Progress,
) -> list[Candidate]:
    if not existing_ranges:
        return candidates
    fresh = [
        candidate for candidate in candidates
        if not _range_is_duplicate(candidate.start, candidate.end, existing_ranges)
    ]
    skipped = len(candidates) - len(fresh)
    if skipped:
        progress(
            f"Память нарезок: пропущено {skipped} уже использованных или почти одинаковых моментов"
        )
    return [replace(candidate, rank=index) for index, candidate in enumerate(fresh, start=1)]


def _exclude_audio_duplicates(
    candidates: list[Candidate],
    timeline: Timeline,
    existing_fingerprints: list[list[float]],
    progress: Progress,
) -> list[Candidate]:
    """Reject the same musical excerpt even when it comes from another upload."""
    if not existing_fingerprints:
        return candidates
    fresh: list[Candidate] = []
    skipped = 0
    for candidate in candidates:
        fingerprint = audio_fingerprint(timeline, candidate.start, candidate.end)
        if fingerprint and any(
            audio_fingerprints_match(fingerprint, previous)
            for previous in existing_fingerprints
        ):
            skipped += 1
            continue
        fresh.append(candidate)
    if skipped:
        progress(
            f"Аудиопамять: пропущено {skipped} музыкально одинаковых фрагментов, "
            "включая возможные повторные загрузки той же записи"
        )
    return [
        replace(candidate, rank=index)
        for index, candidate in enumerate(fresh, start=1)
    ]


def _clip_record(
    output: Path,
    source: str,
    info: dict,
    title: str,
    candidate: Candidate,
    *,
    economy_mode: bool,
    social: dict | None = None,
    music_score: float | None = None,
    fingerprint: list[float] | None = None,
) -> dict:
    return {
        "path": str(output.resolve()),
        # Скрипка+ is deliberately generated only for a final download/export.
        # Candidate creation therefore stays fast and stores only the master.
        "enhanced_path": "",
        "audio_version": "original",
        "source": source,
        "source_title": title,
        "source_url": str(info.get("webpage_url") or source if source.startswith("http") else ""),
        "source_uploader": str(info.get("uploader") or info.get("channel") or ""),
        "rank": candidate.rank,
        "score": candidate.score,
        "music_score": round(float(music_score if music_score is not None else candidate.score), 1),
        "social": social or {},
        "start": candidate.start,
        "end": candidate.end,
        "reasons": candidate.reasons,
        "economy_mode": economy_mode,
        "audio_fingerprint": list(fingerprint or []),
    }


def _render_remote_prepared(
    item: dict,
    *,
    accepted_rank: int,
    source: str,
    info: dict,
    title: str,
    work_dir: Path,
    config: AppConfig,
    progress: Progress,
) -> dict:
    """Fetch and render one already inspected remote candidate."""
    candidate: Candidate = item["candidate"]
    social: dict = item["social"]
    render_candidate = Candidate(
        rank=accepted_rank,
        start=round(float(item["relative_start"]), 3),
        end=round(float(item["relative_end"]), 3),
        score=float(social["overall"]),
        reasons=candidate.reasons,
        components=candidate.components,
    )
    final_section: Path | None = None
    try:
        # Candidate inspection used a small 480p copy. Only an accepted
        # moment is fetched again from YouTube at its best available
        # resolution/frame rate for the actual 1080x1920/60 render.
        final_section, _ = download_source_section(
            source,
            work_dir / "final_sections",
            float(item["section_start"]),
            float(item["section_end"]),
            candidate.rank,
            progress,
            analysis_only=False,
        )
        output = render_clip(
            final_section,
            work_dir / "clips",
            render_candidate,
            item["timeline"],
            config.render,
            progress,
            loop_plan=social.get("loop_plan"),
            framing_plan=social.get("framing_plan"),
        )
    finally:
        if final_section is not None:
            try:
                final_section.unlink()
            except OSError:
                pass
    return _clip_record(
        output,
        source,
        info,
        title,
        Candidate(
            rank=accepted_rank,
            start=float(item["source_start"]),
            end=float(item["source_end"]),
            score=float(social["overall"]),
            reasons=candidate.reasons,
            components=candidate.components,
        ),
        economy_mode=True,
        social=social,
        music_score=candidate.score,
        fingerprint=item.get("audio_fingerprint") or [],
    )


def _process_full_source(
    source: str,
    source_dir: Path,
    config: AppConfig,
    progress: Progress,
    existing_ranges: list[tuple[float, float]],
    existing_fingerprints: list[list[float]] | None = None,
    reference_embeddings: list[np.ndarray] | None = None,
    factor_adjustments: dict[str, float] | None = None,
) -> list[dict]:
    video, info = download_source(source, source_dir / "download", progress)
    title = str(info.get("title") or video.stem)
    work_dir = source_dir / safe_slug(title)
    cache = work_dir / "cache"
    clip_dir = work_dir / "clips"
    progress(f"Исходник: {title}")
    desired_clips = max(1, int(config.analysis.clips_per_video))
    # Always inspect reserves. Otherwise requesting three clips produced only
    # three candidates, leaving nothing to replace a weak hook or duplicate.
    analysis_config = replace(
        config.analysis,
        clips_per_video=min(
            60,
            max(
                desired_clips * 4,
                desired_clips + 12,
                desired_clips + len(existing_ranges) * 2,
            ),
        ),
    )
    timeline, candidates = analyze_video(
        video, cache, analysis_config, progress, reference_embeddings
    )
    candidates = _exclude_existing_candidates(candidates, existing_ranges, progress)
    candidates = _exclude_audio_duplicates(
        candidates, timeline, existing_fingerprints or [], progress
    )
    if not candidates:
        raise RuntimeError("Не удалось найти фрагменты достаточной длины")
    rated: list[tuple[Candidate, dict]] = []
    assessed: list[tuple[Candidate, dict]] = []
    for candidate in candidates:
        if not _confirmed_performer(timeline, candidate.start, candidate.end):
            progress(f"Фрагмент {candidate.rank}: солист не подтверждён — проверяю другие моменты")
            continue
        refined = _refine_to_confirmed_shots(
            timeline,
            candidate.start,
            candidate.end,
            min(float(config.analysis.min_clip_length_seconds), candidate.duration),
        )
        safe_start, safe_end = refined or (candidate.start, candidate.end)
        start, end, social = _optimize_social_window(
            timeline,
            candidate.start,
            candidate.end,
            safe_start,
            safe_end,
            min(float(config.analysis.min_clip_length_seconds), candidate.duration),
            factor_adjustments,
        )
        end, social = _complete_musical_ending(
            timeline, start, end, social, config.analysis, factor_adjustments,
            latest_end=timeline.duration - max(0.0, float(config.analysis.skip_outro_seconds)),
            is_duplicate_end=lambda new_end: _range_is_duplicate(start, new_end, existing_ranges),
        )
        _log_ending_change(social, candidate.rank, progress)
        if not _confirmed_performer(timeline, start, end):
            continue
        assessed.append((replace(candidate, start=start, end=end), social))
        quality_tier = _social_quality_tier(social)
        if quality_tier == 0:
            progress(
                f"Фрагмент-кандидат {candidate.rank} заменён: начало или "
                "удержание / музыкальный стык недостаточно сильные"
            )
            continue
        if int((social.get("loop_plan") or {}).get("pulse_score", 0)) < 52:
            social["loop_plan"]["natural_ending_fallback"] = True
        rated.append((replace(candidate, start=start, end=end), social))
    if len(rated) < desired_clips and assessed:
        missing = desired_clips - len(rated)
        selected_ranks = {candidate.rank for candidate, _ in rated}
        available = sorted(
            (
                (candidate, social)
                for candidate, social in assessed
                if candidate.rank not in selected_ranks
            ),
            key=lambda item: _social_moment_priority(item[1]),
            reverse=True,
        )
        for candidate, social in available[:missing]:
            social["selection_mode"] = "best_available"
            social["selection_note"] = (
                "Лучший доступный момент записи; строгие пороги использованы "
                "для порядка отбора, а не для уменьшения числа клипов"
            )
            rated.append((candidate, social))
        progress(
            f"Строгий отбор дал {desired_clips - missing} из {desired_clips} клипов — "
            f"добираю ещё {min(missing, len(available))} лучших доступных моментов…"
        )
    rated.sort(
        key=lambda item: _social_moment_priority(item[1]),
        reverse=True,
    )
    rated = rated[:desired_clips]
    records: list[dict] = []
    for rank, (candidate, social) in enumerate(rated, start=1):
        render_candidate = Candidate(
            rank=rank, start=candidate.start, end=candidate.end,
            score=float(social["overall"]), reasons=candidate.reasons,
            components=candidate.components,
        )
        output = render_clip(
            video,
            clip_dir,
            render_candidate,
            timeline,
            config.render,
            progress,
            loop_plan=social.get("loop_plan"),
            framing_plan=social.get("framing_plan"),
        )
        records.append(
            _clip_record(
                output, source, info, title, render_candidate,
                economy_mode=False, social=social, music_score=candidate.score,
                fingerprint=audio_fingerprint(
                    timeline, render_candidate.start, render_candidate.end
                ),
            )
        )
    return records


def _process_remote_economy(
    source: str,
    source_dir: Path,
    config: AppConfig,
    progress: Progress,
    existing_ranges: list[tuple[float, float]],
    existing_fingerprints: list[list[float]] | None = None,
    reference_embeddings: list[np.ndarray] | None = None,
    factor_adjustments: dict[str, float] | None = None,
) -> list[dict]:
    source_identity = next((key for key in source_keys(source) if key.startswith("youtube:")), source)
    cache_key = hashlib.sha256(source_identity.encode()).hexdigest()[:20]
    shared_cache = source_dir.parents[1] / ".analysis_cache" / cache_key
    scout_video, info = download_scout_video(source, shared_cache, progress)
    title = str(info.get("title") or info.get("id") or "YouTube video")
    work_dir = source_dir / safe_slug(title)
    progress(f"Исходник: {title}")
    desired_clips = max(1, int(config.analysis.clips_per_video))
    initial_candidate_count = desired_clips + max(4, (desired_clips + 1) // 2)
    # Visual safety is intentionally strict. Keep more audio peaks available
    # so piano/conductor cutaways can be replaced rather than tolerated.
    candidate_pool_size = desired_clips + max(24, desired_clips * 6)
    scouting_config = replace(
        config.analysis,
        clips_per_video=candidate_pool_size,
    )
    audio_cache = shared_cache / "audio"
    audio_cache.mkdir(parents=True, exist_ok=True)
    audio_manifest = audio_cache / "audio_timeline.json"
    scout_timeline = None
    if audio_manifest.exists():
        try:
            loaded = Timeline(**json.loads(audio_manifest.read_text(encoding="utf-8")))
            if abs(loaded.interval - config.analysis.sample_interval_seconds) < 1e-9:
                if not loaded.audio_rms:
                    loaded.audio_rms = cached_audio_rms(audio_cache / "analysis_audio.wav", loaded.pulse_interval)
                    if loaded.audio_rms:
                        loaded.save(audio_manifest)
                if loaded.audio_rms:
                    scout_timeline = loaded
                    progress("Музыкальный анализ уже сохранён — использую его повторно")
        except (OSError, ValueError, TypeError):
            pass
    if scout_timeline is None:
        scout_timeline, _ = analyze_audio_only(scout_video, audio_cache, scouting_config, progress)
    from .analysis import select_candidates
    candidates = select_candidates(scout_timeline, scouting_config)
    # Changing the performer references invalidates identity tracking, but not
    # the already downloaded media or the musical analysis.
    reference_hash = hashlib.sha256(b"".join(np.asarray(value, dtype=np.float32).tobytes() for value in (reference_embeddings or []))).hexdigest()[:12]
    visual_cache = shared_cache / f"standing_v2_{reference_hash}_{scout_timeline.interval:g}"
    visual_manifest = visual_cache / "timeline.json"
    source_timeline = None
    if visual_manifest.exists():
        try:
            source_timeline = Timeline(**json.loads(visual_manifest.read_text(encoding="utf-8")))
            progress("Кадрирование этой записи уже проанализировано — использую сохранённую траекторию солиста")
        except (OSError, ValueError, TypeError):
            pass
    if source_timeline is None:
        source_timeline, _ = analyze_video(
            scout_video, visual_cache, config.analysis, progress,
            reference_embeddings, audio_timeline=scout_timeline,
        )
    else:
        # An earlier vision cache is still useful; only the audio adds data.
        source_timeline.audio_rms = scout_timeline.audio_rms
    if not candidates:
        raise RuntimeError("Аудио-разведка не нашла подходящих моментов")
    candidates = _exclude_existing_candidates(candidates, existing_ranges, progress)
    candidates = _exclude_audio_duplicates(
        candidates, scout_timeline, existing_fingerprints or [], progress
    )
    if not candidates:
        raise RuntimeError(
            "Все найденные сильные моменты этой записи уже существуют в медиатеке"
        )
    if config.analysis.adaptive_duration:
        durations = ", ".join(f"{item.duration:.0f}" for item in candidates[:8])
        progress(
            f"Автодлина выбрала музыкальные фразы по {durations} сек — "
            "дальше проверяю лицо, монтаж и общий рейтинг"
        )
    padding = max(4.5 if config.analysis.adaptive_duration else 0.5, float(config.search.section_padding_seconds))
    duration = float(info.get("duration") or scout_timeline.duration)
    records: list[dict] = []
    section_errors: list[str] = []
    prepared: list[dict] = []
    for candidate in candidates:
        section_start = max(0.0, candidate.start - padding)
        section_end = min(duration, candidate.end + padding)
        try:
            section = None  # The shared overview is retained, never deleted per candidate.
            focus_timeline = slice_timeline(source_timeline, section_start, section_end)
            relative_start = max(0.0, candidate.start - section_start)
            relative_end = min(focus_timeline.duration, relative_start + candidate.duration)
            if relative_end - relative_start < min(6.0, candidate.duration * 0.6):
                raise RuntimeError("YouTube вернул слишком короткий временной фрагмент")
            refined = _refine_to_confirmed_shots(
                focus_timeline,
                relative_start,
                relative_end,
                min(float(config.analysis.min_clip_length_seconds), candidate.duration),
            )
            if refined is not None:
                refined_start, refined_end = refined
                if (
                    abs(refined_start - relative_start) >= 0.5
                    or abs(refined_end - relative_end) >= 0.5
                ):
                    progress(
                        f"Границы фрагмента {candidate.rank} сдвинуты на "
                        f"{refined_start - relative_start:+.1f}/{refined_end - relative_end:+.1f} сек, "
                        "чтобы убрать перебивку без исполнителя"
                    )
                relative_start, relative_end = refined_start, refined_end
            before_social = score_social_candidate(
                focus_timeline, relative_start, relative_end, factor_adjustments
            )
            optimized_start, optimized_end, optimized_social = _optimize_social_window(
                focus_timeline,
                max(0.0, candidate.start - section_start),
                min(
                    focus_timeline.duration,
                    max(0.0, candidate.start - section_start) + candidate.duration,
                ),
                relative_start,
                relative_end,
                min(float(config.analysis.min_clip_length_seconds), candidate.duration),
                factor_adjustments,
            )
            if (
                abs(optimized_start - relative_start) >= 0.5
                or abs(optimized_end - relative_end) >= 0.5
            ):
                old = before_social["factors"]
                new = optimized_social["factors"]
                progress(
                    f"Социальные границы фрагмента {candidate.rank} уточнены: "
                    f"первые 3 сек {old['hook']}→{new['hook']}, "
                    f"удержание {old['retention']}→{new['retention']}, "
                    f"повтор {old['loop']}→{new['loop']}"
                )
            relative_start, relative_end = optimized_start, optimized_end
            relative_end, optimized_social = _complete_musical_ending(
                focus_timeline, relative_start, relative_end, optimized_social, config.analysis,
                factor_adjustments,
                latest_end=min(focus_timeline.duration, duration - section_start - max(0.0, float(config.analysis.skip_outro_seconds))),
                is_duplicate_end=lambda new_end: _range_is_duplicate(
                    section_start + relative_start, section_start + new_end, existing_ranges,
                ),
            )
            _log_ending_change(optimized_social, candidate.rank, progress)
            prepared.append({
                "candidate": candidate,
                "section": section,
                "timeline": focus_timeline,
                "section_start": section_start,
                "section_end": section_end,
                "relative_start": relative_start,
                "relative_end": relative_end,
                "source_start": section_start + relative_start,
                "source_end": section_start + relative_end,
                "audio_fingerprint": audio_fingerprint(
                    scout_timeline,
                    section_start + relative_start,
                    section_start + relative_end,
                ),
                "embedding": getattr(focus_timeline, "_subject_embedding", None),
                "social": optimized_social,
                "tracking": tracking_window_metrics(
                    focus_timeline, relative_start, relative_end
                ),
                "hook_tracking": tracking_window_metrics(
                    focus_timeline,
                    relative_start,
                    min(relative_end, relative_start + 3.0),
                ),
                "intonation": float(
                    candidate.components.get("интонационная устойчивость", 0.5)
                ),
            })
            if candidate.rank >= initial_candidate_count:
                preliminarily_safe = sum(
                    int(item["tracking"]["partial_face_ratio"] <= 0.12)
                    * int(item["tracking"]["portrait_fit_ratio"] >= 0.92)
                    * int(item["tracking"]["performance_fit_ratio"] >= 0.86)
                    * int(item["tracking"]["visibility"] >= 0.35)
                    * int(
                        item["tracking"]["cut_count"]
                        <= _allowed_cut_count(
                            item["relative_end"] - item["relative_start"]
                        )
                    )
                    * int(
                        not (
                            item["tracking"]["visibility"] < 0.55
                            and item["tracking"]["cut_count"] >= 2
                        )
                    )
                    * int(
                            item["tracking"]["max_unconfirmed_shot_seconds"]
                        <= _allowed_identity_gap(
                            item["relative_end"] - item["relative_start"]
                        )
                    )
                    * int(item["intonation"] >= 0.30)
                    * int(_social_quality_tier(item["social"]) >= 1)
                    * int(item["hook_tracking"]["visibility"] >= 0.45)
                    * int(item["hook_tracking"]["partial_face_ratio"] <= 0.03)
                    * int(item["hook_tracking"]["portrait_fit_ratio"] >= 0.96)
                    * int(item["hook_tracking"]["performance_fit_ratio"] >= 0.90)
                    * int(item["hook_tracking"]["subject_prominence"] >= 0.18)
                    * int(
                        not item["timeline"].action_x
                        or item["hook_tracking"]["action_coverage_ratio"] >= 0.65
                    )
                    * int(
                        not item["timeline"].action_x
                        or item["tracking"]["action_coverage_ratio"] >= 0.72
                    )
                    for item in prepared
                )
                if preliminarily_safe >= desired_clips:
                    break
                if candidate.rank == initial_candidate_count:
                    progress(
                        "Первые музыкальные моменты не прошли проверку лица — "
                        "продолжаю искать дальше по записи…"
                    )
        except Exception as exc:
            message = f"Фрагмент {candidate.rank} пропущен: {type(exc).__name__}: {exc}"
            section_errors.append(message)
            progress(message)

    # Compare identities across several independently selected musical peaks.
    # A soloist repeats; a conductor or orchestral close-up usually does not.
    identity_groups: list[dict] = []
    ranked_prepared = sorted(
        enumerate(prepared),
        key=lambda pair: (
            _social_quality_tier(pair[1]["social"]),
            _social_moment_priority(pair[1]["social"]),
            float(pair[1]["intonation"]),
        ),
        reverse=True,
    )
    if ranked_prepared:
        preview = ", ".join(
            f"#{item['candidate'].rank}: {item['social']['overall']}% "
            f"(1с {item['social']['factors']['first_second']}, "
            f"3с {item['social']['factors']['hook']}, "
            f"удерж. {item['social']['factors']['retention']}, "
            f"повтор {item['social']['factors']['loop']}, "
            f"пульс {item['social']['loop_plan']['pulse_score']})"
            for _, item in ranked_prepared[:5]
        )
        progress(f"Социальный рейтинг кандидатов — {preview}")

    rendered_candidate_ranks: set[int] = set()
    for index, item in ranked_prepared:
        raw_embedding = item.get("embedding")
        if raw_embedding is None:
            continue
        embedding = np.asarray(raw_embedding, dtype=np.float32)
        embedding /= float(np.linalg.norm(embedding)) + 1e-9
        similarities = [
            float(np.dot(embedding, group["centroid"])) for group in identity_groups
        ]
        best = int(np.argmax(similarities)) if similarities else -1
        if best < 0 or similarities[best] < 0.26:
            identity_groups.append({"features": [], "centroid": embedding, "indices": []})
            best = len(identity_groups) - 1
        group = identity_groups[best]
        group["features"].append(embedding)
        group["centroid"] = np.mean(group["features"], axis=0)
        group["centroid"] /= float(np.linalg.norm(group["centroid"])) + 1e-9
        group["indices"].append(index)

    dominant_indices: set[int] = set()
    if identity_groups:
        dominant_group = max(
            identity_groups,
            key=lambda group: (
                len(group["indices"]),
                sum(
                    float(prepared[index]["timeline"].subject_visibility)
                    for index in group["indices"]
                ),
            ),
        )
        if len(dominant_group["indices"]) >= 2:
            dominant_indices = set(dominant_group["indices"])
            progress(
                f"Исполнитель подтверждён в {len(dominant_indices)} из "
                f"{len(prepared)} проверенных музыкальных моментов"
            )

    for index, item in ranked_prepared:
        if len(records) >= desired_clips:
            break
        if not _confirmed_performer(item["timeline"], item["relative_start"], item["relative_end"]):
            progress(f"Фрагмент {item['candidate'].rank}: солист не подтверждён — чужое лицо не используется")
            continue
        candidate = item["candidate"]
        section = item["section"]
        focus_timeline = item["timeline"]
        tracking = item["tracking"]
        hook_tracking = item["hook_tracking"]
        cut_count = int(tracking["cut_count"])
        visibility = float(tracking["visibility"])
        partial_face_ratio = float(tracking["partial_face_ratio"])
        portrait_fit_ratio = float(tracking["portrait_fit_ratio"])
        performance_fit_ratio = float(tracking["performance_fit_ratio"])
        max_identity_gap = float(tracking["max_unconfirmed_shot_seconds"])
        intonation_quality = float(item["intonation"])
        social = item["social"]
        render_duration = max(1.0, float(item["relative_end"] - item["relative_start"]))
        allowed_cuts = _allowed_cut_count(render_duration)
        social_factors = social.get("factors") or {}
        pulse_score = int((social.get("loop_plan") or {}).get("pulse_score", 0))
        quality_tier = _social_quality_tier(social)
        first_second_score = int(social_factors.get("first_second", 0))
        if first_second_score < STRICT_FIRST_SECOND:
            message = (
                f"Фрагмент-кандидат {candidate.rank} заменён: первая секунда "
                f"недостаточно сильная ({first_second_score}%)"
            )
            section_errors.append(message)
            progress(message)
            continue
        if int(social_factors.get("hook", 0)) < STRICT_HOOK:
            message = (
                f"Фрагмент-кандидат {candidate.rank} заменён: первые 3 секунды "
                f"набрали только {social_factors.get('hook', 0)}% вместо 80%"
            )
            section_errors.append(message)
            progress(message)
            continue
        if int(social_factors.get("retention", 0)) < FALLBACK_RETENTION:
            message = (
                f"Фрагмент-кандидат {candidate.rank} заменён: сильное начало / "
                "удержание недостаточно сбалансированы "
                f"({social_factors.get('hook', 0)}/"
                f"{social_factors.get('retention', 0)})"
            )
            section_errors.append(message)
            progress(message)
            continue
        if quality_tier == 0:
            message = (
                f"Фрагмент-кандидат {candidate.rank} заменён: обязательный "
                "технический допуск или удержание недостаточны"
            )
            section_errors.append(message)
            progress(message)
            continue
        if pulse_score < 52:
            social["loop_plan"]["natural_ending_fallback"] = True
            progress(
                f"Фрагмент {candidate.rank}: музыкальный повтор получает только "
                f"бонус ({pulse_score}% по пульсу) и не блокирует сильный момент"
            )
        if float(hook_tracking["visibility"]) < 0.45:
            message = (
                f"Фрагмент-кандидат {candidate.rank} заменён: в первые 3 секунды "
                "главный исполнитель ещё не виден достаточно уверенно"
            )
            section_errors.append(message)
            progress(message)
            continue
        if (
            float(hook_tracking["partial_face_ratio"]) > 0.03
            or float(hook_tracking["portrait_fit_ratio"]) < 0.96
            or float(hook_tracking["performance_fit_ratio"]) < 0.90
        ):
            message = (
                f"Фрагмент-кандидат {candidate.rank} заменён: начальный кадр "
                "обрезает лицо или не оставляет безопасного портретного запаса"
            )
            section_errors.append(message)
            progress(message)
            continue
        if float(hook_tracking["subject_prominence"]) < 0.18:
            message = (
                f"Фрагмент-кандидат {candidate.rank} заменён: в первые 3 секунды "
                "исполнитель слишком мелкий для сильного вертикального начала"
            )
            section_errors.append(message)
            progress(message)
            continue
        if focus_timeline.action_x and (
            float(hook_tracking["action_coverage_ratio"]) < 0.65
            or float(tracking["action_coverage_ratio"]) < 0.72
        ):
            message = (
                f"Фрагмент-кандидат {candidate.rank} заменён: вертикальный кадр "
                "не удерживает игровую зону рук, скрипки и смычка достаточно стабильно"
            )
            section_errors.append(message)
            progress(message)
            continue
        if dominant_indices and index not in dominant_indices:
            message = (
                f"Фрагмент-кандидат {candidate.rank} заменён: "
                "в этом плане другой исполнитель"
            )
            section_errors.append(message)
            progress(message)
            continue
        if max_identity_gap > _allowed_identity_gap(render_duration):
            message = (
                f"Фрагмент-кандидат {candidate.rank} заменён: обнаружен план без "
                f"главного исполнителя длиной {max_identity_gap:.1f} сек"
            )
            section_errors.append(message)
            progress(message)
            continue
        if intonation_quality < 0.30:
            message = (
                f"Фрагмент-кандидат {candidate.rank} заменён: интонационная устойчивость "
                f"только {intonation_quality * 100:.0f}%"
            )
            section_errors.append(message)
            progress(message)
            continue
        if partial_face_ratio > 0.12:
            message = (
                f"Фрагмент-кандидат {candidate.rank} заменён: лицо упирается "
                f"в край исходного кадра в {partial_face_ratio * 100:.0f}% планов"
            )
            section_errors.append(message)
            progress(message)
            continue
        if portrait_fit_ratio < 0.92:
            message = (
                f"Фрагмент-кандидат {candidate.rank} заменён: лицо помещается "
                f"целиком в полноэкранное 9:16 только в {portrait_fit_ratio * 100:.0f}% планов"
            )
            section_errors.append(message)
            progress(message)
            continue
        if performance_fit_ratio < 0.86:
            message = (
                f"Фрагмент-кандидат {candidate.rank} заменён: лицо, скрипка и игровая "
                f"зона обеих рук помещаются вместе только в {performance_fit_ratio * 100:.0f}% планов"
            )
            section_errors.append(message)
            progress(message)
            continue
        if cut_count > allowed_cuts:
            message = (
                f"Фрагмент-кандидат {candidate.rank} заменён: слишком частые "
                f"телевизионные склейки ({cut_count} за {render_duration:.0f} сек)"
            )
            section_errors.append(message)
            progress(message)
            continue
        if visibility < 0.35:
            message = (
                f"Фрагмент-кандидат {candidate.rank} заменён: нет достаточно "
                f"крупного устойчивого плана исполнителя ({visibility * 100:.0f}% кадров)"
            )
            section_errors.append(message)
            progress(message)
            continue
        if visibility < 0.55 and cut_count >= 2:
            message = (
                f"Фрагмент-кандидат {candidate.rank} заменён: исполнитель виден "
                f"только {visibility * 100:.0f}% времени, монтажных перебивок — {cut_count}"
            )
            section_errors.append(message)
            progress(message)
            continue
        try:
            accepted_rank = len(records) + 1
            record = _render_remote_prepared(
                item,
                accepted_rank=accepted_rank,
                source=source,
                info=info,
                title=title,
                work_dir=work_dir,
                config=config,
                progress=progress,
            )
            records.append(record)
            rendered_candidate_ranks.add(candidate.rank)
        except Exception as exc:
            message = f"Фрагмент {candidate.rank} пропущен: {type(exc).__name__}: {exc}"
            section_errors.append(message)
            progress(message)

    # Quality thresholds rank candidates; they must not silently reduce the
    # requested clip count. Fill every missing slot with the next best
    # available moments, preferring the visually safe subset first.
    if len(records) < desired_clips and ranked_prepared:
        missing = desired_clips - len(records)
        progress(
            f"Строгий отбор дал {len(records)} из {desired_clips} клипов — "
            f"добираю ещё {missing} лучших доступных моментов…"
        )
        safe_fallbacks: list[tuple[int, dict]] = []
        remaining: list[tuple[int, dict]] = []
        for index, item in ranked_prepared:
            candidate = item["candidate"]
            if candidate.rank in rendered_candidate_ranks:
                continue
            if not _confirmed_performer(item["timeline"], item["relative_start"], item["relative_end"]):
                continue
            remaining.append((index, item))
            tracking = item["tracking"]
            hook_tracking = item["hook_tracking"]
            render_duration = max(
                1.0, float(item["relative_end"] - item["relative_start"])
            )
            if dominant_indices and index not in dominant_indices:
                continue
            if float(hook_tracking["visibility"]) < 0.30:
                continue
            if float(hook_tracking["partial_face_ratio"]) > 0.10:
                continue
            if float(hook_tracking["portrait_fit_ratio"]) < 0.88:
                continue
            if float(hook_tracking["performance_fit_ratio"]) < 0.78:
                continue
            if float(tracking["partial_face_ratio"]) > 0.20:
                continue
            if float(tracking["portrait_fit_ratio"]) < 0.84:
                continue
            if float(tracking["performance_fit_ratio"]) < 0.74:
                continue
            if float(tracking["visibility"]) < 0.28:
                continue
            if float(tracking["max_unconfirmed_shot_seconds"]) > min(
                2.4, max(1.2, render_duration * 0.10)
            ):
                continue
            if int(tracking["cut_count"]) > _allowed_cut_count(render_duration) + 1:
                continue
            if float(item["intonation"]) < 0.22:
                continue
            safe_fallbacks.append((index, item))

        # Once the safe subset is exhausted, continue through all inspected
        # candidates in visual-quality order so the requested count wins over
        # non-critical scoring floors. Dominant performer identity stays first.
        emergency_order = sorted(
            remaining,
            key=lambda pair: (
                int(not dominant_indices or pair[0] in dominant_indices),
                -float(pair[1]["tracking"]["max_unconfirmed_shot_seconds"]),
                float(pair[1]["hook_tracking"]["visibility"]),
                float(pair[1]["tracking"]["performance_fit_ratio"]),
                float(pair[1]["tracking"]["portrait_fit_ratio"]),
                -float(pair[1]["tracking"]["partial_face_ratio"]),
                _social_moment_priority(pair[1]["social"]),
            ),
            reverse=True,
        )
        safe_ranks = {item["candidate"].rank for _, item in safe_fallbacks}
        fallback_items = safe_fallbacks + [
            pair for pair in emergency_order
            if pair[1]["candidate"].rank not in safe_ranks
        ]

        for _, item in fallback_items:
            if len(records) >= desired_clips:
                break
            candidate = item["candidate"]
            social = item["social"]
            social["selection_mode"] = "best_available"
            social["selection_note"] = (
                "Лучший доступный момент для заполнения запрошенного количества; "
                "один или несколько идеальных порогов не достигнуты"
            )
            try:
                record = _render_remote_prepared(
                    item,
                    accepted_rank=len(records) + 1,
                    source=source,
                    info=info,
                    title=title,
                    work_dir=work_dir,
                    config=config,
                    progress=progress,
                )
                records.append(record)
                rendered_candidate_ranks.add(candidate.rank)
                progress(
                    f"Фрагмент {candidate.rank}: создан как лучший доступный "
                    f"({len(records)}/{desired_clips})"
                )
            except Exception as exc:
                message = (
                    f"Фрагмент {candidate.rank} пропущен при резервном рендере: "
                    f"{type(exc).__name__}: {exc}"
                )
                section_errors.append(message)
                progress(message)
    # Keep only final vertical clips; every horizontal candidate was disposable.
    for item in prepared:
        if item["section"] is None:
            continue
        try:
            item["section"].unlink()
        except OSError:
            pass
    if not records:
        details = "\n".join(section_errors) or "в проверенных моментах исполнитель не подтверждён"
        raise RuntimeError("Не удалось получить выбранные фрагменты:\n" + details)
    progress(
        "Полный исходник в высоком качестве не скачивался — получены только "
        "лёгкие копии для анализа и выбранные финальные отрезки в максимальном качестве"
    )
    return records


def process_sources(
    sources: list[str],
    output_root: Path,
    config: AppConfig,
    *,
    rights_confirmed: bool,
    progress: Progress = print,
    excluded_ranges: dict[str, list[tuple[float, float]]] | None = None,
    excluded_fingerprints: list[list[float]] | None = None,
    fallback_sources: list[str] | None = None,
    reference_embeddings: list[np.ndarray] | None = None,
    factor_adjustments: dict[str, float] | None = None,
) -> PipelineResult:
    sources = [source.strip() for source in sources if source.strip()]
    if not sources:
        raise ValueError("Добавьте хотя бы одну ссылку YouTube или локальный видеофайл")
    requested_source_count = len(sources)
    source_queue: list[str] = []
    seen_sources: set[str] = set()
    for source in [*sources, *(fallback_sources or [])]:
        clean = str(source).strip()
        aliases = source_keys(clean)
        identity = next(
            (key for key in aliases if key.startswith("youtube:")),
            clean.casefold(),
        )
        if not clean or identity in seen_sources:
            continue
        seen_sources.add(identity)
        source_queue.append(clean)
    sources = source_queue
    if not rights_confirmed:
        raise PermissionError(
            "Подтвердите, что у вас есть права, разрешение или подходящая лицензия на исходники"
        )
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = output_root.resolve() / f"run_{stamp}"
    suffix = 2
    while run_dir.exists():
        run_dir = output_root.resolve() / f"run_{stamp}_{suffix}"
        suffix += 1
    run_dir.mkdir(parents=True)
    clips: list[dict] = []
    errors: list[str] = []
    remembered_ranges = {
        str(key): [(float(start), float(end)) for start, end in ranges]
        for key, ranges in (excluded_ranges or {}).items()
    }
    remembered_fingerprints = [
        [float(value) for value in fingerprint]
        for fingerprint in (excluded_fingerprints or [])
        if isinstance(fingerprint, list)
    ]
    successful_sources = 0
    for source_index, source in enumerate(sources, start=1):
        if successful_sources >= requested_source_count:
            break
        if source_index > requested_source_count:
            progress(
                f"\n=== Запасная запись {source_index - requested_source_count} ==="
            )
            progress(
                "Предыдущая выбранная запись не дала клипов — пробую следующую "
                "найденную запись автоматически…"
            )
        else:
            progress(f"\n=== Источник {source_index}/{requested_source_count} ===")
        source_dir = run_dir / f"source_{source_index:02d}"
        current_ranges: list[tuple[float, float]] = []
        for key in source_keys(source):
            current_ranges.extend(remembered_ranges.get(key, []))
        try:
            if source.lower().startswith(("http://", "https://")) and config.search.economy_mode:
                new_clips = _process_remote_economy(
                    source, source_dir, config, progress, current_ranges,
                    remembered_fingerprints,
                    reference_embeddings,
                    factor_adjustments,
                )
            else:
                new_clips = _process_full_source(
                    source, source_dir, config, progress, current_ranges,
                    remembered_fingerprints,
                    reference_embeddings,
                    factor_adjustments,
                )
            clips.extend(new_clips)
            successful_sources += 1
            for clip in new_clips:
                interval = (float(clip["start"]), float(clip["end"]))
                aliases = set(source_keys(source))
                aliases.update(source_keys(str(clip.get("source_url") or "")))
                for key in aliases:
                    remembered_ranges.setdefault(key, []).append(interval)
                fingerprint = clip.get("audio_fingerprint") or []
                if isinstance(fingerprint, list) and fingerprint:
                    remembered_fingerprints.append(
                        [float(value) for value in fingerprint]
                    )
        except Exception as exc:
            # This is a process-wide Windows networking restriction, not a bad
            # recording. Trying every fallback source would only repeat the
            # same failure and leave a misleading wall of errors in the UI.
            raise_if_youtube_network_blocked(exc)
            if isinstance(exc, YouTubeNetworkBlockedError):
                raise
            raw_error = str(exc)
            lowered = raw_error.casefold()
            if "video unavailable" in lowered or "video is not available" in lowered:
                message = f"Источник {source_index}: запись сейчас недоступна на YouTube — пропущена"
                progress(f"ПРОПУЩЕНО: {message}")
            else:
                message = f"Источник {source_index}: {type(exc).__name__}: {raw_error}"
                progress(f"ОШИБКА: {message}")
            errors.append(message)
    if not clips:
        joined = "\n".join(errors) or "Неизвестная ошибка"
        raise RuntimeError(f"Ни одного клипа не создано:\n{joined}")
    clips.sort(
        key=lambda item: float(item.get("social", {}).get("overall", item["score"])),
        reverse=True,
    )
    report_path, schedule_path = write_report(run_dir, clips, errors, config)
    progress(f"\nГотово: {len(clips)} клипов")
    progress(f"Отбор: {report_path}")
    progress(f"Календарь: {schedule_path}")
    return PipelineResult(run_dir, report_path, schedule_path, clips, errors)
