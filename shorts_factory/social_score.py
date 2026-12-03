from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from .analysis import Timeline, pulse_continuity_metrics, robust_normalize


PLATFORM_LABELS = {
    "youtube": "YouTube",
    "tiktok": "TikTok",
    "instagram": "Instagram",
    "facebook": "Facebook",
}


# The platforms do not publish a universal scoring formula. These weights turn
# their public guidance into a transparent content-quality rubric. They can be
# calibrated later against the performer's own retention and engagement data.
PLATFORM_WEIGHTS: dict[str, dict[str, float]] = {
    # These are transparent editorial priorities, not claimed platform
    # formulas. Technical delivery is handled by eligibility checks below and
    # therefore cannot inflate an uninteresting clip.
    "youtube": {
        "first_second": 0.27, "hook": 0.22, "retention": 0.22,
        "visual_focus": 0.14, "payoff": 0.11, "loop": 0.04,
    },
    "tiktok": {
        "first_second": 0.30, "hook": 0.22, "retention": 0.19,
        "visual_focus": 0.14, "payoff": 0.10, "loop": 0.05,
    },
    "instagram": {
        "first_second": 0.28, "hook": 0.22, "retention": 0.19,
        "visual_focus": 0.16, "payoff": 0.10, "loop": 0.05,
    },
    "facebook": {
        "first_second": 0.26, "hook": 0.22, "retention": 0.20,
        "visual_focus": 0.16, "payoff": 0.10, "loop": 0.06,
    },
}


# Important factors are not merely larger terms in an average. Falling below
# these platform-specific floors must lower the whole score, because excellent
# sharpness or duration cannot compensate for an immediate swipe, lost subject,
# or musically unreliable excerpt.
PLATFORM_CRITICAL_FLOORS: dict[str, dict[str, float]] = {
    "youtube": {
        "first_second": 0.68, "hook": 0.80, "retention": 0.55,
        "visual_focus": 0.72,
    },
    "tiktok": {
        "first_second": 0.70, "hook": 0.80, "retention": 0.54,
        "visual_focus": 0.72,
    },
    "instagram": {
        "first_second": 0.68, "hook": 0.80, "retention": 0.54,
        "visual_focus": 0.74,
    },
    "facebook": {
        "first_second": 0.64, "hook": 0.78, "retention": 0.56,
        "visual_focus": 0.72,
    },
}


FACTOR_LABELS = {
    "first_second": "первая секунда",
    "hook": "подтверждение интереса на 1–3 секунде",
    "retention": "удерживающая динамика",
    "visual_focus": "исполнитель, скрипка и обе руки",
    "payoff": "музыкальная кульминация",
    "loop": "плавный повтор",
}


ELIGIBILITY_LABELS = {
    "duration": "длина 19–45 секунд",
    "performer": "главный исполнитель в кадре",
    "portrait": "лицо и игровая зона помещаются",
    "audio": "музыка слышна с первого кадра",
    "continuity": "нет длинной перебивки без исполнителя",
    "technical": "достаточная чёткость исходника",
}


def _clip01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def _importance_weighted_score(
    factors: dict[str, float],
    weights: dict[str, float],
    critical_floors: dict[str, float],
) -> tuple[float, dict[str, float | list[str]]]:
    """Combine factors without allowing strong secondary metrics to hide a failure."""
    total_weight = max(1e-9, float(sum(max(0.0, weight) for weight in weights.values())))
    normalized = {key: max(0.0, weight) / total_weight for key, weight in weights.items()}
    values = {key: _clip01(float(factors.get(key, 0.5))) for key in normalized}

    arithmetic = sum(normalized[key] * values[key] for key in normalized)
    geometric = math.exp(
        sum(normalized[key] * math.log(max(0.05, values[key])) for key in normalized)
    )
    # The geometric component makes imbalance expensive: a 20% hook can no
    # longer be hidden by 95% sharpness and an ideal duration.
    balanced = 0.58 * arithmetic + 0.42 * geometric

    deficits: dict[str, float] = {}
    for key, floor in critical_floors.items():
        if floor <= 0:
            continue
        deficits[key] = _clip01((float(floor) - values.get(key, 0.5)) / float(floor))
    failing = [key for key, deficit in deficits.items() if deficit > 0.0]
    if deficits:
        critical_weights = {
            key: normalized.get(key, 0.0) for key in deficits
        }
        critical_total = max(1e-9, sum(critical_weights.values()))
        weighted_deficit = sum(
            deficits[key] * critical_weights[key] / critical_total for key in deficits
        )
        bottleneck = max(deficits.values())
    else:
        weighted_deficit = bottleneck = 0.0
    critical_penalty = _clip01(
        1.0 - 0.22 * weighted_deficit - 0.18 * (bottleneck ** 1.4)
    )
    value = _clip01(balanced * critical_penalty)
    return value, {
        "weighted_average": round(arithmetic, 4),
        "balanced_score": round(balanced, 4),
        "critical_penalty": round(critical_penalty, 4),
        "failing_critical": failing,
    }


def _adjusted_platform_weights(
    factor_adjustments: dict[str, float] | None = None,
) -> dict[str, dict[str, float]]:
    adjustments = factor_adjustments or {}
    result: dict[str, dict[str, float]] = {}
    for platform, weights in PLATFORM_WEIGHTS.items():
        adjusted = {
            key: max(0.01, float(value) * float(np.clip(adjustments.get(key, 1.0), 0.75, 1.30)))
            for key, value in weights.items()
        }
        total = max(1e-9, sum(adjusted.values()))
        result[platform] = {key: value / total for key, value in adjusted.items()}
    return result


def _overall_factor_importance(
    weights_by_platform: dict[str, dict[str, float]] | None = None,
) -> dict[str, int]:
    weights_by_platform = weights_by_platform or PLATFORM_WEIGHTS
    keys = FACTOR_LABELS.keys()
    averages = {
        key: float(np.mean([weights.get(key, 0.0) for weights in weights_by_platform.values()]))
        for key in keys
    }
    total = max(1e-9, sum(averages.values()))
    raw = {key: 100.0 * value / total for key, value in averages.items()}
    result = {key: int(math.floor(value)) for key, value in raw.items()}
    missing = 100 - sum(result.values())
    for key in sorted(raw, key=lambda item: raw[item] - result[item], reverse=True)[:missing]:
        result[key] += 1
    return result


def _slice(values: Iterable[float], interval: float, start: float, end: float) -> np.ndarray:
    array = np.asarray(list(values), dtype=np.float64)
    if not array.size:
        return np.zeros(1, dtype=np.float64)
    step = max(0.001, float(interval))
    left = max(0, min(array.size - 1, int(math.floor(start / step))))
    right = max(left + 1, min(array.size, int(math.ceil(end / step))))
    return np.nan_to_num(array[left:right], nan=0.0, posinf=0.0, neginf=0.0)


def _slice_chroma(
    values: Iterable[Iterable[float]], interval: float, start: float, end: float
) -> np.ndarray:
    array = np.asarray(list(values), dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 12 or not array.size:
        return np.zeros((1, 12), dtype=np.float64)
    step = max(0.001, float(interval))
    left = max(0, min(array.shape[0] - 1, int(math.floor(start / step))))
    right = max(left + 1, min(array.shape[0], int(math.ceil(end / step))))
    return np.nan_to_num(array[left:right], nan=0.0, posinf=0.0, neginf=0.0)


def _chroma_similarity(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= 1e-9:
        return 0.0
    return _clip01(float(np.dot(left, right) / denominator))


def _pitch_class_distance(left: int, right: int) -> int:
    difference = abs(int(left) - int(right)) % 12
    return min(difference, 12 - difference)


def _relative(values: np.ndarray) -> np.ndarray:
    normalized = robust_normalize(values)
    # A completely even signal is neutral, not automatically bad.
    if values.size and float(np.ptp(values)) < 1e-9:
        return np.full(values.size, 0.5, dtype=np.float64)
    return normalized


def _mean(values: np.ndarray) -> float:
    return float(np.mean(values)) if values.size else 0.0


def _front_strength(values: np.ndarray, bins: int) -> float:
    """Compare the opening directly with the clip's ordinary local level."""
    values = np.maximum(np.asarray(values, dtype=np.float64), 0.0)
    if not values.size:
        return 0.0
    reference = float(np.percentile(values, 70))
    opening = _mean(values[: max(1, int(bins))])
    if reference <= 1e-9:
        return 0.0
    return _clip01(opening / (1.15 * reference))


def _duration_score(duration: float) -> float:
    # Public results in this library currently favour about 19-20 seconds.
    # Longer phrases remain valid, but need enough development to justify the
    # extra viewing time; duration stays an eligibility signal, not content.
    if 19.0 <= duration <= 22.0:
        return 1.0
    if 22.0 < duration <= 30.0:
        return 0.96
    if 30.0 < duration <= 38.0:
        return 0.90
    if duration < 19.0:
        return _clip01(0.75 + 0.25 * (duration - 15.0) / 5.0)
    return _clip01(0.90 - 0.22 * (duration - 38.0) / 7.0)


def tracking_window_metrics(timeline: Timeline, start: float, end: float) -> dict[str, float | int]:
    """Measure performer safety only inside the frames that will be rendered."""
    focus_interval = float(timeline.focus_interval or timeline.interval or 0.2)
    cuts = _slice(timeline.shot_changes, focus_interval, start, end)
    cut_count = int(np.count_nonzero(cuts > 0.5))

    prominence_source = timeline.focus_presence or timeline.face_presence
    prominence_interval = focus_interval if timeline.focus_presence else float(timeline.interval)
    raw_prominence = _slice(prominence_source, prominence_interval, start, end)
    # YuNet presence is proportional to detected face area. Around 0.12 means
    # a confident medium/close portrait; 0.03 is a distant figure in a wide shot.
    prominence_curve = np.clip(raw_prominence / 0.12, 0.0, 1.0)
    subject_prominence = _mean(prominence_curve)
    prominent_ratio = float(np.mean(raw_prominence >= 0.055)) if raw_prominence.size else 0.0

    action_coverage_ratio = 0.0
    upper_action_ratio = 0.0
    action_strength = 0.0
    if timeline.action_x and timeline.action_y:
        action_x = _slice(timeline.action_x, focus_interval, start, end)
        action_y = _slice(timeline.action_y, focus_interval, start, end)
        action_presence = _slice(
            timeline.action_presence or np.ones(len(timeline.action_x)),
            focus_interval,
            start,
            end,
        )
        focus_x = _slice(timeline.focus_x, focus_interval, start, end)
        size = min(action_x.size, action_y.size, action_presence.size, focus_x.size)
        if size:
            valid_action = (
                np.isfinite(action_x[:size])
                & np.isfinite(action_y[:size])
                & (action_presence[:size] > 0.0)
            )
            if np.any(valid_action):
                action_strength = float(np.mean(np.clip(
                    action_presence[:size][valid_action] / 0.32,
                    0.0,
                    1.0,
                )))
                action_coverage_ratio = float(np.mean(
                    np.abs(action_x[:size][valid_action] - focus_x[:size][valid_action]) <= 0.145
                ))
                # Bowing/finger activity normally lives from shoulder to waist.
                # Motion concentrated near the floor is not playing activity.
                upper_action_ratio = float(np.mean(
                    (action_y[:size][valid_action] >= 0.20)
                    & (action_y[:size][valid_action] <= 0.68)
                ))

    if timeline.subject_detected:
        detected = _slice(timeline.subject_detected, focus_interval, start, end) > 0.5
        frame_count = max(1, detected.size)
        visible_count = int(np.count_nonzero(detected))
        visibility = visible_count / frame_count
        longest_gap_frames = 0
        current_gap = 0
        for is_visible in detected:
            if is_visible:
                current_gap = 0
            else:
                current_gap += 1
                longest_gap_frames = max(longest_gap_frames, current_gap)
        max_identity_gap_seconds = longest_gap_frames * focus_interval

        # A detector can miss a distant soloist for several seconds while the
        # camera composition remains unchanged. Conversely, a cut to piano
        # hands contains motion but no target identity. Classify each complete
        # source shot using all its frames, then measure only the overlap of
        # wholly unconfirmed shots with this candidate window.
        all_detected = np.asarray(timeline.subject_detected, dtype=np.float64) > 0.5
        all_cuts = np.asarray(timeline.shot_changes, dtype=np.float64) > 0.5
        boundaries = sorted(
            set([0, *np.flatnonzero(all_cuts).tolist(), all_detected.size])
        )
        unconfirmed_shot_seconds = 0.0
        max_unconfirmed_shot_seconds = 0.0
        for shot_start, shot_end in zip(boundaries[:-1], boundaries[1:]):
            if shot_end <= shot_start:
                continue
            shot_detected = all_detected[shot_start:shot_end]
            shot_seconds = shot_detected.size * focus_interval
            confirms_identity = bool(
                np.any(shot_detected)
                and (shot_seconds <= 1.2 or float(np.mean(shot_detected)) >= 0.18)
            )
            if confirms_identity:
                continue
            overlap_start = max(float(start), shot_start * focus_interval)
            overlap_end = min(float(end), shot_end * focus_interval)
            overlap = max(0.0, overlap_end - overlap_start)
            unconfirmed_shot_seconds += overlap
            max_unconfirmed_shot_seconds = max(max_unconfirmed_shot_seconds, overlap)
        window_duration = max(0.1, float(end) - float(start))
        confirmed_shot_ratio = 1.0 - unconfirmed_shot_seconds / window_duration
        if visible_count:
            if timeline.face_edge_risk:
                edge = _slice(timeline.face_edge_risk, focus_interval, start, end) > 0.5
                partial_face_ratio = float(np.count_nonzero(edge & detected) / visible_count)
            else:
                partial_face_ratio = float(timeline.partial_face_ratio)
            if timeline.portrait_safe:
                safe = _slice(timeline.portrait_safe, focus_interval, start, end) > 0.5
                portrait_safe_ratio = float(np.count_nonzero(safe & detected) / visible_count)
            else:
                portrait_safe_ratio = float(timeline.portrait_safe_ratio)
            if timeline.portrait_fit:
                fits = _slice(timeline.portrait_fit, focus_interval, start, end) > 0.5
                portrait_fit_ratio = float(np.count_nonzero(fits & detected) / visible_count)
            else:
                # Old timelines did not distinguish comfortable composition
                # from literal face fit.  Their stricter value is a safe fallback.
                portrait_fit_ratio = float(
                    timeline.portrait_fit_ratio or timeline.portrait_safe_ratio
                )
            if timeline.performance_fit:
                performance = _slice(
                    timeline.performance_fit, focus_interval, start, end
                ) > 0.5
                performance_fit_ratio = float(
                    np.count_nonzero(performance & detected) / visible_count
                )
            else:
                performance_fit_ratio = float(
                    timeline.performance_fit_ratio
                    or min(portrait_fit_ratio, action_coverage_ratio or portrait_fit_ratio)
                )
        else:
            partial_face_ratio = 1.0
            portrait_safe_ratio = 0.0
            portrait_fit_ratio = 0.0
            performance_fit_ratio = 0.0
    else:
        # Backward compatibility for timelines created before per-frame safety
        # evidence was stored.
        visibility = float(timeline.subject_visibility)
        partial_face_ratio = float(timeline.partial_face_ratio)
        portrait_safe_ratio = float(timeline.portrait_safe_ratio)
        portrait_fit_ratio = float(
            timeline.portrait_fit_ratio or timeline.portrait_safe_ratio
        )
        performance_fit_ratio = float(
            timeline.performance_fit_ratio or portrait_fit_ratio
        )
        max_identity_gap_seconds = 0.0
        unconfirmed_shot_seconds = 0.0
        max_unconfirmed_shot_seconds = 0.0
        confirmed_shot_ratio = float(timeline.subject_visibility > 0.0)

    return {
        "cut_count": cut_count,
        "visibility": _clip01(visibility),
        "partial_face_ratio": _clip01(partial_face_ratio),
        "portrait_safe_ratio": _clip01(portrait_safe_ratio),
        "portrait_fit_ratio": _clip01(portrait_fit_ratio),
        "performance_fit_ratio": _clip01(performance_fit_ratio),
        "max_identity_gap_seconds": round(float(max_identity_gap_seconds), 3),
        "unconfirmed_shot_seconds": round(float(unconfirmed_shot_seconds), 3),
        "max_unconfirmed_shot_seconds": round(float(max_unconfirmed_shot_seconds), 3),
        "confirmed_shot_ratio": _clip01(confirmed_shot_ratio),
        "subject_prominence": _clip01(subject_prominence),
        "prominent_ratio": _clip01(prominent_ratio),
        "action_coverage_ratio": _clip01(action_coverage_ratio),
        "upper_action_ratio": _clip01(upper_action_ratio),
        "action_strength": _clip01(action_strength),
        "identity_reference_score": round(float(timeline.identity_reference_score), 4),
        "reference_profile_used": bool(timeline.reference_profile_used),
    }


def score_social_candidate(
    timeline: Timeline,
    start: float,
    end: float,
    factor_adjustments: dict[str, float] | None = None,
) -> dict:
    """Score measurable short-form suitability; this is not a reach forecast."""
    start = max(0.0, float(start))
    end = max(start + 0.1, float(end))
    duration = end - start
    interval = max(0.05, float(timeline.interval))

    energy_raw = _slice(timeline.energy, interval, start, end)
    flux_raw = _slice(timeline.flux, interval, start, end)
    motion_raw = _slice(timeline.motion, interval, start, end)
    sharp_raw = _slice(timeline.sharpness, interval, start, end)
    face_raw = _slice(timeline.face_presence, interval, start, end)
    intonation_raw = (
        _slice(timeline.intonation, interval, start, end)
        if timeline.intonation else np.full(energy_raw.size, 0.60, dtype=np.float64)
    )
    tracking = tracking_window_metrics(timeline, start, end)

    energy = _relative(energy_raw)
    flux = _relative(flux_raw)
    motion = _relative(motion_raw)
    faces = np.clip(face_raw, 0.0, 1.0)
    energy_db = 20.0 * np.log10(np.maximum(energy_raw, 1e-7))
    audible_curve = np.clip((energy_db + 48.0) / 30.0, 0.0, 1.0)
    audible_level = _mean(audible_curve)
    first_bins = max(1, min(energy.size, int(math.ceil(1.0 / interval))))
    hook_bins = max(1, min(energy.size, int(math.ceil(3.0 / interval))))
    half_second_bins = max(1, min(first_bins, int(math.ceil(0.5 / interval))))

    first_tracking = tracking_window_metrics(timeline, start, min(end, start + 1.0))
    hook_tracking = tracking_window_metrics(timeline, start, min(end, start + 3.0))
    hook_subject = (
        0.55 * float(hook_tracking["visibility"])
        + 0.25 * float(hook_tracking["subject_prominence"])
        + 0.20 * float(hook_tracking["confirmed_shot_ratio"])
    )
    hook_action = (
        float(hook_tracking["upper_action_ratio"])
        if timeline.action_x
        else _mean(motion[:hook_bins])
    )
    first_subject = (
        0.45 * float(first_tracking["visibility"])
        + 0.28 * float(first_tracking["subject_prominence"])
        + 0.17 * float(first_tracking["portrait_fit_ratio"])
        + 0.10 * float(first_tracking["confirmed_shot_ratio"])
    )
    if timeline.action_x:
        first_action = (
            0.42 * float(first_tracking["action_strength"])
            + 0.33 * float(first_tracking["upper_action_ratio"])
            + 0.25 * float(first_tracking["action_coverage_ratio"])
        )
    else:
        first_action = (
            0.55 * _front_strength(motion_raw, first_bins)
            + 0.45 * _mean(motion[:first_bins])
        )
    first_audio = (
        0.24 * _front_strength(flux_raw, first_bins)
        + 0.16 * _mean(flux[:first_bins])
        + 0.14 * _front_strength(energy_raw, first_bins)
        + 0.16 * _mean(energy[:first_bins])
        + 0.30 * _mean(audible_curve[:first_bins])
    )
    first_linear = 0.44 * first_audio + 0.31 * first_subject + 0.25 * first_action
    first_geometric = (
        max(0.04, first_audio)
        * max(0.04, first_subject)
        * max(0.04, first_action)
    ) ** (1.0 / 3.0)
    first_second = _clip01(0.64 * first_linear + 0.36 * first_geometric)
    # Averages used to let a strong accent at 0.8 s hide an empty first frame.
    # Make the earliest measurable half-second a bottleneck instead.
    immediate_audio = _clip01(
        0.46 * _mean(audible_curve[:half_second_bins])
        + 0.34 * _front_strength(flux_raw, half_second_bins)
        + 0.20 * _front_strength(energy_raw, half_second_bins)
    )
    immediate_motion = (
        float(first_tracking["action_strength"])
        if timeline.action_x
        else _front_strength(motion_raw, half_second_bins)
    )
    immediate_floor = math.sqrt(
        max(0.03, immediate_audio) * max(0.03, immediate_motion)
    )
    first_second = _clip01(0.78 * first_second + 0.22 * immediate_floor)
    # The viewer sees the actual first second, not the average of a later close
    # shot. A tiny or missing performer makes an otherwise loud start weaker.
    if float(first_tracking["visibility"]) < 0.55:
        first_second *= 0.72
    if float(first_tracking["subject_prominence"]) < 0.18:
        first_second *= 0.82

    # Score seconds 1–3 independently. This prevents double-counting the first
    # second and asks a different question: did the clip confirm its promise?
    confirmation_left = min(first_bins, hook_bins - 1) if hook_bins > 1 else 0
    confirmation = slice(confirmation_left, hook_bins)
    confirmation_energy = _mean(energy[confirmation])
    confirmation_flux = _mean(flux[confirmation])
    confirmation_motion = _mean(motion[confirmation])
    confirmation_audible = _mean(audible_curve[confirmation])
    three_second_hook = (
        0.14 * confirmation_energy
        + 0.18 * confirmation_flux
        + 0.20 * confirmation_motion
        + 0.10 * hook_action
        + 0.18 * confirmation_audible
        + 0.20 * hook_subject
    )
    hook = _clip01((three_second_hook - 0.10) / 0.58)
    # A camera shot that will eventually reveal the soloist is not a good hook
    # if the first three seconds themselves show only an edge or empty stage.
    if float(hook_tracking["visibility"]) < 0.35:
        hook *= 0.72

    composite = 0.38 * energy + 0.23 * flux + 0.22 * motion + 0.17 * faces
    active_share = float(np.mean(composite >= 0.28)) if composite.size else 0.0
    quiet_runs = float(np.mean(composite < 0.14)) if composite.size else 1.0
    sustained_audio = float(np.mean(audible_curve >= 0.28)) if audible_curve.size else 0.0
    effective_visibility = (
        0.52 * float(tracking["visibility"])
        + 0.25 * float(tracking["confirmed_shot_ratio"])
        + 0.23 * float(tracking["subject_prominence"])
    )
    follow_left = min(composite.size, first_bins)
    follow_right = min(composite.size, max(follow_left + 1, int(math.ceil(6.0 / interval))))
    first_activity = _mean(composite[:first_bins])
    follow_activity = _mean(composite[follow_left:follow_right])
    follow_through = _clip01(0.62 + follow_activity - first_activity)
    retention_window = max(1, int(math.ceil(2.0 / interval)))
    if composite.size >= retention_window:
        rolling = np.convolve(
            composite,
            np.ones(retention_window, dtype=np.float64) / retention_window,
            mode="valid",
        )
        dynamic_floor = float(np.percentile(rolling, 20))
    else:
        dynamic_floor = _mean(composite)
    # Sustained expression is retention, too. Do not require constant novelty
    # from a complete classical phrase merely to keep its score high.
    retention = _clip01(
        0.21 * _mean(composite)
        + 0.14 * active_share
        + 0.16 * effective_visibility
        + 0.14 * sustained_audio
        + 0.08 * (1.0 - quiet_runs)
        + 0.07 * _mean(motion)
        + 0.11 * dynamic_floor
        + 0.09 * follow_through
    )
    # The weakest continuous two-second passage is closer to a swipe risk than
    # the clip-wide average. A short expressive quiet phrase is allowed; a
    # visually and aurally empty stretch is not.
    dead_zone_penalty = _clip01((0.24 - dynamic_floor) / 0.24)
    retention *= 1.0 - 0.22 * (dead_zone_penalty ** 1.4)

    portrait_safe = float(tracking["portrait_safe_ratio"])
    performance_fit = float(tracking["performance_fit_ratio"])
    visibility = float(tracking["visibility"])
    confirmed_shots = float(tracking["confirmed_shot_ratio"])
    identity_confidence = (
        _clip01((float(tracking["identity_reference_score"]) - 0.28) / 0.32)
        if bool(tracking["reference_profile_used"])
        else confirmed_shots
    )
    full_face = 1.0 - _clip01(float(tracking["partial_face_ratio"]) / 0.20)
    action_coverage = (
        float(tracking["action_coverage_ratio"])
        if timeline.action_x
        else 0.75
    )
    framing = (
        0.25 * performance_fit
        + 0.20 * action_coverage
        + 0.15 * full_face
        + 0.14 * portrait_safe
        + 0.11 * visibility
        + 0.10 * confirmed_shots
        + 0.05 * float(tracking["subject_prominence"])
    )
    visual_focus = _clip01(
        0.43 * framing
        + 0.20 * performance_fit
        + 0.15 * action_coverage
        + 0.12 * confirmed_shots
        + 0.10 * identity_confidence
    )

    cut_count = int(tracking["cut_count"])
    cuts_per_10 = cut_count * 10.0 / max(duration, 1.0)
    continuity = _clip01(1.0 - max(0.0, cuts_per_10 - 0.35) / 2.2)
    continuity *= _clip01(
        1.0
        - 0.75 * float(tracking["unconfirmed_shot_seconds"]) / max(duration, 1.0)
        - 0.15 * float(tracking["max_unconfirmed_shot_seconds"]) / max(duration, 1.0)
    )

    dynamics = _clip01(float(np.percentile(energy, 90) - np.percentile(energy, 10)))
    intonation = _clip01(
        0.72 * _mean(np.clip(intonation_raw, 0.0, 1.0))
        + 0.28 * float(np.percentile(np.clip(intonation_raw, 0.0, 1.0), 20))
    )

    sharp_median = max(0.0, float(np.median(sharp_raw)))
    # Laplacian variance on the 320 px proxy: logarithmic mapping avoids
    # over-rewarding already-sharp material.
    sharp_score = _clip01((math.log1p(sharp_median) - math.log1p(12.0)) / 3.1)
    technical = 0.72 * sharp_score + 0.28 * portrait_safe

    # Content value: reward a phrase that goes somewhere, not merely one that
    # is loud throughout. A clean quiet climax can still score well through
    # spectral activity, visible playing, intonation and a clear local peak.
    third = max(1, composite.size // 3)
    phrase_peak = float(np.percentile(composite, 90)) if composite.size else 0.0
    phrase_median = float(np.median(composite)) if composite.size else 0.0
    opening_level = _mean(composite[:third])
    middle_level = _mean(composite[third : 2 * third])
    ending_level = _mean(composite[-third:])
    development = _clip01(
        (max(middle_level, ending_level, phrase_peak) - opening_level - 0.05) / 0.55
    )
    peak_contrast = _clip01((phrase_peak - phrase_median - 0.06) / 0.48)
    high_activity_share = float(np.mean(composite >= 0.76)) if composite.size else 1.0
    peak_locality = _clip01(1.0 - high_activity_share / 0.52)
    local_peak = _clip01(
        0.40 * peak_contrast
        + 0.26 * development
        + 0.18 * peak_locality
        + 0.16 * float(np.percentile(flux, 90))
    )
    payoff = _clip01(
        0.30 * local_peak
        + 0.22 * development
        + 0.15 * peak_contrast
        + 0.13 * dynamics
        + 0.12 * intonation
        + 0.08 * effective_visibility
    )
    action_clarity = (
        0.42 * float(tracking["action_strength"])
        + 0.34 * float(tracking["upper_action_ratio"])
        + 0.24 * float(tracking["action_coverage_ratio"])
        if timeline.action_x
        else _mean(motion)
    )
    shareability = _clip01(
        0.50 * payoff
        + 0.20 * local_peak
        + 0.12 * action_clarity
        + 0.12 * intonation
        + 0.06 * first_second
    )
    audience_fit = _clip01(
        0.42 * effective_visibility
        + 0.24 * action_clarity
        + 0.22 * sustained_audio
        + 0.12 * intonation
    )

    allowed_identity_gap = min(1.2, max(0.8, duration * 0.055))
    eligibility_checks = {
        "duration": {
            "score": _duration_score(duration),
            "passed": 19.0 <= duration <= 45.0,
        },
        "performer": {
            "score": _clip01(0.58 * effective_visibility + 0.42 * confirmed_shots),
            "passed": visibility >= 0.28 and confirmed_shots >= 0.68,
        },
        "portrait": {
            "score": _clip01(
                0.42 * performance_fit
                + 0.25 * framing
                + 0.18 * full_face
                + 0.15 * action_coverage
            ),
            "passed": float(tracking["portrait_fit_ratio"]) >= 0.84
            and performance_fit >= 0.82
            and action_coverage >= 0.68
            and float(tracking["partial_face_ratio"]) <= 0.16,
        },
        "audio": {
            "score": _clip01(0.55 * audible_level + 0.45 * immediate_audio),
            "passed": audible_level >= 0.24 and immediate_audio >= 0.18,
        },
        "continuity": {
            "score": continuity,
            "passed": float(tracking["max_unconfirmed_shot_seconds"])
            <= allowed_identity_gap,
        },
        "technical": {
            "score": technical,
            "passed": sharp_score >= 0.12,
        },
    }

    edge = max(1, min(composite.size // 3 or 1, int(math.ceil(2.0 / interval))))
    # Compare several independent boundary cues. Matching only one composite
    # average can call two musically and visually unrelated endings seamless.
    loop_difference = (
        0.30 * abs(_mean(energy[:edge]) - _mean(energy[-edge:]))
        + 0.18 * abs(_mean(flux[:edge]) - _mean(flux[-edge:]))
        + 0.14 * abs(_mean(motion[:edge]) - _mean(motion[-edge:]))
        + 0.24 * abs(_mean(audible_curve[:edge]) - _mean(audible_curve[-edge:]))
        + 0.14 * abs(_mean(faces[:edge]) - _mean(faces[-edge:]))
    )
    loop_compatibility = _clip01(1.0 - loop_difference / 0.55)
    chroma = _slice_chroma(timeline.chroma, interval, start, end)
    chroma_edge = max(1, min(chroma.shape[0] // 3 or 1, edge))
    start_chroma = np.sum(chroma[:chroma_edge], axis=0)
    end_chroma = np.sum(chroma[-chroma_edge:], axis=0)
    tonal_evidence = float(np.linalg.norm(start_chroma) * np.linalg.norm(end_chroma))
    harmony_match = _chroma_similarity(start_chroma, end_chroma)
    if tonal_evidence > 1e-7:
        start_pc = int(np.argmax(start_chroma))
        end_pc = int(np.argmax(end_chroma))
        same_pitch = math.exp(-((_pitch_class_distance(start_pc, end_pc) / 0.85) ** 2))
        end_from_start = (end_pc - start_pc) % 12
        dominant_distance = _pitch_class_distance(end_from_start, 7)
        leading_distance = _pitch_class_distance(end_from_start, 11)
        dominant_pull = max(
            math.exp(-((dominant_distance / 1.10) ** 2)),
            0.90 * math.exp(-((leading_distance / 0.80) ** 2)),
        )
    else:
        same_pitch = dominant_pull = 0.0

    start_attack = _clip01(
        0.44 * _mean(audible_curve[:edge])
        + 0.36 * _mean(flux[:edge])
        + 0.20 * _mean(motion[:edge])
    )
    end_silence = _clip01((0.28 - _mean(audible_curve[-edge:])) / 0.28)
    preceding = audible_curve[max(0, audible_curve.size - 2 * edge) : -edge]
    end_release = _clip01(0.5 + _mean(preceding) - _mean(audible_curve[-edge:]))
    flux_match = 1.0 - min(1.0, abs(_mean(flux[:edge]) - _mean(flux[-edge:])))
    motion_match = 1.0 - min(1.0, abs(_mean(motion[:edge]) - _mean(motion[-edge:])))

    pulse = pulse_continuity_metrics(
        timeline.pulse,
        timeline.pulse_interval,
        start,
        end,
    )
    pulse_score = _clip01(float(pulse["score"]))

    musical_styles = {
        "same_note": (
            0.46 * same_pitch
            + 0.27 * harmony_match
            + 0.17 * loop_compatibility
            + 0.10 * motion_match
        ),
        "dominant_resolution": (
            0.50 * dominant_pull
            + 0.22 * start_attack
            + 0.18 * end_release
            + 0.10 * loop_compatibility
        ),
        "pause_restart": (
            0.52 * end_silence
            + 0.28 * start_attack
            + 0.12 * end_release
            + 0.08 * loop_compatibility
        ),
        "motivic_match": (
            0.46 * harmony_match
            + 0.20 * flux_match
            + 0.18 * motion_match
            + 0.16 * loop_compatibility
        ),
        # A merely similar loudness/texture boundary is a safe fallback, not a
        # creative loop. It must not outrank a tonal resolution or real pause.
        "boundary_match": 0.72 * loop_compatibility,
    }
    # Pitch compatibility alone is not enough. The factor below behaves like a
    # musical gate: a loop that lands between beats is down-ranked even if the
    # notes happen to match, while a clean metrical landing keeps its score.
    pulse_gate = 0.36 + 0.64 * pulse_score
    loop_styles = {
        style: float(value) * pulse_gate
        for style, value in musical_styles.items()
    }
    loop_style = max(loop_styles, key=loop_styles.get)
    loop_style_score = _clip01(float(loop_styles[loop_style]))
    loop = _clip01(0.15 + 0.85 * loop_style_score)
    loop_labels = {
        "same_note": "та же нота / гармония",
        "dominant_resolution": "доминанта или вводный тон → начало",
        "pause_restart": "пауза → повторное вступление",
        "motivic_match": "возврат похожего мотива",
        "boundary_match": "совпадающая музыкальная фактура",
    }
    transition_seconds = {
        "same_note": 0.22,
        "dominant_resolution": 0.07,
        "pause_restart": 0.04,
        "motivic_match": 0.16,
        "boundary_match": 0.12,
    }[loop_style]

    factors_float = {
        "first_second": first_second,
        "hook": hook,
        "retention": retention,
        "visual_focus": visual_focus,
        "payoff": payoff,
        "loop": loop,
    }
    platform_scores: dict[str, int] = {}
    platform_details: dict[str, dict[str, float | list[str]]] = {}
    active_weights = _adjusted_platform_weights(factor_adjustments)
    for platform, weights in active_weights.items():
        value, details = _importance_weighted_score(
            factors_float,
            weights,
            PLATFORM_CRITICAL_FLOORS.get(platform, {}),
        )
        platform_scores[platform] = int(round(100.0 * _clip01(value)))
        platform_details[platform] = details

    values = np.asarray(list(platform_scores.values()), dtype=np.float64) / 100.0
    # Universal clips should work reasonably everywhere, not win one network
    # while being unsuitable for the other three. The cross-platform geometric
    # mean gives the weakest network more leverage than an ordinary average.
    platform_mean = float(np.mean(values))
    platform_geometric = float(np.exp(np.mean(np.log(np.clip(values, 0.05, 1.0)))))
    weakest = float(np.min(values))
    weakest_penalty = _clip01(1.0 - 0.18 * max(0.0, 0.52 - weakest) / 0.52)
    overall = int(round(100.0 * _clip01(
        (0.55 * platform_mean + 0.45 * platform_geometric) * weakest_penalty
    )))
    factors = {key: int(round(100.0 * _clip01(value))) for key, value in factors_float.items()}
    factor_importance = _overall_factor_importance(active_weights)
    critical_factors = sorted({
        key for floors in PLATFORM_CRITICAL_FLOORS.values() for key in floors
    }, key=lambda key: factor_importance.get(key, 0), reverse=True)
    strength_order = sorted(
        factors,
        key=lambda key: factor_importance.get(key, 0) * factors[key],
        reverse=True,
    )
    risk_order = sorted(
        factors,
        key=lambda key: (
            factor_importance.get(key, 0)
            * (100 - factors[key])
            * (1.25 if key in critical_factors else 1.0)
        ),
        reverse=True,
    )
    strengths = [FACTOR_LABELS[key] for key in strength_order if factors[key] >= 76][:3]
    risks = [FACTOR_LABELS[key] for key in risk_order if factors[key] < 62][:3]
    if not strengths:
        strengths = [FACTOR_LABELS[strength_order[0]]]

    checks = {
        key: {
            "label": ELIGIBILITY_LABELS[key],
            "score": int(round(100.0 * _clip01(float(value["score"])))),
            "passed": bool(value["passed"]),
        }
        for key, value in eligibility_checks.items()
    }
    blocking_checks = [key for key, value in checks.items() if not value["passed"]]
    evidence_score = (
        0.22 * float(bool(timeline.subject_detected))
        + 0.16 * float(bool(timeline.action_x))
        + 0.16 * float(bool(timeline.intonation))
        + 0.12 * float(bool(timeline.chroma))
        + 0.12 * float(bool(timeline.pulse))
        + 0.10 * float(bool(timeline.sharpness))
        + 0.12 * float(energy_raw.size >= max(8, int(12.0 / interval)))
    )
    confidence = (
        "высокая" if evidence_score >= 0.78
        else "средняя" if evidence_score >= 0.52
        else "низкая"
    )

    static_wide = bool(
        cut_count <= 1
        and float(tracking["subject_prominence"]) < 0.28
        and confirmed_shots >= 0.70
        and visibility >= 0.20
    )
    if static_wide:
        zoom_start = float(np.clip(
            1.34 - 0.30 * float(tracking["subject_prominence"]),
            1.22,
            1.34,
        ))
        framing_plan = {
            "mode": "static_wide",
            "zoom_start": round(zoom_start, 3),
            "zoom_end": round(min(1.38, zoom_start + 0.045), 3),
            "text_recommended": True,
        }
    else:
        framing_plan = {
            "mode": "performance",
            "zoom_start": 1.0,
            "zoom_end": 1.0,
            "text_recommended": False,
        }

    loop_renderable = bool(
        loop_style_score >= 0.62
        and pulse_score >= 0.58
        and (
            loop_style != "boundary_match"
            or (loop_style_score >= 0.72 and pulse_score >= 0.68)
        )
    )

    return {
        "overall": overall,
        "score_label": "Потенциал до публикации",
        "confidence": confidence,
        "confidence_score": int(round(100.0 * evidence_score)),
        "platforms": platform_scores,
        "factors": factors,
        "factor_importance": factor_importance,
        "critical_factors": critical_factors,
        "platform_details": platform_details,
        "strengths": strengths,
        "risks": risks,
        "eligibility": {
            "passed": not blocking_checks,
            "checks": checks,
            "blocking": blocking_checks,
        },
        "diagnostics": {
            "intonation": int(round(100.0 * intonation)),
            "framing": int(round(100.0 * framing)),
            "performance_fit": int(round(100.0 * performance_fit)),
            "continuity": int(round(100.0 * continuity)),
            "technical": int(round(100.0 * technical)),
            "audibility": int(round(100.0 * audible_level)),
            "dynamic_floor": int(round(100.0 * dynamic_floor)),
            "dead_zone_penalty": int(round(100.0 * dead_zone_penalty)),
            "identity_match": int(round(100.0 * identity_confidence)),
        },
        "cut_count": cut_count,
        "loop_plan": {
            "style": loop_style,
            "label": loop_labels[loop_style],
            "score": int(round(100.0 * loop_style_score)),
            "transition_seconds": transition_seconds,
            "same_note": int(round(100.0 * _clip01(loop_styles["same_note"]))),
            "dominant_resolution": int(round(100.0 * _clip01(loop_styles["dominant_resolution"]))),
            "pause_restart": int(round(100.0 * _clip01(loop_styles["pause_restart"]))),
            "motivic_match": int(round(100.0 * _clip01(loop_styles["motivic_match"]))),
            "pulse_score": int(round(100.0 * pulse_score)),
            "tempo_bpm": int(round(float(pulse["tempo_bpm"]))) if pulse["tempo_bpm"] else 0,
            "beat_period_seconds": round(float(pulse["period_seconds"]), 3),
            "boundary_gap_seconds": round(float(pulse["boundary_gap_seconds"]), 3),
            "duration_beats": round(float(pulse["duration_beats"]), 2),
            "beat_alignment": int(round(100.0 * float(pulse["boundary_alignment"]))),
            "tempo_match": int(round(100.0 * float(pulse["tempo_match"]))),
            "renderable": loop_renderable,
            "natural_ending_fallback": not loop_renderable,
        },
        "framing_plan": framing_plan,
        "calibration": {
            "active": bool(factor_adjustments),
            "factor_multipliers": {
                key: round(float(value), 3)
                for key, value in (factor_adjustments or {}).items()
                if key in FACTOR_LABELS
            },
        },
        "duration_seconds": round(duration, 2),
        "model_version": 11,
        "meaning": "потенциал до публикации, не вероятность просмотров",
    }
