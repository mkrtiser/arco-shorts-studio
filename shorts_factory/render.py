from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import textwrap
from dataclasses import replace
from pathlib import Path
from typing import Callable

import numpy as np

from .analysis import Candidate, Timeline
from .config import RenderConfig
from .media import ffmpeg_executable, run_ffmpeg


Progress = Callable[[str], None]


def violin_plus_path(original: Path) -> Path:
    return original.with_name(f"{original.stem}_violin_plus{original.suffix}")


PRO_MASTERING_PROFILES: dict[str, dict[str, object]] = {
    "solo": {
        "label": "Соло-скрипка",
        "description": "Сохраняет дерево и атаку смычка, мягко убирая жёсткость и шум сцены.",
        "target_lufs": -12.5,
        "target_lra": 8.0,
        "compression_ratio": 1.18,
        "filters": [
            "highpass=f=34:poles=2",
            "equalizer=f=240:t=q:w=1.0:g=-0.7",
            "equalizer=f=3100:t=q:w=1.1:g=0.7",
            "equalizer=f=7200:t=q:w=0.9:g=-0.3",
        ],
    },
    "piano": {
        "label": "Скрипка + фортепиано",
        "description": "Разводит общий низ-середину и оставляет роялю вес без маскировки скрипки.",
        "target_lufs": -12.8,
        "target_lra": 8.5,
        "compression_ratio": 1.20,
        "filters": [
            "highpass=f=31:poles=2",
            "equalizer=f=230:t=q:w=1.0:g=-1.0",
            "equalizer=f=900:t=q:w=1.2:g=-0.4",
            "equalizer=f=2900:t=q:w=1.0:g=0.6",
            "equalizer=f=8200:t=q:w=0.8:g=0.4",
        ],
    },
    "orchestra": {
        "label": "Скрипка + оркестр",
        "description": "Сохраняет масштаб и динамику оркестра, а солисту добавляет читаемость без пережатия.",
        "target_lufs": -13.5,
        "target_lra": 10.0,
        "compression_ratio": 1.10,
        "filters": [
            "highpass=f=28:poles=2",
            "equalizer=f=210:t=q:w=1.0:g=-0.6",
            "equalizer=f=3300:t=q:w=1.0:g=0.45",
            "equalizer=f=8800:t=q:w=0.8:g=0.25",
        ],
    },
}


def detect_mastering_profile(metadata: dict | str) -> str:
    """Choose a conservative ensemble-aware mastering profile from clip metadata."""
    if isinstance(metadata, dict):
        text = " ".join(str(metadata.get(key) or "") for key in (
            "source_title", "title", "description", "source_uploader",
        ))
    else:
        text = str(metadata or "")
    normalized = text.casefold()
    orchestra_terms = (
        "orchestra", "orchestral", "оркестр", "symphony", "симфони",
        "philharmonic", "филармони", "concerto", "concert for violin",
        "концерт для скрипки",
    )
    piano_terms = (
        "piano", "pianoforte", "фортепиано", "фортепьяно", "рояль",
        "ф-но", "violin and piano", "скрипка и фортепиано",
    )
    solo_terms = (
        "solo violin", "violin solo", "скрипка соло", "для скрипки соло",
        "caprice", "каприс", "partita", "партита", "bwv 1001", "bwv 1002",
        "bwv 1003", "bwv 1004", "bwv 1005", "bwv 1006",
    )
    if any(term in normalized for term in orchestra_terms):
        return "orchestra"
    if any(term in normalized for term in piano_terms):
        return "piano"
    if any(term in normalized for term in solo_terms):
        return "solo"
    # A violin short without an explicit ensemble is safer with the least
    # invasive solo profile than with guessed orchestral compression.
    return "solo"


def professional_master_path(original: Path, profile: str) -> Path:
    safe_profile = profile if profile in PRO_MASTERING_PROFILES else "solo"
    return original.with_name(f"{original.stem}_pro_{safe_profile}{original.suffix}")


def _mastering_targets(config: RenderConfig) -> tuple[float, float, float, float]:
    """Return conservative social-feed loudness targets for classical music."""
    integrated = float(np.clip(config.target_lufs, -18.0, -10.0))
    loudness_range = float(np.clip(config.target_lra, 5.0, 14.0))
    true_peak = float(np.clip(config.true_peak_db, -2.5, -0.5))
    compression_ratio = float(np.clip(config.mastering_compression_ratio, 1.0, 1.6))
    return integrated, loudness_range, true_peak, compression_ratio


def _loudnorm_base(config: RenderConfig, *, print_format: str) -> str:
    integrated, loudness_range, true_peak, _ = _mastering_targets(config)
    return (
        f"loudnorm=I={integrated:.2f}:LRA={loudness_range:.2f}:"
        f"TP={true_peak:.2f}:print_format={print_format}"
    )


def _parse_loudnorm_measurement(stderr: bytes | str) -> dict[str, float] | None:
    text = (
        stderr.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes)
        else str(stderr)
    )
    matches = re.findall(r"\{\s*\"input_i\".*?\}", text, flags=re.DOTALL)
    if not matches:
        return None
    try:
        payload = json.loads(matches[-1])
        mapping = {
            "measured_I": "input_i",
            "measured_LRA": "input_lra",
            "measured_TP": "input_tp",
            "measured_thresh": "input_thresh",
            "offset": "target_offset",
        }
        result = {target: float(payload[source]) for target, source in mapping.items()}
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None
    return result if all(math.isfinite(value) for value in result.values()) else None


def _measure_loudness(
    source: Path,
    filters_before: list[str],
    config: RenderConfig,
    *,
    start: float | None = None,
    duration: float | None = None,
) -> dict[str, float] | None:
    """Measure the exact mastered signal so the second pass lands accurately."""
    input_options: list[str] = []
    if start is not None:
        input_options.extend(["-ss", f"{max(0.0, start):.3f}"])
    if duration is not None:
        input_options.extend(["-t", f"{max(0.05, duration):.3f}"])
    filters = ",".join([*filters_before, _loudnorm_base(config, print_format="json")])
    command = [
        ffmpeg_executable(), "-hide_banner", "-loglevel", "info",
        *input_options, "-i", str(source), "-map", "0:a:0", "-vn",
        "-af", filters, "-f", "null", "-",
    ]
    result = subprocess.run(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode != 0:
        return None
    return _parse_loudnorm_measurement(result.stderr)


def _mastering_filter(
    filters_before: list[str],
    config: RenderConfig,
    measurement: dict[str, float] | None,
) -> str:
    """Build a dynamics-preserving loudness chain with a final safety ceiling."""
    integrated, loudness_range, true_peak, _ = _mastering_targets(config)
    loudnorm = (
        f"loudnorm=I={integrated:.2f}:LRA={loudness_range:.2f}:TP={true_peak:.2f}"
    )
    if measurement:
        loudnorm += ":" + ":".join(
            f"{key}={value:.4f}" for key, value in measurement.items()
        ) + ":linear=true"
    peak_limit = 10.0 ** (true_peak / 20.0)
    limiter = (
        f"alimiter=limit={peak_limit:.6f}:attack=5:release=120:level=false"
    )
    return ",".join([*filters_before, loudnorm, limiter])


def _focus_at(timeline: Timeline, timestamp: float) -> tuple[float, float, float]:
    if not timeline.focus_x:
        return 0.5, 0.42, 0.0
    focus_interval = timeline.focus_interval or timeline.interval
    position = max(0.0, timestamp / focus_interval)
    low = min(int(position), len(timeline.focus_x) - 1)
    high = min(low + 1, len(timeline.focus_x) - 1)
    fraction = position - low
    is_cut = bool(
        timeline.shot_changes
        and high < len(timeline.shot_changes)
        and timeline.shot_changes[high] > 0.5
    )
    if is_cut:
        # Never interpolate across unrelated camera compositions and never
        # jump before the source edit. At the exact cut timestamp `low`
        # becomes the new shot automatically.
        chosen = low
        x, y = timeline.focus_x[chosen], timeline.focus_y[chosen]
    else:
        x = timeline.focus_x[low] * (1.0 - fraction) + timeline.focus_x[high] * fraction
        y = timeline.focus_y[low] * (1.0 - fraction) + timeline.focus_y[high] * fraction
    presence_values = timeline.focus_presence or timeline.face_presence
    if presence_values:
        confidence = (
            presence_values[min(low, len(presence_values) - 1)] * (1.0 - fraction)
            + presence_values[min(high, len(presence_values) - 1)] * fraction
        )
    else:
        confidence = 0.0
    # For a few frames around a broadcast edit, show the safe wide layout
    # instead of animating between two unrelated camera compositions.
    if timeline.shot_changes:
        near_low = max(0, low - 1)
        near_high = min(len(timeline.shot_changes), high + 2)
        if any(value > 0.5 for value in timeline.shot_changes[near_low:near_high]):
            confidence = 0.0
    return float(x), float(y), float(np.clip(confidence, 0.0, 1.0))


def _vertical_crop(
    frame: np.ndarray,
    focus_x: float,
    focus_y: float,
    zoom: float = 1.0,
) -> np.ndarray:
    height, width = frame.shape[:2]
    aspect = 9.0 / 16.0
    zoom = float(np.clip(zoom, 1.0, 1.45))
    if width / height > aspect:
        crop_height = max(2, int(round(height / zoom)))
        crop_width = max(2, int(round(crop_height * aspect)))
        center_x = int(round(focus_x * width))
        left = int(np.clip(center_x - crop_width // 2, 0, width - crop_width))
        center_y = int(round((0.88 * focus_y + 0.12 * 0.54) * height))
        top = int(np.clip(center_y - crop_height // 2, 0, height - crop_height))
        return frame[top : top + crop_height, left : left + crop_width]
    crop_width = max(2, int(round(width / zoom)))
    crop_height = max(2, int(round(crop_width / aspect)))
    # Bias downward just enough to retain bowing hands below a detected face.
    center_x = int(round(focus_x * width))
    left = int(np.clip(center_x - crop_width // 2, 0, width - crop_width))
    center_y = int(round((0.86 * focus_y + 0.14 * 0.56) * height))
    top = int(np.clip(center_y - crop_height // 2, 0, height - crop_height))
    return frame[top : top + crop_height, left : left + crop_width]


def _blurred_background(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Create a cheap, subdued full-canvas background at quarter resolution."""
    source_height, source_width = frame.shape[:2]
    small_width = max(2, width // 4)
    small_height = max(2, height // 4)
    scale = max(small_width / source_width, small_height / source_height)
    resized = cv2_resize = None
    try:
        import cv2
        resized = cv2.resize(
            frame,
            (max(small_width, int(round(source_width * scale))),
             max(small_height, int(round(source_height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
        y = max(0, (resized.shape[0] - small_height) // 2)
        x = max(0, (resized.shape[1] - small_width) // 2)
        background = resized[y : y + small_height, x : x + small_width]
        background = cv2.GaussianBlur(background, (0, 0), sigmaX=13, sigmaY=13)
        background = np.clip(background.astype(np.float32) * 0.58, 0, 255).astype(np.uint8)
        cv2_resize = cv2.resize(background, (width, height), interpolation=cv2.INTER_LINEAR)
    except ImportError:  # pragma: no cover - OpenCV is required by the renderer
        pass
    if cv2_resize is None:
        return np.zeros((height, width, 3), dtype=np.uint8)
    return cv2_resize


def _compose_vertical(
    frame: np.ndarray,
    focus_x: float,
    focus_y: float,
    confidence: float,
    width: int,
    height: int,
    zoom: float = 1.0,
) -> np.ndarray:
    """Render a true edge-to-edge 9:16 portrait with no letterbox bands."""
    import cv2

    # Candidate validation guarantees that the face fits this crop. If it
    # cannot fit, the pipeline selects another moment instead of adding bars.
    crop = _vertical_crop(frame, focus_x, focus_y, zoom=zoom)
    return cv2.resize(crop, (width, height), interpolation=cv2.INTER_LANCZOS4)


def _shot_color_parameters(frame: np.ndarray) -> np.ndarray:
    """Return a restrained, shot-stable exposure and white-balance correction."""
    import cv2

    height, width = frame.shape[:2]
    sample = cv2.resize(
        frame,
        (min(192, width), min(108, height)),
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32)
    luminance = cv2.cvtColor(sample.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    median = float(np.median(luminance))
    exposure = float(np.clip(108.0 / max(42.0, median), 0.92, 1.10))
    channels = np.mean(sample.reshape(-1, 3), axis=0)
    neutral = float(np.mean(channels))
    balance = np.clip(neutral / np.maximum(channels, 1.0), 0.96, 1.04)
    return np.asarray(balance * exposure, dtype=np.float32)


def _apply_shot_color(frame: np.ndarray, gains: np.ndarray) -> np.ndarray:
    import cv2
    # A 256-entry LUT avoids allocating full-resolution float images per frame.
    table = np.clip(np.arange(256)[:, None] * np.asarray(gains)[None, :], 0, 255).astype(np.uint8)
    return cv2.LUT(frame, table.reshape(256, 1, 3))


def _loop_bridge_frame(
    current: np.ndarray,
    first: np.ndarray,
    remaining: int,
    bridge_frames: int,
) -> np.ndarray:
    """Ease the final visual frames exactly into the opening composition."""
    bridge_frames = max(1, int(bridge_frames))
    progress_value = np.clip(
        (bridge_frames - max(1, int(remaining)) + 1) / float(bridge_frames),
        0.0,
        1.0,
    )
    alpha = float(progress_value * progress_value * (3.0 - 2.0 * progress_value))
    return np.clip(
        current.astype(np.float32) * (1.0 - alpha)
        + first.astype(np.float32) * alpha,
        0,
        255,
    ).astype(np.uint8)


def _renderable_loop_plan(loop_plan: dict | None) -> dict | None:
    """Return only a musically proven loop; otherwise keep a natural ending."""
    if not loop_plan or loop_plan.get("natural_ending_fallback"):
        return None
    if loop_plan.get("renderable") is False:
        return None
    score = float(loop_plan.get("score", 0))
    pulse = float(loop_plan.get("pulse_score", 0))
    style = str(loop_plan.get("style") or "")
    if score < 62.0 or pulse < 58.0:
        return None
    if style == "boundary_match" and (score < 72.0 or pulse < 68.0):
        return None
    return loop_plan


def _encode_visual(
    source: Path,
    target: Path,
    candidate: Candidate,
    timeline: Timeline,
    config: RenderConfig,
    progress: Progress,
    loop_plan: dict | None = None,
    framing_plan: dict | None = None,
) -> None:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Не установлен OpenCV. Запустите setup.ps1") from exc

    if not loop_plan:
        try:
            _encode_visual_native(source, target, candidate, timeline, config, progress, framing_plan)
            return
        except (RuntimeError, subprocess.CalledProcessError) as exc:
            progress(f"Быстрый рендер недоступен; использую совместимый режим: {str(exc)[-180:]}")

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Не удалось открыть {source.name}")
    source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
    source_fps = float(np.clip(source_fps, 1.0, 240.0))
    fps = float(np.clip(config.fps or source_fps, 1.0, 60.0))
    capture.set(cv2.CAP_PROP_POS_MSEC, candidate.start * 1000.0)
    expected_frames = max(1, int(round(candidate.duration * fps)))
    command = [
        ffmpeg_executable(), "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s:v", f"{config.width}x{config.height}", "-r", f"{fps:.6f}",
        "-i", "-", "-an", "-c:v", "libx264", "-preset", config.encoder_preset,
        "-crf", str(config.video_crf), "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(target),
    ]
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    assert process.stdin is not None
    frame_number = 0
    source_frame_number = 0
    loop_bridge_frames = max(
        2,
        int(round(fps * float((loop_plan or {}).get("transition_seconds", 0.12)))),
    )
    first_loop_frame: np.ndarray | None = None
    shot_color_gains: np.ndarray | None = None
    previous_shot_index = -1
    ok, current_frame = capture.read()
    try:
        while frame_number < expected_frames and ok:
            desired_source_frame = int(frame_number * source_fps / fps)
            while source_frame_number < desired_source_frame:
                ok, next_frame = capture.read()
                if not ok:
                    break
                current_frame = next_frame
                source_frame_number += 1
            if not ok:
                break
            frame = current_frame
            timestamp = candidate.start + frame_number / fps
            focus_interval = float(timeline.focus_interval or timeline.interval or 0.2)
            shot_index = min(
                max(0, int(timestamp / max(0.05, focus_interval))),
                max(0, len(timeline.shot_changes) - 1),
            )
            is_new_shot = (
                shot_color_gains is None
                or (
                    timeline.shot_changes
                    and shot_index != previous_shot_index
                    and timeline.shot_changes[shot_index] > 0.5
                )
            )
            if is_new_shot:
                shot_color_gains = _shot_color_parameters(frame)
            previous_shot_index = shot_index
            if shot_color_gains is not None:
                frame = _apply_shot_color(frame, shot_color_gains)
            focus_x, focus_y, confidence = _focus_at(timeline, timestamp)
            clip_progress = frame_number / max(1.0, expected_frames - 1.0)
            zoom_start = float((framing_plan or {}).get("zoom_start", 1.0))
            zoom_end = float((framing_plan or {}).get("zoom_end", zoom_start))
            zoom = zoom_start + (zoom_end - zoom_start) * clip_progress
            output = _compose_vertical(
                frame, focus_x, focus_y, confidence, config.width, config.height,
                zoom=zoom,
            )
            if abs(config.subtle_contrast - 1.0) > 1e-3:
                contrast_lut = np.clip((np.arange(256) - 127.5) * config.subtle_contrast + 127.5, 0, 255).astype(np.uint8)
                output = cv2.LUT(output, contrast_lut)
            remaining = expected_frames - frame_number
            if first_loop_frame is None:
                first_loop_frame = output.copy()
            if loop_plan and remaining <= loop_bridge_frames and first_loop_frame is not None:
                output = _loop_bridge_frame(
                    output, first_loop_frame, remaining, loop_bridge_frames
                )
            process.stdin.write(output.tobytes())
            frame_number += 1
            if frame_number % max(1, int(fps * 5)) == 0:
                progress(f"  кадрирование: {frame_number / fps:.0f}/{candidate.duration:.0f} сек")
    except (BrokenPipeError, OSError) as exc:
        error = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
        raise RuntimeError(f"FFmpeg прервал кодирование: {error[-500:]}") from exc
    finally:
        capture.release()
        try:
            process.stdin.close()
        except OSError:
            pass
    error_bytes = process.stderr.read() if process.stderr else b""
    code = process.wait()
    if code != 0 or not target.exists():
        error = error_bytes.decode("utf-8", errors="replace")
        raise RuntimeError(f"Не удалось закодировать вертикальное видео: {error[-800:]}")


def _track_expression(knots: list[tuple[float, float]], tolerance: float = 0.75) -> str:
    """Compact piecewise-linear path; do not issue a crop command every frame."""
    if not knots:
        return "0"
    def simplify(points):
        if len(points) < 3:
            return points
        left, right = points[0], points[-1]
        span = max(1e-9, right[0] - left[0])
        errors = [abs(y - (left[1] + (right[1] - left[1]) * (x - left[0]) / span)) for x, y in points]
        index = int(np.argmax(errors))
        if errors[index] <= tolerance:
            return [left, right]
        return simplify(points[:index + 1])[:-1] + simplify(points[index:])
    points = simplify(knots)
    expression = f"{points[-1][1]:.3f}"
    for (left, value), (right, next_value) in reversed(list(zip(points[:-1], points[1:]))):
        if right - left < 1e-8 or abs(next_value - value) < 0.05:
            segment = f"{value:.3f}"
        else:
            segment = f"({value:.3f}+{(next_value - value) / (right - left):.5f}*(t-{left:.5f}))"
        expression = f"if(lt(t,{right:.5f}),{segment},{expression})"
    return expression


def _encode_visual_native(
    source: Path, target: Path, candidate: Candidate, timeline: Timeline,
    config: RenderConfig, progress: Progress, framing_plan: dict | None = None,
) -> None:
    """Decode/crop/scale/encode inside FFmpeg, without a 370 MB/s Python pipe.

    Keep the source resolution, CRF, and 60 fps delivery. A virtual tripod uses
    a fixed shot scale instead of an unnecessary slow artificial zoom. Crop
    position still follows the confirmed performer and resets at source edits.
    """
    import cv2
    capture = cv2.VideoCapture(str(source))
    capture.set(cv2.CAP_PROP_POS_MSEC, candidate.start * 1000)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError("Не удалось прочитать исходник для быстрого рендера")
    height, width = frame.shape[:2]
    zoom = float(np.clip((framing_plan or {}).get("zoom_start", 1.0), 1.0, 1.45))
    crop_height = int(min(height, width * 16 / 9) / zoom) // 2 * 2
    crop_width = int(crop_height * 9 / 16) // 2 * 2
    interval = max(0.05, float(timeline.focus_interval or timeline.interval))
    times = list(np.arange(0.0, candidate.duration, interval)) + [candidate.duration]
    # Two knots at an edit preserve the cut; never animate across other people.
    for index, value in enumerate(timeline.shot_changes):
        cut = index * interval - candidate.start
        if value > 0.5 and 0 < cut < candidate.duration:
            times += [max(0.0, cut - 0.001), cut]
    x_knots, y_knots = [], []
    for timestamp in sorted(set(times)):
        x, y, _ = _focus_at(timeline, candidate.start + timestamp)
        x_knots.append((timestamp, float(np.clip(x * width - crop_width / 2, 0, width - crop_width))))
        y_knots.append((timestamp, float(np.clip((0.88 * y + 0.12 * 0.54) * height - crop_height / 2, 0, height - crop_height))))
    x_expression, y_expression = _track_expression(x_knots), _track_expression(y_knots)
    # A 4:2:0 source needs even luma offsets. Fractional/odd exact crops can
    # corrupt chroma in bundled FFmpeg builds, not merely move it half a pixel.
    filters = [f"crop={crop_width}:{crop_height}:x='2*floor(({x_expression})/2)':y='2*floor(({y_expression})/2)':exact=1",
               f"scale={config.width}:{config.height}:flags=lanczos"]
    cuts = sum(value > 0.5 for index, value in enumerate(timeline.shot_changes)
               if candidate.start < index * interval < candidate.end)
    if not cuts:
        gains = _shot_color_parameters(frame)
        filters.append(f"colorchannelmixer=rr={gains[2]:.5f}:gg={gains[1]:.5f}:bb={gains[0]:.5f}")
    if abs(config.subtle_contrast - 1.0) > 1e-3:
        filters.append(f"eq=contrast={config.subtle_contrast:.5f}")
    filters += [f"fps={float(config.fps or 60):.6f}", "setsar=1"]
    progress("  быстрый рендер FFmpeg: без покадровой пересылки через Python")
    run_ffmpeg([
        "-y", "-ss", f"{candidate.start:.6f}", "-i", str(source),
        "-t", f"{candidate.duration:.6f}", "-an", "-vf", ",".join(filters),
        "-c:v", "libx264", "-preset", config.encoder_preset,
        "-crf", str(config.video_crf), "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(target),
    ], capture=True)
    if not target.is_file() or target.stat().st_size < 1024:
        raise RuntimeError("Быстрый рендер не создал видео")


def _add_original_audio(
    source: Path,
    visual: Path,
    target: Path,
    candidate: Candidate,
    config: RenderConfig,
    loop_plan: dict | None = None,
) -> None:
    if loop_plan:
        # Keep the harmonic relation audible. A long generic fade creates an
        # obvious volume hole; 8–15 ms is enough to suppress a digital click.
        style = str(loop_plan.get("style") or "")
        fade = 0.008 if style == "dominant_resolution" else 0.015
    else:
        # No audible fade-to-silence: only a click-safe edge for a natural
        # cadence. The feed must not appear to dim before the next item.
        fade = 0.015
    fade_out = max(0.0, candidate.duration - fade)
    _, _, _, compression_ratio = _mastering_targets(config)
    filters_before = [
        f"afade=t=in:st=0:d={fade:.3f}",
        f"afade=t=out:st={fade_out:.3f}:d={fade:.3f}",
        (
            "acompressor=threshold=0.125:"
            f"ratio={compression_ratio:.3f}:attack=25:release=280:"
            "knee=2.5:makeup=1.0"
        ),
    ]
    measurement = _measure_loudness(
        source,
        filters_before,
        config,
        start=candidate.start,
        duration=candidate.duration,
    )
    filters = _mastering_filter(filters_before, config, measurement)
    command = [
        ffmpeg_executable(), "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{candidate.start:.3f}", "-t", f"{candidate.duration:.3f}",
        "-i", str(source), "-i", str(visual),
        "-map", "1:v:0", "-map", "0:a:0?", "-c:v", "copy",
        "-c:a", "aac", "-b:a", config.audio_bitrate,
        "-ar", "48000", "-af", filters,
        "-shortest", "-movflags", "+faststart", str(target),
    ]
    result = subprocess.run(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode != 0:
        # A silent input is still valid; retain the finished vertical visual.
        shutil.copy2(visual, target)


def _add_violin_plus_audio(original: Path, target: Path, config: RenderConfig) -> None:
    """Create a reversible, violin-safe listening alternative.

    The chain removes only sub-musical rumble, gently clears low-mid mud,
    restores a little presence/air, and controls peaks without flattening the
    large-scale dynamics of a classical performance.
    """
    filters_before = [
        "highpass=f=35:poles=2",
        "equalizer=f=280:t=q:w=1.1:g=-1.2",
        "equalizer=f=2600:t=q:w=1.0:g=0.8",
        "equalizer=f=8500:t=q:w=0.8:g=1.0",
        "acompressor=threshold=0.10:ratio=1.15:attack=25:release=260:knee=2.5:makeup=1.0",
    ]
    measurement = _measure_loudness(original, filters_before, config)
    filters = _mastering_filter(filters_before, config, measurement)
    command = [
        ffmpeg_executable(), "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(original), "-map", "0:v:0", "-map", "0:a:0",
        "-c:v", "copy", "-af", filters,
        "-c:a", "aac", "-b:a", "320k", "-ar", "48000",
        "-movflags", "+faststart", str(target),
    ]
    result = subprocess.run(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode != 0 or not target.exists():
        error = result.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"Не удалось создать Скрипка+: {error[-500:]}")


def create_violin_plus(original: Path, config: RenderConfig) -> Path:
    """Create or reuse the enhanced listening version without re-rendering video."""
    target = violin_plus_path(original)
    if target.is_file() and target.stat().st_size >= 1024:
        return target
    try:
        _add_violin_plus_audio(original, target, config)
    except Exception:
        if target.exists():
            try:
                target.unlink()
            except OSError:
                pass
        raise
    return target


def create_professional_master(
    original: Path,
    config: RenderConfig,
    profile: str,
) -> Path:
    """Create an ensemble-aware master while copying the 60 fps video unchanged."""
    if profile not in PRO_MASTERING_PROFILES:
        raise ValueError(f"Неизвестный профиль мастеринга: {profile}")
    original = Path(original)
    if not original.is_file():
        raise FileNotFoundError(f"Клип для мастеринга не найден: {original}")
    target = professional_master_path(original, profile)
    if target.is_file() and target.stat().st_size >= 1024:
        return target
    settings = PRO_MASTERING_PROFILES[profile]
    mastering_config = replace(
        config,
        target_lufs=float(settings["target_lufs"]),
        target_lra=float(settings["target_lra"]),
        mastering_compression_ratio=float(settings["compression_ratio"]),
    )
    filters_before = [str(item) for item in settings["filters"]]
    _, _, _, compression_ratio = _mastering_targets(mastering_config)
    filters_before.append(
        "acompressor=threshold=0.11:"
        f"ratio={compression_ratio:.3f}:attack=28:release=300:"
        "knee=2.8:makeup=1.0"
    )
    measurement = _measure_loudness(original, filters_before, mastering_config)
    filters = _mastering_filter(filters_before, mastering_config, measurement)
    temporary = target.with_name(f".{target.stem}.tmp{target.suffix}")
    command = [
        ffmpeg_executable(), "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(original), "-map", "0:v:0", "-map", "0:a:0",
        "-c:v", "copy", "-af", filters,
        "-c:a", "aac", "-b:a", "320k", "-ar", "48000",
        "-movflags", "+faststart", str(temporary),
    ]
    try:
        result = subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode != 0 or not temporary.exists() or temporary.stat().st_size < 1024:
            error = result.stderr.decode("utf-8", errors="replace")
            raise RuntimeError(f"Не удалось создать профессиональный мастер: {error[-700:]}")
        temporary.replace(target)
    finally:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass
    return target


def render_trimmed_clip(
    source: Path,
    target: Path,
    start_seconds: float,
    end_seconds: float,
    config: RenderConfig,
) -> Path:
    """Precisely trim an already-rendered vertical master without changing framing."""
    source = Path(source)
    if not source.is_file():
        raise FileNotFoundError(f"Исходный клип не найден: {source}")
    start = max(0.0, float(start_seconds))
    end = float(end_seconds)
    duration = end - start
    if duration < 19.0:
        raise ValueError("Оставьте в клипе хотя бы 19 секунд")
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.stem}.tmp{target.suffix}")
    command = [
        ffmpeg_executable(), "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(source),
        "-map", "0:v:0", "-map", "0:a:0?",
        "-c:v", "libx264", "-preset", config.encoder_preset,
        "-crf", str(config.video_crf), "-pix_fmt", "yuv420p",
        "-r", f"{config.fps:g}",
        "-c:a", "aac", "-b:a", config.audio_bitrate, "-ar", "48000",
        "-movflags", "+faststart", str(temporary),
    ]
    try:
        result = subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode != 0 or not temporary.exists() or temporary.stat().st_size < 1024:
            error = result.stderr.decode("utf-8", errors="replace")
            raise RuntimeError(f"Не удалось изменить длительность: {error[-700:]}")
        temporary.replace(target)
    finally:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass
    return target


def _ass_timestamp(seconds: float) -> str:
    value = max(0.0, float(seconds))
    hours = int(value // 3600)
    minutes = int((value % 3600) // 60)
    seconds_value = value % 60
    return f"{hours}:{minutes:02d}:{seconds_value:05.2f}"


def _overlay_lines(text: str) -> list[str]:
    """Balance a hook over at most two lines for one-second readability."""
    clean = re.sub(r"\s+", " ", str(text or "")).strip()[:96].rstrip()
    if not clean:
        return []
    if len(clean) <= 27:
        return [clean]
    words = clean.split()
    if len(words) < 2:
        return [clean]
    best = min(
        range(1, len(words)),
        key=lambda index: max(
            len(" ".join(words[:index])), len(" ".join(words[index:]))
        ),
    )
    lines = [" ".join(words[:best]), " ".join(words[best:])]
    # A manually entered paragraph must not turn into unreadable subtitles.
    return [line[:46].rstrip() for line in lines if line]


def _ass_escape(text: str) -> str:
    return (
        str(text)
        .replace("\\", r"\\")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("\n", r"\N")
    )


def _ffmpeg_filter_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/").replace(":", r"\:").replace("'", r"\'")


def suggest_text_position(source: Path) -> str:
    """Choose the safer of the upper and lower text zones from opening frames."""
    try:
        import cv2
    except ImportError:  # pragma: no cover - already required by the renderer
        return "top"
    source = Path(source)
    if not source.is_file() or source.stat().st_size < 1024:
        return "top"
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        return "top"
    detector_path = (
        Path(__file__).resolve().parent.parent
        / "models" / "face_detection_yunet_2023mar.onnx"
    )
    if not detector_path.is_file():
        capture.release()
        return "top"
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
    frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    duration = frame_count / fps if frame_count > 0 and fps > 0 else 3.0
    samples = np.linspace(0.15, min(2.6, max(0.15, duration - 0.05)), 5)
    top_overlap = 0.0
    bottom_overlap = 0.0
    detections = 0
    detector = None
    try:
        for timestamp in samples:
            capture.set(cv2.CAP_PROP_POS_MSEC, float(timestamp) * 1000.0)
            ok, frame = capture.read()
            if not ok:
                continue
            height, width = frame.shape[:2]
            if detector is None:
                detector = cv2.FaceDetectorYN.create(
                    str(detector_path), "", (width, height), 0.40, 0.3, 5000
                )
            else:
                detector.setInputSize((width, height))
            _, faces = detector.detect(frame)
            if faces is None or not len(faces):
                continue
            face = max(faces, key=lambda item: float(item[2] * item[3]))
            y0 = float(face[1]) / max(1.0, float(height))
            y1 = float(face[1] + face[3]) / max(1.0, float(height))
            face_height = max(1e-6, y1 - y0)
            top_overlap += max(0.0, min(y1, 0.27) - max(y0, 0.04)) / face_height
            bottom_overlap += max(0.0, min(y1, 0.90) - max(y0, 0.68)) / face_height
            detections += 1
    except cv2.error:
        return "top"
    finally:
        capture.release()
    # On a close portrait the upper hook would cover the eyes or forehead.
    # Moving it low is still above the platforms' bottom interaction controls.
    return "bottom" if detections and top_overlap > bottom_overlap + 0.25 else "top"


def render_text_overlay(
    source: Path,
    target: Path,
    text: str,
    config: RenderConfig,
    *,
    start_seconds: float = 0.15,
    duration_seconds: float = 2.35,
    position: str = "top",
) -> Path:
    """Burn one restrained hook into a delivery-ready MP4.

    ASS/libass gives reliable Cyrillic shaping on the bundled FFmpeg without an
    extra Python dependency.  The top safe zone avoids the violin, bow, and both
    hands in the centre/lower part of a portrait performance frame.
    """
    source = Path(source)
    if not source.is_file():
        raise FileNotFoundError(f"Клип для текста не найден: {source}")
    lines = _overlay_lines(text)
    if not lines:
        raise ValueError("Введите текст для видео")
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    subtitle = target.with_suffix(".overlay.ass")
    longest = max(len(line) for line in lines)
    font_size = 78 if longest <= 24 else 68 if longest <= 32 else 58
    start = max(0.0, float(start_seconds))
    end = start + float(np.clip(duration_seconds, 1.2, 4.0))
    event_text = r"{\fad(120,180)}" + r"\N".join(_ass_escape(line) for line in lines)
    position = "bottom" if str(position).lower() == "bottom" else "top"
    alignment = 2 if position == "bottom" else 8
    vertical_margin = 300 if position == "bottom" else 128
    ass = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {int(config.width)}
PlayResY: {int(config.height)}
ScaledBorderAndShadow: yes
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Hook,Arial,{font_size},&H00FFFFFF,&H00FFFFFF,&H30000000,&H88000000,-1,0,0,0,100,100,0,0,3,2,0,{alignment},90,90,{vertical_margin},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,{_ass_timestamp(start)},{_ass_timestamp(end)},Hook,,0,0,0,,{event_text}
"""
    subtitle.write_text(ass, encoding="utf-8-sig")
    temporary = target.with_name(f".{target.stem}.tmp{target.suffix}")
    filter_value = f"ass='{_ffmpeg_filter_path(subtitle)}'"
    command = [
        ffmpeg_executable(), "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(source), "-map", "0:v:0", "-map", "0:a:0?",
        "-vf", filter_value,
        "-c:v", "libx264", "-preset", config.encoder_preset,
        "-crf", str(config.video_crf), "-pix_fmt", "yuv420p",
        "-c:a", "copy", "-movflags", "+faststart", str(temporary),
    ]
    try:
        result = subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode != 0 or not temporary.is_file() or temporary.stat().st_size < 1024:
            error = result.stderr.decode("utf-8", errors="replace")
            raise RuntimeError(f"Не удалось добавить текст в видео: {error[-700:]}")
        temporary.replace(target)
    finally:
        for disposable in (subtitle, temporary):
            if disposable.exists():
                try:
                    disposable.unlink()
                except OSError:
                    pass
    return target


def render_clip(
    source: Path,
    destination: Path,
    candidate: Candidate,
    timeline: Timeline,
    config: RenderConfig,
    progress: Progress = print,
    *,
    loop_plan: dict | None = None,
    framing_plan: dict | None = None,
) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / f"clip_{candidate.rank:02d}_score_{candidate.score:.0f}.mp4"
    visual = destination / f".clip_{candidate.rank:02d}_visual.mp4"
    progress(
        f"Рендерю клип {candidate.rank}: {candidate.start:.1f}–{candidate.end:.1f} сек "
        f"(оценка {candidate.score:.0f})"
    )
    active_loop_plan = _renderable_loop_plan(loop_plan)
    if active_loop_plan:
        progress(
            f"  повтор: {active_loop_plan.get('label', 'музыкально согласованная граница')} "
            f"({int(active_loop_plan.get('score', 0))}%)"
        )
    elif loop_plan:
        progress("  повтор: естественное окончание — музыкальный стык недостаточно точен")
    if str((framing_plan or {}).get("mode") or "") == "static_wide":
        progress("  кадрирование: статичный общий план — спокойное погрудное приближение")
    try:
        _encode_visual(
            source, visual, candidate, timeline, config, progress,
            loop_plan=active_loop_plan,
            framing_plan=framing_plan,
        )
        integrated, _, true_peak, _ = _mastering_targets(config)
        progress(
            f"  мастеринг звука: цель {integrated:.0f} LUFS, "
            f"потолок {true_peak:.1f} dBTP"
        )
        _add_original_audio(
            source, visual, output, candidate, config,
            loop_plan=active_loop_plan,
        )
    finally:
        if visual.exists():
            try:
                os.remove(visual)
            except OSError:
                pass
    if not output.exists() or output.stat().st_size < 1024:
        raise RuntimeError(f"Итоговый клип {candidate.rank} не был создан")
    return output
