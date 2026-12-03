"""Decode a local clip, render an A/B alternative, and stream-copy the picture."""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import json
import math
import re
import subprocess
from pathlib import Path
from typing import Callable

import numpy as np

from .config import RenderConfig
from .intonation import (
    ANALYSIS_RATE, SOURCE_REFERENCE_SECONDS, IntonationSettings, StableNote,
    _stable_notes, correct_intonation, track_violin,
)
from .media import ffmpeg_executable
from .source_ids import youtube_id_from_url

PCM_RATE = 48000
MAX_SECONDS = 180
_HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass(frozen=True)
class LocalIntonationContext:
    path: Path
    start: float
    end: float
    duration: float


def find_intonation_context(project_root: Path, clip: dict) -> LocalIntonationContext | None:
    """Only use a matching, already downloaded overview of the same recording."""
    try:
        video_id = youtube_id_from_url(clip.get("source"))
        if not video_id:
            return None
        key = sha256(f"youtube:{video_id}".encode()).hexdigest()[:20]
        cache = (project_root / "output" / ".analysis_cache" / key).resolve()
        saved = json.loads((cache / "overview.json").read_text(encoding="utf-8"))
        if youtube_id_from_url(saved["source"]) != video_id or saved["info"]["id"] != video_id:
            return None
        path = (cache / saved["file"]).resolve()
        start, end = float(clip["start"]), float(clip["end"])
        duration = float(saved["info"]["duration"])
        if (path.parent != cache or not path.is_file() or not math.isfinite(duration)
                or not 0 <= start < end <= duration or path.stat().st_size < 1024):
            return None
        return LocalIntonationContext(path, start, end, duration)
    except (OSError, TypeError, ValueError, KeyError):
        return None


def _nearby_reference_notes(context: LocalIntonationContext) -> list[StableNote]:
    notes = []
    # Exclude the clip itself (allow for encoder lead-in/seek offsets). An
    # earlier performance or applause is not a pitch reference for this one.
    gap = 0.45
    # Align analysis hops to the recording clock so slightly different trims
    # don't yield different pitch evidence for the very same reference note.
    ranges = (
        (max(0, math.floor(context.start - SOURCE_REFERENCE_SECONDS)), context.start - gap, True),
        (math.ceil(context.end + gap), min(context.duration, context.end + SOURCE_REFERENCE_SECONDS), False),
    )
    for start, end, before in ranges:
        if end - start < 0.5:
            continue
        try:
            result = subprocess.run([
                ffmpeg_executable(), "-v", "error", "-nostdin", "-ss", str(start),
                "-i", str(context.path), "-map", "0:a:0", "-t", str(end - start),
                "-ac", "1", "-ar", str(ANALYSIS_RATE), "-f", "f32le", "pipe:1",
            ], capture_output=True, timeout=12, creationflags=_HIDDEN)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if result.returncode or not result.stdout:
            continue
        track = track_violin(np.frombuffer(result.stdout, dtype="<f4")[:, None], ANALYSIS_RATE)
        times = track.time[np.isfinite(track.cents)]
        if not len(times) or (end - start - times[-1] if before else times[0]) > 5.0:
            continue
        breaks = np.flatnonzero(np.diff(times) > 5.0)
        left = times[breaks[-1] + 1] - 0.01 if before and len(breaks) else 0.0
        right = times[breaks[0]] + 0.01 if not before and len(breaks) else end - start
        shift = start - context.start
        notes.extend(replace(note, start=note.start + shift, end=note.end + shift)
                     for note in _stable_notes(track) if left <= note.start < note.end <= right)
    return notes


def source_revision(path: Path | None) -> str:
    """Invalidate a correction when its underlying media or trim changes."""
    if path is None:
        return ""
    try:
        stat = path.stat()
    except OSError:
        return ""
    key = f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}"
    return sha256(key.encode("utf-8")).hexdigest()[:20]


def decode_intonation_audio(source: Path) -> np.ndarray:
    """Use the clip's mono/stereo layout, not an extra mix-down for the render."""
    result = subprocess.run(
        [
            ffmpeg_executable(), "-hide_banner", "-nostdin", "-loglevel", "info",
            "-i", str(source), "-map", "0:a:0", "-vn",
            "-t", str(MAX_SECONDS + 0.1), "-af", f"aresample={PCM_RATE}:async=1:first_pts=0",
            "-c:a", "pcm_f32le", "-f", "f32le", "pipe:1",
        ],
        capture_output=True, timeout=60, creationflags=_HIDDEN,
    )
    description = result.stderr.decode("utf-8", errors="replace")
    layout = re.search(r"Audio:\s*pcm_f32le,\s*48000 Hz,\s*(mono|stereo)\b", description)
    if result.returncode or not result.stdout or not layout:
        raise RuntimeError("Не удалось прочитать моно- или стереозвук клипа для коррекции")
    count = 2 if layout.group(1) == "stereo" else 1
    samples = np.frombuffer(result.stdout, dtype="<f4").reshape(-1, count)
    if len(samples) > (MAX_SECONDS + 0.01) * PCM_RATE:
        raise ValueError(f"Коррекция доступна для клипов не длиннее {MAX_SECONDS} секунд")
    return samples


def render_intonation_variant(
    source: Path, target: Path, settings: IntonationSettings, config: RenderConfig,
    progress: Callable[[str], None] = print, *, context: LocalIntonationContext | None = None,
) -> tuple[Path | None, dict]:
    if source.resolve() == target.resolve():
        raise ValueError("Коррекция не должна перезаписывать исходный клип")
    samples = decode_intonation_audio(source)
    load_references = None
    if context and abs(len(samples) / PCM_RATE - (context.end - context.start)) <= 0.5:
        def load_references() -> list[StableNote]:
            progress("Интонация: ищу повторения нот в сохранённой записи…")
            return _nearby_reference_notes(context)

    corrected, report = correct_intonation(samples, PCM_RATE, settings, progress, load_reference_notes=load_references)
    if report["status"] != "ready":
        return None, report
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.stem}.encoding.mp4")
    progress(f"Интонация: прошли проверку {report['applied_count']} нот; записываю отдельную дорожку…")
    try:
        result = subprocess.run(
            [
                ffmpeg_executable(), "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(source), "-f", "f32le", "-ar", str(PCM_RATE),
                "-ac", str(samples.shape[1]), "-i", "pipe:0",
                "-map", "0:v:0", "-map", "1:a:0", "-map_metadata", "0",
                # Both inputs are finite. Avoid apad/-shortest: the infinite
                # padding can block a pipe + stream-copy mux on Windows.
                "-c:v", "copy", "-c:a", "aac", "-b:a", config.audio_bitrate,
                "-movflags", "+faststart", str(temporary),
            ],
            input=np.ascontiguousarray(corrected, dtype="<f4").tobytes(),
            capture_output=True, timeout=60, creationflags=_HIDDEN,
        )
        if result.returncode or not temporary.is_file() or temporary.stat().st_size < 1024:
            raise RuntimeError("Не удалось собрать версию с коррекцией интонации")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target, report
