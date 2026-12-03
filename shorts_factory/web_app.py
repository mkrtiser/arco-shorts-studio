from __future__ import annotations

import csv
import html
import json
import hashlib
import mimetypes
import os
import re
import threading
import traceback
import webbrowser
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, unquote, urlparse

from .config import AppConfig, load_config, save_config
from .creative import creative_signature, ensure_creative_pack, normalize_overlay_text
from .intonation import ALGORITHM_VERSION as INTONATION_ALGORITHM, IntonationSettings
from .intonation_media import find_intonation_context, render_intonation_variant, source_revision
from .library import LibraryStore
from .instagram_assistant import build_instagram_caption, prepare_instagram_web_upload
from .tiktok_studio_assistant import (
    match_tiktok_posts_to_clips,
    read_tiktok_studio_statistics,
)
from .media import YouTubeNetworkBlockedError
from .pipeline import process_sources
from .performer_profile import (
    add_reference_image,
    auto_build_performer_profile,
    clear_performer_profile,
    load_performer_profile,
    public_profile,
    reference_embeddings,
)
from .render import (
    PRO_MASTERING_PROFILES,
    create_professional_master,
    create_violin_plus,
    detect_mastering_profile,
    render_text_overlay,
    render_trimmed_clip,
)
from .report import write_schedule
from .social_platforms import (
    begin_tiktok_oauth,
    complete_tiktok_oauth,
    disconnect_platform,
    fetch_instagram_statistics,
    fetch_tiktok_statistics,
    integration_status,
    probe_platform,
    publish_schedule_platform,
    remember_account,
    save_platform_credentials,
    save_tiktok_client,
)
from .youtube_search import inspect_youtube_url, search_youtube_for_performer
from .youtube_upload import (
    connect_youtube,
    fetch_youtube_statistics,
    upload_youtube_schedule,
)


def _director_review(clip: dict[str, Any]) -> dict[str, Any]:
    """Turn model factors into concrete time-coded checks before publishing."""
    social = clip.get("social") or {}
    factors = social.get("factors") or {}
    duration = max(0.0, float(clip.get("end", 0.0)) - float(clip.get("start", 0.0)))
    warnings: list[dict[str, str]] = []

    def add(condition: bool, at: str, message: str) -> None:
        if condition:
            warnings.append({"at": at, "message": message})

    add(float(factors.get("first_second", 100)) < 68, "0:00–0:01", "начало может не остановить свайп")
    add(float(factors.get("hook", 100)) < 80, "0:01–0:03", "первые три секунды не подтверждают обещание")
    add(float(factors.get("retention", 100)) < 60, f"0:03–0:{max(4, int(duration) - 2):02d}", "есть риск просадки удержания")
    add(float(factors.get("visual_focus", 100)) < 74, "весь клип", "проверьте лицо, скрипку и обе руки")
    identity_match = (social.get("diagnostics") or {}).get("identity_match")
    add(
        identity_match is not None and float(identity_match) < 35,
        "весь клип",
        "личность исполнителя распознана неуверенно — быстро проверьте лицо",
    )
    add(float(factors.get("payoff", 100)) < 55, "финальная треть", "музыкальная отдача слабее открытия")
    ending = (social.get("ending_plan") or {}).get("kind")
    final_seconds = max(0, int(duration) - 1)
    final_stamp = f"{final_seconds // 60}:{final_seconds % 60:02d}–конец"
    add(ending == "unconfirmed", final_stamp, "в пределах клипа не найдено явного затухания — проверьте конец фразы")
    add(ending is None and float(factors.get("loop", 100)) < 60, final_stamp, "лучше естественный финал, чем заметный повтор")
    eligibility = social.get("eligibility") or {}
    for check in (eligibility.get("checks") or {}).values():
        if not check.get("passed", True):
            warnings.append({"at": "технический допуск", "message": str(check.get("label") or "ограничение")})
    return {
        "ready": not warnings,
        "warning_count": len(warnings),
        "warnings": warnings[:6],
        "summary": (
            "Можно публиковать: критических замечаний нет"
            if not warnings else f"Перед публикацией проверить: {len(warnings)}"
        ),
    }


def _diversify_feed(clips: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Avoid adjacent posts from the same recording or identical presentation."""
    remaining = list(clips)
    ordered: list[dict[str, Any]] = []
    while remaining:
        previous = ordered[-1] if ordered else {}
        previous_source = str(previous.get("source_url") or previous.get("source") or "")
        previous_text = bool((previous.get("creative") or {}).get("enabled"))
        index = max(
            range(len(remaining)),
            key=lambda item: (
                int(str(remaining[item].get("source_url") or remaining[item].get("source") or "") != previous_source),
                int(bool((remaining[item].get("creative") or {}).get("enabled")) != previous_text),
                float((remaining[item].get("social") or {}).get("overall", remaining[item].get("score", 0))),
            ),
        )
        ordered.append(remaining.pop(index))
    return ordered


def _acquire_server_lock(project_root: Path):
    """Keep exactly one local dashboard process alive on Windows."""
    lock_path = project_root / "state" / "server.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+b")
    if lock_path.stat().st_size == 0:
        handle.write(b"0")
        handle.flush()
    handle.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:  # pragma: no cover - the packaged application targets Windows
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (OSError, ImportError):
        handle.close()
        return None
    return handle


class JobManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._state: dict[str, Any] = {
            "status": "idle",
            "kind": "",
            "message": "",
            "logs": [],
            "started_at": "",
            "finished_at": "",
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._state, ensure_ascii=False))

    def progress(self, message: str) -> None:
        clean = str(message).strip()
        if not clean:
            return
        with self._lock:
            self._state["message"] = clean.splitlines()[-1]
            self._state["logs"].append(clean)
            self._state["logs"] = self._state["logs"][-80:]

    def start(self, kind: str, task: Callable[[], Any]) -> dict[str, Any]:
        with self._lock:
            if self._state["status"] == "running":
                raise RuntimeError("Сейчас уже выполняется другая задача")
            self._state = {
                "status": "running",
                "kind": kind,
                "message": "Запуск…",
                "logs": [],
                "started_at": datetime.now().isoformat(timespec="seconds"),
                "finished_at": "",
            }

        def runner() -> None:
            try:
                task()
            except Exception as exc:
                with self._lock:
                    self._state["status"] = "error"
                    if isinstance(exc, YouTubeNetworkBlockedError):
                        self._state["message"] = str(exc)
                        self._state["logs"].append(str(exc))
                    else:
                        self._state["message"] = f"{type(exc).__name__}: {exc}"
                        self._state["logs"].append(traceback.format_exc())
                    self._state["finished_at"] = datetime.now().isoformat(timespec="seconds")
            else:
                with self._lock:
                    self._state["status"] = "completed"
                    self._state["message"] = "Готово"
                    self._state["finished_at"] = datetime.now().isoformat(timespec="seconds")

        threading.Thread(target=runner, daemon=True, name=f"shorts-{kind}").start()
        return self.snapshot()


class Dashboard:
    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root.resolve()
        self.web_root = self.project_root / "web"
        self.config_path = self.project_root / "config.json"
        self.config = load_config(self.config_path)
        self.library = LibraryStore(self.project_root)
        self.jobs = JobManager()
        self._config_lock = threading.RLock()
        self._export_lock = threading.Lock()
        self._profile_lock = threading.Lock()
        self._profile_discovery: dict[str, Any] = {
            "status": "idle", "message": "", "last_error": ""
        }
        self._last_stats_sync = ""
        if not load_performer_profile(self.project_root).get("ready"):
            self._start_auto_profile_discovery()

    def _start_auto_profile_discovery(self, *, force: bool = False) -> None:
        clips = self.library.snapshot().get("clips", [])
        if not clips:
            self._profile_discovery = {
                "status": "waiting",
                "message": "Эталон появится автоматически после первых нарезок",
                "last_error": "",
            }
            return
        if not self._profile_lock.acquire(blocking=False):
            return
        self._profile_discovery = {
            "status": "running",
            "message": "Сравниваю лицо в готовых клипах…",
            "last_error": "",
        }

        def progress(message: str) -> None:
            self._profile_discovery["message"] = str(message)

        def task() -> None:
            try:
                auto_build_performer_profile(
                    self.project_root, clips, progress=progress, force=force
                )
            except Exception as exc:
                self._profile_discovery = {
                    "status": "waiting",
                    "message": "Попробую снова после следующих нарезок",
                    "last_error": str(exc),
                }
            else:
                self._profile_discovery = {
                    "status": "completed",
                    "message": "Главный исполнитель найден автоматически",
                    "last_error": "",
                }
            finally:
                self._profile_lock.release()

        threading.Thread(target=task, daemon=True, name="arco-face-discovery").start()

    def state(self) -> dict[str, Any]:
        with self._config_lock:
            search = self.config.search
            settings = {
                "performer_name": search.performer_name,
                "aliases": search.aliases,
                "auto_search_on_start": search.auto_search_on_start,
                "max_results": search.max_results,
                "videos_per_run": search.videos_per_run,
                "economy_mode": search.economy_mode,
                "clips_per_video": self.config.analysis.clips_per_video,
                "clip_length_seconds": self.config.analysis.clip_length_seconds,
                "adaptive_duration": self.config.analysis.adaptive_duration,
                "min_clip_length_seconds": self.config.analysis.min_clip_length_seconds,
                "max_clip_length_seconds": self.config.analysis.max_clip_length_seconds,
                "posts_per_week": self.config.schedule.posts_per_week,
            }
        library = self.library.snapshot()
        scoring_profile = self.library.scoring_profile()
        performer_profile = public_profile(load_performer_profile(self.project_root))
        library["clips"].sort(
            key=lambda clip: float(
                (clip.get("social") or {}).get("overall", clip.get("score", 0))
            ),
            reverse=True,
        )
        for clip in library["clips"]:
            clip_id = str(clip["clip_id"])
            original = self.library.media_path(clip_id, "original")
            original_token = self._media_token(original)
            clip["original_media_url"] = (
                f"/media/{clip_id}?audio=original&v={original_token}"
                if original is not None else ""
            )
            enhanced_raw = str(clip.get("enhanced_path") or "").strip()
            enhanced = Path(enhanced_raw) if enhanced_raw else None
            clip["enhanced_media_url"] = (
                f"/media/{clip_id}?audio=enhanced&v={self._media_token(enhanced)}"
                if enhanced is not None and enhanced.is_file() else ""
            )
            requested_profile = str(clip.get("mastering_profile") or "auto")
            detected_profile = detect_mastering_profile(clip)
            effective_profile = (
                detected_profile if requested_profile == "auto" else requested_profile
            )
            if effective_profile not in PRO_MASTERING_PROFILES:
                effective_profile = detected_profile
                requested_profile = "auto"
            mastered_raw = str(clip.get("mastered_path") or "").strip()
            mastered = Path(mastered_raw) if mastered_raw else None
            mastered_ready = bool(
                mastered is not None
                and mastered.is_file()
                and str(clip.get("mastered_profile") or "") == effective_profile
            )
            clip["mastered_media_url"] = (
                f"/media/{clip_id}?audio=mastered&v={self._media_token(mastered)}"
                if mastered_ready and mastered is not None else ""
            )
            profile_settings = PRO_MASTERING_PROFILES[effective_profile]
            clip["mastering"] = {
                "requested_profile": requested_profile,
                "detected_profile": detected_profile,
                "effective_profile": effective_profile,
                "label": str(profile_settings["label"]),
                "description": str(profile_settings["description"]),
                "ready": mastered_ready,
            }
            tuning_revision = clip.pop("intonation_source_revision", "")
            tuning_report = clip.pop("intonation_report", {}) or {}
            tuning_path = clip.pop("intonation_path", "")
            if tuning_revision and tuning_revision == source_revision(original):
                tuned = Path(tuning_path) if tuning_path else None
            else:
                tuned, tuning_report = None, {}
            clip["intonation_media_url"] = (
                f"/media/{clip_id}?audio=intonation&v={self._media_token(tuned)}"
                if tuned is not None and tuned.is_file() else ""
            )
            clip["intonation"] = {
                **tuning_report,
                "available": original is not None and detected_profile == "solo",
                "ready": bool(clip["intonation_media_url"]),
            }
            clip["audio_version"] = str(clip.get("audio_version") or "original")
            if (clip["audio_version"] == "mastered" and not mastered_ready) or (
                clip["audio_version"] == "intonation" and not clip["intonation_media_url"]
            ):
                clip["audio_version"] = "original"
            clip["media_url"] = (
                clip["enhanced_media_url"]
                if clip["audio_version"] == "enhanced" and clip["enhanced_media_url"]
                else clip["mastered_media_url"]
                if clip["audio_version"] == "mastered" and clip["mastered_media_url"]
                else clip["intonation_media_url"]
                if clip["audio_version"] == "intonation"
                else clip["original_media_url"]
            )
            base_start = float(clip.get("base_start", clip.get("start", 0.0)))
            base_end = float(clip.get("base_end", clip.get("end", base_start)))
            base_duration = max(0.0, base_end - base_start)
            trim_start = float(
                clip.get("trim_start_seconds", float(clip.get("start", base_start)) - base_start)
            )
            trim_end = float(
                clip.get("trim_end_seconds", float(clip.get("end", base_end)) - base_start)
            )
            clip["trim"] = {
                "base_duration": round(base_duration, 3),
                "start": round(max(0.0, trim_start), 3),
                "end": round(min(base_duration, trim_end), 3),
                "duration": round(max(0.0, trim_end - trim_start), 3),
                "edited": bool(str(clip.get("trimmed_path") or "").strip()),
            }
            pack = ensure_creative_pack(clip)
            render_raw = str(pack.get("render_path") or "").strip()
            render_path = Path(render_raw) if render_raw else None
            expected_signature = creative_signature(
                pack, str(clip.get("audio_version") or "original")
            )
            pack["render_ready"] = bool(
                render_path is not None
                and render_path.is_file()
                and pack.get("render_signature") == expected_signature
            )
            pack["render_media_url"] = (
                f"/media/{clip_id}?audio=overlay&v={self._media_token(render_path)}"
                if pack["render_ready"] else ""
            )
            if pack["render_ready"]:
                clip["media_url"] = pack["render_media_url"]
            pack.pop("render_path", None)
            pack.pop("render_signature", None)
            pack.pop("render_audio_version", None)
            clip["creative"] = pack
            clip["director_review"] = _director_review(clip)
            clip["experiment"] = {
                "label": str(clip.get("experiment_label") or "A"),
                "parent": str(clip.get("experiment_parent") or ""),
                "can_create_b": not bool(clip.get("experiment_parent")),
            }
            clip.pop("path", None)
            clip.pop("trimmed_path", None)
            clip.pop("enhanced_path", None)
            clip.pop("mastered_path", None)
            clip.pop("mastered_profile", None)
            clip.pop("before_extension", None)
        return {
            "settings": settings,
            "library": library,
            "job": self.jobs.snapshot(),
            "youtube_ready": integration_status(self.project_root)["youtube"]["connected"],
            "integrations": integration_status(self.project_root),
            "performer_profile": performer_profile,
            "performer_discovery": deepcopy(self._profile_discovery),
            "scoring_profile": scoring_profile,
            "last_stats_sync": self._last_stats_sync,
        }

    @staticmethod
    def _media_token(path: Path | None) -> str:
        if path is None or not path.is_file():
            return "0"
        stat = path.stat()
        return f"{stat.st_mtime_ns:x}-{stat.st_size:x}"

    def start_search(self, payload: dict[str, Any]) -> dict[str, Any]:
        name = str(payload.get("performer_name") or "").strip()
        aliases_raw = payload.get("aliases") or []
        if isinstance(aliases_raw, str):
            aliases = [part.strip() for part in re.split(r"[,;\n]", aliases_raw) if part.strip()]
        else:
            aliases = [str(part).strip() for part in aliases_raw if str(part).strip()]
        if not name:
            raise ValueError("Введите имя и фамилию")
        with self._config_lock:
            self.config.search.performer_name = name
            self.config.search.aliases = aliases
            self.config.search.auto_search_on_start = bool(payload.get("auto_search_on_start", True))
            if payload.get("max_results") is not None:
                self.config.search.max_results = min(200, max(20, int(payload["max_results"])))
            save_config(self.config, self.config_path)

        def task() -> None:
            with self._config_lock:
                search_config = self.config.search
            results = search_youtube_for_performer(
                name, aliases, search_config, progress=self.jobs.progress
            )
            self.library.save_search_results([result.to_dict() for result in results])
            self.jobs.progress(f"Готово: {len(results)} записей для просмотра")

        return self.jobs.start("search", task)

    def start_processing(self, payload: dict[str, Any]) -> dict[str, Any]:
        video_ids = [str(item) for item in payload.get("video_ids") or []]
        records = self.library.search_results_by_ids(video_ids)
        if not records:
            raise ValueError("Отметьте хотя бы одну найденную запись")
        with self._config_lock:
            if payload.get("clips_per_video") is not None:
                self.config.analysis.clips_per_video = min(15, max(1, int(payload["clips_per_video"])))
            if payload.get("clip_length_seconds") is not None:
                self.config.analysis.clip_length_seconds = min(
                    60.0, max(19.0, float(payload["clip_length_seconds"]))
                )
            if payload.get("adaptive_duration") is not None:
                self.config.analysis.adaptive_duration = bool(payload["adaptive_duration"])
            if payload.get("min_clip_length_seconds") is not None:
                self.config.analysis.min_clip_length_seconds = min(
                    45.0, max(19.0, float(payload["min_clip_length_seconds"]))
                )
            if payload.get("max_clip_length_seconds") is not None:
                self.config.analysis.max_clip_length_seconds = min(
                    60.0, max(
                        self.config.analysis.min_clip_length_seconds,
                        float(payload["max_clip_length_seconds"]),
                    )
                )
            if payload.get("videos_per_run") is not None:
                self.config.search.videos_per_run = min(10, max(1, int(payload["videos_per_run"])))
            save_config(self.config, self.config_path)
            active_config = self.config
        sources = [str(record["url"]) for record in records]
        selected_ids = {str(record.get("video_id") or "") for record in records}
        fallback_records = [
            record
            for record in self.library.snapshot().get("search_results", [])
            if str(record.get("video_id") or "") not in selected_ids
            and str(record.get("url") or "").strip()
        ]
        fallback_records.sort(
            key=lambda record: (
                bool(record.get("processed")),
                -float(record.get("confidence") or 0.0),
                int(record.get("search_rank") or 999999),
            )
        )
        fallback_limit = max(12, len(records) * 6)
        fallback_sources = [
            str(record["url"])
            for record in fallback_records[:fallback_limit]
        ]

        def task() -> None:
            result = process_sources(
                sources,
                self.project_root / "output",
                active_config,
                rights_confirmed=True,
                progress=self.jobs.progress,
                excluded_ranges=self.library.existing_clip_ranges(),
                excluded_fingerprints=self.library.existing_audio_fingerprints(),
                fallback_sources=fallback_sources,
                reference_embeddings=reference_embeddings(self.project_root),
                factor_adjustments=(
                    self.library.scoring_profile().get("factor_multipliers")
                    if self.library.scoring_profile().get("active") else None
                ),
            )
            added = self.library.add_pipeline_result(result)
            self.jobs.progress(f"Добавлено в ленту: {len(added)} клипов")
            if not load_performer_profile(self.project_root).get("ready"):
                self._start_auto_profile_discovery()

        return self.jobs.start("process", task)

    def register_local_upload(self, path: Path) -> dict[str, Any]:
        video_id = "local-" + hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:12]
        thumbnail_dir = self.project_root / "state" / "thumbnails"
        thumbnail_dir.mkdir(parents=True, exist_ok=True)
        thumbnail_path = thumbnail_dir / f"{video_id}.jpg"
        duration: float | None = None
        try:
            import cv2
            capture = cv2.VideoCapture(str(path))
            fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
            frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            duration = frames / fps if fps > 0 else None
            capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frames * 0.12)))
            ok, frame = capture.read()
            capture.release()
            if ok:
                height, width = frame.shape[:2]
                target_width = min(720, width)
                if target_width < width:
                    frame = cv2.resize(frame, (target_width, int(height * target_width / width)))
                cv2.imwrite(str(thumbnail_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 86])
        except Exception:
            pass
        result = {
            "video_id": video_id,
            "url": str(path.resolve()),
            "title": path.stem,
            "channel": "Загружено с компьютера",
            "duration": duration,
            "view_count": None,
            "upload_date": "",
            "thumbnail": f"/thumbnail/{video_id}" if thumbnail_path.exists() else "",
            "confidence": 100.0,
            "reasons": ["добавлено вами", "локальный оригинал"],
            "search_rank": 0,
            "last_seen": datetime.now().isoformat(timespec="seconds"),
        }
        self.library.add_search_result(result)
        return result

    def register_youtube_url(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Add one explicitly supplied YouTube video to the candidate library."""
        url = str(payload.get("url") or "").strip()
        result = inspect_youtube_url(url, progress=lambda _message: None).to_dict()
        self.library.save_search_results([result])
        return result

    def update_clip(self, payload: dict[str, Any]) -> dict[str, Any]:
        clip_id = str(payload.get("clip_id") or "")
        if not clip_id:
            raise ValueError("Не указан clip_id")
        changes = {
            key: payload[key]
            for key in (
                "decision", "title", "description", "audio_version",
                "mastering_profile",
                "creative_language", "creative_variant_id", "creative_text",
                "creative_enabled", "creative_start_seconds", "creative_duration_seconds",
                "analytics",
            )
            if key in payload
        }
        return self.library.update_clip(clip_id, changes)

    def create_experiment(self, payload: dict[str, Any]) -> dict[str, Any]:
        clip_id = str(payload.get("clip_id") or "")
        if not clip_id:
            raise ValueError("Не указан clip_id")
        return self.library.create_experiment_variant(clip_id)

    def clear_performer_reference(self) -> dict[str, Any]:
        return clear_performer_profile(self.project_root)

    def delete_clip(self, payload: dict[str, Any]) -> dict[str, Any]:
        clip_id = str(payload.get("clip_id") or "")
        if not clip_id:
            raise ValueError("Не указан clip_id")
        return self.library.delete_clip(clip_id)

    def start_trim_clip(self, payload: dict[str, Any]) -> dict[str, Any]:
        clip_id = str(payload.get("clip_id") or "")
        if not clip_id:
            raise ValueError("Не указан clip_id")
        clip = self.library.get_clip(clip_id)
        base = self.library.base_media_path(clip_id)
        if base is None:
            raise FileNotFoundError("Полная версия созданного клипа не найдена")
        base_start = float(clip.get("base_start", clip.get("start", 0.0)))
        base_end = float(clip.get("base_end", clip.get("end", base_start)))
        base_duration = max(0.0, base_end - base_start)
        trim_start = round(float(payload.get("trim_start", 0.0)), 3)
        trim_end = round(float(payload.get("trim_end", base_duration)), 3)
        if base_duration < 19.0:
            raise ValueError("Исходный клип слишком короткий для ручного монтажа")
        if trim_start < 0.0 or trim_end > base_duration + 0.05:
            raise ValueError(f"Границы должны быть внутри 0–{base_duration:.1f} сек")
        trim_end = min(trim_end, base_duration)
        if trim_end - trim_start < 19.0:
            raise ValueError("Минимальная ручная длительность — 19 секунд")
        destination = self.project_root / "output" / "edited_versions"
        target = destination / (
            f"{clip_id}_trim_{round(trim_start * 1000):06d}_"
            f"{round(trim_end * 1000):06d}.mp4"
        )

        def task() -> None:
            self.jobs.progress(
                f"Меняю длительность: {trim_end - trim_start:.1f} сек, "
                "кадрирование и 60 FPS сохраняются…"
            )
            render_trimmed_clip(
                base, target, trim_start, trim_end, self.config.render
            )
            self.library.register_trimmed_video(
                clip_id, target, trim_start, trim_end
            )
            self.jobs.progress(
                f"Новая длительность готова: {trim_end - trim_start:.1f} сек"
            )

        return self.jobs.start("trim", task)

    def start_professional_master(self, payload: dict[str, Any]) -> dict[str, Any]:
        clip_id = str(payload.get("clip_id") or "")
        if not clip_id:
            raise ValueError("Не указан clip_id")
        clip = self.library.get_clip(clip_id)
        requested = str(payload.get("profile") or clip.get("mastering_profile") or "auto")
        if requested not in {"auto", "solo", "piano", "orchestra"}:
            raise ValueError("Выберите авто, соло, фортепиано или оркестр")
        detected = detect_mastering_profile(clip)
        effective = detected if requested == "auto" else requested
        source = self.library.media_path(clip_id, "original")
        if source is None:
            raise FileNotFoundError("Исходный клип не найден")
        label = str(PRO_MASTERING_PROFILES[effective]["label"])

        def task() -> None:
            self.library.update_clip(clip_id, {"mastering_profile": requested})
            self.jobs.progress(f"Профессиональный мастеринг: {label}…")
            mastered = create_professional_master(
                source, self.config.render, effective
            )
            self.library.register_mastered_audio(clip_id, mastered, effective)
            self.jobs.progress(f"Профи-мастер готов: {label}")

        return self.jobs.start("mastering", task)

    def enhance_clip_audio(self, payload: dict[str, Any]) -> dict[str, Any]:
        clip_id = str(payload.get("clip_id") or "")
        if not clip_id:
            raise ValueError("Не указан clip_id")
        original = self.library.media_path(clip_id, "original")
        if original is None:
            raise FileNotFoundError("Исходный клип не найден")
        enhanced = create_violin_plus(original, self.config.render)
        self.library.register_enhanced_audio(clip_id, enhanced)
        return {"clip_id": clip_id, "enhanced": True}

    def start_intonation(self, payload: dict[str, Any]) -> dict[str, Any]:
        clip_id = str(payload.get("clip_id") or "")
        if not clip_id:
            raise ValueError("Не указан clip_id")
        clip = self.library.get_clip(clip_id)
        if detect_mastering_profile(clip) != "solo" or payload.get("solo_confirmed") is not True:
            raise ValueError("Коррекция доступна только для подтверждённой записи скрипки соло")
        reference = payload.get("reference_hz")
        try:
            hz = None if reference in (None, "", "auto") else float(reference)
        except (TypeError, ValueError) as exc:
            raise ValueError("Некорректная частота строя A4") from exc
        settings = IntonationSettings(
            mode=str(payload.get("mode") or "passages"),
            strength=str(payload.get("strength") or "gentle"),
            reference_hz=hz,
        )
        source = self.library.media_path(clip_id, "original")
        if source is None:
            raise FileNotFoundError("Не найден клип для коррекции интонации")
        revision = source_revision(source)
        context = find_intonation_context(self.project_root, clip) if hz is None else None
        context_signature = [source_revision(context.path), context.start, context.end] if context else None
        signature = hashlib.sha256(
            json.dumps([clip_id, revision, INTONATION_ALGORITHM, asdict(settings), context_signature], sort_keys=True).encode("utf-8")
        ).hexdigest()[:24]
        destination = self.project_root / "output" / "intonation_versions" / f"intonation_{signature}.mp4"

        def task() -> None:
            stored = clip.get("intonation_report") or {}
            if (
                clip.get("intonation_source_revision") == revision
                and source_revision(source) == revision
                and stored.get("algorithm") == INTONATION_ALGORITHM
                and stored.get("settings") == asdict(settings)
                and stored.get("context_signature") == context_signature
                and (stored.get("status") == "no_edits" or self.library.media_path(clip_id, "intonation") is not None)
            ):
                self.jobs.progress("Интонация: открываю сохранённый результат проверки")
                return
            path, report = render_intonation_variant(
                source, destination, settings, self.config.render, self.jobs.progress, context=context,
            )
            report["context_signature"] = context_signature
            self.library.register_intonation_result(clip_id, revision, path, report)
            if path is None:
                self.jobs.progress("Интонация: безопасных поправок нет, оставлен оригинал")
            else:
                self.jobs.progress(f"Интонация: готово для A/B, поправок — {report['applied_count']}")

        return self.jobs.start("intonation", task)

    def _render_creative_version(self, clip_id: str) -> Path:
        clip = self.library.get_clip(clip_id)
        pack = ensure_creative_pack(clip)
        text = normalize_overlay_text(pack.get("text"))
        if not pack.get("enabled") or not text:
            raise ValueError("Сначала выберите вариант текста")
        audio_version = str(clip.get("audio_version") or "original")
        source = self.library.media_path(clip_id, audio_version)
        if source is None:
            raise FileNotFoundError("Исходная версия клипа не найдена")
        signature = creative_signature(pack, audio_version)
        destination = self.project_root / "output" / "creative_versions"
        revision_suffix = f"_{source_revision(source)}" if audio_version == "intonation" else ""
        target = destination / f"{clip_id}_{signature}{revision_suffix}.mp4"
        self.jobs.progress(
            f"Добавляю текст ({str(pack.get('language') or 'ru').upper()}) в итоговый MP4…"
        )
        render_text_overlay(
            source,
            target,
            text,
            self.config.render,
            start_seconds=float(pack.get("start_seconds") or 0.15),
            duration_seconds=float(pack.get("duration_seconds") or 2.35),
            position=str(pack.get("position") or "top"),
        )
        self.library.register_creative_render(
            clip_id, target, signature, audio_version
        )
        return target

    def start_creative_render(self, payload: dict[str, Any]) -> dict[str, Any]:
        clip_id = str(payload.get("clip_id") or "")
        if not clip_id:
            raise ValueError("Не указан clip_id")

        def task() -> None:
            target = self._render_creative_version(clip_id)
            self.jobs.progress(f"Версия с текстом готова: {target.name}")

        return self.jobs.start("creative", task)

    def _ensure_accepted_creative_versions(self) -> None:
        accepted = [
            clip for clip in self.library.snapshot().get("clips", [])
            if clip.get("decision") == "accepted"
        ]
        for clip in accepted:
            pack = ensure_creative_pack(clip)
            if not pack.get("enabled") or not normalize_overlay_text(pack.get("text")):
                continue
            audio_version = str(clip.get("audio_version") or "original")
            expected = creative_signature(pack, audio_version)
            rendered = str(pack.get("render_path") or "").strip()
            if (
                pack.get("render_signature") == expected
                and rendered
                and Path(rendered).is_file()
            ):
                continue
            self._render_creative_version(str(clip["clip_id"]))

    def _ensure_accepted_violin_plus_versions(self) -> None:
        """Create Скрипка+ lazily, only when accepted MP4 files are exported."""
        accepted = [
            clip for clip in self.library.snapshot().get("clips", [])
            if clip.get("decision") == "accepted"
        ]
        for index, clip in enumerate(accepted, start=1):
            clip_id = str(clip["clip_id"])
            selected_audio = str(clip.get("audio_version") or "original")
            if selected_audio in {"mastered", "intonation"} and self.library.media_path(clip_id, selected_audio) is not None:
                continue
            enhanced = self.library.media_path(clip_id, "enhanced")
            if enhanced is None:
                original = self.library.media_path(clip_id, "original")
                if original is None:
                    raise FileNotFoundError(f"Исходный клип не найден: {clip_id}")
                self.jobs.progress(
                    f"Применяю Скрипка+ к итоговому MP4 {index}/{len(accepted)}…"
                )
                enhanced = create_violin_plus(original, self.config.render)
                self.library.register_enhanced_audio(clip_id, enhanced)
            # The downloaded/exported file always uses Скрипка+; changing the
            # selected audio invalidates an older text render over the original.
            self.library.update_clip(clip_id, {"audio_version": "enhanced"})

    def export_accepted(self) -> Path:
        # Rendering a text overlay is intentionally synchronous, but several
        # HTTP clicks must never launch FFmpeg against the same temporary file.
        # The lock also lets a queued second request reuse the first render.
        with self._export_lock:
            self._ensure_accepted_violin_plus_versions()
            self._ensure_accepted_creative_versions()
            accepted = _diversify_feed(self.library.accepted_clips())
            if not accepted:
                raise ValueError("Сначала примите хотя бы один клип")
            export_dir = self.project_root / "output" / "approved_queue"
            export_dir.mkdir(parents=True, exist_ok=True)
            schedule = write_schedule(export_dir, accepted, self.config)
            self.library.set_last_export(schedule)
            return schedule

    def start_export(self) -> dict[str, Any]:
        def task() -> None:
            self.jobs.progress("Готовлю итоговые MP4 и календарь публикаций…")
            schedule = self.export_accepted()
            self.jobs.progress(f"Календарь готов: {schedule}")

        return self.jobs.start("export", task)

    def start_youtube_upload(self) -> dict[str, Any]:
        secrets = self.project_root / "client_secrets.json"
        if not secrets.exists():
            raise FileNotFoundError("Сначала положите client_secrets.json рядом со start.bat")
        accepted = self.library.accepted_clips()
        if not accepted:
            raise ValueError("Сначала примите хотя бы один клип")
        schedule = self.export_accepted()

        def task() -> None:
            try:
                uploaded = upload_youtube_schedule(schedule, secrets, progress=self.jobs.progress)
            finally:
                # The uploader rewrites each successful row immediately. Even if
                # the next video fails, already-created YouTube IDs stay linked
                # to the correct Arco card and can receive statistics.
                if schedule.is_file():
                    with schedule.open("r", encoding="utf-8-sig", newline="") as handle:
                        rows = list(csv.DictReader(handle))
                    for row in rows:
                        video_id = str(row.get("youtube_video_id") or "")
                        clip_id = str(row.get("clip_id") or "")
                        if row.get("platform") != "youtube" or not video_id or not clip_id:
                            continue
                        self.library.register_publication(clip_id, "youtube", {
                            "remote_id": video_id,
                            "remote_url": f"https://youtu.be/{video_id}",
                            "status": str(row.get("status") or "uploaded"),
                            "scheduled_at": str(row.get("scheduled_at") or ""),
                            "published_at": str(row.get("scheduled_at") or ""),
                        })
            self.jobs.progress(f"YouTube: загружено {len(uploaded)} видео")

        return self.jobs.start("youtube", task)

    def configure_integration(self, payload: dict[str, Any]) -> dict[str, Any]:
        platform = str(payload.get("platform") or "").casefold()
        if platform not in {"instagram", "tiktok"}:
            raise ValueError("Выберите Instagram или TikTok")
        save_platform_credentials(self.project_root, platform, payload)

        def task() -> None:
            self.jobs.progress(f"Проверяю подключение {platform.title()}…")
            connected = probe_platform(self.project_root, platform)
            self.jobs.progress(
                f"{platform.title()} подключён: "
                f"{connected.get('account_name') or connected.get('account_id')}"
            )

        return self.jobs.start("connect", task)

    def connect_youtube_account(self) -> dict[str, Any]:
        secrets = self.project_root / "client_secrets.json"
        token = self.project_root / "youtube_token.json"
        if not secrets.is_file():
            raise FileNotFoundError("Сначала положите client_secrets.json рядом со start.bat")

        def task() -> None:
            self.jobs.progress("Готовлю одну безопасную ссылку для входа Google…")
            account = connect_youtube(secrets, token, progress=self.jobs.progress)
            remember_account(
                self.project_root,
                "youtube",
                account_id=account["account_id"],
                account_name=account["account_name"],
            )
            self.jobs.progress(f"YouTube подключён: {account['account_name']}")

        return self.jobs.start("connect", task)

    def connect_tiktok_account(
        self, payload: dict[str, Any], redirect_uri: str
    ) -> dict[str, Any]:
        save_tiktok_client(
            self.project_root,
            client_key=str(payload.get("client_key") or ""),
            client_secret=str(payload.get("client_secret") or ""),
            privacy_level=str(payload.get("privacy_level") or "PUBLIC_TO_EVERYONE"),
        )
        return {
            "authorization_url": begin_tiktok_oauth(self.project_root, redirect_uri),
            "redirect_uri": redirect_uri,
        }

    def complete_tiktok_account(self, query: dict[str, str]) -> dict[str, Any]:
        return complete_tiktok_oauth(
            self.project_root,
            code=str(query.get("code") or ""),
            state=str(query.get("state") or ""),
            error=str(query.get("error") or ""),
            error_description=str(query.get("error_description") or ""),
        )

    def disconnect_integration(self, payload: dict[str, Any]) -> dict[str, Any]:
        platform = str(payload.get("platform") or "").casefold()
        if platform == "youtube":
            (self.project_root / "youtube_token.json").unlink(missing_ok=True)
            return integration_status(self.project_root)["youtube"]
        return disconnect_platform(self.project_root, platform)

    def retry_auto_performer(self) -> dict[str, Any]:
        self._start_auto_profile_discovery(force=True)
        return deepcopy(self._profile_discovery)

    def start_platform_publish(self, payload: dict[str, Any]) -> dict[str, Any]:
        platform = str(payload.get("platform") or "").casefold()
        if platform == "youtube":
            return self.start_youtube_upload()
        if platform not in {"instagram", "tiktok"}:
            raise ValueError("Поддерживаются YouTube, Instagram и TikTok")
        status = integration_status(self.project_root).get(platform) or {}
        if not status.get("connected"):
            raise ValueError(f"Сначала подключите и проверьте {platform.title()} API")
        if not self.library.accepted_clips():
            raise ValueError("Сначала примите хотя бы один клип")
        schedule = self.export_accepted()

        def registered(publication: dict[str, Any]) -> None:
            self.library.register_publication(
                str(publication.get("clip_id") or ""), platform, publication
            )

        def task() -> None:
            publications = publish_schedule_platform(
                self.project_root,
                schedule,
                platform,
                progress=self.jobs.progress,
                callback=registered,
            )
            self.jobs.progress(
                f"{platform.title()}: опубликовано или отправлено в обработку "
                f"{len(publications)} видео"
            )

        return self.jobs.start(platform, task)

    def start_instagram_assistant(self, payload: dict[str, Any]) -> dict[str, Any]:
        clip_id = str(payload.get("clip_id") or "").strip()
        if not clip_id:
            raise ValueError("Не выбран клип для Instagram")
        clip = self.library.get_clip(clip_id)
        if clip.get("decision") != "accepted":
            raise ValueError("Сначала примите этот клип")

        def task() -> None:
            self.jobs.progress("Готовлю выбранный Reel для личного аккаунта Instagram…")
            schedule = self.export_accepted()
            with schedule.open("r", encoding="utf-8-sig", newline="") as handle:
                row = next(
                    (
                        item for item in csv.DictReader(handle)
                        if item.get("clip_id") == clip_id and item.get("platform") == "instagram"
                    ),
                    None,
                )
            if row is None:
                raise RuntimeError("Instagram-строка выбранного клипа не найдена в календаре")
            media = Path(str(row.get("clip_path") or ""))
            caption = build_instagram_caption(
                str(row.get("title") or ""), str(row.get("description") or "")
            )
            prepare_instagram_web_upload(
                self.project_root, media, caption, progress=self.jobs.progress
            )

        return self.jobs.start("instagram_assistant", task)

    def start_tiktok_studio_sync(self) -> dict[str, Any]:
        """Read deep per-video metrics for personal or business TikTok accounts."""

        def task() -> None:
            self.jobs.progress("Открываю TikTok Studio для глубокой статистики…")
            posts = read_tiktok_studio_statistics(
                self.project_root, progress=self.jobs.progress
            )
            matches = match_tiktok_posts_to_clips(
                posts, self.library.snapshot().get("clips") or []
            )
            for match in matches:
                post = dict(match["post"])
                post_id = str(post.get("post_id") or "")
                clip_id = str(match["clip_id"])
                self.library.register_publication(clip_id, "tiktok", {
                    "remote_id": post_id,
                    "post_id": post_id,
                    "remote_url": str(post.get("remote_url") or ""),
                    "status": "published",
                    "published_at": str(post.get("published_date") or ""),
                })
                self.library.update_platform_statistics(clip_id, "tiktok", post)
            self._last_stats_sync = datetime.now().isoformat(timespec="seconds")
            unmatched = len(posts) - len(matches)
            self.jobs.progress(
                f"TikTok Studio: обновлено {len(matches)} карточек"
                + (f"; {unmatched} старых публикаций не привязаны автоматически" if unmatched else "")
            )

        return self.jobs.start("tiktok_studio", task)

    def start_statistics_sync(self) -> dict[str, Any]:
        statuses = integration_status(self.project_root)

        def task() -> None:
            updated = 0
            errors: list[str] = []
            youtube_publications = self.library.publications_for_platform("youtube")
            if statuses["youtube"].get("connected") and youtube_publications:
                try:
                    stats = fetch_youtube_statistics(
                        self.project_root / "client_secrets.json",
                        self.project_root / "youtube_token.json",
                        [str(item.get("remote_id") or "") for item in youtube_publications],
                    )
                    for publication in youtube_publications:
                        remote_id = str(publication.get("remote_id") or "")
                        if remote_id in stats:
                            self.library.update_platform_statistics(
                                str(publication["clip_id"]), "youtube", stats[remote_id]
                            )
                            updated += 1
                except Exception as exc:
                    errors.append(f"YouTube: {exc}")
            instagram_publications = self.library.publications_for_platform("instagram")
            if statuses["instagram"].get("connected") and instagram_publications:
                try:
                    stats = fetch_instagram_statistics(
                        self.project_root,
                        [str(item.get("remote_id") or "") for item in instagram_publications],
                    )
                    for publication in instagram_publications:
                        remote_id = str(publication.get("remote_id") or "")
                        if remote_id in stats:
                            self.library.update_platform_statistics(
                                str(publication["clip_id"]), "instagram", stats[remote_id]
                            )
                            updated += 1
                except Exception as exc:
                    errors.append(f"Instagram: {exc}")
            tiktok_publications = self.library.publications_for_platform("tiktok")
            if statuses["tiktok"].get("connected") and tiktok_publications:
                try:
                    stats, resolved = fetch_tiktok_statistics(
                        self.project_root, tiktok_publications
                    )
                    for publication in tiktok_publications:
                        clip_id = str(publication["clip_id"])
                        post_id = resolved.get(clip_id) or str(publication.get("post_id") or "")
                        if post_id in stats:
                            self.library.update_platform_statistics(
                                clip_id,
                                "tiktok",
                                stats[post_id],
                                publication_changes={
                                    "remote_id": post_id,
                                    "post_id": post_id,
                                    "status": "published",
                                    "remote_url": stats[post_id].get("remote_url"),
                                },
                            )
                            updated += 1
                except Exception as exc:
                    errors.append(f"TikTok: {exc}")
            self._last_stats_sync = datetime.now().isoformat(timespec="seconds")
            self.jobs.progress(f"Статистика обновлена для {updated} публикаций")
            for error in errors:
                self.jobs.progress(f"Не удалось обновить {error}")

        return self.jobs.start("stats", task)


class DashboardHandler(BaseHTTPRequestHandler):
    dashboard: Dashboard
    server_version = "ShortsFactory/0.2"
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _json(self, payload: Any, status: int = 200) -> None:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(encoded)

    def _html(self, title: str, message: str, status: int = 200) -> None:
        encoded = (
            "<!doctype html><html lang='ru'><meta charset='utf-8'>"
            f"<title>{html.escape(title)}</title>"
            "<style>body{font:18px system-ui;background:#f3efe7;color:#11100f;"
            "display:grid;place-items:center;min-height:100vh;margin:0}main{max-width:620px;"
            "padding:44px;background:#fbf8f2;border:1px solid #d9cfbf}h1{font-family:Georgia,serif}"
            "</style><main>"
            f"<h1>{html.escape(title)}</h1><p>{html.escape(message)}</p>"
            "<p>Это окно можно закрыть и вернуться в Arco.</p></main></html>"
        ).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(encoded)

    def _body(self) -> dict[str, Any]:
        length = min(int(self.headers.get("Content-Length", "0") or 0), 1_000_000)
        if not length:
            return {}
        decoded = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(decoded, dict):
            raise ValueError("JSON-запрос должен быть объектом")
        return decoded

    def _static(self, relative: str) -> None:
        allowed = {
            "": "index.html",
            "/": "index.html",
            "/index.html": "index.html",
            "/app.js": "app.js",
            "/styles.css": "styles.css",
        }
        filename = allowed.get(relative)
        if not filename:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        path = self.dashboard.web_root / filename
        if not path.exists():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        content = path.read_bytes()
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if content_type.startswith("text/") or content_type == "application/javascript":
            content_type += "; charset=utf-8"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(content)

    def _thumbnail(self, video_id: str) -> None:
        if not re.fullmatch(r"local-[a-f0-9]{12}", video_id):
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        path = self.dashboard.project_root / "state" / "thumbnails" / f"{video_id}.jpg"
        if not path.exists():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        content = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "private, max-age=86400")
        self.end_headers()
        self.wfile.write(content)

    def _performer_face(self, filename: str) -> None:
        clean = Path(unquote(filename)).name
        if clean != unquote(filename) or not re.fullmatch(r"[A-Za-z0-9_.-]+", clean):
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        path = self.dashboard.project_root / "state" / "performer_references" / clean
        if not path.is_file() or path.suffix.casefold() not in {".jpg", ".jpeg", ".png", ".webp"}:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        content = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "image/jpeg")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "private, max-age=86400")
        self.end_headers()
        self.wfile.write(content)

    def _upload(self) -> dict[str, Any]:
        raw_name = unquote(self.headers.get("X-Filename", "video.mp4"))
        filename = Path(raw_name).name
        extension = Path(filename).suffix.lower()
        if extension not in {".mp4", ".mov", ".mkv", ".webm", ".m4v"}:
            raise ValueError("Поддерживаются MP4, MOV, MKV, WEBM и M4V")
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            raise ValueError("Получен пустой видеофайл")
        import_dir = self.dashboard.project_root / "imports"
        import_dir.mkdir(parents=True, exist_ok=True)
        target = import_dir / filename
        suffix = 2
        while target.exists():
            target = import_dir / f"{Path(filename).stem}_{suffix}{extension}"
            suffix += 1
        remaining = length
        try:
            with target.open("wb") as handle:
                while remaining > 0:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    handle.write(chunk)
                    remaining -= len(chunk)
            if remaining:
                raise ValueError("Загрузка видео оборвалась")
            return self.dashboard.register_local_upload(target)
        except Exception:
            if target.exists():
                target.unlink()
            raise

    def _reference_upload(self) -> dict[str, Any]:
        raw_name = unquote(self.headers.get("X-Filename", "portrait.jpg"))
        filename = Path(raw_name).name
        extension = Path(filename).suffix.lower()
        if extension not in {".jpg", ".jpeg", ".png", ".webp"}:
            raise ValueError("Для эталона подходят JPG, PNG и WEBP")
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0 or length > 20 * 1024 * 1024:
            raise ValueError("Фотография должна быть не больше 20 МБ")
        reference_dir = self.dashboard.project_root / "state" / "performer_references"
        reference_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha1(f"{filename}|{datetime.now().isoformat()}".encode("utf-8")).hexdigest()[:10]
        target = reference_dir / f"reference_{digest}{extension}"
        remaining = length
        try:
            with target.open("wb") as handle:
                while remaining > 0:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    handle.write(chunk)
                    remaining -= len(chunk)
            if remaining:
                raise ValueError("Загрузка фотографии оборвалась")
            return add_reference_image(
                self.dashboard.project_root,
                target,
            )
        except Exception:
            target.unlink(missing_ok=True)
            raise

    def _media(
        self, clip_id: str, head_only: bool = False, audio_version: str = "selected"
    ) -> None:
        path = self.dashboard.library.media_path(clip_id, audio_version)
        if not path:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        size = path.stat().st_size
        start, end = 0, size - 1
        partial = False
        range_header = self.headers.get("Range", "")
        match = re.match(r"bytes=(\d*)-(\d*)", range_header)
        if match:
            partial = True
            if match.group(1):
                start = int(match.group(1))
            if match.group(2):
                end = min(end, int(match.group(2)))
            if not match.group(1) and match.group(2):
                suffix = int(match.group(2))
                start = max(0, size - suffix)
                end = size - 1
        if start > end or start >= size:
            self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            return
        length = end - start + 1
        self.send_response(HTTPStatus.PARTIAL_CONTENT if partial else HTTPStatus.OK)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if partial:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Cache-Control", "private, max-age=3600")
        self.end_headers()
        if head_only:
            return
        with path.open("rb") as handle:
            handle.seek(start)
            remaining = length
            while remaining > 0:
                chunk = handle.read(min(1024 * 256, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    # Browsers routinely cancel old range requests when a card
                    # rerenders or its audio/text version changes. That is not a
                    # server error and must not create a second JSON response on
                    # an already closed media socket.
                    return
                remaining -= len(chunk)

    def do_HEAD(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path.startswith("/media/"):
            version = (parse_qs(parsed.query).get("audio") or ["selected"])[0]
            self._media(
                parsed.path.removeprefix("/media/"), head_only=True,
                audio_version=version,
            )
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/oauth/tiktok/callback":
                query = {
                    key: values[0] if values else ""
                    for key, values in parse_qs(parsed.query).items()
                }
                try:
                    status = self.dashboard.complete_tiktok_account(query)
                    account = status.get("account_name") or status.get("account_id") or "TikTok"
                    self._html("TikTok подключён", f"Arco подключён к аккаунту {account}.")
                except Exception as exc:
                    self._html("TikTok не подключён", str(exc), HTTPStatus.CONFLICT)
            elif parsed.path == "/api/state":
                self._json(self.dashboard.state())
            elif parsed.path == "/api/health":
                self._json({"ok": True})
            elif parsed.path.startswith("/media/"):
                version = (parse_qs(parsed.query).get("audio") or ["selected"])[0]
                self._media(parsed.path.removeprefix("/media/"), audio_version=version)
            elif parsed.path.startswith("/thumbnail/"):
                self._thumbnail(parsed.path.removeprefix("/thumbnail/"))
            elif parsed.path.startswith("/performer-face/"):
                self._performer_face(parsed.path.removeprefix("/performer-face/"))
            else:
                self._static(parsed.path)
        except Exception as exc:
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/upload":
                self._json(self._upload())
                return
            if parsed.path == "/api/performer-reference":
                self._json(self._reference_upload())
                return
            payload = self._body()
            if parsed.path == "/api/search":
                result = self.dashboard.start_search(payload)
            elif parsed.path == "/api/add-youtube-url":
                result = self.dashboard.register_youtube_url(payload)
            elif parsed.path == "/api/process":
                result = self.dashboard.start_processing(payload)
            elif parsed.path == "/api/clip":
                result = self.dashboard.update_clip(payload)
            elif parsed.path == "/api/delete-clip":
                result = self.dashboard.delete_clip(payload)
            elif parsed.path == "/api/create-experiment":
                result = self.dashboard.create_experiment(payload)
            elif parsed.path == "/api/clear-performer-reference":
                result = self.dashboard.clear_performer_reference()
            elif parsed.path == "/api/auto-performer-reference":
                result = self.dashboard.retry_auto_performer()
            elif parsed.path == "/api/trim-clip":
                result = self.dashboard.start_trim_clip(payload)
            elif parsed.path == "/api/enhance-audio":
                result = self.dashboard.enhance_clip_audio(payload)
            elif parsed.path == "/api/master-audio":
                result = self.dashboard.start_professional_master(payload)
            elif parsed.path == "/api/intonation":
                result = self.dashboard.start_intonation(payload)
            elif parsed.path == "/api/render-creative":
                result = self.dashboard.start_creative_render(payload)
            elif parsed.path == "/api/export":
                result = self.dashboard.start_export()
            elif parsed.path == "/api/upload-youtube":
                result = self.dashboard.start_youtube_upload()
            elif parsed.path == "/api/integrations/configure":
                result = self.dashboard.configure_integration(payload)
            elif parsed.path == "/api/integrations/connect-youtube":
                result = self.dashboard.connect_youtube_account()
            elif parsed.path == "/api/integrations/connect-tiktok":
                port = int(self.server.server_address[1])
                redirect_uri = f"http://127.0.0.1:{port}/oauth/tiktok/callback"
                result = self.dashboard.connect_tiktok_account(payload, redirect_uri)
            elif parsed.path == "/api/integrations/disconnect":
                result = self.dashboard.disconnect_integration(payload)
            elif parsed.path == "/api/publish-platform":
                result = self.dashboard.start_platform_publish(payload)
            elif parsed.path == "/api/instagram-assistant":
                result = self.dashboard.start_instagram_assistant(payload)
            elif parsed.path == "/api/tiktok-studio-sync":
                result = self.dashboard.start_tiktok_studio_sync()
            elif parsed.path == "/api/sync-statistics":
                result = self.dashboard.start_statistics_sync()
            else:
                self._json({"error": "Неизвестный API-маршрут"}, 404)
                return
            self._json(result)
        except (ValueError, KeyError, FileNotFoundError, RuntimeError) as exc:
            self._json({"error": str(exc)}, 409)
        except Exception as exc:
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)


def create_server(project_root: Path, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    dashboard = Dashboard(project_root)
    handler = type("BoundDashboardHandler", (DashboardHandler,), {"dashboard": dashboard})
    last_error: OSError | None = None
    for candidate in range(port, port + 20):
        try:
            server = ThreadingHTTPServer((host, candidate), handler)
            server.daemon_threads = True
            return server
        except OSError as exc:
            last_error = exc
    raise RuntimeError(f"Не удалось открыть локальный адрес: {last_error}")


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    port = int(os.environ.get("SHORTS_FACTORY_PORT", "8765"))
    server_lock = _acquire_server_lock(project_root)
    if server_lock is None:
        url = f"http://127.0.0.1:{port}/"
        print("Arco уже запущен. Открываю существующий локальный сайт.")
        if os.environ.get("SHORTS_FACTORY_NO_BROWSER") != "1":
            webbrowser.open(url)
        return
    server = create_server(project_root, port=port)
    host, port = server.server_address[:2]
    url = f"http://{host}:{port}/"
    print(f"Shorts Factory: {url}")
    print("Закройте это окно, чтобы остановить локальный сайт.")
    if os.environ.get("SHORTS_FACTORY_NO_BROWSER") != "1":
        threading.Timer(0.45, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        server_lock.close()


if __name__ == "__main__":
    main()
