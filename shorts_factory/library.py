from __future__ import annotations

import hashlib
import json
import math
import shutil
import threading
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

from .creative import (
    creative_pack_for_clip,
    creative_signature,
    ensure_creative_pack,
    normalize_overlay_text,
    selected_variant,
)
from .pipeline import PipelineResult
from .intonation_media import source_revision
from .render import suggest_text_position
from .source_ids import source_keys, youtube_id_from_url


def _existing_media(raw_path: Any) -> Path | None:
    text = str(raw_path or "").strip()
    if not text:
        return None
    path = Path(text)
    return path if path.is_file() else None


def _original_media(clip: dict[str, Any]) -> Path | None:
    return _existing_media(clip.get("trimmed_path")) or _existing_media(clip.get("path"))


def _intonation_media(clip: dict[str, Any]) -> Path | None:
    revision = clip.get("intonation_source_revision")
    if not revision or revision != source_revision(_original_media(clip)):
        return None
    return _existing_media(clip.get("intonation_path"))


def _reset_intonation(clip: dict[str, Any]) -> None:
    for key in ("intonation_path", "intonation_report", "intonation_source_revision"):
        clip.pop(key, None)
    if clip.get("audio_version") == "intonation":
        clip["audio_version"] = "original"


class LibraryStore:
    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root.resolve()
        self.state_dir = self.project_root / "state"
        self.state_path = self.state_dir / "library.json"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._data = self._load()
        self._migrate_overlay_positions()

    def _migrate_overlay_positions(self) -> None:
        """Inspect each old clip once so live preview avoids the opening face."""
        changed = False
        for clip in self._data.get("clips", []):
            if clip.get("overlay_position") in {"top", "bottom"}:
                continue
            media = _existing_media(clip.get("path"))
            clip["overlay_position"] = (
                suggest_text_position(media) if media is not None else "top"
            )
            changed = True
        if changed:
            self._save()

    def _default(self) -> dict[str, Any]:
        return {
            "version": 3,
            "search_results": [],
            "clips": [],
            "runs": [],
            "last_export": "",
        }

    def _load(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return self._default()
        try:
            loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return self._default()
        base = self._default()
        if isinstance(loaded, dict):
            base.update(loaded)
        return base

    def _save(self) -> None:
        temporary = self.state_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(self._data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.state_path)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            data = deepcopy(self._data)
        processed = self.processed_video_ids()
        processed_sources = self.processed_source_urls()
        for result in data["search_results"]:
            result["processed"] = (
                result.get("video_id") in processed
                or str(result.get("url") or "") in processed_sources
            )
        counts = {"pending": 0, "accepted": 0, "rejected": 0}
        for clip in data["clips"]:
            clip["creative"] = ensure_creative_pack(clip)
            clip["publications"] = deepcopy(clip.get("publications") or {})
            decision = clip.get("decision", "pending")
            counts[decision] = counts.get(decision, 0) + 1
        data["stats"] = {
            "found": len(data["search_results"]),
            "clips": len(data["clips"]),
            **counts,
        }
        return data

    def processed_video_ids(self) -> set[str]:
        with self._lock:
            return {
                youtube_id_from_url(str(clip.get("source_url") or clip.get("source") or ""))
                for clip in self._data["clips"]
                if youtube_id_from_url(str(clip.get("source_url") or clip.get("source") or ""))
            }

    def processed_source_urls(self) -> set[str]:
        with self._lock:
            return {
                str(clip.get("source_url") or clip.get("source") or "")
                for clip in self._data["clips"]
                if str(clip.get("source_url") or clip.get("source") or "")
            }

    def existing_clip_ranges(self) -> dict[str, list[tuple[float, float]]]:
        """Return every previously generated source interval under stable aliases."""
        ranges: dict[str, list[tuple[float, float]]] = {}
        with self._lock:
            clips = deepcopy(self._data["clips"])
        for clip in clips:
            try:
                start = float(clip.get("start"))
                end = float(clip.get("end"))
            except (TypeError, ValueError):
                continue
            if end <= start:
                continue
            aliases: set[str] = set()
            aliases.update(source_keys(str(clip.get("source") or "")))
            aliases.update(source_keys(str(clip.get("source_url") or "")))
            for key in aliases:
                ranges.setdefault(key, []).append((start, end))
        return ranges

    def existing_audio_fingerprints(self) -> list[list[float]]:
        """Return stored musical fingerprints for cross-upload deduplication."""
        with self._lock:
            clips = deepcopy(self._data["clips"])
        fingerprints: list[list[float]] = []
        for clip in clips:
            raw = clip.get("audio_fingerprint")
            if not isinstance(raw, list) or len(raw) < 16:
                continue
            try:
                fingerprints.append([float(value) for value in raw])
            except (TypeError, ValueError):
                continue
        return fingerprints

    def save_search_results(self, results: list[dict]) -> None:
        with self._lock:
            previous = {item.get("video_id"): item for item in self._data["search_results"]}
            merged: list[dict] = []
            for result in results:
                old = previous.get(result.get("video_id"), {})
                merged.append({**old, **result, "last_seen": datetime.now().isoformat(timespec="seconds")})
            # A new search expands the library. Older discoveries remain even
            # when YouTube returns a different page of results next time.
            current_ids = {new.get("video_id") for new in merged}
            retained_items = [
                item for item in self._data["search_results"]
                if item.get("video_id") not in current_ids
            ]
            self._data["search_results"] = [*merged, *retained_items]
            self._save()

    def add_search_result(self, result: dict) -> None:
        with self._lock:
            video_id = result.get("video_id")
            existing = [item for item in self._data["search_results"] if item.get("video_id") != video_id]
            self._data["search_results"] = [result, *existing]
            self._save()

    def search_results_by_ids(self, video_ids: list[str]) -> list[dict]:
        wanted = set(video_ids)
        with self._lock:
            return [deepcopy(item) for item in self._data["search_results"] if item.get("video_id") in wanted]

    def add_pipeline_result(self, result: PipelineResult) -> list[dict]:
        added: list[dict] = []
        with self._lock:
            existing = {item.get("clip_id") for item in self._data["clips"]}
            for clip in result.clips:
                seed = f"{clip.get('path')}|{clip.get('start')}|{clip.get('source_url')}"
                clip_id = hashlib.sha1(seed.encode("utf-8")).hexdigest()[:16]
                if clip_id in existing:
                    continue
                source_title = str(clip.get("source_title") or "Музыкальный момент")
                record = {
                    **clip,
                    "clip_id": clip_id,
                    "decision": "pending",
                    "trimmed_path": "",
                    "mastered_path": "",
                    "mastering_profile": "auto",
                    "mastered_profile": "",
                    "publications": {},
                    "title": f"{source_title} — яркий момент 🎻 #shorts"[:100],
                    "description": "Выразительный фрагмент исполнения.\n\n#violin #classicalmusic #скрипка #shorts",
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                }
                record["overlay_position"] = suggest_text_position(Path(record["path"]))
                record["creative"] = creative_pack_for_clip(record)
                self._data["clips"].append(record)
                existing.add(clip_id)
                added.append(deepcopy(record))
            self._data["runs"].append(
                {
                    "run_dir": str(result.run_dir),
                    "report_path": str(result.report_path),
                    "schedule_path": str(result.schedule_path),
                    "clip_ids": [item["clip_id"] for item in added],
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                    "errors": result.errors,
                }
            )
            self._save()
        return added

    def update_clip(self, clip_id: str, changes: dict[str, Any]) -> dict[str, Any]:
        allowed = {
            "decision", "title", "description", "audio_version",
            "mastering_profile",
            "creative_language", "creative_variant_id", "creative_text",
            "creative_enabled", "creative_start_seconds", "creative_duration_seconds",
            "analytics",
        }
        with self._lock:
            for clip in self._data["clips"]:
                if clip.get("clip_id") != clip_id:
                    continue
                if changes.get("audio_version") == "intonation" and _intonation_media(clip) is None:
                    raise ValueError("Проверенная версия с коррекцией интонации не готова")
                creative_before = ensure_creative_pack(clip)
                signature_before = creative_signature(
                    creative_before, str(clip.get("audio_version") or "original")
                )
                for key, value in changes.items():
                    if key in allowed and not key.startswith("creative_"):
                        clip[key] = (
                            self._normalize_analytics(value)
                            if key == "analytics" else value
                        )
                if clip.get("decision") not in {"pending", "accepted", "rejected"}:
                    clip["decision"] = "pending"
                if clip.get("audio_version") not in {"original", "enhanced", "mastered", "intonation"}:
                    clip["audio_version"] = "original"
                profile = str(clip.get("mastering_profile") or "auto")
                if profile not in {"auto", "solo", "piano", "orchestra"}:
                    profile = "auto"
                if "mastering_profile" in changes and profile != str(
                    clip.get("mastered_profile") or ""
                ):
                    old_master = _existing_media(clip.get("mastered_path"))
                    if old_master is not None:
                        try:
                            old_master.resolve().relative_to(self.project_root)
                        except ValueError:
                            pass
                        else:
                            old_master.unlink(missing_ok=True)
                    clip["mastered_path"] = ""
                    clip["mastered_profile"] = ""
                    if clip.get("audio_version") == "mastered":
                        clip["audio_version"] = "original"
                clip["mastering_profile"] = profile
                pack = ensure_creative_pack(clip)
                language = str(changes.get("creative_language") or pack.get("language") or "ru")
                if language not in {"ru", "en", "it"}:
                    language = "ru"
                if language != pack.get("language"):
                    previous_id = str(pack.get("selected_id") or "none")
                    previous_enabled = bool(pack.get("enabled"))
                    previous_text = normalize_overlay_text(pack.get("text"))
                    pack = creative_pack_for_clip(clip, language)
                    if previous_id in {item.get("id") for item in pack["variants"]}:
                        pack["selected_id"] = previous_id
                        variant = selected_variant(pack)
                        pack["text"] = (
                            previous_text if previous_id == "custom"
                            else str((variant or {}).get("text") or "")
                        )
                        pack["estimated_hook_lift"] = int(
                            (variant or {}).get("estimated_hook_lift") or 0
                        )
                        pack["enabled"] = previous_enabled and previous_id != "none"
                if "creative_variant_id" in changes:
                    selected_id = str(changes.get("creative_variant_id") or "none")
                    valid_ids = {str(item.get("id")) for item in pack.get("variants") or []}
                    if selected_id not in valid_ids:
                        selected_id = "none"
                    pack["selected_id"] = selected_id
                    variant = selected_variant(pack) or {}
                    if selected_id != "custom":
                        pack["text"] = normalize_overlay_text(variant.get("text"))
                    pack["estimated_hook_lift"] = int(
                        variant.get("estimated_hook_lift") or 0
                    )
                    pack["enabled"] = selected_id != "none"
                if "creative_text" in changes:
                    pack["text"] = normalize_overlay_text(changes.get("creative_text"))
                    pack["selected_id"] = "custom" if pack["text"] else "none"
                    pack["enabled"] = bool(pack["text"])
                    pack["estimated_hook_lift"] = 5 if pack["text"] else 0
                if "creative_enabled" in changes:
                    pack["enabled"] = bool(changes.get("creative_enabled")) and bool(
                        normalize_overlay_text(pack.get("text"))
                    )
                if "creative_start_seconds" in changes:
                    pack["start_seconds"] = min(
                        1.0, max(0.0, float(changes["creative_start_seconds"]))
                    )
                if "creative_duration_seconds" in changes:
                    pack["duration_seconds"] = min(
                        4.0, max(1.2, float(changes["creative_duration_seconds"]))
                    )
                signature_after = creative_signature(
                    pack, str(clip.get("audio_version") or "original")
                )
                if signature_after != signature_before:
                    pack["render_path"] = ""
                    pack["render_signature"] = ""
                    pack["render_audio_version"] = ""
                clip["creative"] = pack
                self._save()
                return deepcopy(clip)
        raise KeyError(f"Клип не найден: {clip_id}")

    @staticmethod
    def _normalize_analytics(raw: Any) -> dict[str, Any]:
        data = raw if isinstance(raw, dict) else {}
        platform = str(data.get("platform") or "youtube").casefold()
        if platform not in {"youtube", "instagram", "tiktok", "facebook"}:
            platform = "youtube"

        def number(key: str, maximum: float = 1_000_000_000.0) -> float:
            try:
                return round(min(maximum, max(0.0, float(data.get(key) or 0.0))), 3)
            except (TypeError, ValueError):
                return 0.0

        return {
            "platform": platform,
            "views": int(number("views")),
            "likes": int(number("likes")),
            "comments": int(number("comments")),
            "shares": int(number("shares")),
            "saves": int(number("saves")),
            "follows": int(number("follows")),
            "average_watch_seconds": number("average_watch_seconds", 3600.0),
            "completion_rate": number("completion_rate", 100.0),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }

    def scoring_profile(self) -> dict[str, Any]:
        """Learn restrained factor multipliers from the performer's own results."""
        factor_keys = (
            "first_second", "hook", "retention",
            "visual_focus", "payoff", "loop",
        )
        samples: list[tuple[dict[str, float], float]] = []
        with self._lock:
            clips = deepcopy(self._data["clips"])
        raw_rows: list[dict[str, Any]] = []
        for clip in clips:
            analytics = clip.get("analytics") or {}
            social = clip.get("social") or {}
            factors = social.get("factors") or {}
            views = float(analytics.get("views") or 0.0)
            if views <= 0 or not all(key in factors for key in factor_keys):
                continue
            duration = max(1.0, float(clip.get("end", 0.0)) - float(clip.get("start", 0.0)))
            completion = float(analytics.get("completion_rate") or 0.0) / 100.0
            watch = float(analytics.get("average_watch_seconds") or 0.0) / duration
            retention = max(completion, min(1.5, watch))
            weighted_actions = (
                float(analytics.get("likes") or 0.0)
                + 1.5 * float(analytics.get("comments") or 0.0)
                + 3.0 * float(analytics.get("shares") or 0.0)
                + 3.0 * float(analytics.get("saves") or 0.0)
                + 4.0 * float(analytics.get("follows") or 0.0)
            )
            raw_rows.append({
                "factors": {key: float(factors[key]) / 100.0 for key in factor_keys},
                "retention": retention,
                "engagement": weighted_actions / views,
                "views_log": math.log1p(views),
            })
        if len(raw_rows) >= 3:
            for metric in ("engagement", "views_log"):
                values = [float(row[metric]) for row in raw_rows]
                low, high = min(values), max(values)
                for row, value in zip(raw_rows, values):
                    row[f"{metric}_norm"] = (
                        (value - low) / (high - low) if high - low > 1e-9 else 0.5
                    )
            for row in raw_rows:
                outcome = (
                    0.58 * min(1.0, float(row["retention"]))
                    + 0.30 * float(row["engagement_norm"])
                    + 0.12 * float(row["views_log_norm"])
                )
                samples.append((row["factors"], outcome))
        multipliers = {key: 1.0 for key in factor_keys}
        correlations = {key: 0.0 for key in factor_keys}
        if len(samples) >= 3:
            import numpy as np

            outcomes = np.asarray([outcome for _, outcome in samples], dtype=np.float64)
            for key in factor_keys:
                values = np.asarray([factors[key] for factors, _ in samples], dtype=np.float64)
                if float(np.std(values)) < 1e-6 or float(np.std(outcomes)) < 1e-6:
                    continue
                correlation = float(np.corrcoef(values, outcomes)[0, 1])
                if not np.isfinite(correlation):
                    continue
                correlations[key] = round(correlation, 3)
                # Real analytics should calibrate the editorial model, not
                # completely overturn it after three unusually lucky posts.
                multipliers[key] = round(float(np.clip(1.0 + 0.18 * correlation, 0.82, 1.18)), 3)
        return {
            "active": len(samples) >= 3,
            "sample_size": len(samples),
            "minimum_samples": 3,
            "factor_multipliers": multipliers,
            "correlations": correlations,
            "message": (
                f"Модель откалибрована по {len(samples)} опубликованным клипам"
                if len(samples) >= 3
                else f"Добавьте статистику ещё для {max(0, 3 - len(samples))} клипов"
            ),
        }

    def create_experiment_variant(self, clip_id: str) -> dict[str, Any]:
        """Create an independent B version for a text/no-text retention test."""
        parent = self.get_clip(clip_id)
        with self._lock:
            existing = next(
                (
                    deepcopy(item) for item in self._data["clips"]
                    if item.get("experiment_parent") == clip_id
                ),
                None,
            )
        if existing is not None:
            existing["creative"] = ensure_creative_pack(existing)
            return existing
        source = self.base_media_path(clip_id)
        if source is None:
            raise FileNotFoundError("Исходный MP4 для варианта B не найден")
        destination = self.project_root / "output" / "experiments"
        destination.mkdir(parents=True, exist_ok=True)
        target = destination / f"{clip_id}_variant_b.mp4"
        if not target.is_file():
            shutil.copy2(source, target)
        seed = f"{target.resolve()}|variant-b|{clip_id}"
        variant_id = hashlib.sha1(seed.encode("utf-8")).hexdigest()[:16]
        record = deepcopy(parent)
        _reset_intonation(record)
        record.update({
            "clip_id": variant_id,
            "path": str(target.resolve()),
            "trimmed_path": "",
            "enhanced_path": "",
            "mastered_path": "",
            "mastered_profile": "",
            "audio_version": "original",
            "decision": "pending",
            "experiment_parent": clip_id,
            "experiment_label": "B",
            "analytics": {},
            "publications": {},
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "title": (str(parent.get("title") or "Клип") + " · вариант B")[:100],
        })
        pack = creative_pack_for_clip(record, str((parent.get("creative") or {}).get("language") or "ru"))
        parent_pack = ensure_creative_pack(parent)
        if parent_pack.get("enabled"):
            pack["selected_id"] = "none"
            pack["enabled"] = False
            pack["text"] = ""
        else:
            recommended = next(
                (item for item in pack.get("variants") or [] if item.get("recommended") and item.get("id") != "none"),
                next((item for item in pack.get("variants") or [] if item.get("id") != "none"), {}),
            )
            pack["selected_id"] = str(recommended.get("id") or "none")
            pack["enabled"] = pack["selected_id"] != "none"
            pack["text"] = str(recommended.get("text") or "")
        record["creative"] = pack
        with self._lock:
            self._data["clips"].append(record)
            self._save()
        return deepcopy(record)

    def delete_clip(self, clip_id: str) -> dict[str, Any]:
        """Permanently remove one generated clip and its optional audio version."""
        with self._lock:
            record = next(
                (deepcopy(item) for item in self._data["clips"] if item.get("clip_id") == clip_id),
                None,
            )
        if record is None:
            raise KeyError(f"Клип не найден: {clip_id}")

        deleted_paths: list[str] = []
        media_paths: set[Path] = set()
        creative = ensure_creative_pack(record)
        for key in ("path", "trimmed_path", "enhanced_path", "mastered_path", "intonation_path"):
            raw = str(record.get(key) or "").strip()
            if not raw:
                continue
            candidate = Path(raw).resolve()
            try:
                candidate.relative_to(self.project_root)
            except ValueError:
                # Never delete arbitrary files outside the Arco project.
                continue
            media_paths.add(candidate)
        creative_render = str(creative.get("render_path") or "").strip()
        if creative_render:
            candidate = Path(creative_render).resolve()
            try:
                candidate.relative_to(self.project_root)
            except ValueError:
                pass
            else:
                media_paths.add(candidate)
        for media in media_paths:
            if media.is_file():
                media.unlink()
                deleted_paths.append(str(media))

        with self._lock:
            self._data["clips"] = [
                item for item in self._data["clips"] if item.get("clip_id") != clip_id
            ]
            for run in self._data["runs"]:
                run["clip_ids"] = [
                    item for item in run.get("clip_ids", []) if item != clip_id
                ]
            self._save()
        return {"clip_id": clip_id, "deleted_paths": deleted_paths}

    def accepted_clips(self) -> list[dict]:
        with self._lock:
            accepted = [
                deepcopy(item) for item in self._data["clips"]
                if item.get("decision") == "accepted"
            ]
        for clip in accepted:
            enhanced = _existing_media(clip.get("enhanced_path"))
            mastered = _existing_media(clip.get("mastered_path"))
            intonation = _intonation_media(clip) if clip.get("audio_version") == "intonation" else None
            if intonation is not None:
                clip["path"] = str(intonation.resolve())
            elif clip.get("audio_version") == "enhanced" and enhanced is not None:
                clip["path"] = str(enhanced.resolve())
            elif clip.get("audio_version") == "mastered" and mastered is not None:
                clip["path"] = str(mastered.resolve())
            else:
                if clip.get("audio_version") == "intonation":
                    clip["audio_version"] = "original"
                trimmed = _existing_media(clip.get("trimmed_path"))
                if trimmed is not None:
                    clip["path"] = str(trimmed.resolve())
            pack = ensure_creative_pack(clip)
            expected_signature = creative_signature(
                pack, str(clip.get("audio_version") or "original")
            )
            rendered = _existing_media(pack.get("render_path"))
            if (
                pack.get("enabled")
                and normalize_overlay_text(pack.get("text"))
                and pack.get("render_signature") == expected_signature
                and rendered is not None
            ):
                clip["path"] = str(rendered.resolve())
            clip["creative"] = pack
        return accepted

    def get_clip(self, clip_id: str) -> dict[str, Any]:
        with self._lock:
            for clip in self._data["clips"]:
                if clip.get("clip_id") == clip_id:
                    record = deepcopy(clip)
                    record["creative"] = ensure_creative_pack(record)
                    return record
        raise KeyError(f"Клип не найден: {clip_id}")

    def register_creative_render(
        self,
        clip_id: str,
        path: Path,
        signature: str,
        audio_version: str,
    ) -> dict[str, Any]:
        if not path.is_file():
            raise FileNotFoundError(f"Версия с текстом не создана: {path}")
        with self._lock:
            for clip in self._data["clips"]:
                if clip.get("clip_id") != clip_id:
                    continue
                pack = ensure_creative_pack(clip)
                pack["render_path"] = str(path.resolve())
                pack["render_signature"] = str(signature)
                pack["render_audio_version"] = str(audio_version)
                clip["creative"] = pack
                self._save()
                return deepcopy(clip)
        raise KeyError(f"Клип не найден: {clip_id}")

    def register_enhanced_audio(self, clip_id: str, path: Path) -> dict[str, Any]:
        if not path.is_file():
            raise FileNotFoundError(f"Аудиоверсия не создана: {path}")
        with self._lock:
            for clip in self._data["clips"]:
                if clip.get("clip_id") != clip_id:
                    continue
                clip["enhanced_path"] = str(path.resolve())
                self._save()
                return deepcopy(clip)
        raise KeyError(f"Клип не найден: {clip_id}")

    def register_intonation_result(
        self, clip_id: str, revision: str, path: Path | None, report: dict[str, Any],
    ) -> dict[str, Any]:
        """Store an A/B option without silently switching the selected audio."""
        if path is not None:
            path = path.resolve()
            path.relative_to(self.project_root)
            if not path.is_file() or path.stat().st_size < 1024 or report.get("status") != "ready":
                raise ValueError("Файл с проверенной интонацией не готов")
        with self._lock:
            for clip in self._data["clips"]:
                if clip.get("clip_id") != clip_id:
                    continue
                original = _original_media(clip)
                if not revision or revision != source_revision(original):
                    raise RuntimeError("Клип изменился во время анализа; запустите проверку ещё раз")
                if original is not None and path == original.resolve():
                    raise ValueError("Исходная дорожка должна оставаться неизменной")
                old = _intonation_media(clip)
                clip["intonation_path"] = str(path) if path is not None else ""
                clip["intonation_source_revision"] = revision
                clip["intonation_report"] = deepcopy(report)
                if old != path:
                    if clip.get("audio_version") == "intonation":
                        clip["audio_version"] = "original"
                    pack = ensure_creative_pack(clip)
                    if pack.get("render_audio_version") == "intonation":
                        for key in ("render_path", "render_signature", "render_audio_version"):
                            pack[key] = ""
                        clip["creative"] = pack
                self._save()
                return deepcopy(clip)
        raise KeyError(f"Клип не найден: {clip_id}")

    def register_mastered_audio(
        self, clip_id: str, path: Path, profile: str
    ) -> dict[str, Any]:
        if not path.is_file():
            raise FileNotFoundError(f"Профессиональный мастер не создан: {path}")
        if profile not in {"solo", "piano", "orchestra"}:
            raise ValueError(f"Неизвестный профиль мастеринга: {profile}")
        with self._lock:
            for clip in self._data["clips"]:
                if clip.get("clip_id") != clip_id:
                    continue
                previous = _existing_media(clip.get("mastered_path"))
                if previous is not None and previous.resolve() != path.resolve():
                    try:
                        previous.resolve().relative_to(self.project_root)
                    except ValueError:
                        pass
                    else:
                        previous.unlink(missing_ok=True)
                clip["mastered_path"] = str(path.resolve())
                clip["mastered_profile"] = profile
                clip["audio_version"] = "mastered"
                pack = ensure_creative_pack(clip)
                pack["render_path"] = ""
                pack["render_signature"] = ""
                pack["render_audio_version"] = ""
                clip["creative"] = pack
                self._save()
                return deepcopy(clip)
        raise KeyError(f"Клип не найден: {clip_id}")

    def base_media_path(self, clip_id: str) -> Path | None:
        """Return the immutable full-length vertical master for manual trimming."""
        with self._lock:
            for clip in self._data["clips"]:
                if clip.get("clip_id") == clip_id:
                    return _existing_media(clip.get("path"))
        return None

    def register_reframed_video(
        self, clip_id: str, path: Path, social: dict[str, Any],
        *, extension: tuple[float, float, float] | None = None,
        audio_fingerprint: list[float] | None = None,
    ) -> dict[str, Any]:
        """Replace the master without losing decisions, text, IDs or publications.

        The old master remains on disk and its path is retained for recovery.
        When adding a source tail, update the main and trim bounds together.
        Dependent audio/text renders must not keep serving the old master.
        """
        path = path.resolve()
        path.relative_to(self.project_root)
        if not path.is_file() or path.stat().st_size < 1024:
            raise FileNotFoundError("Новый вертикальный мастер не создан")
        with self._lock:
            for clip in self._data["clips"]:
                if clip.get("clip_id") != clip_id:
                    continue
                if extension is not None:
                    expected_start, expected_end, new_end = extension
                    actual = float(clip["start"]), float(clip["end"])
                    if actual != (expected_start, expected_end):
                        raise ValueError("Клип уже изменился; готовый файл сохранён отдельно")
                    if not math.isfinite(new_end) or round(new_end, 3) <= expected_end:
                        raise ValueError("Новый конец должен быть после предыдущей границы")
                    clip["before_extension"] = {
                        "start": actual[0], "end": actual[1],
                        "path": clip.get("path", ""), "trimmed_path": clip.get("trimmed_path", ""),
                    }
                    clip["base_start"] = actual[0]
                    clip["end"] = clip["base_end"] = round(new_end, 3)
                    clip["trim_start_seconds"] = 0.0
                    clip["trim_end_seconds"] = round(new_end - actual[0], 3)
                if audio_fingerprint is not None:
                    clip["audio_fingerprint"] = list(audio_fingerprint)
                clip.setdefault("framing_previous_path", clip.get("path", ""))
                clip["path"] = str(path)
                clip["social"] = deepcopy(social)
                clip["score"] = float(social.get("overall", clip.get("score", 0)))
                clip["enhanced_path"] = ""
                clip["mastered_path"] = ""
                clip["mastered_profile"] = ""
                clip["trimmed_path"] = ""
                _reset_intonation(clip)
                pack = ensure_creative_pack(clip)
                for key in ("render_path", "render_signature", "render_audio_version"):
                    pack[key] = ""
                clip["creative"] = pack
                clip["reframed_at"] = datetime.now().isoformat(timespec="seconds")
                self._save()
                return deepcopy(clip)
        raise KeyError(f"Клип не найден: {clip_id}")

    def register_trimmed_video(
        self,
        clip_id: str,
        path: Path,
        trim_start: float,
        trim_end: float,
    ) -> dict[str, Any]:
        if not path.is_file():
            raise FileNotFoundError(f"Новая версия клипа не создана: {path}")
        with self._lock:
            for clip in self._data["clips"]:
                if clip.get("clip_id") != clip_id:
                    continue
                base_start = float(clip.get("base_start", clip.get("start", 0.0)))
                base_end = float(clip.get("base_end", clip.get("end", base_start)))
                if base_end <= base_start:
                    base_end = base_start + max(float(trim_end), 0.0)
                disposable: set[Path] = set()
                pack = ensure_creative_pack(clip)
                for raw in (
                    clip.get("trimmed_path"), clip.get("enhanced_path"),
                    clip.get("mastered_path"), pack.get("render_path"),
                ):
                    candidate = _existing_media(raw)
                    if candidate is not None and candidate.resolve() != path.resolve():
                        try:
                            candidate.resolve().relative_to(self.project_root)
                        except ValueError:
                            continue
                        disposable.add(candidate)
                for candidate in disposable:
                    candidate.unlink(missing_ok=True)
                clip["base_start"] = base_start
                clip["base_end"] = base_end
                clip["trim_start_seconds"] = round(float(trim_start), 3)
                clip["trim_end_seconds"] = round(float(trim_end), 3)
                clip["trimmed_path"] = str(path.resolve())
                clip["start"] = round(base_start + float(trim_start), 3)
                clip["end"] = round(base_start + float(trim_end), 3)
                clip["enhanced_path"] = ""
                clip["mastered_path"] = ""
                clip["mastered_profile"] = ""
                clip["audio_version"] = "original"
                _reset_intonation(clip)
                pack["render_path"] = ""
                pack["render_signature"] = ""
                pack["render_audio_version"] = ""
                clip["creative"] = pack
                self._save()
                return deepcopy(clip)
        raise KeyError(f"Клип не найден: {clip_id}")

    def set_social_score(self, clip_id: str, social: dict[str, Any]) -> dict[str, Any]:
        """Store an analysis result for a rendered clip, including old clips."""
        with self._lock:
            for clip in self._data["clips"]:
                if clip.get("clip_id") != clip_id:
                    continue
                clip["social"] = deepcopy(social)
                clip["score"] = float(social.get("overall", clip.get("score", 0)))
                self._save()
                return deepcopy(clip)
        raise KeyError(f"Клип не найден: {clip_id}")

    def set_last_export(self, path: Path) -> None:
        with self._lock:
            self._data["last_export"] = str(path.resolve())
            self._save()

    def register_publication(
        self, clip_id: str, platform: str, publication: dict[str, Any]
    ) -> dict[str, Any]:
        platform = str(platform).casefold()
        if platform not in {"youtube", "instagram", "tiktok", "facebook"}:
            raise ValueError(f"Неизвестная платформа: {platform}")
        with self._lock:
            for clip in self._data["clips"]:
                if clip.get("clip_id") != clip_id:
                    continue
                publications = clip.setdefault("publications", {})
                current = publications.get(platform) or {}
                allowed = {
                    "remote_id", "remote_url", "status", "published_at", "scheduled_at",
                    "container_id", "publish_id", "post_id", "privacy_level", "last_error",
                }
                for key, value in publication.items():
                    if key in allowed and value is not None:
                        current[key] = value
                current["platform"] = platform
                current["updated_at"] = datetime.now().isoformat(timespec="seconds")
                publications[platform] = current
                self._save()
                return deepcopy(current)
        raise KeyError(f"Клип не найден: {clip_id}")

    def publications_for_platform(self, platform: str) -> list[dict[str, Any]]:
        platform = str(platform).casefold()
        result: list[dict[str, Any]] = []
        with self._lock:
            clips = deepcopy(self._data["clips"])
        for clip in clips:
            publication = (clip.get("publications") or {}).get(platform)
            if not isinstance(publication, dict):
                continue
            result.append({"clip_id": str(clip.get("clip_id") or ""), **publication})
        return result

    def update_platform_statistics(
        self,
        clip_id: str,
        platform: str,
        statistics: dict[str, Any],
        *,
        publication_changes: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        platform = str(platform).casefold()
        normalized = self._normalize_analytics({"platform": platform, **statistics})
        extended = {
            **normalized,
            "reach": int(max(0, float(statistics.get("reach") or 0))),
            "interactions": int(max(0, float(statistics.get("interactions") or 0))),
            "total_watch_seconds": round(max(0.0, float(statistics.get("total_watch_seconds") or 0.0)), 3),
            "drop_off_seconds": round(max(0.0, float(statistics.get("drop_off_seconds") or 0.0)), 3),
            "for_you_percent": round(min(100.0, max(0.0, float(statistics.get("for_you_percent") or 0.0))), 3),
            "profile_percent": round(min(100.0, max(0.0, float(statistics.get("profile_percent") or 0.0))), 3),
            "search_percent": round(min(100.0, max(0.0, float(statistics.get("search_percent") or 0.0))), 3),
            "duration_seconds": round(max(0.0, float(statistics.get("duration_seconds") or 0.0)), 3),
            "published_date": str(statistics.get("published_date") or ""),
            "caption": str(statistics.get("caption") or "")[:2200],
            "source": str(statistics.get("source") or "api"),
            "synced_at": datetime.now().isoformat(timespec="seconds"),
        }
        with self._lock:
            for clip in self._data["clips"]:
                if clip.get("clip_id") != clip_id:
                    continue
                publications = clip.setdefault("publications", {})
                publication = publications.setdefault(platform, {"platform": platform})
                if publication_changes:
                    for key, value in publication_changes.items():
                        if key in {"remote_id", "remote_url", "post_id", "publish_id", "status"} and value:
                            publication[key] = value
                if statistics.get("remote_url"):
                    publication["remote_url"] = str(statistics["remote_url"])
                publication["stats"] = extended
                publication["updated_at"] = extended["synced_at"]
                # Keep the historical learning model working, while preserving
                # each platform separately. The largest real sample is the most
                # stable signal when the same edit is cross-posted.
                current = clip.get("analytics") or {}
                if int(normalized.get("views") or 0) >= int(current.get("views") or 0):
                    clip["analytics"] = normalized
                self._save()
                return deepcopy(publication)
        raise KeyError(f"Клип не найден: {clip_id}")

    def media_path(self, clip_id: str, audio_version: str = "selected") -> Path | None:
        with self._lock:
            for clip in self._data["clips"]:
                if clip.get("clip_id") == clip_id:
                    if audio_version == "overlay":
                        pack = ensure_creative_pack(clip)
                        return _existing_media(pack.get("render_path"))
                    version = (
                        str(clip.get("audio_version") or "original")
                        if audio_version == "selected" else audio_version
                    )
                    if version == "enhanced":
                        raw_path = clip.get("enhanced_path")
                    elif version == "mastered":
                        raw_path = clip.get("mastered_path")
                    elif version == "intonation":
                        edited = _intonation_media(clip)
                        return (edited or _original_media(clip)) if audio_version == "selected" else edited
                    else:
                        return _original_media(clip)
                    return _existing_media(raw_path)
        return None
