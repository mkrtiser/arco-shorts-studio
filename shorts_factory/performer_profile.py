from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np


PROFILE_VERSION = 1
MAX_REFERENCE_IMAGES = 8
AUTO_FACE_POSITIONS = (0.12, 0.38, 0.64, 0.86)
AUTO_IDENTITY_THRESHOLD = 0.42
_profile_write_lock = threading.RLock()


def _model_paths(project_root: Path) -> tuple[Path, Path]:
    models = project_root / "models"
    return (
        models / "face_detection_yunet_2023mar.onnx",
        models / "face_recognition_sface_2021dec.onnx",
    )


def profile_path(project_root: Path) -> Path:
    return project_root / "state" / "performer_profile.json"


def load_performer_profile(project_root: Path) -> dict[str, Any]:
    path = profile_path(project_root)
    base: dict[str, Any] = {
        "version": PROFILE_VERSION,
        "references": [],
        "embeddings": [],
        "ready": False,
    }
    if not path.is_file():
        return base
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return base
    if not isinstance(loaded, dict):
        return base
    base.update(loaded)
    embeddings: list[list[float]] = []
    for raw in base.get("embeddings") or []:
        try:
            vector = np.asarray(raw, dtype=np.float32).flatten()
        except (TypeError, ValueError):
            continue
        norm = float(np.linalg.norm(vector))
        if vector.size < 32 or norm <= 1e-9:
            continue
        embeddings.append((vector / norm).tolist())
    base["embeddings"] = embeddings[-MAX_REFERENCE_IMAGES:]
    base["references"] = list(base.get("references") or [])[-MAX_REFERENCE_IMAGES:]
    base["ready"] = bool(embeddings)
    return base


def reference_embeddings(project_root: Path) -> list[np.ndarray]:
    return [
        np.asarray(item, dtype=np.float32)
        for item in load_performer_profile(project_root).get("embeddings") or []
    ]


def _extract_embedding(image_path: Path, project_root: Path) -> tuple[np.ndarray, dict]:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Для эталона лица нужен OpenCV. Запустите setup.ps1") from exc

    detector_path, recognizer_path = _model_paths(project_root)
    if not detector_path.is_file() or not recognizer_path.is_file():
        raise FileNotFoundError("Локальные модели распознавания лица не найдены в папке models")
    image = cv2.imread(str(image_path))
    if image is None or image.size == 0:
        raise ValueError("Не удалось прочитать выбранную фотографию")
    height, width = image.shape[:2]
    detector = cv2.FaceDetectorYN.create(
        str(detector_path), "", (width, height), 0.55, 0.3, 5000
    )
    recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")
    _, faces = detector.detect(image)
    if faces is None or not len(faces):
        raise ValueError("На фотографии не найдено достаточно чёткое лицо")
    # A reference portrait should normally contain one person. If there are
    # several, the largest and most central face is the least surprising choice.
    face = max(
        faces,
        key=lambda item: float(item[2] * item[3])
        / (1.0 + 0.45 * abs((item[0] + item[2] / 2.0) / width - 0.5)),
    )
    area_ratio = float(face[2] * face[3] / max(1.0, width * height))
    if area_ratio < 0.018:
        raise ValueError("Лицо на фотографии слишком маленькое; выберите портрет крупнее")
    try:
        aligned = recognizer.alignCrop(image, face)
        feature = recognizer.feature(aligned).flatten().astype(np.float32)
    except cv2.error as exc:
        raise ValueError("Не удалось построить эталон по этой фотографии") from exc
    feature /= float(np.linalg.norm(feature)) + 1e-9
    return feature, {
        "filename": image_path.name,
        "added_at": datetime.now().isoformat(timespec="seconds"),
        "face_area_percent": round(100.0 * area_ratio, 1),
    }


def add_reference_image(project_root: Path, image_path: Path) -> dict[str, Any]:
    profile = load_performer_profile(project_root)
    embedding, metadata = _extract_embedding(image_path, project_root)
    embeddings = [
        np.asarray(item, dtype=np.float32)
        for item in profile.get("embeddings") or []
    ]
    # Do not count an accidental double upload as additional identity evidence.
    if embeddings and max(float(np.dot(embedding, item)) for item in embeddings) >= 0.995:
        raise ValueError("Эта фотография уже добавлена как эталон")
    profile["embeddings"] = [
        *[item.tolist() for item in embeddings],
        embedding.tolist(),
    ][-MAX_REFERENCE_IMAGES:]
    profile["references"] = [
        *list(profile.get("references") or []),
        metadata,
    ][-MAX_REFERENCE_IMAGES:]
    profile["version"] = PROFILE_VERSION
    profile["ready"] = True
    profile["updated_at"] = datetime.now().isoformat(timespec="seconds")
    path = profile_path(project_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with _profile_write_lock:
        temporary.write_text(
            json.dumps(profile, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    return public_profile(profile)


def _source_key(clip: dict[str, Any]) -> str:
    return str(
        clip.get("source_url") or clip.get("source") or clip.get("source_title") or ""
    ).strip()


def _clip_media(clip: dict[str, Any]) -> Path | None:
    for key in ("path", "trimmed_path", "enhanced_path", "mastered_path"):
        raw = str(clip.get(key) or "").strip()
        if raw and Path(raw).is_file():
            return Path(raw)
    return None


def _face_observations(
    project_root: Path,
    clips: list[dict[str, Any]],
    progress: Callable[[str], None],
) -> list[dict[str, Any]]:
    """Sample existing reels cheaply and describe every recognisable face."""
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Для автоматического поиска лица нужен OpenCV") from exc

    detector_path, recognizer_path = _model_paths(project_root)
    if not detector_path.is_file() or not recognizer_path.is_file():
        raise FileNotFoundError("Локальные модели распознавания лиц не найдены в папке models")
    recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")
    observations: list[dict[str, Any]] = []
    # More clips from one concert do not count as independent identity evidence.
    by_source: dict[str, list[dict[str, Any]]] = {}
    for clip in clips:
        media = _clip_media(clip)
        source = _source_key(clip)
        if media is None or not source:
            continue
        by_source.setdefault(source, []).append({**clip, "_media": media})
    selected: list[dict[str, Any]] = []
    for source_clips in by_source.values():
        source_clips.sort(
            key=lambda item: float((item.get("social") or {}).get("overall", item.get("score", 0))),
            reverse=True,
        )
        selected.extend(source_clips[:3])
    selected.sort(
        key=lambda item: float((item.get("social") or {}).get("overall", item.get("score", 0))),
        reverse=True,
    )
    selected = selected[:24]

    reference_dir = project_root / "state" / "performer_references"
    reference_dir.mkdir(parents=True, exist_ok=True)
    for clip_index, clip in enumerate(selected, start=1):
        media = Path(clip["_media"])
        capture = cv2.VideoCapture(str(media))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if frame_count <= 0:
            capture.release()
            continue
        progress(f"Ищу главное лицо: клип {clip_index}/{len(selected)}")
        for position_index, position in enumerate(AUTO_FACE_POSITIONS):
            capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, int((frame_count - 1) * position)))
            ok, frame = capture.read()
            if not ok or frame is None or frame.size == 0:
                continue
            height, width = frame.shape[:2]
            scale = min(1.0, 960.0 / max(1, width))
            analysis_frame = (
                cv2.resize(frame, (round(width * scale), round(height * scale)))
                if scale < 0.999 else frame
            )
            ah, aw = analysis_frame.shape[:2]
            detector = cv2.FaceDetectorYN.create(
                str(detector_path), "", (aw, ah), 0.58, 0.3, 5000
            )
            _, faces = detector.detect(analysis_frame)
            if faces is None:
                continue
            for face_index, face in enumerate(faces):
                area_ratio = float(face[2] * face[3] / max(1.0, aw * ah))
                if area_ratio < 0.004:
                    continue
                try:
                    aligned = recognizer.alignCrop(analysis_frame, face)
                    feature = recognizer.feature(aligned).flatten().astype(np.float32)
                except cv2.error:
                    continue
                norm = float(np.linalg.norm(feature))
                if feature.size < 32 or norm <= 1e-9:
                    continue
                feature /= norm
                centre = abs(float((face[0] + face[2] / 2.0) / aw) - 0.5)
                crop_name = (
                    f"auto_{clip.get('clip_id', clip_index)}_{position_index}_{face_index}.jpg"
                )
                crop_path = reference_dir / crop_name
                x1 = max(0, int((face[0] - 0.38 * face[2]) / scale))
                y1 = max(0, int((face[1] - 0.55 * face[3]) / scale))
                x2 = min(width, int((face[0] + 1.38 * face[2]) / scale))
                y2 = min(height, int((face[1] + 1.45 * face[3]) / scale))
                crop = frame[y1:y2, x1:x2]
                observations.append({
                    "embedding": feature,
                    "source": _source_key(clip),
                    "source_title": str(clip.get("source_title") or media.stem),
                    "clip_id": str(clip.get("clip_id") or ""),
                    "frame_seconds": round((frame_count * position) / fps, 2) if fps > 0 else 0.0,
                    "area": area_ratio,
                    "centrality": max(0.0, 1.0 - 2.0 * centre),
                    "crop_path": crop_path,
                    "crop": crop.copy() if crop.size else None,
                })
        capture.release()
    return observations


def _cluster_faces(observations: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    clusters: list[list[dict[str, Any]]] = []
    centroids: list[np.ndarray] = []
    # Start from the clearest faces so weak detections cannot seed a wrong cluster.
    for observation in sorted(
        observations, key=lambda item: (float(item["area"]), float(item["centrality"])), reverse=True
    ):
        embedding = np.asarray(observation["embedding"], dtype=np.float32)
        scores = [float(np.dot(embedding, centroid)) for centroid in centroids]
        best = int(np.argmax(scores)) if scores else -1
        if best >= 0 and scores[best] >= AUTO_IDENTITY_THRESHOLD:
            clusters[best].append(observation)
            centroid = np.mean(
                [np.asarray(item["embedding"], dtype=np.float32) for item in clusters[best]],
                axis=0,
            )
            centroids[best] = centroid / (float(np.linalg.norm(centroid)) + 1e-9)
        else:
            clusters.append([observation])
            centroids.append(embedding)
    return clusters


def auto_build_performer_profile(
    project_root: Path,
    clips: list[dict[str, Any]],
    progress: Callable[[str], None] = lambda _message: None,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Learn the main performer from repeated appearances in existing reels."""
    current = load_performer_profile(project_root)
    if current.get("ready") and not force:
        return public_profile(current)
    observations = _face_observations(project_root, clips, progress)
    if not observations:
        raise ValueError("В готовых клипах пока не найдено достаточно чётких лиц")
    clusters = _cluster_faces(observations)
    total_sources = len({_source_key(clip) for clip in clips if _source_key(clip)})

    def cluster_rank(cluster: list[dict[str, Any]]) -> tuple[float, ...]:
        sources = {str(item["source"]) for item in cluster}
        clips_seen = {str(item["clip_id"]) for item in cluster}
        clear = sum(min(0.08, float(item["area"])) for item in cluster)
        centre = sum(float(item["centrality"]) for item in cluster) / len(cluster)
        return (float(len(sources)), float(len(clips_seen)), clear, centre, float(len(cluster)))

    clusters.sort(key=cluster_rank, reverse=True)
    chosen = clusters[0]
    source_count = len({str(item["source"]) for item in chosen})
    clip_count = len({str(item["clip_id"]) for item in chosen})
    if source_count < min(2, total_sources) and clip_count < 4:
        raise ValueError(
            "Одно и то же лицо ещё не подтвердилось в нескольких записях; "
            "Arco попробует снова после следующих нарезок"
        )
    chosen.sort(key=lambda item: (float(item["area"]), float(item["centrality"])), reverse=True)
    representatives: list[dict[str, Any]] = []
    used_sources: set[str] = set()
    # First take one clear face per concert, then add the best remaining angles.
    for item in chosen:
        if str(item["source"]) in used_sources:
            continue
        representatives.append(item)
        used_sources.add(str(item["source"]))
        if len(representatives) >= MAX_REFERENCE_IMAGES:
            break
    representative_ids = {id(item) for item in representatives}
    for item in chosen:
        if id(item) in representative_ids:
            continue
        if max(
            float(np.dot(item["embedding"], previous["embedding"]))
            for previous in representatives
        ) >= 0.995:
            continue
        representatives.append(item)
        representative_ids.add(id(item))
        if len(representatives) >= MAX_REFERENCE_IMAGES:
            break

    try:
        import cv2
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Для сохранения автоматического эталона нужен OpenCV") from exc
    references: list[dict[str, Any]] = []
    embeddings: list[list[float]] = []
    for item in representatives:
        crop = item.pop("crop", None)
        crop_path = Path(item["crop_path"])
        if crop is not None and crop.size:
            cv2.imwrite(str(crop_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 91])
        embeddings.append(np.asarray(item["embedding"], dtype=np.float32).tolist())
        references.append({
            "filename": crop_path.name,
            "added_at": datetime.now().isoformat(timespec="seconds"),
            "face_area_percent": round(100.0 * float(item["area"]), 1),
            "automatic": True,
            "source_title": str(item["source_title"]),
            "frame_seconds": float(item["frame_seconds"]),
        })
    profile = {
        "version": PROFILE_VERSION,
        "references": references,
        "embeddings": embeddings,
        "ready": True,
        "source": "automatic_video_consensus",
        "confirmed_sources": source_count,
        "confirmed_clips": clip_count,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    path = profile_path(project_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with _profile_write_lock:
        temporary.write_text(
            json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        temporary.replace(path)
    progress(
        f"Главный исполнитель найден автоматически: {source_count} независимых записей, "
        f"{len(embeddings)} эталонных ракурсов"
    )
    return public_profile(profile)


def clear_performer_profile(project_root: Path) -> dict[str, Any]:
    path = profile_path(project_root)
    path.unlink(missing_ok=True)
    reference_dir = project_root / "state" / "performer_references"
    if reference_dir.is_dir():
        for image in reference_dir.iterdir():
            if image.is_file() and image.suffix.casefold() in {".jpg", ".jpeg", ".png", ".webp"}:
                image.unlink(missing_ok=True)
    return public_profile(load_performer_profile(project_root))


def public_profile(profile: dict[str, Any]) -> dict[str, Any]:
    references = list(profile.get("references") or [])
    return {
        "ready": bool(profile.get("embeddings")),
        "reference_count": len(profile.get("embeddings") or []),
        "references": references,
        "source": str(profile.get("source") or ("manual" if references else "")),
        "automatic": str(profile.get("source") or "") == "automatic_video_consensus",
        "confirmed_sources": int(profile.get("confirmed_sources") or 0),
        "updated_at": str(profile.get("updated_at") or ""),
        "message": (
            (
                f"Arco сам подтвердил лицо по {int(profile.get('confirmed_sources') or 0)} независимым записям"
                if str(profile.get("source") or "") == "automatic_video_consensus"
                else "Главный исполнитель будет подтверждаться по вашим фотографиям"
            )
            if profile.get("embeddings")
            else "Arco сам найдёт ваше лицо в готовых клипах; фото можно добавить только как подсказку"
        ),
    }
