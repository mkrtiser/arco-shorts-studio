from __future__ import annotations

import os
import json
import re
import shutil
import socket
import subprocess
from pathlib import Path
from typing import Callable


Progress = Callable[[str], None]


class YtDlpLogger:
    """Keep yt-dlp diagnostics inside the app instead of printing noisy ERROR lines."""

    def __init__(self, progress: Progress) -> None:
        self.progress = progress

    def debug(self, message: str) -> None:
        return

    def info(self, message: str) -> None:
        return

    def warning(self, message: str) -> None:
        clean = str(message).removeprefix("WARNING: ").strip()
        technical_fallback_warnings = (
            "remote component challenge solver script",
            "n challenge solving failed",
            "some android client https formats have been skipped",
        )
        if any(fragment in clean.casefold() for fragment in technical_fallback_warnings):
            return
        if clean:
            self.progress(f"YouTube: {clean}")

    def error(self, message: str) -> None:
        clean = str(message).removeprefix("ERROR: ").strip()
        if clean:
            self.progress(f"YouTube пропустил запись: {clean}")


def ffmpeg_executable() -> str:
    """Return the bundled FFmpeg path supplied by imageio-ffmpeg."""
    try:
        import imageio_ffmpeg
    except ImportError as exc:  # pragma: no cover - friendly runtime error
        raise RuntimeError("Не установлен imageio-ffmpeg. Запустите setup.ps1") from exc
    original = Path(imageio_ffmpeg.get_ffmpeg_exe()).resolve()
    standard_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    standard = original.with_name(standard_name)
    if original.name.casefold() != standard_name.casefold() and not standard.exists():
        try:
            os.link(original, standard)
        except OSError:
            shutil.copy2(original, standard)
    executable = standard if standard.exists() else original
    binary_dir = str(executable.parent)
    current_path = os.environ.get("PATH", "")
    if binary_dir.casefold() not in current_path.casefold().split(os.pathsep):
        os.environ["PATH"] = binary_dir + os.pathsep + current_path
    return str(executable)


def ytdlp_runtime_options() -> dict:
    """Enable the JavaScript runtime already installed on this Windows machine."""
    node = shutil.which("node")
    return {"js_runtimes": {"node": {"path": node}}} if node else {}


YOUTUBE_CLIENT_PROFILES: tuple[tuple[str, ...], ...] = (
    ("default", "-android_sdkless"),
    ("android_vr",),
    ("web_safari", "web_embedded"),
)


YOUTUBE_NETWORK_BLOCK_MESSAGE = (
    "Windows запретила текущему процессу Arco подключаться к YouTube "
    "(WinError 10013). Закройте локальный сервер и запустите start.bat "
    "обычным двойным щелчком в Проводнике, не из Codex. Если запрет "
    "останется, разрешите python.exe и pythonw.exe в брандмауэре или антивирусе."
)


class YouTubeNetworkBlockedError(RuntimeError):
    """The current Windows process is explicitly forbidden from opening HTTPS."""


def youtube_network_access_denied(error: BaseException) -> bool:
    """Recognize Windows socket policy failures through wrapped yt-dlp errors."""
    current: BaseException | None = error
    inspected: set[int] = set()
    while current is not None and id(current) not in inspected:
        inspected.add(id(current))
        if getattr(current, "winerror", None) == 10013:
            return True
        message = str(current).casefold()
        if (
            "winerror 10013" in message
            or "сокету методом, запрещенным правами доступа" in message
            or "access a socket in a way forbidden by its access permissions" in message
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


_youtube_preflight_succeeded = False


def assert_youtube_network_access(timeout: float = 4.0) -> None:
    """Fail fast when this process cannot open YouTube's HTTPS socket.

    A successful check is cached for the process so candidate downloads do not
    incur an extra connection for every short fragment. Ordinary transient
    network failures are still left to yt-dlp's own retry handling.
    """
    global _youtube_preflight_succeeded
    if _youtube_preflight_succeeded:
        return
    try:
        connection = socket.create_connection(("www.youtube.com", 443), timeout=timeout)
        connection.close()
    except OSError as exc:
        if youtube_network_access_denied(exc):
            raise YouTubeNetworkBlockedError(YOUTUBE_NETWORK_BLOCK_MESSAGE) from exc
        return
    _youtube_preflight_succeeded = True


def raise_if_youtube_network_blocked(error: BaseException) -> None:
    """Convert a deeply wrapped downloader failure into one actionable error."""
    if youtube_network_access_denied(error):
        raise YouTubeNetworkBlockedError(YOUTUBE_NETWORK_BLOCK_MESSAGE) from error


def ytdlp_media_options(player_clients: tuple[str, ...] | list[str] | None = None) -> dict:
    """Options that make public YouTube media playable on this machine.

    Some older concert recordings are incorrectly reported as unavailable by
    YouTube's anonymous web player even though they play normally.  The
    anonymous Android player exposes a valid progressive stream for those same
    public videos and does not require browser cookies or a Google login.
    """
    return {
        **ytdlp_runtime_options(),
        # `android_sdkless` increasingly returns GVS 403 without a PO token.
        # Exclude it while retaining yt-dlp's normal anonymous fallbacks (most
        # commonly android_vr). Other clients are tried by download functions.
        "extractor_args": {"youtube": {"player_client": list(
            player_clients or YOUTUBE_CLIENT_PROFILES[0]
        )}},
    }


def _retryable_youtube_media_error(error: BaseException) -> bool:
    message = str(error).casefold()
    return any(fragment in message for fragment in (
        "http error 403", "403: forbidden", "unable to download video data",
        "requested format is not available", "signature", "n challenge",
    ))


def configure_ytdlp_ffmpeg() -> str:
    """Apply yt-dlp's API-level FFmpeg context used by partial downloads."""
    path = ffmpeg_executable()
    try:
        from yt_dlp.postprocessor.ffmpeg import FFmpegPostProcessor
        FFmpegPostProcessor._ffmpeg_location.set(path)
    except ImportError:
        pass
    return path


def safe_slug(value: str, fallback: str = "video") -> str:
    value = re.sub(r"[^\w\-]+", "_", value, flags=re.UNICODE).strip("_-")
    return value[:70] or fallback


def _download_progress_hook(progress: Progress):
    progress_marks: dict[str, int] = {}

    def hook(data: dict) -> None:
        status = data.get("status")
        if status == "downloading":
            key = str(data.get("filename") or data.get("tmpfilename") or "stream")
            total = data.get("total_bytes") or data.get("total_bytes_estimate") or 0
            downloaded = data.get("downloaded_bytes") or 0
            numeric = int(downloaded * 100 / total) if total else -1
            mark = min(100, max(0, numeric // 10 * 10)) if numeric >= 0 else -1
            if mark >= 0 and mark > progress_marks.get(key, -10):
                progress_marks[key] = mark
                speed = re.sub(
                    r"\x1b\[[0-9;]*m", "", str(data.get("_speed_str", ""))
                ).strip()
                progress(f"Загрузка {mark}% {speed}".strip())
        elif status == "finished":
            progress("Загрузка дорожки завершена…")

    return hook


def _latest_media(destination: Path, prefix: str) -> Path:
    media_extensions = {".mp4", ".mkv", ".webm", ".mov", ".m4v", ".m4a", ".opus", ".ogg"}
    for extension in (".mp4", ".mkv", ".webm", ".m4a", ".opus", ".ogg", ".mov", ".m4v"):
        exact = destination / f"{prefix}{extension}"
        if exact.exists():
            return exact.resolve()
    matches = [
        item for item in destination.glob(f"{prefix}*")
        if item.is_file() and item.suffix.lower() in media_extensions
    ]
    if not matches:
        raise RuntimeError(f"Загрузка завершилась, но файл {prefix} не найден")
    return max(matches, key=lambda item: (item.stat().st_mtime, item.stat().st_size)).resolve()


def _clear_download_artifacts(destination: Path, prefix: str) -> None:
    """Remove only disposable files for one failed section before retrying it."""
    for item in destination.glob(f"{prefix}*"):
        if not item.is_file():
            continue
        try:
            item.unlink()
        except OSError:
            pass


def download_source(source: str, destination: Path, progress: Progress = print) -> tuple[Path, dict]:
    """Download one URL or register an existing local media file."""
    local = Path(source.strip().strip('"'))
    if local.exists() and local.is_file():
        progress(f"Локальный файл: {local.name}")
        return local.resolve(), {"title": local.stem, "webpage_url": "", "uploader": ""}

    if not re.match(r"^https?://", source.strip(), flags=re.IGNORECASE):
        raise ValueError(f"Не найден файл и это не URL: {source}")

    assert_youtube_network_access()

    try:
        import yt_dlp
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Не установлен yt-dlp. Запустите setup.ps1") from exc

    destination.mkdir(parents=True, exist_ok=True)
    ffmpeg = Path(configure_ytdlp_ffmpeg())

    options = {
        "outtmpl": str(destination / "%(title).70B [%(id)s].%(ext)s"),
        "format": "bv*+ba/b",
        "merge_output_format": "mp4",
        # yt-dlp accepts an exact binary path. The bundled imageio binary has a
        # versioned filename, so passing only its directory makes yt-dlp look
        # for a non-existent plain `ffmpeg.exe` on Windows.
        "ffmpeg_location": str(ffmpeg),
        "noplaylist": True,
        "windowsfilenames": True,
        "progress_hooks": [_download_progress_hook(progress)],
        "logger": YtDlpLogger(progress),
        "quiet": True,
        "no_warnings": True,
        **ytdlp_media_options(),
    }
    progress("Получаю видео…")
    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(source.strip(), download=True)

    requested = info.get("requested_downloads") or []
    candidate_strings = [info.get("filepath"), info.get("_filename")]
    candidate_strings.extend(item.get("filepath") for item in requested if isinstance(item, dict))
    for raw in candidate_strings:
        if not raw:
            continue
        candidate = Path(raw)
        if candidate.exists():
            return candidate.resolve(), info
        mp4 = candidate.with_suffix(".mp4")
        if mp4.exists():
            return mp4.resolve(), info

    video_id = str(info.get("id", ""))
    matches = sorted(destination.glob(f"*[{video_id}].*")) if video_id else []
    if not matches:
        matches = sorted(destination.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
    media_extensions = {".mp4", ".mkv", ".webm", ".mov", ".m4v"}
    matches = [item for item in matches if item.suffix.lower() in media_extensions]
    if not matches:
        raise RuntimeError("yt-dlp завершился, но итоговый видеофайл не найден")
    return matches[0].resolve(), info


def download_scout_audio(
    source: str, destination: Path, progress: Progress = print
) -> tuple[Path, dict]:
    """Download only the lightest audio stream for whole-recording highlight scouting."""
    assert_youtube_network_access()
    try:
        import yt_dlp
        from yt_dlp.utils import DownloadError
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Не установлен yt-dlp. Запустите setup.ps1") from exc
    destination.mkdir(parents=True, exist_ok=True)
    configure_ytdlp_ffmpeg()
    progress("Экономный анализ: получаю самый лёгкий обзорный поток выбранной записи…")
    info: dict = {}
    last_error: DownloadError | None = None
    formats = (
        "worstaudio[abr>0]/worstaudio/worst",
        "worstaudio[abr>0]/worstaudio/worst",
        "worstaudio[protocol^=m3u8]/worst[protocol^=m3u8]/worstaudio/worst",
    )
    for attempt, (clients, format_selector) in enumerate(
        zip(YOUTUBE_CLIENT_PROFILES, formats), start=1
    ):
        _clear_download_artifacts(destination, "scout_audio")
        options = {
            "outtmpl": str(destination / "scout_audio.%(ext)s"),
            "format": format_selector,
            "ffmpeg_location": ffmpeg_executable(),
            "noplaylist": True,
            "overwrites": True,
            "retries": 2,
            "fragment_retries": 2,
            "progress_hooks": [_download_progress_hook(progress)],
            "logger": YtDlpLogger(progress),
            "quiet": True,
            "no_warnings": True,
            **ytdlp_media_options(clients),
        }
        try:
            with yt_dlp.YoutubeDL(options) as downloader:
                info = downloader.extract_info(source.strip(), download=True)
            break
        except DownloadError as exc:
            raise_if_youtube_network_blocked(exc)
            last_error = exc
            if attempt >= len(YOUTUBE_CLIENT_PROFILES) or not _retryable_youtube_media_error(exc):
                raise
            progress(
                "YouTube отклонил временную ссылку — автоматически пробую "
                "другой совместимый поток…"
            )
    else:
        assert last_error is not None
        raise last_error
    path = _latest_media(destination, "scout_audio")
    progress(f"Обзорный поток для поиска моментов: {path.stat().st_size / 1024 / 1024:.1f} МБ")
    return path, info


def _section_download_profiles(analysis_only: bool) -> tuple[tuple[str, bool], ...]:
    """Keep candidate inspection cheap and accepted renders source-faithful."""
    if analysis_only:
        return (
            ("bv*[height<=480][fps<=30]+ba/b[height<=480][fps<=30]/b[height<=480]/worst", True),
            ("b[height<=480]/worst", False),
        )
    return (
        ("bv*[fps>=50][dynamic_range=SDR]+ba/bv*[fps>=50]+ba/bv*+ba/b", True),
        ("bv*[fps>=50][dynamic_range=SDR]+ba/bv*[fps>=50]+ba/bv*+ba/b", False),
        ("b[ext=mp4]/b", False),
    )


def download_scout_video(source: str, destination: Path, progress: Progress = print) -> tuple[Path, dict]:
    """One reusable 360p overview, not a separate download for every candidate.

    This is deliberately NOT the final-quality source. Only accepted time
    ranges are subsequently downloaded in the best available quality.
    """
    destination.mkdir(parents=True, exist_ok=True)
    manifest = destination / "overview.json"
    if manifest.exists():
        try:
            saved = json.loads(manifest.read_text(encoding="utf-8"))
            path = destination / Path(saved["file"]).name
            if saved.get("source") == source and path.is_file() and path.stat().st_size > 1024:
                progress("Использую сохранённый лёгкий обзор — повторное скачивание не требуется")
                return path, saved["info"]
        except (OSError, ValueError, KeyError):
            pass
    assert_youtube_network_access()
    import yt_dlp
    from yt_dlp.utils import DownloadError
    configure_ytdlp_ffmpeg()
    progress("Получаю один лёгкий обзор 360p для всей записи; финальные отрезки будут в максимальном качестве…")
    last_error = None
    for clients in YOUTUBE_CLIENT_PROFILES:
        try:
            options = {
                "outtmpl": str(destination / "overview.%(ext)s"),
                "format": "bv[height<=360][fps<=30]+worstaudio/b[height<=360]/bv[height<=480]+worstaudio/worst",
                "merge_output_format": "mp4",
                "ffmpeg_location": ffmpeg_executable(),
                "noplaylist": True, "retries": 2, "fragment_retries": 2,
                "quiet": True, "no_warnings": True,
                "progress_hooks": [_download_progress_hook(progress)],
                "logger": YtDlpLogger(progress),
                **ytdlp_media_options(clients),
            }
            with yt_dlp.YoutubeDL(options) as downloader:
                raw = downloader.extract_info(source.strip(), download=True)
            info = {key: raw.get(key) for key in ("id", "title", "duration", "webpage_url", "uploader", "channel", "height", "width", "fps")}
            path = _latest_media(destination, "overview")
            manifest.write_text(json.dumps({"source": source, "file": path.name, "info": info}, ensure_ascii=False), encoding="utf-8")
            progress(f"Обзор всей записи: {path.stat().st_size / 1024 / 1024:.1f} МБ; повторно используется для всех кандидатов")
            return path, info
        except DownloadError as exc:
            raise_if_youtube_network_blocked(exc)
            last_error = exc
            if not _retryable_youtube_media_error(exc):
                raise
    raise last_error or RuntimeError("Не удалось получить лёгкий обзор записи")


def download_source_section(
    source: str,
    destination: Path,
    start: float,
    end: float,
    rank: int,
    progress: Progress = print,
    *,
    analysis_only: bool = False,
) -> tuple[Path, dict]:
    """Download one precise range in lightweight-analysis or final quality."""
    assert_youtube_network_access()
    try:
        import yt_dlp
        from yt_dlp.utils import DownloadError, download_range_func
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Не установлен yt-dlp. Запустите setup.ps1") from exc
    start = max(0.0, float(start))
    end = max(start + 0.5, float(end))
    destination.mkdir(parents=True, exist_ok=True)
    configure_ytdlp_ffmpeg()
    prefix = f"section_{rank:02d}"
    if analysis_only:
        progress(
            f"Скачиваю лёгкую копию фрагмента {rank} для анализа: "
            f"{start:.1f}–{end:.1f} сек…"
        )
        # Face/hand tracking is performed on a 320 px proxy, so downloading
        # 1080p/4K candidates first only wastes time. Keep enough detail for
        # identity and composition while capping both resolution and frame rate.
    else:
        progress(
            f"Скачиваю финальный фрагмент {rank} в максимальном качестве: "
            f"{start:.1f}–{end:.1f} сек…"
        )
        # Prefer a genuine high-frame-rate source when YouTube provides one;
        # otherwise fall back to its best video and audio streams.
    profiles = _section_download_profiles(analysis_only)
    info: dict = {}
    last_error: DownloadError | None = None
    _clear_download_artifacts(destination, prefix)
    for attempt, (format_selector, force_exact_cut) in enumerate(profiles, start=1):
        client_profile = YOUTUBE_CLIENT_PROFILES[min(
            attempt - 1, len(YOUTUBE_CLIENT_PROFILES) - 1
        )]
        options = {
            "outtmpl": str(destination / f"{prefix}.%(ext)s"),
            "format": format_selector,
            "merge_output_format": "mp4",
            "ffmpeg_location": ffmpeg_executable(),
            "download_ranges": download_range_func([], [(start, end)]),
            "force_keyframes_at_cuts": force_exact_cut,
            "socket_timeout": 20,
            "external_downloader_args": {"ffmpeg_i": ["-rw_timeout", "20000000"]},
            "noplaylist": True,
            "overwrites": True,
            "progress_hooks": [_download_progress_hook(progress)],
            "logger": YtDlpLogger(progress),
            "quiet": True,
            "no_warnings": True,
            "retries": 2,
            "fragment_retries": 2,
            **ytdlp_media_options(client_profile),
        }
        try:
            with yt_dlp.YoutubeDL(options) as downloader:
                info = downloader.extract_info(source.strip(), download=True)
            break
        except DownloadError as exc:
            raise_if_youtube_network_blocked(exc)
            last_error = exc
            _clear_download_artifacts(destination, prefix)
            # Compatibility profiles can help a crashed FFmpeg cut/merge, but
            # retrying a removed video or a network failure three times cannot.
            retryable_media = _retryable_youtube_media_error(exc)
            if "ffmpeg" not in str(exc).casefold() and not retryable_media:
                raise
            if attempt < len(profiles):
                if retryable_media:
                    progress(
                        "YouTube отклонил поток — повторяю фрагмент через "
                        "другой клиент…"
                    )
                elif attempt == 1 and not analysis_only:
                    progress(
                        "Точная FFmpeg-перерезка не удалась — повторяю тот же "
                        "максимальный поток без принудительной перекодировки…"
                    )
                elif not analysis_only:
                    progress(
                        "Высококачественные раздельные дорожки несовместимы с этим "
                        "фрагментом — пробую цельный MP4-поток…"
                    )
    else:
        assert last_error is not None
        raise last_error
    path = _latest_media(destination, prefix)
    height = int(info.get("height") or 0)
    fps = float(info.get("fps") or 0)
    quality = ""
    if height:
        quality = f" • {height}p"
        if fps:
            quality += f", {fps:g} fps"
    label = "Лёгкая копия получена" if analysis_only else "Финальный исходник получен"
    progress(f"{label}: {path.stat().st_size / 1024 / 1024:.1f} МБ{quality}")
    return path, info


def run_ffmpeg(arguments: list[str], *, capture: bool = False) -> subprocess.CompletedProcess:
    command = [ffmpeg_executable(), "-hide_banner", "-loglevel", "error", *arguments]
    return subprocess.run(
        command,
        check=True,
        text=True,
        capture_output=capture,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def copy_config_if_missing(project_root: Path) -> None:
    target = project_root / "config.json"
    example = project_root / "config.example.json"
    if not target.exists() and example.exists():
        shutil.copy2(example, target)
