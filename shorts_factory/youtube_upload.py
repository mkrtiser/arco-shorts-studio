from __future__ import annotations

import csv
import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable

from .report import SCHEDULE_FIELDS


Progress = Callable[[str], None]
YOUTUBE_UPLOAD_SCOPE = "https://www.googleapis.com/auth/youtube.upload"
YOUTUBE_READ_SCOPE = "https://www.googleapis.com/auth/youtube.readonly"
YOUTUBE_ANALYTICS_SCOPE = "https://www.googleapis.com/auth/yt-analytics.readonly"
YOUTUBE_SCOPES = [YOUTUBE_UPLOAD_SCOPE, YOUTUBE_READ_SCOPE, YOUTUBE_ANALYTICS_SCOPE]
YOUTUBE_OAUTH_TIMEOUT_SECONDS = 10 * 60


class _OAuthUrlHandler(logging.Handler):
    """Forward the one Google authorization URL into the dashboard job log."""

    def __init__(self, progress: Progress) -> None:
        super().__init__(level=logging.INFO)
        self.progress = progress
        self.seen = False

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if self.seen or not message.startswith("GOOGLE_OAUTH_URL "):
            return
        self.seen = True
        self.progress(message)
        self.progress("Нажмите «Открыть Google» в Arco. Новые окна сами открываться не будут.")


def _credentials(
    client_secrets: Path,
    token_file: Path,
    *,
    progress: Progress = print,
    allow_interactive: bool = True,
):
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Не установлены Google API пакеты. Запустите setup.ps1") from exc

    credentials = None
    if token_file.exists():
        try:
            credentials = Credentials.from_authorized_user_file(
                str(token_file), YOUTUBE_SCOPES
            )
        except (ValueError, json.JSONDecodeError):
            credentials = None
    if credentials and not credentials.has_scopes(YOUTUBE_SCOPES):
        credentials = None
    if credentials and credentials.expired and credentials.refresh_token:
        credentials.refresh(Request())
    if not credentials or not credentials.valid:
        if not allow_interactive:
            raise RuntimeError(
                "YouTube нужно переподключить вручную в разделе «К публикации»"
            )
        flow = InstalledAppFlow.from_client_secrets_file(
            str(client_secrets), YOUTUBE_SCOPES
        )
        oauth_logger = logging.getLogger("google_auth_oauthlib.flow")
        previous_logger_level = oauth_logger.level
        url_handler = _OAuthUrlHandler(progress)
        oauth_logger.setLevel(logging.INFO)
        oauth_logger.addHandler(url_handler)
        try:
            credentials = flow.run_local_server(
                port=0,
                prompt="consent",
                open_browser=False,
                timeout_seconds=YOUTUBE_OAUTH_TIMEOUT_SECONDS,
                authorization_prompt_message="GOOGLE_OAUTH_URL {url}",
                success_message=(
                    "YouTube подключён к Arco. Это окно можно закрыть и вернуться в приложение."
                ),
            )
        finally:
            oauth_logger.removeHandler(url_handler)
            oauth_logger.setLevel(previous_logger_level)
    token_file.write_text(credentials.to_json(), encoding="utf-8")
    return credentials


def connect_youtube(
    client_secrets: Path,
    token_file: Path,
    *,
    progress: Progress = print,
) -> dict[str, str]:
    """Authorize once and return the connected channel without uploading."""
    if not client_secrets.is_file():
        raise FileNotFoundError("Не найден client_secrets.json")
    try:
        from googleapiclient.discovery import build
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Не установлен google-api-python-client. Запустите setup.ps1") from exc
    credentials = _credentials(client_secrets, token_file, progress=progress)
    youtube = build("youtube", "v3", credentials=credentials, cache_discovery=False)
    response = youtube.channels().list(part="snippet", mine=True, maxResults=1).execute()
    item = (response.get("items") or [{}])[0]
    channel_id = str(item.get("id") or "")
    title = str((item.get("snippet") or {}).get("title") or "YouTube")
    if not channel_id:
        raise RuntimeError("YouTube не вернул канал для выбранного аккаунта")
    return {"account_id": channel_id, "account_name": title}


def fetch_youtube_statistics(
    client_secrets: Path,
    token_file: Path,
    video_ids: list[str],
) -> dict[str, dict[str, float | int | str]]:
    """Fetch public counters and owner-only retention for uploaded Shorts."""
    unique_ids = list(dict.fromkeys(str(item).strip() for item in video_ids if str(item).strip()))
    if not unique_ids:
        return {}
    try:
        from googleapiclient.discovery import build
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Не установлен google-api-python-client. Запустите setup.ps1") from exc
    credentials = _credentials(
        client_secrets,
        token_file,
        allow_interactive=False,
    )
    youtube = build("youtube", "v3", credentials=credentials, cache_discovery=False)
    result: dict[str, dict[str, float | int | str]] = {}
    for offset in range(0, len(unique_ids), 50):
        response = youtube.videos().list(
            part="statistics,snippet,status", id=",".join(unique_ids[offset:offset + 50])
        ).execute()
        for item in response.get("items") or []:
            stats = item.get("statistics") or {}
            video_id = str(item.get("id") or "")
            result[video_id] = {
                "views": int(stats.get("viewCount") or 0),
                "likes": int(stats.get("likeCount") or 0),
                "comments": int(stats.get("commentCount") or 0),
                "shares": 0,
                "saves": 0,
                "average_watch_seconds": 0.0,
                "completion_rate": 0.0,
                "remote_url": f"https://youtu.be/{video_id}",
                "remote_status": str((item.get("status") or {}).get("privacyStatus") or ""),
            }
    # Analytics is owner-only and can occasionally lag behind public counters.
    try:
        analytics = build("youtubeAnalytics", "v2", credentials=credentials, cache_discovery=False)
        end_date = date.today().isoformat()
        for video_id in unique_ids:
            if video_id not in result:
                continue
            try:
                report = analytics.reports().query(
                    ids="channel==MINE",
                    startDate="2006-01-01",
                    endDate=end_date,
                    metrics=(
                        "views,likes,comments,shares,averageViewDuration,"
                        "averageViewPercentage"
                    ),
                    filters=f"video=={video_id}",
                ).execute()
            except Exception:
                continue
            rows = report.get("rows") or []
            if not rows:
                continue
            values = rows[0]
            result[video_id].update({
                "views": int(values[0] or result[video_id]["views"]),
                "likes": int(values[1] or result[video_id]["likes"]),
                "comments": int(values[2] or result[video_id]["comments"]),
                "shares": int(values[3] or 0),
                "average_watch_seconds": round(float(values[4] or 0.0), 3),
                "completion_rate": round(float(values[5] or 0.0), 3),
            })
    except Exception:
        pass
    return result


def _parse_publish_at(value: str) -> str | None:
    if not value:
        return None
    scheduled = datetime.fromisoformat(value)
    if scheduled.tzinfo is None:
        scheduled = scheduled.astimezone()
    if scheduled <= datetime.now(tz=scheduled.tzinfo):
        return None
    utc = scheduled.astimezone(timezone.utc)
    return utc.isoformat(timespec="seconds").replace("+00:00", "Z")


def _upload_one(youtube, row: dict[str, str], progress: Progress) -> str:
    try:
        from googleapiclient.http import MediaFileUpload
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Не установлен google-api-python-client") from exc
    clip_path = Path(row["clip_path"])
    if not clip_path.exists():
        raise FileNotFoundError(f"Клип не найден: {clip_path}")
    status: dict[str, object] = {
        "privacyStatus": "private",
        "selfDeclaredMadeForKids": False,
    }
    publish_at = _parse_publish_at(row.get("scheduled_at", ""))
    if publish_at:
        status["publishAt"] = publish_at
    body = {
        "snippet": {
            "title": row.get("title", clip_path.stem)[:100],
            "description": row.get("description", "")[:5000],
            "categoryId": "10",
        },
        "status": status,
    }
    media = MediaFileUpload(str(clip_path), mimetype="video/mp4", chunksize=8 * 1024 * 1024, resumable=True)
    request = youtube.videos().insert(
        part="snippet,status", body=body, media_body=media, notifySubscribers=False
    )
    response = None
    while response is None:
        upload_status, response = request.next_chunk()
        if upload_status:
            progress(f"  загрузка {upload_status.progress() * 100:.0f}%")
    video_id = response.get("id")
    if not video_id:
        raise RuntimeError(f"YouTube вернул ответ без video id: {response}")
    return str(video_id)


def upload_youtube_schedule(
    schedule_path: Path,
    client_secrets: Path,
    *,
    token_file: Path | None = None,
    progress: Progress = print,
    max_uploads: int | None = None,
) -> list[str]:
    if not schedule_path.exists():
        raise FileNotFoundError(f"Календарь не найден: {schedule_path}")
    if not client_secrets.exists():
        raise FileNotFoundError(
            "Не найден client_secrets.json. Создайте Desktop OAuth client в Google Cloud "
            "и скачайте JSON-файл."
        )
    with schedule_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    pending = [
        row for row in rows
        if row.get("platform", "").lower() == "youtube" and row.get("status", "ready") == "ready"
    ]
    if max_uploads is not None:
        pending = pending[:max_uploads]
    if not pending:
        progress("В календаре нет новых строк YouTube со статусом ready")
        return []

    try:
        from googleapiclient.discovery import build
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Не установлен google-api-python-client. Запустите setup.ps1") from exc
    token_file = token_file or client_secrets.with_name("youtube_token.json")
    credentials = _credentials(client_secrets, token_file, progress=progress)
    youtube = build("youtube", "v3", credentials=credentials, cache_discovery=False)
    uploaded: list[str] = []
    for index, row in enumerate(pending, start=1):
        progress(f"YouTube {index}/{len(pending)}: {row.get('title', '')}")
        try:
            video_id = _upload_one(youtube, row, progress)
        except Exception:
            # Preserve already completed uploads in the CSV before surfacing the failure.
            _rewrite_schedule(schedule_path, rows)
            raise
        row["status"] = "scheduled" if _parse_publish_at(row.get("scheduled_at", "")) else "uploaded_private"
        row["youtube_video_id"] = video_id
        uploaded.append(video_id)
        _rewrite_schedule(schedule_path, rows)
        progress(f"  готово: https://youtu.be/{video_id}")
    return uploaded


def _rewrite_schedule(path: Path, rows: list[dict[str, str]]) -> None:
    extra = []
    for row in rows:
        for key in row:
            if key not in SCHEDULE_FIELDS and key not in extra:
                extra.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*SCHEDULE_FIELDS, *extra])
        writer.writeheader()
        writer.writerows(rows)
