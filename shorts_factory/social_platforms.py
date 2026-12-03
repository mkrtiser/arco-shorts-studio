from __future__ import annotations

import csv
import hashlib
import http.client
import json
import math
import secrets
import ssl
import subprocess
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

from .report import SCHEDULE_FIELDS


Progress = Callable[[str], None]
PublicationCallback = Callable[[dict[str, Any]], None]
META_DEFAULT_VERSION = "v24.0"
TIKTOK_BASE = "https://open.tiktokapis.com"
TIKTOK_AUTHORIZE = "https://www.tiktok.com/v2/auth/authorize/"
TIKTOK_SCOPES = ("user.info.basic", "video.list", "video.publish")
TIKTOK_CHUNK_SIZE = 16 * 1024 * 1024


def credentials_path(project_root: Path) -> Path:
    return project_root / "state" / "platform_credentials.json"


def _load_store(project_root: Path) -> dict[str, Any]:
    path = credentials_path(project_root)
    if not path.is_file():
        return {"version": 1, "instagram": {}, "tiktok": {}, "accounts": {}}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"version": 1, "instagram": {}, "tiktok": {}, "accounts": {}}
    if not isinstance(loaded, dict):
        return {"version": 1, "instagram": {}, "tiktok": {}, "accounts": {}}
    loaded.setdefault("version", 1)
    loaded.setdefault("instagram", {})
    loaded.setdefault("tiktok", {})
    loaded.setdefault("accounts", {})
    return loaded


def _save_store(project_root: Path, data: dict[str, Any]) -> None:
    path = credentials_path(project_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def platform_credentials(project_root: Path, platform: str) -> dict[str, Any]:
    return deepcopy(_load_store(project_root).get(platform) or {})


def integration_status(project_root: Path) -> dict[str, dict[str, Any]]:
    store = _load_store(project_root)
    accounts = store.get("accounts") or {}
    youtube_configured = (project_root / "client_secrets.json").is_file()
    youtube_connected = (project_root / "youtube_token.json").is_file()
    instagram = store.get("instagram") or {}
    tiktok = store.get("tiktok") or {}
    instagram_account = accounts.get("instagram") or {}
    tiktok_account = accounts.get("tiktok") or {}

    def status(
        key: str,
        *,
        configured: bool,
        connected: bool,
        capabilities: list[str],
        setup_hint: str,
    ) -> dict[str, Any]:
        account = accounts.get(key) or {}
        return {
            "platform": key,
            "configured": configured,
            "connected": connected,
            "can_publish": connected,
            "can_read_stats": connected,
            "account_name": str(account.get("account_name") or ""),
            "account_id": str(account.get("account_id") or ""),
            "last_checked": str(account.get("last_checked") or ""),
            "last_error": str(account.get("last_error") or ""),
            "capabilities": capabilities,
            "setup_hint": setup_hint,
        }

    return {
        "youtube": status(
            "youtube",
            configured=youtube_configured,
            connected=youtube_configured and youtube_connected,
            capabilities=["публикация", "просмотры", "лайки", "комментарии", "удержание"],
            setup_hint=(
                "Нажмите «Войти в YouTube» — в Arco появится одна официальная ссылка Google"
                if youtube_configured else "Положите client_secrets.json рядом со start.bat"
            ),
        ),
        "instagram": status(
            "instagram",
            configured=bool(instagram.get("access_token") and instagram.get("user_id")),
            connected=bool(
                instagram.get("access_token") and instagram.get("user_id")
                and instagram_account.get("account_id") and not instagram_account.get("last_error")
            ),
            capabilities=["Reels", "просмотры", "охват", "лайки", "комментарии", "отправки", "сохранения", "время просмотра"],
            setup_hint="Нужен Professional-аккаунт и токен Meta с правами публикации и insights",
        ),
        "tiktok": status(
            "tiktok",
            configured=bool(
                tiktok.get("access_token")
                or (tiktok.get("client_key") and tiktok.get("client_secret"))
            ),
            connected=bool(
                tiktok.get("access_token") and tiktok_account.get("account_id")
                and not tiktok_account.get("last_error")
            ),
            capabilities=["публикация", "просмотры", "лайки", "комментарии", "репосты"],
            setup_hint=(
                "Добавьте Login Kit, Display API и Content Posting API: "
                "user.info.basic, video.list, video.publish"
            ),
        ),
    }


def save_tiktok_client(
    project_root: Path,
    *,
    client_key: str,
    client_secret: str,
    privacy_level: str = "PUBLIC_TO_EVERYONE",
) -> dict[str, Any]:
    key = client_key.strip()
    secret = client_secret.strip()
    if not key or not secret:
        raise ValueError("Укажите Client key и Client secret из TikTok Developer Portal")
    store = _load_store(project_root)
    previous = store.get("tiktok") or {}
    changed_app = bool(previous.get("client_key") and previous.get("client_key") != key)
    tiktok = {} if changed_app else dict(previous)
    tiktok.update({
        "client_key": key,
        "client_secret": secret,
        "privacy_level": privacy_level or "PUBLIC_TO_EVERYONE",
    })
    store["tiktok"] = tiktok
    account = store.setdefault("accounts", {}).setdefault("tiktok", {})
    account.update({"last_checked": "", "last_error": ""})
    _save_store(project_root, store)
    return integration_status(project_root)["tiktok"]


def begin_tiktok_oauth(project_root: Path, redirect_uri: str) -> str:
    store = _load_store(project_root)
    tiktok = store.get("tiktok") or {}
    client_key = str(tiktok.get("client_key") or "").strip()
    client_secret = str(tiktok.get("client_secret") or "").strip()
    if not client_key or not client_secret:
        raise ValueError("Сначала сохраните Client key и Client secret TikTok")
    parsed = urlparse(redirect_uri)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in {"127.0.0.1", "localhost"}:
        raise ValueError("Redirect URI TikTok должен вести на localhost или 127.0.0.1")
    state = secrets.token_urlsafe(32)
    verifier = secrets.token_urlsafe(64)[:96]
    challenge = hashlib.sha256(verifier.encode("ascii")).hexdigest()
    tiktok["oauth"] = {
        "state": state,
        "code_verifier": verifier,
        "redirect_uri": redirect_uri,
        "started_at": int(time.time()),
    }
    store["tiktok"] = tiktok
    _save_store(project_root, store)
    parameters = {
        'client_key': client_key,
        'response_type': 'code',
        'scope': ','.join(TIKTOK_SCOPES),
        'redirect_uri': redirect_uri,
        'state': state,
        'code_challenge': challenge,
        'code_challenge_method': 'S256',
        'disable_auto_auth': 1,
    }
    return f"{TIKTOK_AUTHORIZE}?{urlencode(parameters)}"


def complete_tiktok_oauth(
    project_root: Path,
    *,
    code: str,
    state: str,
    error: str = "",
    error_description: str = "",
) -> dict[str, Any]:
    if error:
        raise RuntimeError(error_description or error)
    store = _load_store(project_root)
    tiktok = store.get("tiktok") or {}
    oauth = tiktok.get("oauth") or {}
    if not state or not secrets.compare_digest(state, str(oauth.get("state") or "")):
        raise RuntimeError("TikTok вернул неверный state; начните вход заново")
    if int(time.time()) - int(oauth.get("started_at") or 0) > 900:
        raise RuntimeError("Ссылка TikTok устарела; начните вход заново")
    if not code:
        raise RuntimeError("TikTok не вернул код авторизации")
    token = _request_json(
        f"{TIKTOK_BASE}/v2/oauth/token/",
        method="POST",
        form={
            "client_key": tiktok.get("client_key"),
            "client_secret": tiktok.get("client_secret"),
            "code": code,
            "grant_type": "authorization_code",
            "redirect_uri": oauth.get("redirect_uri"),
            "code_verifier": oauth.get("code_verifier"),
        },
    )
    now = int(time.time())
    tiktok.update({
        "access_token": str(token.get("access_token") or ""),
        "refresh_token": str(token.get("refresh_token") or ""),
        "open_id": str(token.get("open_id") or ""),
        "scope": str(token.get("scope") or ""),
        "expires_at": now + int(token.get("expires_in") or 0),
        "refresh_expires_at": now + int(token.get("refresh_expires_in") or 0),
    })
    tiktok.pop("oauth", None)
    store["tiktok"] = tiktok
    _save_store(project_root, store)
    return probe_platform(project_root, "tiktok")


def _tiktok_access_token(project_root: Path) -> str:
    store = _load_store(project_root)
    tiktok = store.get("tiktok") or {}
    token = str(tiktok.get("access_token") or "")
    expires_at = int(tiktok.get("expires_at") or 0)
    if token and (not expires_at or expires_at > int(time.time()) + 300):
        return token
    refresh_token = str(tiktok.get("refresh_token") or "")
    if not refresh_token:
        return token
    refreshed = _request_json(
        f"{TIKTOK_BASE}/v2/oauth/token/",
        method="POST",
        form={
            "client_key": tiktok.get("client_key"),
            "client_secret": tiktok.get("client_secret"),
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
        },
    )
    now = int(time.time())
    tiktok.update({
        "access_token": str(refreshed.get("access_token") or token),
        "refresh_token": str(refreshed.get("refresh_token") or refresh_token),
        "open_id": str(refreshed.get("open_id") or tiktok.get("open_id") or ""),
        "scope": str(refreshed.get("scope") or tiktok.get("scope") or ""),
        "expires_at": now + int(refreshed.get("expires_in") or 0),
        "refresh_expires_at": now + int(refreshed.get("refresh_expires_in") or 0),
    })
    store["tiktok"] = tiktok
    _save_store(project_root, store)
    return str(tiktok.get("access_token") or "")


def save_platform_credentials(
    project_root: Path, platform: str, payload: dict[str, Any]
) -> dict[str, Any]:
    if platform not in {"instagram", "tiktok"}:
        raise ValueError("Через эту форму подключаются только Instagram и TikTok")
    token = str(payload.get("access_token") or "").strip()
    if not token:
        raise ValueError("Вставьте access token")
    store = _load_store(project_root)
    if platform == "instagram":
        user_id = str(payload.get("user_id") or "").strip()
        if not user_id:
            raise ValueError("Укажите ID профессионального Instagram-аккаунта")
        origin = str(payload.get("graph_origin") or "https://graph.instagram.com").rstrip("/")
        if origin not in {"https://graph.instagram.com", "https://graph.facebook.com"}:
            origin = "https://graph.instagram.com"
        store[platform] = {
            "access_token": token,
            "user_id": user_id,
            "graph_origin": origin,
            "api_version": str(payload.get("api_version") or META_DEFAULT_VERSION).strip(),
        }
    else:
        store[platform] = {
            "access_token": token,
            "privacy_level": str(payload.get("privacy_level") or "PUBLIC_TO_EVERYONE"),
        }
    account = store.setdefault("accounts", {}).setdefault(platform, {})
    account.update({"last_checked": "", "last_error": ""})
    _save_store(project_root, store)
    return integration_status(project_root)[platform]


def disconnect_platform(project_root: Path, platform: str) -> dict[str, Any]:
    if platform not in {"instagram", "tiktok"}:
        raise ValueError("Эту платформу нельзя отключить здесь")
    store = _load_store(project_root)
    store[platform] = {}
    (store.get("accounts") or {}).pop(platform, None)
    _save_store(project_root, store)
    return integration_status(project_root)[platform]


def _remember_probe(
    project_root: Path,
    platform: str,
    *,
    account_id: str = "",
    account_name: str = "",
    error: str = "",
) -> None:
    store = _load_store(project_root)
    account = store.setdefault("accounts", {}).setdefault(platform, {})
    account.update({
        "account_id": account_id or str(account.get("account_id") or ""),
        "account_name": account_name or str(account.get("account_name") or ""),
        "last_checked": datetime.now().isoformat(timespec="seconds"),
        "last_error": error,
    })
    _save_store(project_root, store)


def remember_account(
    project_root: Path,
    platform: str,
    *,
    account_id: str,
    account_name: str,
) -> None:
    _remember_probe(
        project_root,
        platform,
        account_id=account_id,
        account_name=account_name,
    )


def _api_error(error: Exception) -> RuntimeError:
    if isinstance(error, HTTPError):
        try:
            body = error.read().decode("utf-8", "replace")
            parsed = json.loads(body)
            detail = parsed.get("error") or parsed
        except Exception:
            detail = str(error)
        return RuntimeError(f"API вернул HTTP {error.code}: {detail}")
    if isinstance(error, URLError):
        return RuntimeError(f"Не удалось связаться с API: {error.reason}")
    return RuntimeError(str(error))


def _request_json(
    url: str,
    *,
    method: str = "GET",
    token: str = "",
    json_body: dict[str, Any] | None = None,
    form: dict[str, Any] | None = None,
    timeout: float = 45.0,
) -> dict[str, Any]:
    headers = {"Accept": "application/json", "User-Agent": "ArcoShortsStudio/1.0"}
    body: bytes | None = None
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if json_body is not None:
        headers["Content-Type"] = "application/json; charset=utf-8"
        body = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
    elif form is not None:
        headers["Content-Type"] = "application/x-www-form-urlencoded"
        body = urlencode({key: value for key, value in form.items() if value is not None}).encode("utf-8")
    request = Request(url, data=body, headers=headers, method=method)
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", "replace")
    except (HTTPError, URLError) as exc:
        raise _api_error(exc) from exc
    try:
        parsed = json.loads(raw or "{}")
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"API вернул не JSON: {raw[:180]}") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError("API вернул неожиданный ответ")
    api_error = parsed.get("error")
    if api_error:
        harmless = (
            isinstance(api_error, dict)
            and str(api_error.get("code") or "").casefold() in {"ok", "0"}
        )
        if not harmless:
            raise RuntimeError(f"API: {api_error}")
    return parsed


def _graph_url(credentials: dict[str, Any], path: str) -> str:
    origin = str(credentials.get("graph_origin") or "https://graph.instagram.com").rstrip("/")
    version = str(credentials.get("api_version") or META_DEFAULT_VERSION).strip("/")
    return f"{origin}/{version}/{path.lstrip('/')}"


def probe_platform(project_root: Path, platform: str) -> dict[str, Any]:
    credentials = platform_credentials(project_root, platform)
    try:
        if platform == "instagram":
            user_id = str(credentials.get("user_id") or "")
            token = str(credentials.get("access_token") or "")
            if not user_id or not token:
                raise ValueError("Instagram ещё не настроен")
            response = _request_json(
                _graph_url(credentials, f"{user_id}?fields=id,username,account_type"), token=token
            )
            _remember_probe(
                project_root, platform,
                account_id=str(response.get("id") or user_id),
                account_name=str(response.get("username") or "Instagram Professional"),
            )
        elif platform == "tiktok":
            token = _tiktok_access_token(project_root)
            if not token:
                raise ValueError("TikTok ещё не настроен")
            creator = _tiktok_creator_info(token)
            _remember_probe(
                project_root, platform,
                account_id=str(creator.get("creator_username") or creator.get("creator_nickname") or "tiktok"),
                account_name=str(creator.get("creator_nickname") or creator.get("creator_username") or "TikTok"),
            )
        else:
            raise ValueError("Неизвестная платформа")
    except Exception as exc:
        _remember_probe(project_root, platform, error=str(exc))
        raise
    return integration_status(project_root)[platform]


def _post_file(
    url: str,
    path: Path,
    headers: dict[str, str],
    progress: Progress,
) -> dict[str, Any]:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise RuntimeError("API вернул небезопасный адрес загрузки")
    target = parsed.path + (f"?{parsed.query}" if parsed.query else "")
    size = path.stat().st_size
    connection = http.client.HTTPSConnection(
        parsed.hostname, parsed.port or 443, timeout=90, context=ssl.create_default_context()
    )
    connection.putrequest("POST", target)
    connection.putheader("Content-Length", str(size))
    connection.putheader("Content-Type", "application/octet-stream")
    for key, value in headers.items():
        connection.putheader(key, value)
    connection.endheaders()
    sent = 0
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            connection.send(block)
            sent += len(block)
            progress(f"  загрузка {100.0 * sent / max(1, size):.0f}%")
    response = connection.getresponse()
    raw = response.read().decode("utf-8", "replace")
    connection.close()
    if not 200 <= response.status < 300:
        raise RuntimeError(f"Instagram upload HTTP {response.status}: {raw[:500]}")
    try:
        parsed_response = json.loads(raw or "{}")
    except json.JSONDecodeError:
        parsed_response = {"response": raw}
    return parsed_response if isinstance(parsed_response, dict) else {}


def _instagram_compatible_copy(
    project_root: Path, clip_path: Path, progress: Progress
) -> Path:
    """Keep the 60 FPS video bit-for-bit and fit audio to Meta's Reel limit."""
    try:
        import imageio_ffmpeg
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Для Instagram-версии нужен ffmpeg. Запустите setup.ps1") from exc
    destination = project_root / "output" / "instagram_uploads"
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / f"{clip_path.stem}_instagram.mp4"
    if target.is_file() and target.stat().st_mtime_ns >= clip_path.stat().st_mtime_ns:
        return target
    temporary = target.with_suffix(".tmp.mp4")
    temporary.unlink(missing_ok=True)
    progress("Instagram: готовлю совместимую копию — видео и 60 FPS без перекодирования…")
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", str(clip_path),
        "-map", "0:v:0", "-map", "0:a:0?", "-c:v", "copy",
        "-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart", "-map_metadata", "-1", str(temporary),
    ]
    completed = subprocess.run(
        command, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if completed.returncode != 0 or not temporary.is_file():
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            "Не удалось подготовить Instagram-совместимый MP4: "
            + (completed.stderr or "ffmpeg error")[-600:]
        )
    temporary.replace(target)
    return target


def publish_instagram_reel(
    project_root: Path,
    clip_path: Path,
    caption: str,
    progress: Progress,
) -> dict[str, Any]:
    credentials = platform_credentials(project_root, "instagram")
    token = str(credentials.get("access_token") or "")
    user_id = str(credentials.get("user_id") or "")
    if not token or not user_id:
        raise ValueError("Сначала подключите Instagram API")
    if not clip_path.is_file():
        raise FileNotFoundError(f"MP4 не найден: {clip_path}")
    clip_path = _instagram_compatible_copy(project_root, clip_path, progress)
    if clip_path.stat().st_size > 1_000_000_000:
        raise ValueError("Instagram принимает Reels размером не более 1 ГБ")
    progress("Instagram: создаю контейнер Reels…")
    container = _request_json(
        _graph_url(credentials, f"{user_id}/media"),
        method="POST",
        token=token,
        form={
            "media_type": "REELS",
            "upload_type": "resumable",
            "caption": caption[:2200],
            "share_to_feed": "true",
        },
    )
    container_id = str(container.get("id") or "")
    upload_uri = str(container.get("uri") or "")
    if not container_id or not upload_uri:
        raise RuntimeError(f"Instagram не вернул контейнер и upload URI: {container}")
    progress("Instagram: отправляю локальный MP4…")
    _post_file(
        upload_uri,
        clip_path,
        {"Authorization": f"OAuth {token}", "offset": "0", "file_size": str(clip_path.stat().st_size)},
        progress,
    )
    for attempt in range(31):
        status = _request_json(
            _graph_url(credentials, f"{container_id}?fields=id,status,status_code,video_status"),
            token=token,
        )
        code = str(status.get("status_code") or "").upper()
        progress(f"Instagram: обработка файла — {code or 'ожидание'}")
        if code == "FINISHED":
            break
        if code in {"ERROR", "EXPIRED"}:
            raise RuntimeError(f"Instagram не обработал Reel: {status.get('status') or code}")
        if attempt == 30:
            raise RuntimeError("Instagram обрабатывает Reel дольше 90 секунд; попробуйте публикацию снова")
        time.sleep(3)
    published = _request_json(
        _graph_url(credentials, f"{user_id}/media_publish"),
        method="POST",
        token=token,
        form={"creation_id": container_id},
    )
    media_id = str(published.get("id") or "")
    if not media_id:
        raise RuntimeError(f"Instagram не вернул ID опубликованного Reel: {published}")
    details = _request_json(
        _graph_url(credentials, f"{media_id}?fields=id,permalink,timestamp"), token=token
    )
    return {
        "platform": "instagram",
        "remote_id": media_id,
        "container_id": container_id,
        "remote_url": str(details.get("permalink") or ""),
        "status": "published",
        "published_at": str(details.get("timestamp") or datetime.now().isoformat(timespec="seconds")),
    }


def _tiktok_put_chunk(
    upload_url: str, data: bytes, start: int, total: int
) -> None:
    end = start + len(data) - 1
    request = Request(
        upload_url,
        data=data,
        method="PUT",
        headers={
            "Content-Type": "video/mp4",
            "Content-Length": str(len(data)),
            "Content-Range": f"bytes {start}-{end}/{total}",
        },
    )
    try:
        with urlopen(request, timeout=120) as response:
            response.read()
    except (HTTPError, URLError) as exc:
        raise _api_error(exc) from exc


def _tiktok_creator_info(token: str) -> dict[str, Any]:
    response = _request_json(
        f"{TIKTOK_BASE}/v2/post/publish/creator_info/query/",
        method="POST",
        token=token,
        json_body={},
    )
    return response.get("data") or {}


def publish_tiktok_video(
    project_root: Path,
    clip_path: Path,
    title: str,
    progress: Progress,
) -> dict[str, Any]:
    credentials = platform_credentials(project_root, "tiktok")
    token = _tiktok_access_token(project_root)
    if not token:
        raise ValueError("Сначала подключите TikTok API")
    if not clip_path.is_file():
        raise FileNotFoundError(f"MP4 не найден: {clip_path}")
    creator = _tiktok_creator_info(token)
    allowed = [str(item) for item in creator.get("privacy_level_options") or []]
    requested = str(credentials.get("privacy_level") or "PUBLIC_TO_EVERYONE")
    privacy = requested if requested in allowed else (
        "PUBLIC_TO_EVERYONE" if "PUBLIC_TO_EVERYONE" in allowed else
        "SELF_ONLY" if "SELF_ONLY" in allowed else
        (allowed[0] if allowed else "SELF_ONLY")
    )
    total = clip_path.stat().st_size
    chunk_size = total if total < 5 * 1024 * 1024 else TIKTOK_CHUNK_SIZE
    chunk_count = max(1, math.ceil(total / chunk_size))
    progress(f"TikTok: создаю публикацию ({privacy})…")
    initialized = _request_json(
        f"{TIKTOK_BASE}/v2/post/publish/video/init/",
        method="POST",
        token=token,
        json_body={
            "post_info": {
                "title": title[:2200],
                "privacy_level": privacy,
                "disable_duet": bool(creator.get("duet_disabled", False)),
                "disable_comment": bool(creator.get("comment_disabled", False)),
                "disable_stitch": bool(creator.get("stitch_disabled", False)),
            },
            "source_info": {
                "source": "FILE_UPLOAD",
                "video_size": total,
                "chunk_size": chunk_size,
                "total_chunk_count": chunk_count,
            },
        },
    )
    data = initialized.get("data") or {}
    publish_id = str(data.get("publish_id") or "")
    upload_url = str(data.get("upload_url") or "")
    if not publish_id or not upload_url:
        raise RuntimeError(f"TikTok не вернул адрес загрузки: {initialized}")
    with clip_path.open("rb") as handle:
        for index in range(chunk_count):
            block = handle.read(chunk_size)
            if not block:
                break
            _tiktok_put_chunk(upload_url, block, index * chunk_size, total)
            progress(f"TikTok: загружено {100.0 * (index + 1) / chunk_count:.0f}%")
    status = fetch_tiktok_publish_status(token, publish_id)
    post_ids = status.get("publicaly_available_post_id") or status.get("publicly_available_post_id") or []
    post_id = str(post_ids[0]) if post_ids else ""
    return {
        "platform": "tiktok",
        "remote_id": post_id or publish_id,
        "publish_id": publish_id,
        "post_id": post_id,
        "remote_url": f"https://www.tiktok.com/@me/video/{post_id}" if post_id else "",
        "status": str(status.get("status") or "processing").casefold(),
        "privacy_level": privacy,
        "published_at": datetime.now().isoformat(timespec="seconds"),
    }


def fetch_tiktok_publish_status(token: str, publish_id: str) -> dict[str, Any]:
    response = _request_json(
        f"{TIKTOK_BASE}/v2/post/publish/status/fetch/",
        method="POST",
        token=token,
        json_body={"publish_id": publish_id},
    )
    return response.get("data") or {}


def _schedule_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _rewrite_schedule(path: Path, rows: list[dict[str, str]]) -> None:
    fields = list(SCHEDULE_FIELDS)
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def publish_schedule_platform(
    project_root: Path,
    schedule_path: Path,
    platform: str,
    *,
    progress: Progress = print,
    callback: PublicationCallback | None = None,
) -> list[dict[str, Any]]:
    if platform not in {"instagram", "tiktok"}:
        raise ValueError("Поддерживаются Instagram и TikTok")
    rows = _schedule_rows(schedule_path)
    pending = [
        row for row in rows
        if str(row.get("platform") or "").casefold() == platform
        and str(row.get("status") or "ready").casefold() in {"ready", "failed"}
    ]
    if not pending:
        progress(f"{platform.title()}: новых клипов для публикации нет")
        return []
    publications: list[dict[str, Any]] = []
    for index, row in enumerate(pending, start=1):
        progress(f"{platform.title()} {index}/{len(pending)}: {row.get('title') or row.get('clip_id')}")
        path = Path(str(row.get("clip_path") or ""))
        caption = "\n\n".join(
            part.strip() for part in (str(row.get("title") or ""), str(row.get("description") or ""))
            if part.strip()
        )
        try:
            publication = (
                publish_instagram_reel(project_root, path, caption, progress)
                if platform == "instagram"
                else publish_tiktok_video(project_root, path, caption, progress)
            )
        except Exception as exc:
            row["status"] = "failed"
            row["platform_error"] = str(exc)[:500]
            _rewrite_schedule(schedule_path, rows)
            raise
        publication["clip_id"] = str(row.get("clip_id") or "")
        row.update({
            "status": str(publication.get("status") or "published"),
            "remote_id": str(publication.get("remote_id") or ""),
            "remote_url": str(publication.get("remote_url") or ""),
            "published_at": str(publication.get("published_at") or ""),
            "platform_error": "",
        })
        if publication.get("publish_id"):
            row["publish_id"] = str(publication["publish_id"])
        _rewrite_schedule(schedule_path, rows)
        publications.append(publication)
        if callback:
            callback(publication)
    return publications


def fetch_instagram_statistics(
    project_root: Path, media_ids: list[str]
) -> dict[str, dict[str, Any]]:
    credentials = platform_credentials(project_root, "instagram")
    token = str(credentials.get("access_token") or "")
    if not token:
        raise ValueError("Instagram API не подключён")
    result: dict[str, dict[str, Any]] = {}
    metrics = (
        "views", "reach", "likes", "comments", "shares", "saved",
        "total_interactions", "ig_reels_avg_watch_time", "ig_reels_video_view_total_time",
    )
    for media_id in dict.fromkeys(str(item) for item in media_ids if str(item)):
        base = _request_json(
            _graph_url(credentials, f"{media_id}?fields=id,permalink,like_count,comments_count,timestamp"),
            token=token,
        )
        values: dict[str, Any] = {}
        for metric in metrics:
            try:
                response = _request_json(
                    _graph_url(credentials, f"{media_id}/insights?metric={metric}"), token=token
                )
            except RuntimeError:
                continue
            row = (response.get("data") or [{}])[0]
            raw = row.get("values") or []
            value = raw[0].get("value") if raw and isinstance(raw[0], dict) else row.get("value")
            if value is not None:
                values[metric] = value
        result[media_id] = {
            "views": int(values.get("views") or 0),
            "reach": int(values.get("reach") or 0),
            "likes": int(values.get("likes") or base.get("like_count") or 0),
            "comments": int(values.get("comments") or base.get("comments_count") or 0),
            "shares": int(values.get("shares") or 0),
            "saves": int(values.get("saved") or 0),
            "interactions": int(values.get("total_interactions") or 0),
            "average_watch_seconds": round(float(values.get("ig_reels_avg_watch_time") or 0.0) / 1000.0, 3),
            "total_watch_seconds": round(float(values.get("ig_reels_video_view_total_time") or 0.0) / 1000.0, 3),
            "completion_rate": 0.0,
            "remote_url": str(base.get("permalink") or ""),
        }
    return result


def fetch_tiktok_statistics(
    project_root: Path,
    publications: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    token = _tiktok_access_token(project_root)
    if not token:
        raise ValueError("TikTok API не подключён")
    post_ids: list[str] = []
    resolved: dict[str, str] = {}
    for publication in publications:
        clip_id = str(publication.get("clip_id") or "")
        post_id = str(publication.get("post_id") or "")
        publish_id = str(publication.get("publish_id") or "")
        if not post_id and publish_id:
            try:
                status = fetch_tiktok_publish_status(token, publish_id)
            except RuntimeError:
                status = {}
            candidates = status.get("publicaly_available_post_id") or status.get("publicly_available_post_id") or []
            if candidates:
                post_id = str(candidates[0])
        if post_id:
            post_ids.append(post_id)
            if clip_id:
                resolved[clip_id] = post_id
    result: dict[str, dict[str, Any]] = {}
    fields = "id,title,like_count,comment_count,share_count,view_count,create_time,video_description"
    for offset in range(0, len(post_ids), 20):
        response = _request_json(
            f"{TIKTOK_BASE}/v2/video/query/?fields={fields}",
            method="POST",
            token=token,
            json_body={"filters": {"video_ids": post_ids[offset:offset + 20]}},
        )
        for video in (response.get("data") or {}).get("videos") or []:
            video_id = str(video.get("id") or "")
            result[video_id] = {
                "views": int(video.get("view_count") or 0),
                "likes": int(video.get("like_count") or 0),
                "comments": int(video.get("comment_count") or 0),
                "shares": int(video.get("share_count") or 0),
                "saves": 0,
                "average_watch_seconds": 0.0,
                "completion_rate": 0.0,
                "remote_url": f"https://www.tiktok.com/@me/video/{video_id}",
            }
    return result, resolved
