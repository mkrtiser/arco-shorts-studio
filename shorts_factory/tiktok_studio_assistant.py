from __future__ import annotations

import json
import math
import re
import subprocess
import time
import unicodedata
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable
from urllib.error import URLError
from urllib.request import urlopen

from .instagram_assistant import _CdpPage, _edge_executable, _free_local_port


Progress = Callable[[str], None]
TIKTOK_STUDIO_CONTENT_URL = "https://www.tiktok.com/tiktokstudio/content"
_VIDEO_ID = re.compile(r"/video/(\d+)")
_TIME_CODE = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)")


def _cdp_ready(port: int) -> bool:
    try:
        with urlopen(f"http://127.0.0.1:{port}/json/version", timeout=0.6) as response:
            return response.status == 200
    except (OSError, URLError):
        return False


def _assistant_state_path(project_root: Path) -> Path:
    return project_root / "state" / "tiktok_studio_browser.json"


def _existing_browser_port(project_root: Path) -> int | None:
    state_path = _assistant_state_path(project_root)
    if not state_path.is_file():
        return None
    try:
        port = int(json.loads(state_path.read_text(encoding="utf-8")).get("port") or 0)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    return port if port > 0 and _cdp_ready(port) else None


def _start_edge(project_root: Path) -> int:
    port = _free_local_port()
    profile = project_root / "state" / "tiktok_studio_edge_profile"
    profile.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen(
        [
            str(_edge_executable()),
            f"--remote-debugging-port={port}",
            f"--user-data-dir={profile}",
            "--no-first-run",
            "--disable-features=msEdgeFirstRunExperience",
            "--remote-allow-origins=*",
            "--start-maximized",
            TIKTOK_STUDIO_CONTENT_URL,
        ],
        creationflags=0,
    )
    state_path = _assistant_state_path(project_root)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(
        json.dumps({"port": port, "pid": process.pid}, indent=2) + "\n",
        encoding="utf-8",
    )
    for _ in range(80):
        if _cdp_ready(port):
            return port
        if process.poll() is not None:
            break
        time.sleep(0.25)
    raise RuntimeError("Не удалось открыть отдельное окно Edge для TikTok Studio")


def _page_websocket(port: int) -> str:
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        try:
            with urlopen(f"http://127.0.0.1:{port}/json/list", timeout=1.0) as response:
                targets = json.loads(response.read().decode("utf-8"))
        except (OSError, URLError, json.JSONDecodeError):
            time.sleep(0.25)
            continue
        pages = [item for item in targets if item.get("type") == "page"]
        tiktok = [item for item in pages if "tiktok.com" in str(item.get("url") or "")]
        selected = (tiktok or pages)[-1] if (tiktok or pages) else {}
        websocket = str(selected.get("webSocketDebuggerUrl") or "")
        if websocket:
            return websocket
        time.sleep(0.25)
    raise RuntimeError("Edge открылся, но вкладка TikTok Studio недоступна")


_LOGIN_VISIBLE = r"""(() => {
  const text = (document.body?.innerText || '').toLocaleLowerCase();
  return location.pathname.includes('/login') ||
    !!document.querySelector('input[type="password"]') ||
    (text.includes('войти') && !location.pathname.includes('/tiktokstudio/'));
})()"""

_POSTS_VISIBLE = "!!document.querySelector('[data-tt=\"components_PostTable_Container\"]')"

_READ_VISIBLE_POSTS = r"""(() =>
  [...document.querySelectorAll('a[data-tt="components_PostInfoCell_a"]')].map(a => {
    const href = a.href || '';
    const id = (href.match(/\/video\/(\d+)/) || [])[1] || '';
    const row = a.closest('[data-tt="components_RowLayout_FlexRow"]');
    const lines = (row?.innerText || '').split('\n').map(x => x.trim()).filter(Boolean);
    const duration = lines.find(x => /^\d{1,2}:\d{2}$/.test(x)) || '';
    const dateNode = row?.querySelector('[data-tt="components_PublishStageLabel_TUXText"]');
    const numeric = lines.filter(x => /^\d[\d\s.,]*$/.test(x));
    return {
      post_id: id,
      remote_url: href,
      caption: (a.innerText || a.textContent || '').trim(),
      duration_text: duration,
      published_label: (dateNode?.innerText || '').trim(),
      views: numeric.length >= 3 ? numeric.at(-3) : '',
      likes: numeric.length >= 2 ? numeric.at(-2) : '',
      comments: numeric.length >= 1 ? numeric.at(-1) : ''
    };
  }).filter(x => x.post_id)
)()"""

_READ_OVERVIEW = r"""(() => ({
  text: document.body?.innerText || '',
  counters: [...document.querySelectorAll('[data-tt="VideoOverviewPage_VideoInfoCard_FlexRow"]')]
    .map(x => (x.innerText || '').trim()).find(x => /^\d[\s\d.,]*$/.test(x)) || '',
  metrics: [...document.querySelectorAll('[data-tt="VideoOverviewPage_VideoMetricsCard_Clickable"]')]
    .map(x => (x.innerText || '').trim()).filter(Boolean)
}))()"""


def _plain_number(value: Any) -> float:
    raw = str(value or "").replace("\u00a0", "").replace(" ", "").strip()
    match = re.fullmatch(r"([\d.,]+)\s*([KkMm]?)", raw)
    if not match:
        return 0.0
    number = match.group(1)
    if number.count(",") == 1 and "." not in number:
        number = number.replace(",", ".")
    else:
        number = number.replace(",", "")
    try:
        result = float(number)
    except ValueError:
        return 0.0
    suffix = match.group(2).casefold()
    return result * ({"k": 1_000.0, "m": 1_000_000.0}.get(suffix, 1.0))


def _duration_seconds(value: str) -> float:
    match = _TIME_CODE.search(str(value or ""))
    if not match:
        return 0.0
    return float(int(match.group(1)) * 60 + int(match.group(2)))


def _published_date(text: str) -> str:
    match = re.search(r"(?:Опубликовано|Published|Pubblicato)\s+(\d{2})[./](\d{2})[./](\d{4})", text)
    if not match:
        return ""
    return f"{match.group(3)}-{match.group(2)}-{match.group(1)}"


def _metric_value(metrics: list[str], labels: tuple[str, ...]) -> str:
    for item in metrics:
        folded = item.casefold()
        for label in labels:
            if folded.startswith(label.casefold()):
                return item[len(label):].strip()
    return ""


def _watch_seconds(value: str) -> float:
    raw = str(value or "")
    hours = re.search(r"([\d.,]+)\s*h", raw, re.I)
    minutes = re.search(r"([\d.,]+)\s*m", raw, re.I)
    seconds = re.search(r"([\d.,]+)\s*s", raw, re.I)
    return round(
        _plain_number(hours.group(1) if hours else 0) * 3600
        + _plain_number(minutes.group(1) if minutes else 0) * 60
        + _plain_number(seconds.group(1) if seconds else 0),
        3,
    )


def _percent_after(text: str, labels: tuple[str, ...]) -> float:
    for label in labels:
        match = re.search(re.escape(label) + r"\s*\n?\s*<?\s*([\d.,]+)%", text, re.I)
        if match:
            return round(_plain_number(match.group(1)), 3)
    return 0.0


def parse_tiktok_studio_overview(
    post: dict[str, Any], overview: dict[str, Any]
) -> dict[str, Any]:
    """Convert the visible TikTok Studio overview into stable Arco fields."""
    text = str(overview.get("text") or "")
    metrics = [str(item) for item in overview.get("metrics") or []]
    counters = re.findall(r"\d[\d.,]*", str(overview.get("counters") or ""))
    average = _metric_value(metrics, (
        "Среднее время просмотра", "Average watch time", "Tempo medio di visualizzazione",
    ))
    completion = _metric_value(metrics, (
        "Просмотрели видео полностью", "Watched full video", "Video guardato per intero",
    ))
    total_watch = _metric_value(metrics, (
        "Общая продолжительность просмотра", "Total play time", "Tempo di riproduzione totale",
    ))
    follows = _metric_value(metrics, (
        "Новые подписчики", "New followers", "Nuovi follower",
    ))
    drop = re.search(
        r"(?:перестали смотреть[^\n]*? в|stopped watching[^\n]*? at|hanno smesso di guardare[^\n]*? a)\s*(\d{1,2}:\d{2})",
        text,
        re.I,
    )
    return {
        "views": int(_plain_number(post.get("views") or (counters[0] if counters else 0))),
        "likes": int(_plain_number(post.get("likes") or (counters[1] if len(counters) > 1 else 0))),
        "comments": int(_plain_number(post.get("comments") or (counters[2] if len(counters) > 2 else 0))),
        "shares": int(_plain_number(counters[3] if len(counters) > 3 else 0)),
        "saves": int(_plain_number(counters[4] if len(counters) > 4 else 0)),
        "follows": int(_plain_number(follows)),
        "average_watch_seconds": _plain_number(average.rstrip("sSсС")),
        "completion_rate": _plain_number(completion.rstrip("%")),
        "total_watch_seconds": _watch_seconds(total_watch),
        "drop_off_seconds": _duration_seconds(drop.group(1) if drop else ""),
        "for_you_percent": _percent_after(text, ("Для вас", "For You", "Per te")),
        "profile_percent": _percent_after(text, ("Личный профиль", "Personal profile", "Profilo personale")),
        "search_percent": _percent_after(text, ("Поиск", "Search", "Ricerca")),
        "duration_seconds": _duration_seconds(str(post.get("duration_text") or "")),
        "published_date": _published_date(text),
        "caption": str(post.get("caption") or "").strip(),
        "remote_url": str(post.get("remote_url") or ""),
        "source": "tiktok_studio",
    }


def _tokens(value: Any) -> set[str]:
    folded = unicodedata.normalize("NFKD", str(value or "")).casefold()
    words = set(re.findall(r"[a-zа-яё0-9]{3,}", folded))
    return words - {
        "violin", "classicalmusic", "shorts", "music", "moment", "яркий",
        "момент", "скрипка", "sergey", "mkrtchyan", "сергей", "мкртчян",
        "lugano", "video", "original", "recording", "concert", "concerto",
    }


def _clip_duration(clip: dict[str, Any]) -> float:
    try:
        return max(0.0, float(clip.get("end") or 0) - float(clip.get("start") or 0))
    except (TypeError, ValueError):
        return 0.0


def _iso_date(value: Any) -> date | None:
    try:
        return datetime.fromisoformat(str(value or "").replace("Z", "+00:00")).date()
    except ValueError:
        return None


def match_tiktok_posts_to_clips(
    posts: list[dict[str, Any]], clips: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Match by remote ID first, then by date, exact duration and musical title."""
    result: list[dict[str, Any]] = []
    used: set[str] = set()
    by_remote: dict[str, dict[str, Any]] = {}
    for clip in clips:
        publication = (clip.get("publications") or {}).get("tiktok") or {}
        remote_id = str(publication.get("remote_id") or publication.get("post_id") or "")
        if remote_id:
            by_remote[remote_id] = clip

    for post in posts:
        post_id = str(post.get("post_id") or "")
        direct = by_remote.get(post_id)
        if direct is not None:
            used.add(str(direct.get("clip_id") or ""))
            result.append({"clip_id": direct["clip_id"], "confidence": 1.0, "post": post})
            continue

        post_duration = float(post.get("duration_seconds") or 0.0)
        post_date = _iso_date(post.get("published_date"))
        post_tokens = _tokens(post.get("caption"))
        ranked: list[tuple[float, dict[str, Any]]] = []
        for clip in clips:
            clip_id = str(clip.get("clip_id") or "")
            if not clip_id or clip_id in used:
                continue
            score = 0.0
            duration = _clip_duration(clip)
            if post_duration and duration:
                difference = abs(post_duration - duration)
                score += max(0.0, 0.48 - 0.09 * difference)
            clip_date = _iso_date(clip.get("created_at"))
            if post_date and clip_date:
                days = abs((post_date - clip_date).days)
                score += 0.38 if days == 0 else 0.24 if days == 1 else 0.10 if days <= 3 else 0.0
            clip_text = " ".join(str(clip.get(key) or "") for key in (
                "title", "description", "source_title", "creative_text",
            ))
            clip_tokens = _tokens(clip_text)
            if post_tokens and clip_tokens:
                overlap = len(post_tokens & clip_tokens) / max(1, min(len(post_tokens), len(clip_tokens)))
                score += 0.34 * overlap
            if clip.get("decision") == "accepted":
                score += 0.05
            ranked.append((score, clip))
        ranked.sort(key=lambda item: item[0], reverse=True)
        if not ranked:
            continue
        best_score, best = ranked[0]
        second_score = ranked[1][0] if len(ranked) > 1 else 0.0
        # Ambiguous same-day/same-length candidates are deliberately left unlinked.
        if best_score < 0.66 or (second_score > 0 and best_score - second_score < 0.08):
            continue
        used.add(str(best.get("clip_id") or ""))
        result.append({
            "clip_id": best["clip_id"],
            "confidence": round(min(1.0, best_score), 3),
            "post": post,
        })
    return result


def read_tiktok_studio_statistics(
    project_root: Path, *, progress: Progress = print
) -> list[dict[str, Any]]:
    """Read visible TikTok Studio analytics without touching cookies or passwords."""
    port = _existing_browser_port(project_root)
    if port is None:
        progress("TikTok Studio: открываю отдельное безопасное окно Edge…")
        port = _start_edge(project_root)
    else:
        progress("TikTok Studio: использую уже открытое окно Edge…")

    page = _CdpPage(_page_websocket(port))
    try:
        page.navigate(TIKTOK_STUDIO_CONTENT_URL)
        if page.evaluate(_LOGIN_VISIBLE):
            progress("TikTok Studio: войдите в открытом Edge один раз; пароль остаётся только в браузере…")
            if not page.wait_for(f"!({_LOGIN_VISIBLE})", seconds=5 * 60):
                raise RuntimeError("Вход в TikTok Studio не завершён за 5 минут")
            page.navigate(TIKTOK_STUDIO_CONTENT_URL)
        if not page.wait_for(_POSTS_VISIBLE, seconds=35):
            raise RuntimeError("TikTok Studio не показал таблицу публикаций")

        page.evaluate("window.scrollTo(0, 0); true")
        posts_by_id: dict[str, dict[str, Any]] = {}
        unchanged = 0
        for _ in range(20):
            visible = page.evaluate(_READ_VISIBLE_POSTS) or []
            before = len(posts_by_id)
            for post in visible:
                post_id = str((post or {}).get("post_id") or "")
                if post_id:
                    posts_by_id[post_id] = dict(post)
            unchanged = unchanged + 1 if len(posts_by_id) == before else 0
            if unchanged >= 3:
                break
            page.evaluate("window.scrollBy(0, Math.max(650, window.innerHeight * 0.8)); true")
            time.sleep(0.45)
        posts = list(posts_by_id.values())
        if not posts:
            raise RuntimeError("В TikTok Studio не найдены опубликованные ролики")
        progress(f"TikTok Studio: найдено {len(posts)} публикаций; читаю удержание…")

        enriched: list[dict[str, Any]] = []
        for index, post in enumerate(posts, start=1):
            post_id = str(post.get("post_id") or "")
            try:
                page.navigate(f"https://www.tiktok.com/tiktokstudio/analytics/{post_id}")
                page.wait_for("document.body && document.body.innerText.length > 120", seconds=25)
                overview = page.evaluate(_READ_OVERVIEW) or {}
                stats = parse_tiktok_studio_overview(post, overview)
                enriched.append({**post, **stats})
                progress(f"TikTok Studio: статистика {index}/{len(posts)}")
            except (RuntimeError, TimeoutError, OSError) as exc:
                progress(f"TikTok Studio: ролик {post_id} пропущен — {exc}")
        return enriched
    finally:
        # Only visible page data is read. Authentication remains in the local
        # Edge profile; cookies and password fields are never requested.
        page.close()
