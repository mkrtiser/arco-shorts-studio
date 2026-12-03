from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import asdict, dataclass
from typing import Callable, Iterable

from .config import SearchConfig
from .media import (
    YtDlpLogger,
    assert_youtube_network_access,
    raise_if_youtube_network_blocked,
    ytdlp_runtime_options,
)
from .source_ids import youtube_id_from_url


Progress = Callable[[str], None]
MUSIC_WORDS = {
    "violin", "violinist", "violine", "violon", "skripka", "скрипка", "скрипач",
    "concert", "concerto", "recital", "sonata", "orchestra", "festival", "live",
    "performance", "solo", "classical", "концерт", "исполняет", "оркестр", "соната",
}
DEEP_SEARCH_SUFFIXES = [
    "violin", "violinist", "скрипка", "скрипач", "concert", "concerto",
    "концерт", "recital", "sonata", "соната", "orchestra", "оркестр",
    "festival", "competition", "конкурс", "live", "performance", "classical",
]


@dataclass
class SearchResult:
    video_id: str
    url: str
    title: str
    channel: str
    duration: float | None
    view_count: int | None
    upload_date: str
    thumbnail: str
    confidence: float
    reasons: list[str]
    search_rank: int

    def to_dict(self) -> dict:
        return asdict(self)


def normalize_text(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value.casefold())
    without_marks = "".join(char for char in decomposed if not unicodedata.combining(char))
    return re.sub(r"[^\w]+", " ", without_marks, flags=re.UNICODE).strip()


def _tokens(value: str) -> list[str]:
    return [token for token in normalize_text(value).split() if len(token) > 1]


def _thumbnail(entry: dict) -> str:
    direct = entry.get("thumbnail")
    if direct:
        return str(direct)
    thumbnails = entry.get("thumbnails") or []
    for item in reversed(thumbnails):
        if isinstance(item, dict) and item.get("url"):
            return str(item["url"])
    video_id = entry.get("id")
    return f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg" if video_id else ""


def _deduplicate_text(values: Iterable[str]) -> list[str]:
    unique: list[str] = []
    seen: set[str] = set()
    for value in values:
        clean = " ".join(str(value).split()).strip()
        key = normalize_text(clean)
        if clean and key and key not in seen:
            seen.add(key)
            unique.append(clean)
    return unique


def _deduplicate_queries(values: Iterable[str]) -> list[str]:
    unique: list[str] = []
    seen: set[str] = set()
    for value in values:
        clean = " ".join(str(value).split()).strip()
        key = clean.casefold()
        if clean and key not in seen:
            seen.add(key)
            unique.append(clean)
    return unique


def _automatic_name_variants(names: list[str]) -> list[str]:
    """Add common order and transliteration variants without changing settings."""
    variants: list[str] = list(names)
    for raw_name in names:
        parts = raw_name.split()
        if len(parts) >= 2:
            variants.append(" ".join([parts[-1], *parts[:-1]]))
        if not raw_name.isascii() or len(parts) != 2:
            continue
        first, last = parts
        first_forms = [first]
        if first.casefold() == "sergei":
            first_forms.extend(["Sergey", "Serguei"])
        elif first.casefold() == "sergey":
            first_forms.extend(["Sergei", "Serguei"])
        last_forms = [last]
        lowered_last = last.casefold()
        if lowered_last.endswith("ian"):
            last_forms.append(last[:-3] + "yan")
        elif lowered_last.endswith("yan"):
            last_forms.append(last[:-3] + "ian")
        for last_form in list(last_forms):
            lowered_form = last_form.casefold()
            if "tich" in lowered_form:
                index = lowered_form.index("tich")
                last_forms.append(last_form[:index] + "tch" + last_form[index + 4 :])
        for first_form in first_forms:
            for last_form in last_forms:
                variants.append(f"{first_form} {last_form}")
    return _deduplicate_text(variants)[:24]


def _build_search_queries(name: str, aliases: list[str], config: SearchConfig) -> list[str]:
    explicit_names = _deduplicate_text([name, *aliases])
    all_names = _automatic_name_variants(explicit_names)
    queries: list[str] = []

    # Exact phrases and reversed/transliterated forms find archive uploads whose
    # titles contain nothing except the performer and work name.
    queries.extend(f'"{performer}"' for performer in all_names)
    # Unquoted explicit names tolerate punctuation and extra initials.
    queries.extend(explicit_names)

    suffixes = _deduplicate_text([*config.query_suffixes, *DEEP_SEARCH_SUFFIXES])
    queries.extend(f'"{name}" {suffix}' for suffix in suffixes)
    # Give each manually supplied alias two broad musical searches as well.
    for alias in explicit_names[1:]:
        queries.extend([f'"{alias}" violin', f'"{alias}" концерт'])
    return _deduplicate_queries(queries)[:48]


def rank_search_results(entries: Iterable[dict], names: list[str]) -> list[SearchResult]:
    clean_names = [name.strip() for name in names if name.strip()]
    name_forms = [(normalize_text(name), _tokens(name)) for name in clean_names]
    ranked: list[SearchResult] = []
    aggregated: dict[str, dict] = {}
    for fallback_rank, entry in enumerate(entries, start=1):
        video_id = str(entry.get("id") or "").strip()
        if not video_id:
            continue
        item = dict(entry)
        item["_search_rank"] = int(item.get("_search_rank") or fallback_rank)
        item["_search_hits"] = 1
        if video_id in aggregated:
            previous = aggregated[video_id]
            previous["_search_hits"] = int(previous.get("_search_hits") or 1) + 1
            previous["_search_rank"] = min(
                int(previous.get("_search_rank") or fallback_rank),
                item["_search_rank"],
            )
            for key, value in item.items():
                if value not in (None, "", [], {}) and previous.get(key) in (None, "", [], {}):
                    previous[key] = value
            continue
        aggregated[video_id] = item

    for entry in aggregated.values():
        video_id = str(entry["id"])
        title = str(entry.get("title") or "Без названия")
        channel = str(entry.get("channel") or entry.get("uploader") or "")
        haystack = normalize_text(f"{title} {channel}")
        haystack_tokens = set(haystack.split())
        best_phrase = 0.0
        best_coverage = 0.0
        for phrase, tokens in name_forms:
            if not tokens:
                continue
            best_phrase = max(best_phrase, 1.0 if phrase and phrase in haystack else 0.0)
            best_coverage = max(
                best_coverage,
                sum(1 for token in tokens if token in haystack_tokens) / len(tokens),
            )
        music_hits = sorted(word for word in MUSIC_WORDS if word in haystack_tokens)
        duration_raw = entry.get("duration")
        try:
            duration = float(duration_raw) if duration_raw is not None else None
        except (TypeError, ValueError):
            duration = None
        duration_quality = 1.0 if duration and 60 <= duration <= 7200 else 0.45 if duration else 0.55
        if duration and duration < 45:
            duration_quality = 0.15
        source_rank = int(entry.get("_search_rank") or fallback_rank)
        rank_quality = max(0.0, 1.0 - (source_rank - 1) / 40.0)
        view_count_raw = entry.get("view_count")
        try:
            view_count = int(view_count_raw) if view_count_raw is not None else None
        except (TypeError, ValueError):
            view_count = None
        view_quality = min(1.0, math.log10(max(1, view_count or 1)) / 6.0)
        search_hits = max(1, int(entry.get("_search_hits") or 1))
        repeat_quality = min(8.0, 2.5 * math.log2(search_hits))
        score = (
            18.0 * best_phrase
            + 47.0 * best_coverage
            + 12.0 * min(1.0, len(music_hits) / 2.0)
            + 10.0 * duration_quality
            + 9.0 * rank_quality
            + 4.0 * view_quality
            + repeat_quality
        )
        if best_coverage < 0.5:
            score *= 0.55
        reasons: list[str] = []
        if best_phrase:
            reasons.append("имя целиком в названии или канале")
        elif best_coverage >= 0.5:
            reasons.append("совпадение по имени")
        if music_hits:
            reasons.append("музыкальная запись")
        if duration_quality >= 0.9:
            reasons.append("подходящая длина для поиска моментов")
        if search_hits >= 2:
            reasons.append(f"найдено по {search_hits} вариантам запроса")
        if not reasons:
            reasons.append("найдено по связанному запросу")
        url = str(entry.get("webpage_url") or entry.get("url") or "")
        if not url.startswith("http"):
            url = f"https://www.youtube.com/watch?v={video_id}"
        ranked.append(
            SearchResult(
                video_id=video_id,
                url=url,
                title=title,
                channel=channel,
                duration=duration,
                view_count=view_count,
                upload_date=str(entry.get("upload_date") or ""),
                thumbnail=_thumbnail(entry),
                confidence=round(min(99.0, max(1.0, score)), 1),
                reasons=reasons[:3],
                search_rank=source_rank,
            )
        )
    ranked.sort(key=lambda item: (item.confidence, item.view_count or 0), reverse=True)
    return ranked


def search_youtube_for_performer(
    name: str,
    aliases: list[str],
    config: SearchConfig,
    progress: Progress = print,
) -> list[SearchResult]:
    name = name.strip()
    if not name:
        raise ValueError("Введите имя и фамилию исполнителя")
    assert_youtube_network_access()
    try:
        import yt_dlp
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Не установлен yt-dlp. Запустите setup.ps1") from exc

    names = _deduplicate_text([name, *(alias.strip() for alias in aliases if alias.strip())])
    queries = _build_search_queries(name, aliases, config)
    per_query = max(20, min(30, math.ceil(config.max_results / 4)))
    options = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": "in_playlist",
        "skip_download": True,
        "noplaylist": False,
        "socket_timeout": 15,
        "retries": 2,
        "logger": YtDlpLogger(progress),
        **ytdlp_runtime_options(),
    }
    entries: list[dict] = []
    with yt_dlp.YoutubeDL(options) as downloader:
        for query_index, query in enumerate(queries, start=1):
            progress(f"Поиск YouTube {query_index}/{len(queries)}: {query}")
            try:
                payload = downloader.extract_info(f"ytsearch{per_query}:{query}", download=False)
            except Exception as exc:
                raise_if_youtube_network_blocked(exc)
                progress(f"Запрос пропущен: {type(exc).__name__}")
                continue
            for position, entry in enumerate((payload or {}).get("entries") or [], start=1):
                if isinstance(entry, dict):
                    item = dict(entry)
                    item["_search_rank"] = position
                    entries.append(item)
    if not entries:
        raise RuntimeError("YouTube не вернул результатов. Проверьте интернет или варианты написания имени")
    ranked = rank_search_results(entries, names)
    progress(
        f"Глубокий поиск завершён: {len(queries)} запросов, "
        f"{len(ranked)} уникальных записей"
    )
    return ranked[: config.max_results]


def inspect_youtube_url(url: str, progress: Progress = print) -> SearchResult:
    """Validate one user-supplied YouTube video and fetch lightweight metadata."""
    clean = str(url or "").strip()
    video_id = youtube_id_from_url(clean)
    if not video_id:
        raise ValueError(
            "Вставьте ссылку на отдельное видео YouTube, например "
            "https://www.youtube.com/watch?v=…"
        )
    assert_youtube_network_access()
    try:
        import yt_dlp
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Не установлен yt-dlp. Запустите setup.ps1") from exc

    progress("Проверяю добавленную ссылку YouTube…")
    options = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "noplaylist": True,
        "socket_timeout": 15,
        "retries": 2,
        "logger": YtDlpLogger(progress),
        **ytdlp_runtime_options(),
    }
    try:
        with yt_dlp.YoutubeDL(options) as downloader:
            payload = downloader.extract_info(clean, download=False)
    except Exception as exc:
        raise_if_youtube_network_blocked(exc)
        raise
    if not isinstance(payload, dict):
        raise RuntimeError("YouTube не вернул сведения об этой записи")
    resolved_id = str(payload.get("id") or video_id).strip()
    if not resolved_id:
        raise RuntimeError("Не удалось определить идентификатор видео YouTube")
    duration_raw = payload.get("duration")
    views_raw = payload.get("view_count")
    result = SearchResult(
        video_id=resolved_id,
        url=f"https://www.youtube.com/watch?v={resolved_id}",
        title=str(payload.get("title") or f"YouTube {resolved_id}"),
        channel=str(payload.get("channel") or payload.get("uploader") or "YouTube"),
        duration=float(duration_raw) if duration_raw is not None else None,
        view_count=int(views_raw) if views_raw is not None else None,
        upload_date=str(payload.get("upload_date") or ""),
        thumbnail=_thumbnail(payload),
        confidence=100.0,
        reasons=["добавлено по вашей ссылке", "выбрано вручную"],
        search_rank=0,
    )
    progress(f"Добавлена запись: {result.title}")
    return result
