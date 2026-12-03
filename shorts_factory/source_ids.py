from __future__ import annotations

from urllib.parse import parse_qs, urlparse


def youtube_id_from_url(url: str) -> str:
    parsed = urlparse(str(url or ""))
    hostname = (parsed.hostname or "").casefold()
    if hostname in {"youtu.be", "www.youtu.be"}:
        return parsed.path.strip("/").split("/")[0]
    if "youtube" in hostname:
        if parsed.path.startswith("/shorts/") or parsed.path.startswith("/embed/"):
            parts = parsed.path.strip("/").split("/")
            return parts[1] if len(parts) > 1 else ""
        return (parse_qs(parsed.query).get("v") or [""])[0]
    return ""


def source_keys(source: str) -> set[str]:
    """Return stable aliases used to match a source across different URL forms."""
    text = str(source or "").strip()
    keys = {text} if text else set()
    video_id = youtube_id_from_url(text)
    if video_id:
        keys.add(f"youtube:{video_id}")
    return keys
