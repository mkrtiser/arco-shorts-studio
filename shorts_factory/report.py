from __future__ import annotations

import csv
import html
import json
from datetime import date, datetime, time, timedelta
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .config import AppConfig


SCHEDULE_FIELDS = [
    "clip_id", "clip_path", "platform", "scheduled_at", "title", "description",
    "status", "youtube_video_id", "remote_id", "remote_url", "publish_id",
    "published_at", "platform_error",
]


def _timezone(name: str):
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError:
        return datetime.now().astimezone().tzinfo


def posting_slots(count: int, config: AppConfig) -> list[datetime]:
    schedule = config.schedule
    hour, minute = (int(part) for part in schedule.local_time.split(":", 1))
    weekdays = sorted(set(int(day) % 7 for day in schedule.weekdays))
    if schedule.posts_per_week > 0:
        weekdays = weekdays[: schedule.posts_per_week]
    if not weekdays:
        weekdays = [1, 3, 6]
    zone = _timezone(schedule.timezone)
    cursor = date.today() + timedelta(days=1)
    slots: list[datetime] = []
    while len(slots) < count:
        if cursor.weekday() in weekdays:
            slots.append(datetime.combine(cursor, time(hour, minute), tzinfo=zone))
        cursor += timedelta(days=1)
    return slots


def _caption(source_title: str, rank: int, hashtags: list[str]) -> tuple[str, str]:
    clean_title = " ".join(source_title.split()).strip() or "Музыкальный момент"
    if len(clean_title) > 72:
        clean_title = clean_title[:69].rstrip() + "…"
    title = f"{clean_title} — момент #{rank} 🎻 #shorts"
    tags = " ".join(f"#{tag.lstrip('#')}" for tag in hashtags)
    description = f"Выразительный фрагмент исполнения.\n\n{tags}"
    return title, description


def write_schedule(run_dir: Path, clips: list[dict], config: AppConfig) -> Path:
    schedule_path = run_dir / "schedule.csv"
    previous_rows: dict[tuple[str, str], dict[str, str]] = {}
    if schedule_path.exists():
        try:
            with schedule_path.open("r", encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    previous_rows[(row.get("clip_id", ""), row.get("platform", ""))] = row
        except (OSError, csv.Error):
            previous_rows = {}
    slots = posting_slots(len(clips), config)
    rows: list[dict[str, str]] = []
    for index, (clip, slot) in enumerate(zip(clips, slots), start=1):
        generated_title, generated_description = _caption(
            str(clip.get("source_title", "")), index, config.branding.default_hashtags
        )
        title = str(clip.get("title") or generated_title)[:100]
        description = str(clip.get("description") or generated_description)[:5000]
        clip_id = str(clip.get("clip_id") or f"clip_{index:03d}")
        for platform in config.schedule.platforms:
            prior = previous_rows.get((clip_id, platform), {})
            rows.append({
                "clip_id": clip_id,
                "clip_path": str(Path(clip["path"]).resolve()),
                "platform": platform,
                "scheduled_at": prior.get("scheduled_at") or slot.isoformat(),
                "title": title,
                "description": description,
                "status": prior.get("status") or "ready",
                "youtube_video_id": prior.get("youtube_video_id") or "",
                "remote_id": prior.get("remote_id") or "",
                "remote_url": prior.get("remote_url") or "",
                "publish_id": prior.get("publish_id") or "",
                "published_at": prior.get("published_at") or "",
                "platform_error": prior.get("platform_error") or "",
            })
    with schedule_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCHEDULE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return schedule_path


def write_report(run_dir: Path, clips: list[dict], errors: list[str], config: AppConfig) -> tuple[Path, Path]:
    schedule_path = write_schedule(run_dir, clips, config)
    metadata_path = run_dir / "clips.json"
    metadata_path.write_text(
        json.dumps({"clips": clips, "errors": errors}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    cards: list[str] = []
    for index, clip in enumerate(clips, start=1):
        path = Path(clip["path"])
        try:
            relative = path.relative_to(run_dir)
        except ValueError:
            relative = path
        src = quote(relative.as_posix())
        reasons = ", ".join(html.escape(str(item)) for item in clip.get("reasons", []))
        social = clip.get("social") or {}
        platforms = social.get("platforms") or {}
        platform_names = {
            "youtube": "YouTube", "tiktok": "TikTok",
            "instagram": "Instagram", "facebook": "Facebook",
        }
        platform_scores = "".join(
            f'<span><b>{label}</b> {int(platforms[key])}%</span>'
            for key, label in platform_names.items() if key in platforms
        )
        overall = int(social.get("overall", round(float(clip["score"]))))
        cards.append(
            f"""
            <article class="card">
              <video controls preload="metadata" src="{src}"></video>
              <div class="meta">
                <h2>#{index} · потенциал {overall}/100</h2>
                <div class="platforms">{platform_scores}</div>
                <p><strong>{html.escape(str(clip.get('source_title', 'Видео')))}</strong></p>
                <p>{float(clip['start']):.1f}–{float(clip['end']):.1f} сек · {reasons}</p>
              </div>
            </article>"""
        )
    errors_html = "".join(f"<li>{html.escape(item)}</li>" for item in errors)
    report = f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Shorts Factory — отбор</title>
<style>
:root{{--bg:#0d0e12;--panel:#171920;--text:#f4f1ea;--muted:#a9adb9;--accent:#e8b565}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--text);font:16px/1.5 system-ui,sans-serif}}
header,main{{max-width:1180px;margin:auto;padding:28px}}header{{display:flex;gap:20px;align-items:end;justify-content:space-between}}
h1{{margin:0;font-size:clamp(28px,4vw,48px)}}.lead{{color:var(--muted);max-width:680px}}a{{color:var(--accent)}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:22px}}.card{{background:var(--panel);border:1px solid #2b2e37;border-radius:18px;overflow:hidden;box-shadow:0 12px 35px #0005}}
video{{width:100%;aspect-ratio:9/16;background:#000;display:block;max-height:68vh}}.meta{{padding:16px}}h2,p{{margin:0 0 9px}}.errors{{color:#ffc1c1}}
.platforms{{display:flex;flex-wrap:wrap;gap:6px;margin:0 0 10px}}.platforms span{{border:1px solid #3a3e49;border-radius:99px;padding:4px 7px;font-size:11px}}.platforms b{{color:var(--accent)}}
</style></head><body>
<header><div><h1>Отбор вертикальных клипов</h1><p class="lead">Сначала просмотрите клипы. Загружайте только те записи, на которые у вас есть права или разрешение.</p></div>
<p><a href="{quote(schedule_path.name)}">Открыть календарь CSV</a></p></header>
<main>{f'<ul class="errors">{errors_html}</ul>' if errors_html else ''}<section class="grid">{''.join(cards)}</section></main>
</body></html>"""
    report_path = run_dir / "review.html"
    report_path.write_text(report, encoding="utf-8")
    return report_path, schedule_path
