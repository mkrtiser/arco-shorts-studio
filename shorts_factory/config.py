from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class AnalysisConfig:
    clip_length_seconds: float = 27.0
    adaptive_duration: bool = True
    min_clip_length_seconds: float = 19.0
    max_clip_length_seconds: float = 45.0
    clips_per_video: int = 8
    sample_interval_seconds: float = 0.5
    minimum_gap_seconds: float = 8.0
    skip_intro_seconds: float = 4.0
    skip_outro_seconds: float = 3.0


@dataclass
class RenderConfig:
    width: int = 1080
    height: int = 1920
    fps: float = 60.0
    video_crf: int = 17
    encoder_preset: str = "slow"
    audio_bitrate: str = "320k"
    target_lufs: float = -13.0
    target_lra: float = 9.0
    true_peak_db: float = -1.0
    mastering_compression_ratio: float = 1.30
    subtle_contrast: float = 1.03
    fade_seconds: float = 0.18


@dataclass
class ScheduleConfig:
    timezone: str = "Europe/Zurich"
    posts_per_week: int = 3
    weekdays: list[int] = field(default_factory=lambda: [1, 3, 6])
    local_time: str = "18:30"
    platforms: list[str] = field(
        default_factory=lambda: ["youtube", "instagram", "tiktok", "facebook"]
    )


@dataclass
class BrandingConfig:
    default_hashtags: list[str] = field(
        default_factory=lambda: ["violin", "classicalmusic", "скрипка", "shorts"]
    )


@dataclass
class SearchConfig:
    performer_name: str = ""
    aliases: list[str] = field(default_factory=list)
    auto_search_on_start: bool = True
    max_results: int = 120
    videos_per_run: int = 3
    economy_mode: bool = True
    section_padding_seconds: float = 6.0
    query_suffixes: list[str] = field(
        default_factory=lambda: [
            "violin", "violinist", "скрипка", "скрипач", "concert", "concerto",
            "концерт", "recital", "sonata", "соната", "orchestra", "оркестр",
            "festival", "competition", "конкурс", "live", "performance", "classical",
        ]
    )


@dataclass
class AppConfig:
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    branding: BrandingConfig = field(default_factory=BrandingConfig)
    search: SearchConfig = field(default_factory=SearchConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _section(cls: type, values: object):
    if not isinstance(values, dict):
        return cls()
    allowed = cls.__dataclass_fields__.keys()
    return cls(**{key: value for key, value in values.items() if key in allowed})


def load_config(path: str | Path | None = None) -> AppConfig:
    if not path:
        return AppConfig()
    config_path = Path(path)
    if not config_path.exists():
        return AppConfig()
    with config_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("Корень файла конфигурации должен быть JSON-объектом")
    return AppConfig(
        analysis=_section(AnalysisConfig, data.get("analysis")),
        render=_section(RenderConfig, data.get("render")),
        schedule=_section(ScheduleConfig, data.get("schedule")),
        branding=_section(BrandingConfig, data.get("branding")),
        search=_section(SearchConfig, data.get("search")),
    )


def save_config(config: AppConfig, path: str | Path) -> None:
    target = Path(path)
    target.write_text(
        json.dumps(config.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
