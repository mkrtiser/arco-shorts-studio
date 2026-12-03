from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config
from .pipeline import process_sources
from .youtube_upload import upload_youtube_schedule


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="shorts-factory", description="Поиск и монтаж вертикальных музыкальных клипов"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    process = sub.add_parser("process", help="скачать, проанализировать и смонтировать")
    process.add_argument("sources", nargs="*", help="URL или локальные файлы")
    process.add_argument("--sources-file", type=Path)
    process.add_argument("--output", type=Path, default=Path("output"))
    process.add_argument("--config", type=Path, default=Path("config.json"))
    process.add_argument("--i-have-rights", action="store_true", required=True)

    upload = sub.add_parser("upload-youtube", help="загрузить строки YouTube из schedule.csv")
    upload.add_argument("schedule", type=Path)
    upload.add_argument("--client-secrets", type=Path, default=Path("client_secrets.json"))
    upload.add_argument("--max-uploads", type=int)
    upload.add_argument("--confirm-upload", action="store_true", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "process":
        sources = list(args.sources)
        if args.sources_file:
            sources.extend(
                line.strip()
                for line in args.sources_file.read_text(encoding="utf-8-sig").splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            )
        result = process_sources(
            sources,
            args.output,
            load_config(args.config),
            rights_confirmed=args.i_have_rights,
        )
        print(result.report_path)
        return 0
    if args.command == "upload-youtube":
        ids = upload_youtube_schedule(
            args.schedule,
            args.client_secrets,
            max_uploads=args.max_uploads,
        )
        print(f"Загружено: {len(ids)}")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

