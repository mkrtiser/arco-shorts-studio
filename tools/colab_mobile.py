"""Run one Arco job from a trusted source archive, separate from the desktop app."""
from datetime import datetime, timezone
from hashlib import file_digest
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4
from zipfile import ZipFile


def source_argument(value, inbox):
    source = value.strip()
    if source.startswith(("https://", "http://")):
        parsed = urlsplit(source)
        parts = parsed.path.strip("/").split("/")
        host = (parsed.hostname or "").lower()
        if host in {"youtu.be", "www.youtu.be"}:
            video_id = parts[0]
        elif host in {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}:
            video_id = (parts[1] if len(parts) == 2 and parts[0] in {"shorts", "live", "embed"}
                        else parse_qs(parsed.query).get("v", [""])[0])
        else:
            video_id = ""
        if not re.fullmatch(r"[\w-]{11}", video_id, re.ASCII):
            raise ValueError("Вставь ссылку на одно видео YouTube или имя файла из Arco/inbox.")
        return f"https://www.youtube.com/watch?v={video_id}"
    path = (inbox / source).resolve()
    if not path.is_relative_to(inbox.resolve()) or not path.is_file():
        raise ValueError("Файл не найден в Arco/inbox. Укажи его точное имя, включая .mp4.")
    if path.suffix.lower() not in {".mp4", ".mov", ".mkv", ".webm", ".avi"}:
        raise ValueError("Нужен видеофайл MP4, MOV, MKV, WebM или AVI.")
    return str(path)


def extract_source(archive, destination):
    """Copy only the runner inputs; never unpack project metadata or credentials."""
    required = {"requirements.txt", "config.example.json", "shorts_factory/__main__.py", "tools/fetch_models.py"}
    with ZipFile(archive) as package:
        entries = package.infolist()
        names = {entry.filename for entry in entries}
        if len(entries) > 1000 or sum(entry.file_size for entry in entries) > 16_000_000:
            raise ValueError("Это не небольшой архив исходников Arco. Не добавляй в архив видео и модели.")
        prefixes = [name[:-len("requirements.txt")] for name in names if name.endswith("requirements.txt")]
        prefixes = [prefix for prefix in prefixes if all(prefix + name in names for name in required)]
        if len(prefixes) != 1:
            raise ValueError("В архиве должны быть исходники Arco и requirements.txt.")
        prefix = prefixes[0]
        for entry in entries:
            if entry.is_dir() or not entry.filename.startswith(prefix):
                continue
            relative = PurePosixPath(entry.filename[len(prefix):])
            if relative.is_absolute() or ".." in relative.parts or "\\" in str(relative) or ":" in str(relative):
                raise ValueError("Недопустимый путь в архиве исходников.")
            allowed = str(relative) in required or (relative.parts[:1] == ("shorts_factory",) and relative.suffix == ".py")
            if allowed:
                target = destination.joinpath(*relative.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with package.open(entry) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
    (destination / "models").mkdir(exist_ok=True)


def runtime_python(snapshot):
    environment = snapshot / ".venv"
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    ready = snapshot / ".ready"
    if not python.is_file() or not ready.is_file():
        print("Готовлю окружение и модели. Это нужно один раз за сессию Colab.", flush=True)
        subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(environment)], check=True)
        subprocess.run([str(python), "-m", "pip", "install", "-q", "-r", "requirements.txt"], cwd=snapshot, check=True)
        subprocess.run([str(python), "tools/fetch_models.py"], cwd=snapshot, check=True)
        ready.touch()
    return python


def export_clips(run_dir, destination):
    report = json.loads((run_dir / "clips.json").read_text(encoding="utf-8"))
    exported = []
    for index, clip in enumerate(report["clips"], start=1):
        source = Path(clip["path"]).resolve()
        if not source.is_relative_to(run_dir.resolve()) or not source.is_file() or source.suffix.lower() != ".mp4":
            raise ValueError("Нет проверенного выходного MP4 для копирования.")
        name = f"clip_{index:02d}.mp4"
        temporary = destination / f".{name}.part"
        shutil.copyfile(source, temporary)
        temporary.replace(destination / name)
        exported.append({"file": name, "start": clip["start"], "end": clip["end"],
                         "score": (clip.get("social") or {}).get("overall", clip["score"])})
    (destination / "clips.json").write_text(json.dumps(exported, ensure_ascii=False, indent=2), encoding="utf-8")
    return exported


def run_mobile(source, clip_count, confirmed, drive_root, cache_root):
    drive_root = drive_root.resolve()
    inbox = drive_root / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    archive = drive_root / "arco-source.zip"
    if not source.strip():
        print("Укажи имя файла из Arco/inbox или ссылку на YouTube. Папка inbox уже подготовлена.")
        return None
    if confirmed is not True:
        raise ValueError("Отметь rights_confirmed, только если у тебя есть права на запись.")
    if not 1 <= clip_count <= 8:
        raise ValueError("Выбери от 1 до 8 клипов.")
    if not archive.is_file() or archive.stat().st_size > 8_000_000:
        raise ValueError("Положи ZIP с исходниками в Мой диск/Arco/arco-source.zip.")
    input_value = source_argument(source, inbox)
    with archive.open("rb") as stream:
        snapshot_id = file_digest(stream, "sha256").hexdigest()[:16]
    cache_root.mkdir(parents=True, exist_ok=True)
    snapshot = cache_root / snapshot_id
    if not snapshot.is_dir():
        with TemporaryDirectory(prefix="source-", dir=cache_root) as temporary:
            extracted = Path(temporary) / "arco"
            extract_source(archive, extracted)
            extracted.rename(snapshot)

    python = runtime_python(snapshot)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%SZ")
    destination = drive_root / "results" / f"arco-{stamp}-{uuid4().hex[:6]}"
    destination.mkdir(parents=True)
    print(f"Результаты будут на Google Диске: Arco/results/{destination.name}", flush=True)
    with TemporaryDirectory(prefix="job-", dir=cache_root) as temporary:
        work = Path(temporary)
        if not input_value.startswith("https://"):
            local_input = work / Path(input_value).name
            shutil.copyfile(input_value, local_input)
            input_value = str(local_input)
        config = json.loads((snapshot / "config.example.json").read_text(encoding="utf-8"))
        config["analysis"]["clips_per_video"] = clip_count
        config_path = work / "config.json"
        config_path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
        out = work / "render"
        env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1")
        args = [str(python), "-m", "shorts_factory", "process", "--i-have-rights", "--config",
                str(config_path), "--output", str(out), input_value]
        with (destination / "progress.log").open("w", encoding="utf-8", buffering=1) as log:
            with subprocess.Popen(args, cwd=snapshot, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding="utf-8", errors="replace") as child:
                try:
                    for line in child.stdout:
                        print(line, end="", flush=True)
                        log.write(line)
                    if child.wait() != 0:
                        raise RuntimeError("Обработка не завершилась. Подробности в progress.log на Диске. Если YouTube не открылся, попробуй исходный MP4.")
                except KeyboardInterrupt:
                    child.terminate()
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        child.kill()
                    raise
        runs = list(out.glob("run_*/clips.json"))
        if len(runs) != 1:
            raise RuntimeError("Arco не вернул отчёт о готовых клипах.")
        clips = export_clips(runs[0].parent, destination)
    print(f"Готово: {len(clips)} клипов в Arco/results/{destination.name}. В соцсети ничего не отправлено.", flush=True)
    return destination
