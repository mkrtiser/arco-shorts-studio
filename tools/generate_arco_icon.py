from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "web" / "arco-app-icon.png"
BASE = ROOT / "web" / ".arco-app-icon-base.png"


def main() -> None:
    canvas = np.full((1024, 1024, 3), (231, 239, 243), dtype=np.uint8)
    ink = (15, 16, 17)
    gold = (74, 166, 211)

    cv2.circle(canvas, (512, 512), 396, gold, thickness=-1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, (512, 512), 378, ink, thickness=-1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, (512, 512), 340, gold, thickness=2, lineType=cv2.LINE_AA)
    cv2.imwrite(str(BASE), canvas)

    font_italic = "C\\:/Windows/Fonts/georgiai.ttf"
    font_bold = "C\\:/Windows/Fonts/georgiab.ttf"
    filters = ",".join(
        (
            f"drawtext=fontfile='{font_italic}':text='A':fontcolor=0xF3EFE7:"
            "fontsize=470:x=(w-text_w)/2-8:y=205",
            f"drawtext=fontfile='{font_bold}':text='A R C O':fontcolor=0xF3EFE7:"
            "fontsize=64:x=(w-text_w)/2:y=700",
        )
    )
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(BASE),
            "-vf",
            filters,
            "-frames:v",
            "1",
            str(OUTPUT),
        ],
        check=True,
    )
    BASE.unlink(missing_ok=True)
    print(OUTPUT)


if __name__ == "__main__":
    main()
