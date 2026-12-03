"""Regenerate the one-cell mobile notebook from the tested runner."""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FORM = '''# @title Запустить Arco { display-mode: "form" }
source = ""  # @param {type:"string"}
clip_count = 3  # @param {type:"integer"}
rights_confirmed = False  # @param {type:"boolean"}

'''
LAUNCH = '''
from google.colab import drive
drive.mount("/content/drive")
run_mobile(source, clip_count, rights_confirmed, Path("/content/drive/MyDrive/Arco"), Path("/content/arco-cache"))
'''
INTRO = '''# Arco · запуск с телефона

**Один раз:** скачай [ZIP с исходниками Arco](https://github.com/mkrtiser/arco-shorts-studio/archive/4e191110979c6c2177555358eb33ba5040c75971.zip) из своего GitHub и помести его на Google Диск под именем `Мой диск/Arco/arco-source.zip`. Это архив кода — видео и ключи туда не кладём.

**Для обработки:** введи ссылку на одно видео YouTube или имя видеофайла из `Мой диск/Arco/inbox`, например `concert.mp4`. Если папки `inbox` нет, один раз нажми ▶ с пустым полем: блок предложит подключить Диск и создаст папку.

Выбери количество клипов, подтверди права на запись (`rights_confirmed`) и нажми **▶**. Готовые MP4 появятся в `Мой диск/Arco/results`. Ничего не публикуется автоматически.

Во время расчёта не отключай сессию Colab. После разрыва может потребоваться новый запуск. Оригинал с Диска не изменяется.
'''


def notebook():
    runner = (ROOT / "tools" / "colab_mobile.py").read_text(encoding="utf-8")
    return {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "colab": {"name": "Arco Mobile"}},
        "cells": [
            {"cell_type": "markdown", "id": "arco-help", "metadata": {}, "source": INTRO.splitlines(keepends=True)},
            {"cell_type": "code", "id": "arco-run", "metadata": {"id": "arco-run", "cellView": "form"},
             "execution_count": None, "outputs": [], "source": (FORM + runner + LAUNCH).splitlines(keepends=True)},
        ],
    }


if __name__ == "__main__":
    path = ROOT / "notebooks" / "Arco_Mobile.ipynb"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(notebook(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(path)
