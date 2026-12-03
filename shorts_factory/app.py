from __future__ import annotations

import queue
import threading
import traceback
import webbrowser
from pathlib import Path
from tkinter import BooleanVar, END, IntVar, StringVar, Text, Tk, filedialog, messagebox, ttk

from .config import AppConfig, load_config
from .media import copy_config_if_missing
from .pipeline import PipelineResult, process_sources
from .youtube_upload import upload_youtube_schedule


class ShortsFactoryApp:
    def __init__(self, root: Tk) -> None:
        self.root = root
        self.project_root = Path(__file__).resolve().parent.parent
        copy_config_if_missing(self.project_root)
        self.config_path = self.project_root / "config.json"
        self.config = load_config(self.config_path)
        self.output_dir = StringVar(value=str(self.project_root / "output"))
        self.clip_count = IntVar(value=self.config.analysis.clips_per_video)
        self.rights = BooleanVar(value=False)
        self.last_result: PipelineResult | None = None
        self.events: queue.Queue[tuple[str, object]] = queue.Queue()
        self._build()
        self.root.after(120, self._poll_events)

    def _build(self) -> None:
        self.root.title("Shorts Factory — скрипка")
        self.root.geometry("900x720")
        self.root.minsize(760, 620)
        style = ttk.Style()
        style.configure("Title.TLabel", font=("Segoe UI", 21, "bold"))
        style.configure("Accent.TButton", font=("Segoe UI", 11, "bold"), padding=10)

        main = ttk.Frame(self.root, padding=20)
        main.pack(fill="both", expand=True)
        ttk.Label(main, text="Shorts Factory", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            main,
            text="YouTube/файл → сильные моменты → авто‑кадрирование 9:16 → календарь публикаций",
        ).pack(anchor="w", pady=(2, 14))

        ttk.Label(main, text="Ссылки YouTube или локальные файлы — по одному в строке:").pack(anchor="w")
        self.sources = Text(main, height=7, wrap="word", font=("Segoe UI", 10))
        self.sources.pack(fill="x", pady=(5, 7))
        row = ttk.Frame(main)
        row.pack(fill="x")
        ttk.Button(row, text="Добавить видеофайл…", command=self._add_file).pack(side="left")
        ttk.Button(row, text="Очистить", command=lambda: self.sources.delete("1.0", END)).pack(side="left", padx=7)

        settings = ttk.LabelFrame(main, text="Настройки", padding=12)
        settings.pack(fill="x", pady=14)
        ttk.Label(settings, text="Клипов из каждого видео:").grid(row=0, column=0, sticky="w")
        ttk.Spinbox(settings, from_=1, to=20, textvariable=self.clip_count, width=7).grid(row=0, column=1, padx=(8, 25))
        ttk.Label(settings, text="Длина автоматически: 15–45 сек по музыкальной фразе").grid(
            row=0, column=2, columnspan=2, sticky="w"
        )
        ttk.Label(settings, text="Папка результата:").grid(row=1, column=0, sticky="w", pady=(10, 0))
        ttk.Entry(settings, textvariable=self.output_dir).grid(row=1, column=1, columnspan=2, sticky="ew", padx=8, pady=(10, 0))
        ttk.Button(settings, text="Выбрать…", command=self._choose_output).grid(row=1, column=3, pady=(10, 0))
        settings.columnconfigure(2, weight=1)

        ttk.Checkbutton(
            main,
            variable=self.rights,
            text="У меня есть права, разрешение или лицензия на использование этих записей",
        ).pack(anchor="w", pady=(0, 10))
        actions = ttk.Frame(main)
        actions.pack(fill="x")
        self.process_button = ttk.Button(
            actions, text="Создать клипы", style="Accent.TButton", command=self._start_processing
        )
        self.process_button.pack(side="left")
        self.youtube_button = ttk.Button(
            actions, text="Поставить YouTube в расписание", command=self._start_youtube_upload
        )
        self.youtube_button.pack(side="left", padx=9)
        self.open_button = ttk.Button(actions, text="Открыть результат", command=self._open_result, state="disabled")
        self.open_button.pack(side="left")

        ttk.Label(main, text="Журнал:").pack(anchor="w", pady=(15, 4))
        self.log = Text(main, height=13, state="disabled", wrap="word", font=("Consolas", 9))
        self.log.pack(fill="both", expand=True)

    def _add_file(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Выберите видео", filetypes=[("Видео", "*.mp4 *.mov *.mkv *.webm *.m4v"), ("Все файлы", "*.*")]
        )
        for path in paths:
            if self.sources.get("1.0", END).strip():
                self.sources.insert(END, "\n")
            self.sources.insert(END, path)

    def _choose_output(self) -> None:
        selected = filedialog.askdirectory(initialdir=self.output_dir.get())
        if selected:
            self.output_dir.set(selected)

    def _log(self, message: object) -> None:
        self.events.put(("log", str(message)))

    def _start_processing(self) -> None:
        source_lines = [line.strip() for line in self.sources.get("1.0", END).splitlines() if line.strip()]
        if not source_lines:
            messagebox.showwarning("Нет исходников", "Добавьте хотя бы одну ссылку или видеофайл.")
            return
        if not self.rights.get():
            messagebox.showwarning("Права на запись", "Сначала подтвердите право использования исходников.")
            return
        self.config.analysis.clips_per_video = max(1, int(self.clip_count.get()))
        self.config.analysis.adaptive_duration = True
        self.config.analysis.min_clip_length_seconds = 19.0
        self.config.analysis.max_clip_length_seconds = 45.0
        self.process_button.configure(state="disabled")
        self.open_button.configure(state="disabled")
        self._log("Запуск обработки…")

        def work() -> None:
            try:
                result = process_sources(
                    source_lines, Path(self.output_dir.get()), self.config,
                    rights_confirmed=True, progress=self._log,
                )
                self.events.put(("complete", result))
            except Exception as exc:
                self.events.put(("error", f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}"))

        threading.Thread(target=work, daemon=True).start()

    def _start_youtube_upload(self) -> None:
        schedule = self.last_result.schedule_path if self.last_result else None
        if not schedule or not schedule.exists():
            selected = filedialog.askopenfilename(
                title="Выберите schedule.csv", filetypes=[("CSV", "*.csv")]
            )
            if not selected:
                return
            schedule = Path(selected)
        secrets = self.project_root / "client_secrets.json"
        if not secrets.exists():
            selected = filedialog.askopenfilename(
                title="Выберите client_secrets.json", filetypes=[("JSON", "*.json")]
            )
            if not selected:
                messagebox.showinfo(
                    "Нужен OAuth-файл",
                    "Скачайте Desktop OAuth client JSON в Google Cloud после включения YouTube Data API.",
                )
                return
            secrets = Path(selected)
        if not messagebox.askyesno(
            "Реальная загрузка",
            "Загрузить все строки YouTube со статусом ready? Видео будут приватными и получат даты публикации из календаря.",
        ):
            return
        self.youtube_button.configure(state="disabled")

        def work() -> None:
            try:
                ids = upload_youtube_schedule(schedule, secrets, progress=self._log)
                self.events.put(("upload_complete", ids))
            except Exception as exc:
                self.events.put(("error", f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}"))

        threading.Thread(target=work, daemon=True).start()

    def _poll_events(self) -> None:
        try:
            while True:
                event, payload = self.events.get_nowait()
                if event == "log":
                    self.log.configure(state="normal")
                    self.log.insert(END, str(payload) + "\n")
                    self.log.see(END)
                    self.log.configure(state="disabled")
                elif event == "complete":
                    self.last_result = payload  # type: ignore[assignment]
                    self.process_button.configure(state="normal")
                    self.open_button.configure(state="normal")
                    messagebox.showinfo("Готово", f"Клипы созданы: {len(self.last_result.clips)}")
                    webbrowser.open(self.last_result.report_path.as_uri())
                elif event == "upload_complete":
                    self.youtube_button.configure(state="normal")
                    messagebox.showinfo("YouTube", f"Загружено видео: {len(payload)}")
                elif event == "error":
                    self.process_button.configure(state="normal")
                    self.youtube_button.configure(state="normal")
                    self._log(payload)
                    messagebox.showerror("Ошибка", str(payload).split("\n", 1)[0])
        except queue.Empty:
            pass
        self.root.after(120, self._poll_events)

    def _open_result(self) -> None:
        if self.last_result:
            webbrowser.open(self.last_result.report_path.as_uri())


def main() -> None:
    root = Tk()
    ShortsFactoryApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
