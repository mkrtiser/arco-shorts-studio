from __future__ import annotations

import json
import socket
import subprocess
import time
from pathlib import Path
from typing import Callable
from urllib.error import URLError
from urllib.request import urlopen


Progress = Callable[[str], None]
INSTAGRAM_CREATE_URL = "https://www.instagram.com/create/select/"


def build_instagram_caption(title: str, description: str) -> str:
    clean_title = str(title or "").strip()
    clean_description = str(description or "").strip()
    if clean_title and clean_description and clean_title.casefold() not in clean_description.casefold():
        return f"{clean_title}\n\n{clean_description}"[:2200]
    return (clean_description or clean_title)[:2200]


def _edge_executable() -> Path:
    candidates = (
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Microsoft Edge не найден")


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _cdp_ready(port: int) -> bool:
    try:
        with urlopen(f"http://127.0.0.1:{port}/json/version", timeout=0.6) as response:
            return response.status == 200
    except (OSError, URLError):
        return False


def _assistant_state_path(project_root: Path) -> Path:
    return project_root / "state" / "instagram_browser.json"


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
    profile = project_root / "state" / "instagram_edge_profile"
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
            INSTAGRAM_CREATE_URL,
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
    raise RuntimeError("Не удалось подключиться к отдельному окну Edge для Instagram")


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
        instagram = [item for item in pages if "instagram.com" in str(item.get("url") or "")]
        selected = (instagram or pages)[-1] if (instagram or pages) else {}
        websocket = str(selected.get("webSocketDebuggerUrl") or "")
        if websocket:
            return websocket
        time.sleep(0.25)
    raise RuntimeError("Edge открылся, но вкладка Instagram недоступна для подготовки")


class _CdpPage:
    def __init__(self, websocket_url: str) -> None:
        try:
            from websockets.sync.client import connect
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Не установлен локальный компонент websockets. Запустите setup.ps1") from exc
        self._socket = connect(websocket_url, open_timeout=10, close_timeout=1)
        self._request_id = 0

    def close(self) -> None:
        self._socket.close()

    def call(self, method: str, params: dict | None = None, *, timeout: float = 30.0) -> dict:
        self._request_id += 1
        request_id = self._request_id
        self._socket.send(json.dumps({"id": request_id, "method": method, "params": params or {}}))
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            raw = self._socket.recv(timeout=max(0.1, deadline - time.monotonic()))
            response = json.loads(raw)
            if response.get("id") != request_id:
                continue
            if response.get("error"):
                raise RuntimeError(f"Edge: {response['error'].get('message') or response['error']}")
            return response.get("result") or {}
        raise TimeoutError(f"Edge не ответил на команду {method}")

    def evaluate(self, expression: str):
        result = self.call(
            "Runtime.evaluate",
            {"expression": expression, "returnByValue": True, "awaitPromise": True},
        )
        return (result.get("result") or {}).get("value")

    def wait_for(self, expression: str, *, seconds: float) -> bool:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            try:
                if self.evaluate(expression):
                    return True
            except (RuntimeError, TimeoutError, OSError):
                pass
            time.sleep(0.5)
        return False

    def navigate(self, url: str) -> None:
        self.call("Page.enable")
        self.call("Runtime.enable")
        self.call("Page.navigate", {"url": url})
        if not self.wait_for("document.readyState === 'complete' || document.readyState === 'interactive'", seconds=45):
            raise RuntimeError("Instagram слишком долго открывает страницу создания Reel")

    def set_file(self, path: Path) -> None:
        document = self.call("DOM.getDocument", {"depth": -1, "pierce": True})
        root_id = int((document.get("root") or {}).get("nodeId") or 0)
        node = self.call("DOM.querySelector", {"nodeId": root_id, "selector": 'input[type="file"]'})
        node_id = int(node.get("nodeId") or 0)
        if not node_id:
            raise RuntimeError("Instagram не показал поле выбора видео")
        self.call("DOM.setFileInputFiles", {"files": [str(path.resolve())], "nodeId": node_id})


LOGIN_VISIBLE = "location.pathname.includes('/accounts/login') || !!document.querySelector('input[name=username]')"
FILE_VISIBLE = "!!document.querySelector('input[type=file]')"
NEXT_BUTTON = r"""(() => {
  const labels = new Set(['next', 'далее', 'avanti']);
  const items = [...document.querySelectorAll('button,[role="button"]')].filter(el => {
    const style = getComputedStyle(el);
    const text = (el.innerText || el.textContent || '').trim().toLocaleLowerCase();
    return labels.has(text) && style.display !== 'none' && style.visibility !== 'hidden';
  });
  const target = items.at(-1);
  if (!target) return false;
  target.scrollIntoView({block:'center'}); target.click(); return true;
})()"""
CAPTION_VISIBLE = "!!document.querySelector('textarea,[contenteditable=\"true\"]')"


def _fill_caption(page: _CdpPage, caption: str) -> None:
    text = json.dumps(str(caption or "")[:2200], ensure_ascii=False)
    expression = f"""(() => {{
      const el = document.querySelector('textarea') || document.querySelector('[contenteditable="true"]');
      if (!el) return false;
      el.focus();
      if (el instanceof HTMLTextAreaElement || el instanceof HTMLInputElement) {{
        const proto = el instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
        Object.getOwnPropertyDescriptor(proto, 'value').set.call(el, {text});
        el.dispatchEvent(new Event('input', {{bubbles:true}}));
      }} else {{
        const selection = window.getSelection(); const range = document.createRange();
        range.selectNodeContents(el); selection.removeAllRanges(); selection.addRange(range);
        document.execCommand('insertText', false, {text});
        el.dispatchEvent(new InputEvent('input', {{bubbles:true, inputType:'insertText', data:{text}}}));
      }}
      return true;
    }})()"""
    if not page.evaluate(expression):
        raise RuntimeError("Instagram не принял подготовленную подпись")


def prepare_instagram_web_upload(
    project_root: Path,
    clip_path: Path,
    caption: str,
    *,
    progress: Progress = print,
) -> None:
    """Prepare one Reel in Instagram Web and stop before the final Share click."""
    if not clip_path.is_file():
        raise FileNotFoundError(f"MP4 не найден: {clip_path}")
    port = _existing_browser_port(project_root)
    if port is None:
        progress("Instagram: открываю отдельное окно Edge…")
        port = _start_edge(project_root)
    else:
        progress("Instagram: использую уже открытое безопасное окно Edge…")

    page = _CdpPage(_page_websocket(port))
    try:
        page.navigate(INSTAGRAM_CREATE_URL)
        if page.evaluate(LOGIN_VISIBLE):
            progress("Instagram: войдите в открытом Edge один раз — пароль остаётся только в браузере…")
            if not page.wait_for(f"!({LOGIN_VISIBLE})", seconds=5 * 60):
                raise RuntimeError("Instagram не был авторизован за 5 минут; запустите помощник ещё раз")
            page.navigate(INSTAGRAM_CREATE_URL)
        progress("Instagram: выбираю итоговый MP4…")
        if not page.wait_for(FILE_VISIBLE, seconds=25):
            raise RuntimeError("Instagram не показал окно выбора видео")
        page.set_file(clip_path)

        for step in range(2):
            progress(f"Instagram: подготовка публикации {step + 1}/2…")
            if not page.wait_for(NEXT_BUTTON, seconds=45):
                raise RuntimeError(f"Instagram не показал кнопку «Далее» на шаге {step + 1}")
            time.sleep(0.7)

        if not page.wait_for(CAPTION_VISIBLE, seconds=25):
            raise RuntimeError("Instagram не показал поле подписи")
        _fill_caption(page, caption)
        progress(
            "Instagram готов: проверьте обложку и подпись в Edge, затем сами нажмите «Поделиться»."
        )
    finally:
        # Disconnecting leaves Edge open for the user's final review and click.
        # The assistant never requests, reads or exports browser cookies.
        page.close()
