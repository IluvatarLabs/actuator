"""Minimal OpenAI-compatible file-editing agent for external-agent GRPO training."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

SYSTEM = (
    "You work in the folder /app on a small task. Act only through these replies:\n"
    "To write a file, reply with a fenced block whose first line names it, like:\n"
    "```file:/app/answer.txt\n42\n```\n"
    "To read a file, reply with a line: read: /app/<name>\n"
    "When the task is done, reply with the single line: DONE"
)
_FILE_BLOCK = re.compile(r"```file:(?P<path>[^\n`]+)\n(?P<body>.*?)```", re.DOTALL)
_READ_LINE = re.compile(r"^\s*read:\s*(?P<path>\S+)\s*$", re.MULTILINE)
_DONE_LINE = re.compile(r"^\s*DONE\s*$", re.MULTILINE)


def _inside_app(raw: str, app: Path) -> Path | None:
    name = raw.strip()
    rel = name[len("/app/") :] if name.startswith("/app/") else name.lstrip("/")
    target = (app / rel).resolve()
    return target if target == app or app in target.parents else None


def act(reply: str, app: Path) -> tuple[str, bool]:
    notes: list[str] = []
    for match in _FILE_BLOCK.finditer(reply):
        target = _inside_app(match.group("path"), app)
        if target is None:
            notes.append(f"Refused: {match.group('path').strip()} is outside /app.")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(match.group("body"), encoding="utf-8")
        notes.append(
            f"Wrote {match.group('path').strip()} ({len(match.group('body'))} characters)."
        )
    for match in _READ_LINE.finditer(reply):
        target = _inside_app(match.group("path"), app)
        if target is None or not target.is_file():
            notes.append(f"There is no file {match.group('path')} in /app.")
            continue
        notes.append(f"{match.group('path')}:\n{target.read_text(encoding='utf-8')[:4000]}")
    done = bool(_DONE_LINE.search(reply))
    if not notes and not done:
        notes.append("Nothing happened: write a file, read a file, or reply DONE.")
    return "\n".join(notes), done


def chat(base_url: str, api_key: str, model: str, messages: list[dict[str, str]]) -> str | None:
    body = json.dumps({"model": model, "messages": messages, "max_tokens": 512}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        if exc.code == 400 and "token budget" in detail:
            return None
        raise SystemExit(f"The model server answered {exc.code}: {detail[:500]}") from None
    return str(payload["choices"][0]["message"].get("content") or "")


def main() -> int:
    parser = argparse.ArgumentParser(description="Minimal OpenAI-compatible file-editing agent.")
    parser.add_argument("--turns", type=int, default=4, help="most model calls (default 4)")
    args = parser.parse_args()
    task = os.environ.get("ACTUATOR_TASK", "").strip()
    base_url = os.environ.get("OPENAI_BASE_URL", "").strip()
    if not task or not base_url:
        print("ACTUATOR_TASK and OPENAI_BASE_URL must be set.", file=sys.stderr)
        return 2
    api_key = os.environ.get("OPENAI_API_KEY", "")
    model = os.environ.get("ACTUATOR_MODEL", "model")
    app = Path.cwd().resolve()
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]
    for turn in range(max(1, args.turns)):
        reply = chat(base_url, api_key, model, messages)
        if reply is None:
            print(f"turn {turn}: the episode's token budget is spent")
            break
        messages.append({"role": "assistant", "content": reply})
        result, done = act(reply, app)
        print(f"turn {turn}: {result}")
        if done:
            break
        messages.append({"role": "user", "content": result})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
