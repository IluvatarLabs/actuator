"""Find the coding CLIs a user is signed in to, and run one headless with its tools switched off."""

from __future__ import annotations

import os
import platform as _platform
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from actuator.errors import ActuatorRefusal

if TYPE_CHECKING:
    from actuator.eval.providers._spec import ParsedProvider

_CLI_NAMES = {
    "claude": "Claude Code",
    "codex": "Codex CLI",
    "agy": "Antigravity CLI",
    "gemini": "Gemini CLI",
    "opencode": "OpenCode CLI",
}
CLI_PROVIDERS: tuple[dict[str, str], ...] = tuple(
    {"id": cid, "name": name, "command": cid, "spec_prefix": f"cli:{cid}"}
    for cid, name in _CLI_NAMES.items()
)
ISOLATED_CLI_PROVIDERS = frozenset({"claude"})
_ARCH_MAP = {"arm64": "aarch64", "aarch64": "aarch64", "x86_64": "x86_64", "amd64": "x86_64"}


def _norm_platform(plat: str | None) -> str:
    raw = (sys.platform if plat is None else plat).strip().lower()
    if raw.startswith("win"):
        return "win32"
    return "darwin" if raw in ("darwin", "mac", "macos") else "linux"


def _norm_arch(arch: str | None) -> str:
    raw = (_platform.machine() if arch is None else arch).strip().lower()
    return _ARCH_MAP.get(raw, "")


def _user_bin_dirs(plat: str) -> tuple[str, ...]:
    return (
        ".local/bin",
        "bin",
        ".npm-global/bin",
        ".volta/bin",
        "Library/pnpm" if plat == "darwin" else ".local/share/pnpm",
        ".bun/bin",
        ".local/share/mise/shims",
        ".asdf/shims",
        ".local/share/fnm/aliases/default/bin",
        "Library/Application Support/fnm/aliases/default/bin",
    )


_WINDOWS_BIN_DIRS = ("Programs/OpenAI/Codex/bin", "Volta/bin", "pnpm")
_CODEX_IN_APP = (
    "Contents/Resources/codex-cli/bin/codex",
    "Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex",
    "Contents/Resources/codex",
)


def _version(name: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", name))


def _newest_first(folder: Path, pattern: str) -> list[Path]:
    return sorted(folder.glob(pattern), key=lambda hit: _version(hit.name), reverse=True)


def _npm_shim_target(shim: str, *, arch: str) -> str | None:
    """The program a Windows npm ``.cmd`` file starts; a ``.cmd`` itself is never run, since
    cmd.exe would interpret its arguments."""
    try:
        text = Path(shim).read_text(encoding="utf-8", errors="replace")[:65536]
    except OSError:
        return None
    named = re.findall(r'"%(?:~dp0|dp0%)\\([^"%]+)"', text)
    if not named:
        return None
    program = Path(shim).parent.joinpath(*named[-1].split("\\"))
    if program.suffix.lower() == ".exe":
        return shutil.which(str(program))
    if not program.as_posix().lower().endswith("/@openai/codex/bin/codex.js"):
        return None
    package = program.parent.parent.resolve()
    cpu = "arm64" if arch == "aarch64" else "x64"
    for root in (
        package / "node_modules" / "@openai" / f"codex-win32-{cpu}",
        package.parent / f"codex-win32-{cpu}",
        package,
    ):
        for folder in ("bin", "codex"):
            exe = root / "vendor" / f"{arch}-pc-windows-msvc" / folder / "codex.exe"
            if exe.is_file():
                return str(exe)
    return None


def _first_program(candidates: Iterable[str | Path], *, arch: str) -> str | None:
    for path in candidates:
        found = shutil.which(str(path)) if os.path.isabs(path) else None
        if not found:
            continue
        program = _npm_shim_target(found, arch=arch) if found.lower().endswith(".cmd") else found
        if program:
            return program
    return None


def _path_dirs(env: Mapping[str, str]) -> list[str]:
    listed = env.get("PATH") or env.get("Path") or ""
    return [entry.strip().strip('"') for entry in listed.split(os.pathsep) if entry.strip()]


def _expand_home(raw: str, home: Path) -> str:
    if raw == "~":
        return str(home)
    if raw.startswith(("~/", "~\\")):
        return str(home / raw[2:])
    return raw


def _install_dirs(command: str, env: Mapping[str, str], *, home: Path, plat: str) -> list[Path]:
    named = [("VOLTA_HOME", "bin"), ("PNPM_HOME", ""), ("BUN_INSTALL", "bin")]
    if command == "codex":
        named.append(("CODEX_INSTALL_DIR", ""))
    if plat == "win32":
        named += [("LOCALAPPDATA", sub) for sub in _WINDOWS_BIN_DIRS] + [("APPDATA", "npm")]
    nvm = Path(_expand_home(env.get("NVM_DIR") or str(home / ".nvm"), home)) / "versions" / "node"
    return [
        *(Path(_expand_home(env[name], home)) / sub for name, sub in named if env.get(name)),
        *([home / ".opencode" / "bin"] if command == "opencode" else ()),
        *(home / folder for folder in _user_bin_dirs(plat)),
        *(version / "bin" for version in _newest_first(nvm, "v[0-9]*")),
        Path("/opt/homebrew/bin"),
        Path("/usr/local/bin"),
    ]


def _find(
    name: str, folders: Iterable[str | Path], *, home: Path, plat: str, arch: str
) -> str | None:
    """The first runnable ``name``: a path as given, a bare name looked up in ``folders``."""
    path = _expand_home(name.strip(), home)
    if os.path.isabs(path):
        return _first_program([path], arch=arch)
    if not path or "/" in path or "\\" in path:
        return None
    names = [f"{path}.exe", f"{path}.cmd"] if plat == "win32" and not Path(path).suffix else [path]
    return _first_program((Path(folder) / each for folder in folders for each in names), arch=arch)


def _bundled_codex(*, home: Path, plat: str, arch: str) -> str | None:
    """Codex inside the ChatGPT or Codex Mac app, or inside the newest VS Code extension."""
    apps = [
        Path(root) / app / inside
        for root in ("/Applications", home / "Applications")
        for app in ("ChatGPT.app", "Codex.app")
        for inside in _CODEX_IN_APP
    ]
    system = "macos" if plat == "darwin" else "windows" if plat == "win32" else "linux"
    program = f"bin/{system}-{arch}/{'codex.exe' if plat == 'win32' else 'codex'}"
    extensions = [
        extension / program
        for editor in (".vscode", ".vscode-insiders")
        for extension in _newest_first(home / editor / "extensions", "openai.chatgpt-[0-9]*")
    ]
    return _first_program([*(apps if plat == "darwin" else ()), *extensions], arch=arch)


def resolve_cli_binary(
    provider: str,
    *,
    env: Mapping[str, str] | None = None,
    home: str | None = None,
    platform: str | None = None,
    arch: str | None = None,
) -> str | None:
    """Where ``provider``'s program is: ``ACTUATOR_<NAME>_BIN``, PATH, then the usual folders."""
    env_map = os.environ if env is None else env
    home_path = Path.home() if home is None else Path(home).expanduser()
    plat = _norm_platform(platform)
    arch_name = _norm_arch(arch)
    name = provider.strip().lower()
    chosen = (env_map.get(f"ACTUATOR_{name.upper()}_BIN") or "").strip()
    if chosen:
        return _find(chosen, _path_dirs(env_map), home=home_path, plat=plat, arch=arch_name)
    dirs = [*_path_dirs(env_map), *_install_dirs(name, env_map, home=home_path, plat=plat)]
    found = _find(name, dirs, home=home_path, plat=plat, arch=arch_name)
    return found or (
        _bundled_codex(home=home_path, plat=plat, arch=arch_name) if name == "codex" else None
    )


def _env_with_program_dir(binary: str, env: Mapping[str, str] | None = None) -> dict[str, str]:
    """This process's environment with the program's own folder first on PATH, where its ``node``
    usually is."""
    out = dict(os.environ if env is None else env)
    folder = os.path.dirname(binary)
    dirs = _path_dirs(out)
    if folder not in dirs:
        out["PATH"] = os.pathsep.join([folder, *dirs])
    return out


def _reported_version(binary: str, *, env: Mapping[str, str] | None = None) -> str | None:
    try:
        proc = subprocess.run(
            [binary, "--version"],
            capture_output=True,
            text=True,
            timeout=5.0,
            env=_env_with_program_dir(binary, env),
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    lines = (proc.stdout or proc.stderr or "").strip().splitlines()
    return lines[0].strip()[:120] if lines else None


def detect_local_clis(
    *,
    probe_version: bool = True,
    env: Mapping[str, str] | None = None,
    home: str | None = None,
    platform: str | None = None,
    arch: str | None = None,
) -> list[dict[str, Any]]:
    """Every supported CLI with its program and version, without reading credentials."""
    rows = []
    for entry in CLI_PROVIDERS:
        binary = resolve_cli_binary(
            entry["command"], env=env, home=home, platform=platform, arch=arch
        )
        rows.append(
            {
                **entry,
                "command": binary,
                "installed": binary is not None,
                "isolated": entry["id"] in ISOLATED_CLI_PROVIDERS,
                "version": _reported_version(binary, env=env) if binary and probe_version else None,
            }
        )
    return rows


def _env_allows_unisolated_cli() -> bool:
    value = os.environ.get("ACTUATOR_ALLOW_UNISOLATED_CLI", "")
    return value.strip().lower() in ("1", "true", "yes", "on")


_NO_ISOLATION = {
    "codex": "`codex exec --sandbox read-only` still allows reading host files and lacks a "
    'universal `--tools ""` switch across versions',
    "agy": "`agy --print` does not expose a zero-tool / zero-file-access flag",
    "gemini": "`gemini` does not expose a verified zero-tool / zero-file-access flag",
    "opencode": "`opencode run` does not expose a zero-tool / zero-file-access flag",
}


def require_cli_isolation(
    spec_or_provider: str | ParsedProvider, *, allow_unisolated_cli: bool = False, context: str = ""
) -> None:
    """Refuse a CLI that cannot be started with every tool and file access switched off."""
    from actuator.eval.providers._spec import as_provider

    cid = as_provider(spec_or_provider).cli_id
    if (
        cid is None
        or cid in ISOLATED_CLI_PROVIDERS
        or allow_unisolated_cli
        or _env_allows_unisolated_cli()
    ):
        return
    where = f" for {context}" if context else ""
    safe = ", ".join(f"cli:{name}" for name in sorted(ISOLATED_CLI_PROVIDERS))
    raise ActuatorRefusal(
        f"Refusing to run unisolated CLI provider cli:{cid}{where}: {_NO_ISOLATION[cid]}, so "
        "untrusted model outputs in prompts could trigger file reads or tool calls on this "
        f"machine. Use an isolated CLI ({safe}), a local model/server (local:<model>, "
        "ollama/<model>, vllm/<model>), or an HTTP API (openai/<model>, anthropic/<model>). "
        "To opt in explicitly for trusted inputs, pass allow_unisolated_cli=True or set "
        "ACTUATOR_ALLOW_UNISOLATED_CLI=1.",
        code="refused",
        facts={"cli_id": cid, "isolated_cli_providers": sorted(ISOLATED_CLI_PROVIDERS)},
    )


def _headless_args(cid: str, system: str, folder: str, last_message: Path) -> list[str]:
    if cid == "claude":
        return [
            "-p",
            "--output-format",
            "text",
            "--no-session-persistence",
            "--tools",
            "",
            "--disable-slash-commands",
            "--strict-mcp-config",
            "--setting-sources",
            "",
            *(["--system-prompt", system] if system else ()),
        ]
    if cid == "codex":
        off = ("features.shell_tool", "features.unified_exec", "features.view_image")
        settings = [*(f"{name}=false" for name in off), "mcp_servers={}"]
        return [
            "exec",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--ephemeral",
            "--ignore-user-config",
            "--ignore-rules",
            "-C",
            folder,
            *(arg for setting in settings for arg in ("-c", setting)),
            "--output-last-message",
            str(last_message),
        ]
    if cid == "agy":
        return ["--print", "--output-format", "text", "--disable-slash-commands", "--sandbox"]
    return ["-p", ""] if cid == "gemini" else ["run", "--archived"]


def _run_local_cli(
    parsed: ParsedProvider, prompt: str, *, system_prompt: str = "", timeout: float = 120.0
) -> str:
    """One headless reply from an installed CLI, started in an empty folder with the prompt on
    stdin."""
    cid = str(parsed.cli_id)
    binary = resolve_cli_binary(cid)
    if binary is None:
        raise ActuatorRefusal(
            f"Local CLI provider {cid!r} was not found on PATH or standard install locations. "
            f"Install {cid} (or set ACTUATOR_{cid.upper()}_BIN) and run `actuator doctor` to "
            "confirm detection.",
            code="refused",
            facts={"cli_id": cid},
        )
    if system_prompt and cid != "claude":
        prompt = f"System instructions:\n{system_prompt}\n\n{prompt}"
    model = ["-m" if cid == "gemini" else "--model", parsed.model] if parsed.model else []
    with tempfile.TemporaryDirectory(prefix="actuator-cli-sandbox-") as folder:
        last_message = Path(folder) / "last-message.txt"
        command = [binary, *_headless_args(cid, system_prompt, folder, last_message), *model]
        try:
            proc = subprocess.run(
                [*command, "-"] if cid == "codex" else command,
                input=prompt,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=_env_with_program_dir(binary),
                cwd=folder,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"Local CLI {cid!r} timed out after {timeout:.1f}s.") from exc
        except OSError as exc:
            raise RuntimeError(f"Failed to start local CLI {cid!r}: {exc}") from exc
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()[:300] or "no output"
            raise RuntimeError(f"Local CLI {cid!r} exited with status {proc.returncode}: {detail}")
        if last_message.is_file():
            last = last_message.read_text(encoding="utf-8").strip()
            if last:
                return last
        return proc.stdout.strip()
