"""Safe local CLI binary discovery and isolated headless CLI execution (pure stdlib)."""

from __future__ import annotations

import os
import platform as _platform
import re
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from actuator.errors import ActuatorRefusal

if TYPE_CHECKING:
    from actuator.eval.providers._models import ParsedProvider

__all__ = [
    "CLI_PROVIDERS",
    "ISOLATED_CLI_PROVIDERS",
    "detect_local_clis",
    "find_command",
    "require_cli_isolation",
    "resolve_cli_binary",
    "with_binary_path",
]

CLI_PROVIDERS: tuple[dict[str, str], ...] = (
    {"id": "claude", "name": "Claude Code", "command": "claude", "spec_prefix": "cli:claude"},
    {"id": "codex", "name": "Codex CLI", "command": "codex", "spec_prefix": "cli:codex"},
    {"id": "agy", "name": "Antigravity CLI", "command": "agy", "spec_prefix": "cli:agy"},
    {"id": "gemini", "name": "Gemini CLI", "command": "gemini", "spec_prefix": "cli:gemini"},
    {
        "id": "opencode",
        "name": "OpenCode CLI",
        "command": "opencode",
        "spec_prefix": "cli:opencode",
    },
)
_CLI_PROVIDER_IDS = frozenset(item["id"] for item in CLI_PROVIDERS)
ISOLATED_CLI_PROVIDERS: frozenset[str] = frozenset({"claude"})

_CODEX_WINDOWS_TRIPLES: dict[str, str] = {
    "x64": "x86_64-pc-windows-msvc",
    "amd64": "x86_64-pc-windows-msvc",
    "x86_64": "x86_64-pc-windows-msvc",
    "arm64": "aarch64-pc-windows-msvc",
    "aarch64": "aarch64-pc-windows-msvc",
}
_EXTENSION_TARGET_MAP: dict[tuple[str, str], str] = {
    ("darwin", "arm64"): "macos-aarch64",
    ("darwin", "x64"): "macos-x86_64",
    ("linux", "arm64"): "linux-aarch64",
    ("linux", "x64"): "linux-x86_64",
    ("win32", "arm64"): "windows-aarch64",
    ("win32", "x64"): "windows-x86_64",
}
_CMD_SCRIPT_TARGET_RE = re.compile(r'"%(?:~dp0|dp0%)\\([^"%]+)"')


def _norm_platform(platform_name: str | None = None) -> str:
    raw = (platform_name or sys.platform).lower()
    if raw.startswith("win") or raw == "nt":
        return "win32"
    if raw.startswith("darwin") or raw == "macos":
        return "darwin"
    return "linux" if raw.startswith("linux") else raw


def _norm_arch(arch_name: str | None = None) -> str:
    raw = (arch_name or _platform.machine()).lower()
    if raw in ("arm64", "aarch64"):
        return "arm64"
    return "x64" if raw in ("x86_64", "amd64", "x64") else raw


def _is_abs_path(value: str, platform_name: str) -> bool:
    if platform_name == "win32":
        return bool(re.match(r"^(?:[A-Za-z]:[\\/]|\\\\[^\\/]+[\\/])", value))
    return os.path.isabs(value)


def _expand_home(value: str, home: str) -> str:
    if value == "~":
        return home
    return os.path.join(home, value[2:]) if value.startswith(("~/", "~\\")) else value


def _executable_file(file_path: str, platform_name: str) -> bool:
    try:
        st = os.stat(file_path)
    except OSError:
        return False
    if not os.path.isfile(file_path) or not st.st_mode:
        return False
    return True if platform_name == "win32" else os.access(file_path, os.X_OK)


def _windows_script_target(script_path: str, arch_name: str) -> str | None:
    try:
        if os.path.getsize(script_path) > 64 * 1024:
            return None
        text = Path(script_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    matches = _CMD_SCRIPT_TARGET_RE.findall(text)
    if not matches:
        return None
    program = os.path.join(os.path.dirname(script_path), *matches[-1].split("\\"))
    if program.lower().endswith(".exe"):
        return program if _executable_file(program, "win32") else None
    triple = _CODEX_WINDOWS_TRIPLES.get(arch_name)
    if not triple or not re.search(
        r"[\\/]@openai[\\/]codex[\\/]bin[\\/]codex\.js$", program, re.IGNORECASE
    ):
        return None
    codex_dir = os.path.dirname(os.path.dirname(program))
    try:
        codex_dir = os.path.realpath(codex_dir)
    except OSError:
        pass
    roots = (
        os.path.join(codex_dir, "node_modules", "@openai", f"codex-win32-{arch_name}"),
        os.path.join(os.path.dirname(codex_dir), f"codex-win32-{arch_name}"),
        codex_dir,
    )
    for root in roots:
        for folder in ("bin", "codex"):
            candidate = os.path.join(root, "vendor", triple, folder, "codex.exe")
            if _executable_file(candidate, "win32"):
                return candidate
    return None


def _first_runnable(candidates: Sequence[str], platform_name: str, arch_name: str) -> str | None:
    for candidate in candidates:
        if not _is_abs_path(candidate, platform_name) or not _executable_file(
            candidate, platform_name
        ):
            continue
        found = (
            _windows_script_target(candidate, arch_name)
            if (platform_name == "win32" and candidate.lower().endswith(".cmd"))
            else candidate
        )
        if found:
            return found
    return None


def _command_names(name: str, platform_name: str) -> list[str]:
    return (
        [f"{name}.exe", f"{name}.cmd"]
        if (platform_name == "win32" and not os.path.splitext(name)[1])
        else [name]
    )


def _search_path(env: Mapping[str, str], platform_name: str) -> list[str]:
    raw = env.get("PATH") or env.get("Path") or ""
    sep = ";" if platform_name == "win32" else os.pathsep
    out: list[str] = []
    for entry in raw.split(sep):
        cleaned = entry.strip()
        if (
            platform_name == "win32"
            and len(cleaned) >= 2
            and cleaned[0] == '"'
            and cleaned[-1] == '"'
        ):
            cleaned = cleaned[1:-1]
        if cleaned and _is_abs_path(cleaned, platform_name):
            out.append(cleaned)
    return out


def _version_tuple(version_str: str) -> tuple[int, ...]:
    return tuple(int(p) if p.isdigit() else 0 for p in version_str.split("."))


def _nvm_bin_dirs(home: str, env: Mapping[str, str]) -> list[str]:
    nvm_base = (
        _expand_home(env["NVM_DIR"], home) if env.get("NVM_DIR") else os.path.join(home, ".nvm")
    )
    root = os.path.join(nvm_base, "versions", "node")
    try:
        entries = list(os.scandir(root))
    except OSError:
        return []
    found = [
        (_version_tuple(e.name[1:]), os.path.join(root, e.name, "bin"))
        for e in entries
        if (e.is_dir(follow_symlinks=True) or e.is_symlink())
        and re.fullmatch(r"v\d+(?:\.\d+)*", e.name)
    ]
    found.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in found]


def _extension_codex_executables(
    roots: Sequence[str], platform_name: str, arch_name: str
) -> list[str]:
    target = _EXTENSION_TARGET_MAP.get((platform_name, arch_name))
    if not target:
        return []
    exe_name = "codex.exe" if platform_name == "win32" else "codex"
    found: list[tuple[tuple[int, ...], str, str]] = []
    for root in roots:
        try:
            entries = list(os.scandir(root))
        except OSError:
            continue
        for entry in entries:
            if not (entry.is_dir(follow_symlinks=True) or entry.is_symlink()):
                continue
            match = re.match(r"^openai\.chatgpt-(\d+(?:\.\d+)*)(.*)$", entry.name)
            if not match:
                continue
            host = re.search(r"-(darwin|linux|win32)-(arm64|x64)(?:$|-)", match.group(2))
            if host and (host.group(1) != platform_name or host.group(2) != arch_name):
                continue
            found.append(
                (
                    _version_tuple(match.group(1)),
                    entry.name,
                    os.path.join(root, entry.name, "bin", target, exe_name),
                )
            )
    found.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in found]


def _install_folders(
    command: str, env: Mapping[str, str], home: str, plat: str, sys_dirs: Sequence[str]
) -> list[str]:
    folders: list[str] = []
    if command == "codex" and env.get("CODEX_INSTALL_DIR"):
        folders.append(_expand_home(env["CODEX_INSTALL_DIR"], home))
    if command == "opencode":
        folders.append(os.path.join(home, ".opencode", "bin"))
    volta_bin = (
        os.path.join(_expand_home(env["VOLTA_HOME"], home), "bin")
        if env.get("VOLTA_HOME")
        else os.path.join(home, ".volta", "bin")
    )
    pnpm_bin = (
        _expand_home(env["PNPM_HOME"], home)
        if env.get("PNPM_HOME")
        else (
            os.path.join(home, "Library", "pnpm")
            if plat == "darwin"
            else os.path.join(home, ".local", "share", "pnpm")
        )
    )
    bun_bin = (
        os.path.join(_expand_home(env["BUN_INSTALL"], home), "bin")
        if env.get("BUN_INSTALL")
        else os.path.join(home, ".bun", "bin")
    )
    folders.extend(
        [
            os.path.join(home, ".local", "bin"),
            os.path.join(home, "bin"),
            os.path.join(home, ".npm-global", "bin"),
            volta_bin,
            pnpm_bin,
            bun_bin,
            os.path.join(home, ".local", "share", "mise", "shims"),
            os.path.join(home, ".asdf", "shims"),
            os.path.join(home, ".local", "share", "fnm", "aliases", "default", "bin"),
            os.path.join(
                home, "Library", "Application Support", "fnm", "aliases", "default", "bin"
            ),
            *_nvm_bin_dirs(home, env),
            *sys_dirs,
        ]
    )
    if plat == "win32":
        win: list[str] = []
        if env.get("LOCALAPPDATA"):
            win.extend(
                [
                    os.path.join(env["LOCALAPPDATA"], "Programs", "OpenAI", "Codex", "bin"),
                    os.path.join(env["LOCALAPPDATA"], "Volta", "bin"),
                    os.path.join(env["LOCALAPPDATA"], "pnpm"),
                ]
            )
        if env.get("APPDATA"):
            win.append(os.path.join(env["APPDATA"], "npm"))
        folders = win + folders
    return folders


def with_binary_path(
    bin_path: str, env: Mapping[str, str] | None = None, *, platform: str | None = None
) -> dict[str, str]:
    """Return a copy of ``env`` with ``dirname(bin_path)`` prepended to ``PATH``."""
    base_env = dict(os.environ if env is None else env)
    plat = _norm_platform(platform)
    if not isinstance(bin_path, str) or not _is_abs_path(bin_path, plat):
        return base_env
    key = "Path" if (plat == "win32" and "PATH" not in base_env and "Path" in base_env) else "PATH"
    delim = ";" if plat == "win32" else os.pathsep
    folder = os.path.dirname(bin_path)
    entries = [e for e in base_env.get(key, "").split(delim) if e]
    if folder not in entries:
        base_env[key] = delim.join([folder, *entries])
    return base_env


def find_command(
    command: str,
    *,
    env: Mapping[str, str] | None = None,
    home: str | None = None,
    platform: str | None = None,
    arch: str | None = None,
    system_bin_dirs: Sequence[str] | None = None,
) -> str | None:
    """Safely locate an executable on absolute ``PATH`` entries or standard install folders."""
    env_map = os.environ if env is None else env
    home_dir = os.path.expanduser("~") if home is None else home
    plat = _norm_platform(platform)
    arch_name = _norm_arch(arch)
    sys_dirs = (
        list(system_bin_dirs)
        if system_bin_dirs is not None
        else ["/opt/homebrew/bin", "/usr/local/bin"]
    )
    expanded = _expand_home(command.strip(), home_dir)
    if not expanded:
        return None
    if _is_abs_path(expanded, plat):
        return _first_runnable([expanded], plat, arch_name)
    if "/" in expanded or "\\" in expanded:
        return None
    names = _command_names(expanded, plat)
    folders = [
        *_search_path(env_map, plat),
        *_install_folders(expanded, env_map, home_dir, plat, sys_dirs),
    ]
    return _first_runnable(
        [os.path.join(folder, name) for folder in folders for name in names], plat, arch_name
    )


def resolve_cli_binary(
    provider: str,
    *,
    override: str | None = None,
    env: Mapping[str, str] | None = None,
    home: str | None = None,
    platform: str | None = None,
    arch: str | None = None,
    application_roots: Sequence[str] | None = None,
    extension_roots: Sequence[str] | None = None,
    system_bin_dirs: Sequence[str] | None = None,
) -> str | None:
    """Resolve a local CLI binary for ``provider`` (e.g. ``claude``, ``codex``, ``agy``)."""
    env_map = os.environ if env is None else env
    home_dir = os.path.expanduser("~") if home is None else home
    plat = _norm_platform(platform)
    arch_name = _norm_arch(arch)
    app_roots = (
        list(application_roots)
        if application_roots is not None
        else ["/Applications", os.path.join(home_dir, "Applications")]
    )
    ext_roots = (
        list(extension_roots)
        if extension_roots is not None
        else [
            os.path.join(home_dir, ".vscode", "extensions"),
            os.path.join(home_dir, ".vscode-insiders", "extensions"),
        ]
    )
    clean = provider.strip().lower()
    chosen = (override or env_map.get(f"ACTUATOR_{clean.upper()}_BIN") or "").strip()
    if chosen:
        expanded = _expand_home(chosen, home_dir)
        if _is_abs_path(expanded, plat):
            return _first_runnable([expanded], plat, arch_name)
        if "/" in expanded or "\\" in expanded:
            return None
        names = _command_names(expanded, plat)
        return _first_runnable(
            [os.path.join(f, n) for f in _search_path(env_map, plat) for n in names],
            plat,
            arch_name,
        )

    standard = find_command(
        clean,
        env=env_map,
        home=home_dir,
        platform=plat,
        arch=arch_name,
        system_bin_dirs=system_bin_dirs,
    )
    if standard:
        return standard
    if clean != "codex":
        return None
    if plat == "darwin":
        bundled = [
            os.path.join(root, app, *rel)
            for root in app_roots
            for app in ("ChatGPT.app", "Codex.app")
            for rel in (
                ("Contents", "Resources", "codex-cli", "bin", "codex"),
                (
                    "Contents",
                    "Resources",
                    "codex-cli",
                    "CodexCLI.app",
                    "Contents",
                    "MacOS",
                    "codex",
                ),
                ("Contents", "Resources", "codex"),
            )
        ]
        found = _first_runnable(bundled, plat, arch_name)
        if found:
            return found
    return _first_runnable(
        _extension_codex_executables(ext_roots, plat, arch_name), plat, arch_name
    )


def _probe_cli_version(
    binary: str,
    *,
    env: Mapping[str, str] | None = None,
    platform: str | None = None,
    timeout: float = 5.0,
) -> str | None:
    try:
        proc = subprocess.run(
            [binary, "--version"],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=with_binary_path(binary, env, platform=platform),
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    output = (proc.stdout or proc.stderr or "").strip()
    first = output.splitlines()[0].strip() if output else ""
    return first[:120] if first else None


def detect_local_clis(
    *,
    probe_version: bool = True,
    env: Mapping[str, str] | None = None,
    home: str | None = None,
    platform: str | None = None,
    arch: str | None = None,
) -> list[dict[str, Any]]:
    """Detect installed local user-subscription CLIs without reading credentials."""
    results: list[dict[str, Any]] = []
    for entry in CLI_PROVIDERS:
        cmd = resolve_cli_binary(entry["command"], env=env, home=home, platform=platform, arch=arch)
        ver = (
            _probe_cli_version(cmd, env=env, platform=platform)
            if (cmd is not None and probe_version)
            else None
        )
        results.append(
            {
                "id": entry["id"],
                "name": entry["name"],
                "command": cmd,
                "installed": cmd is not None,
                "isolated": entry["id"] in ISOLATED_CLI_PROVIDERS,
                "version": ver,
                "spec_prefix": entry["spec_prefix"],
            }
        )
    return results


def _env_allows_unisolated_cli() -> bool:
    return os.environ.get("ACTUATOR_ALLOW_UNISOLATED_CLI", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def require_cli_isolation(
    spec_or_provider: str | ParsedProvider,
    *,
    allow_unisolated_cli: bool = False,
    context: str = "",
) -> None:
    """Refuse local CLI providers lacking enforceable zero-tool / zero-file-access flags."""
    from actuator.eval.providers._models import ParsedProvider, parse_provider_spec

    parsed = (
        spec_or_provider
        if isinstance(spec_or_provider, ParsedProvider)
        else parse_provider_spec(spec_or_provider)
    )
    if parsed.kind != "cli" or parsed.cli_id is None:
        return
    if (
        parsed.cli_id in ISOLATED_CLI_PROVIDERS
        or allow_unisolated_cli
        or _env_allows_unisolated_cli()
    ):
        return
    where = f" for {context}" if context else ""
    safe_clis = ", ".join(f"cli:{cid}" for cid in sorted(ISOLATED_CLI_PROVIDERS))
    detail_by_cli = {
        "codex": (
            "`codex exec --sandbox read-only` still allows reading host files and lacks a "
            'universal `--tools ""` switch across versions'
        ),
        "agy": "`agy --print` does not expose a zero-tool / zero-file-access flag",
        "gemini": "`gemini` does not expose a verified zero-tool / zero-file-access flag",
        "opencode": "`opencode run` does not expose a zero-tool / zero-file-access flag",
    }
    why = detail_by_cli.get(
        parsed.cli_id,
        (
            f"CLI provider {parsed.cli_id!r} does not expose a verified zero-tool / "
            "zero-file-access flag"
        ),
    )
    raise ActuatorRefusal(
        f"Refusing to run unisolated CLI provider cli:{parsed.cli_id}{where}: {why}, so untrusted model outputs in prompts "
        f"could trigger file reads or tool calls on this machine. Use an isolated CLI ({safe_clis}), a local model/server "
        f"(local:<model>, ollama/<model>, vllm/<model>), or an HTTP API (openai/<model>, anthropic/<model>). "
        f"To opt in explicitly for trusted inputs, pass allow_unisolated_cli=True or set ACTUATOR_ALLOW_UNISOLATED_CLI=1.",
        code="refused",
        facts={"cli_id": parsed.cli_id, "isolated_cli_providers": sorted(ISOLATED_CLI_PROVIDERS)},
    )


def _exec_cli_command(
    cmd: Sequence[str],
    stdin_text: str,
    *,
    run_env: Mapping[str, str],
    timeout: float,
    cli_id: str,
    cwd: str,
) -> tuple[str, dict[str, int]]:
    try:
        proc = subprocess.run(
            list(cmd),
            input=stdin_text,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=dict(run_env),
            cwd=cwd,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Local CLI {cli_id!r} timed out after {timeout:.1f}s.") from exc
    except OSError as exc:
        raise RuntimeError(f"Failed to start local CLI {cli_id!r}: {exc}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[:300]
        raise RuntimeError(
            f"Local CLI {cli_id!r} exited with status {proc.returncode}: {detail or 'no output'}"
        )
    return (proc.stdout or "").strip(), {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }


def _run_local_cli(
    parsed: ParsedProvider,
    prompt: str,
    *,
    system_prompt: str | None = None,
    timeout: float = 120.0,
    allow_unisolated_cli: bool = False,
) -> tuple[str, dict[str, int]]:
    assert parsed.cli_id is not None
    require_cli_isolation(parsed, allow_unisolated_cli=allow_unisolated_cli)
    binary = resolve_cli_binary(parsed.cli_id)
    if binary is None:
        raise ActuatorRefusal(
            f"Local CLI provider {parsed.cli_id!r} was not found on PATH or standard install locations. "
            f"Install {parsed.cli_id} (or set ACTUATOR_{parsed.cli_id.upper()}_BIN) and run `actuator doctor` to confirm detection.",
            code="refused",
            facts={"cli_id": parsed.cli_id},
        )
    run_env = with_binary_path(binary)
    combined = (
        f"System instructions:\n{system_prompt.strip()}\n\n{prompt}"
        if (system_prompt and system_prompt.strip())
        else prompt
    )
    with tempfile.TemporaryDirectory(prefix="actuator-cli-sandbox-") as sandbox_dir:
        if parsed.cli_id == "claude":
            cmd = [
                binary,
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
            ]
            if parsed.model:
                cmd.extend(["--model", parsed.model])
            if system_prompt and system_prompt.strip():
                cmd.extend(["--system-prompt", system_prompt.strip()])
            return _exec_cli_command(
                cmd, prompt, run_env=run_env, timeout=timeout, cli_id="claude", cwd=sandbox_dir
            )
        if parsed.cli_id == "codex":
            with tempfile.NamedTemporaryFile(
                mode="r+", encoding="utf-8", suffix=".txt", prefix="actuator-codex-", delete=True
            ) as out_f:
                cmd = [
                    binary,
                    "exec",
                    "--skip-git-repo-check",
                    "--sandbox",
                    "read-only",
                    "--ephemeral",
                    "--ignore-user-config",
                    "--ignore-rules",
                    "-C",
                    sandbox_dir,
                    "-c",
                    "features.shell_tool=false",
                    "-c",
                    "features.unified_exec=false",
                    "-c",
                    "features.view_image=false",
                    "-c",
                    "mcp_servers={}",
                ]
                if parsed.model:
                    cmd.extend(["--model", parsed.model])
                cmd.extend(["--output-last-message", out_f.name, "-"])
                stdout_text, usage = _exec_cli_command(
                    cmd, combined, run_env=run_env, timeout=timeout, cli_id="codex", cwd=sandbox_dir
                )
                try:
                    last_msg = Path(out_f.name).read_text(encoding="utf-8").strip()
                except OSError:
                    last_msg = ""
                return (last_msg or stdout_text), usage
        simple_cmds: dict[str, tuple[list[str], str]] = {
            "agy": (
                [
                    binary,
                    "--print",
                    "--output-format",
                    "text",
                    "--disable-slash-commands",
                    "--sandbox",
                ],
                "--model",
            ),
            "gemini": ([binary, "-p", ""], "-m"),
            "opencode": ([binary, "run", "--archived"], "--model"),
        }
        if parsed.cli_id in simple_cmds:
            base_cmd, model_flag = simple_cmds[parsed.cli_id]
            cmd = [*base_cmd, *([model_flag, parsed.model] if parsed.model else [])]
            return _exec_cli_command(
                cmd,
                combined,
                run_env=run_env,
                timeout=timeout,
                cli_id=parsed.cli_id,
                cwd=sandbox_dir,
            )
    raise ActuatorRefusal(f"Unsupported local CLI provider {parsed.cli_id!r}.")
