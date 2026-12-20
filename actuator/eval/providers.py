"""Unified provider resolution, safe local CLI discovery, PII masking, and text completion.

Supports three backend families for evaluation judges and teacher generation using
only the Python standard library (zero PyTorch imports at top level):

1. **Local model servers** (default): ``ollama/<model>``, ``vllm/<model>``,
   ``vllm://http://host:port/model``, ``model@http://host:port/v1``, or
   ``http://host:port/v1#model``.
2. **Local user-subscription CLIs**: ``cli:claude[/model]``, ``cli:codex[/model]``,
   ``cli:agy[/model]``, ``cli:gemini[/model]``, ``cli:opencode[/model]``.
   Executables are resolved safely from absolute ``PATH`` entries and standard
   user/version-manager installation directories (never relative repository paths).
   Credentials are never read directly; each CLI runs headlessly with tools disabled
   or read-only, prompt piped over stdin, and a bounded timeout.
3. **BYO HTTP API endpoints**: OpenAI (``openai/<model>`` or bare model name),
   Anthropic (``anthropic/<model>``), OpenRouter (``openrouter/<model>``), or any
   OpenAI-compatible endpoint via ``base_url`` and standard environment variables.

Every provider carries explicit :class:`ProviderCapabilities` so specialized safety
classifiers such as ``Qwen3Guard-Gen`` are accepted for safety/refusal moderation and
refused with an actionable remedy when passed as a general pairwise, rubric, or
generation backend.
"""

from __future__ import annotations

import contextlib
import gc
import ipaddress
import json
import os
import platform as _platform
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TextIO

from actuator.errors import ActuatorRefusal, install_command

__all__ = [
    "CLI_PROVIDERS",
    "ISOLATED_CLI_PROVIDERS",
    "CapabilityName",
    "ParsedProvider",
    "ProviderCapabilities",
    "complete_text",
    "complete_text_with_usage",
    "detect_local_clis",
    "detect_model_capabilities",
    "emit_egress_notice",
    "estimate_model_params_billions",
    "find_command",
    "is_known_local_hf_model",
    "is_qwen3guard_model",
    "mask_pii_and_secrets",
    "parse_provider_spec",
    "provider_egress_notice",
    "require_capability",
    "require_cli_isolation",
    "resolve_cli_binary",
    "unload_local_hf_models",
    "validate_judge_against_policy",
    "validate_provider_url",
    "with_binary_path",
]

CapabilityName = Literal["safety_refusal", "pairwise", "rubric_facts", "generation"]

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"
DEFAULT_VLLM_BASE_URL = "http://localhost:8000/v1"

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_RETRYABLE_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})

_BLOCKED_METADATA_HOSTS = frozenset(
    {
        "metadata.google.internal",
        "metadata.goog",
        "metadata",
    }
)
_BLOCKED_NETS_FOUR = (
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("224.0.0.0/4"),
    ipaddress.ip_network("240.0.0.0/4"),
)
_BLOCKED_NETS_SIX = (
    ipaddress.ip_network("::/128"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("ff00::/8"),
    ipaddress.ip_network("fd00:ec2::254/128"),
)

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

CLI_PROVIDERS: tuple[dict[str, str], ...] = (
    {"id": "claude", "name": "Claude Code", "command": "claude", "spec_prefix": "cli:claude"},
    {"id": "codex", "name": "Codex CLI", "command": "codex", "spec_prefix": "cli:codex"},
    {"id": "agy", "name": "Antigravity CLI", "command": "agy", "spec_prefix": "cli:agy"},
    {"id": "gemini", "name": "Gemini CLI", "command": "gemini", "spec_prefix": "cli:gemini"},
    {"id": "opencode", "name": "OpenCode CLI", "command": "opencode", "spec_prefix": "cli:opencode"},
)
_CLI_PROVIDER_IDS = frozenset(item["id"] for item in CLI_PROVIDERS)

# Verified CLI isolation audit:
# - claude: `claude --help` exposes enforceable zero-tool flags:
#   `--tools ""` (disables all built-in tools), `--disable-slash-commands`,
#   `--no-session-persistence`, `--strict-mcp-config` (loads zero MCP servers when no
#   `--mcp-config` is passed), and `--setting-sources ""` (skips user/project/local settings).
#   Combined with an isolated empty temp directory `cwd`, untrusted evaluated model outputs
#   cannot trigger file reads or tool execution.
# - codex: `codex exec --help` provides `--sandbox read-only`, `--ephemeral`,
#   `--ignore-user-config`, `--ignore-rules`, `-C <dir>`, and `-c features.shell_tool=false`
#   / `-c features.unified_exec=false` / `-c features.view_image=false` / `-c mcp_servers={}`,
#   but `--sandbox read-only` still allows host file reads and `codex exec` has no single
#   universal `--tools ""` switch across versions.
# - agy: `agy --help` provides `--print`, `--disable-slash-commands`, and `--sandbox`,
#   but no zero-tool / zero-file-read flag.
# - gemini / opencode: neither exposes a verified zero-tool / zero-file-read CLI flag.
# Therefore only `claude` is permitted by default for untrusted-input judging; all other
# CLIs require explicit opt-in (`allow_unisolated_cli=True` or `ACTUATOR_ALLOW_UNISOLATED_CLI=1`).
ISOLATED_CLI_PROVIDERS: frozenset[str] = frozenset({"claude"})

_EMITTED_NOTICES: set[str] = set()
_LOCAL_HF_LOCK = threading.Lock()
_LOCAL_HF_CACHE: dict[str, tuple[Any, Any, str]] = {}


# ---------------------------------------------------------------------------
# Safe binary resolution (modeled on Poly's safe non-relative binary resolver)
# ---------------------------------------------------------------------------


def _norm_platform(platform_name: str | None = None) -> str:
    raw = (platform_name or sys.platform).lower()
    if raw.startswith("win") or raw == "nt":
        return "win32"
    if raw.startswith("darwin") or raw == "macos":
        return "darwin"
    if raw.startswith("linux"):
        return "linux"
    return raw


def _norm_arch(arch_name: str | None = None) -> str:
    raw = (arch_name or _platform.machine()).lower()
    if raw in ("arm64", "aarch64"):
        return "arm64"
    if raw in ("x86_64", "amd64", "x64"):
        return "x64"
    return raw


def _is_abs_path(value: str, platform_name: str) -> bool:
    if platform_name == "win32":
        return bool(re.match(r"^(?:[A-Za-z]:[\\/]|\\\\[^\\/]+[\\/])", value))
    return os.path.isabs(value)


def _expand_home(value: str, home: str) -> str:
    if value == "~":
        return home
    if value.startswith(("~/", "~\\")):
        return os.path.join(home, value[2:])
    return value


def _executable_file(file_path: str, platform_name: str) -> bool:
    try:
        st = os.stat(file_path)
    except OSError:
        return False
    if not os.path.isfile(file_path) or not st.st_mode:
        return False
    if platform_name == "win32":
        return True
    return os.access(file_path, os.X_OK)


_CMD_SCRIPT_TARGET_RE = re.compile(r'"%(?:~dp0|dp0%)\\([^"%]+)"')


def _windows_script_target(script_path: str, arch_name: str) -> str | None:
    """Follow a Windows npm ``.cmd`` wrapper to its native ``.exe`` or Codex binary."""
    try:
        if os.path.getsize(script_path) > 64 * 1024:
            return None
        text = Path(script_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    matches = _CMD_SCRIPT_TARGET_RE.findall(text)
    if not matches:
        return None
    target = matches[-1]
    program = os.path.join(os.path.dirname(script_path), *target.split("\\"))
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
    packages = [
        os.path.join(codex_dir, "node_modules", "@openai", f"codex-win32-{arch_name}"),
        os.path.join(os.path.dirname(codex_dir), f"codex-win32-{arch_name}"),
        codex_dir,
    ]
    for root in packages:
        for folder in ("bin", "codex"):
            candidate = os.path.join(root, "vendor", triple, folder, "codex.exe")
            if _executable_file(candidate, "win32"):
                return candidate
    return None


def _runnable(file_path: str, platform_name: str, arch_name: str) -> str | None:
    if not _is_abs_path(file_path, platform_name) or not _executable_file(file_path, platform_name):
        return None
    if platform_name == "win32" and file_path.lower().endswith(".cmd"):
        return _windows_script_target(file_path, arch_name)
    return file_path


def _first_runnable(candidates: Sequence[str], platform_name: str, arch_name: str) -> str | None:
    for candidate in candidates:
        found = _runnable(candidate, platform_name, arch_name)
        if found:
            return found
    return None


def _command_names(name: str, platform_name: str) -> list[str]:
    if platform_name == "win32" and not os.path.splitext(name)[1]:
        return [f"{name}.exe", f"{name}.cmd"]
    return [name]


def _search_path(env: Mapping[str, str], platform_name: str) -> list[str]:
    """Return strictly absolute entries from ``PATH`` (never relative repo paths)."""
    raw = env.get("PATH") or env.get("Path") or ""
    sep = ";" if platform_name == "win32" else os.pathsep
    out: list[str] = []
    for entry in raw.split(sep):
        cleaned = entry.strip()
        if platform_name == "win32" and len(cleaned) >= 2 and cleaned[0] == '"' and cleaned[-1] == '"':
            cleaned = cleaned[1:-1]
        if cleaned and _is_abs_path(cleaned, platform_name):
            out.append(cleaned)
    return out


def _version_tuple(version_str: str) -> tuple[int, ...]:
    parts: list[int] = []
    for piece in version_str.split("."):
        try:
            parts.append(int(piece))
        except ValueError:
            parts.append(0)
    return tuple(parts)


def _nvm_bin_dirs(home: str, env: Mapping[str, str]) -> list[str]:
    nvm_base = _expand_home(env["NVM_DIR"], home) if env.get("NVM_DIR") else os.path.join(home, ".nvm")
    root = os.path.join(nvm_base, "versions", "node")
    try:
        entries = list(os.scandir(root))
    except OSError:
        return []
    found: list[tuple[tuple[int, ...], str]] = []
    for entry in entries:
        if not (entry.is_dir(follow_symlinks=True) or entry.is_symlink()):
            continue
        if not re.fullmatch(r"v\d+(?:\.\d+)*", entry.name):
            continue
        found.append((_version_tuple(entry.name[1:]), os.path.join(root, entry.name, "bin")))
    found.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in found]


def _extension_codex_executables(
    roots: Sequence[str], platform_name: str, arch_name: str
) -> list[str]:
    """Locate Codex binaries bundled inside VS Code ChatGPT extensions, newest first."""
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
    command: str,
    env: Mapping[str, str],
    home: str,
    platform_name: str,
    system_bin_dirs: Sequence[str],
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
        else os.path.join(
            home, "Library", "pnpm" if platform_name == "darwin" else os.path.join(".local", "share", "pnpm")
        )
    )
    if platform_name != "darwin" and not env.get("PNPM_HOME"):
        pnpm_bin = os.path.join(home, ".local", "share", "pnpm")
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
            os.path.join(home, "Library", "Application Support", "fnm", "aliases", "default", "bin"),
            *_nvm_bin_dirs(home, env),
            *system_bin_dirs,
        ]
    )
    if platform_name == "win32":
        windows_folders: list[str] = []
        if env.get("LOCALAPPDATA"):
            windows_folders.extend(
                [
                    os.path.join(env["LOCALAPPDATA"], "Programs", "OpenAI", "Codex", "bin"),
                    os.path.join(env["LOCALAPPDATA"], "Volta", "bin"),
                    os.path.join(env["LOCALAPPDATA"], "pnpm"),
                ]
            )
        if env.get("APPDATA"):
            windows_folders.append(os.path.join(env["APPDATA"], "npm"))
        folders = windows_folders + folders
    return folders


def with_binary_path(
    bin_path: str,
    env: Mapping[str, str] | None = None,
    *,
    platform: str | None = None,
) -> dict[str, str]:
    """Return a copy of ``env`` with ``dirname(bin_path)`` prepended to ``PATH``.

    Ensures ``#!/usr/bin/env node`` and sibling helper binaries resolve cleanly
    when spawning a CLI discovered outside the current shell ``PATH``.
    """
    base_env = dict(os.environ if env is None else env)
    plat = _norm_platform(platform)
    if not isinstance(bin_path, str) or not _is_abs_path(bin_path, plat):
        return base_env
    key = "Path" if (plat == "win32" and "PATH" not in base_env and "Path" in base_env) else "PATH"
    delimiter = ";" if plat == "win32" else os.pathsep
    folder = os.path.dirname(bin_path)
    entries = [entry for entry in base_env.get(key, "").split(delimiter) if entry]
    if folder in entries:
        return base_env
    base_env[key] = delimiter.join([folder, *entries])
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
    """Safely locate an executable on absolute ``PATH`` entries or standard install folders.

    Never searches relative ``PATH`` entries or the current working directory. An
    explicit absolute path is checked directly; any relative path containing a path
    separator returns ``None``.
    """
    env_map = os.environ if env is None else env
    home_dir = home if home is not None else os.path.expanduser("~")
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
    candidates = [os.path.join(folder, name) for folder in folders for name in names]
    return _first_runnable(candidates, plat, arch_name)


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
    """Resolve a local CLI binary for ``provider`` (e.g. ``claude``, ``codex``, ``agy``).

    Precedence: explicit ``override`` -> ``ACTUATOR_<PROVIDER>_BIN`` -> standard
    search (:func:`find_command`) -> for ``codex``, macOS ``ChatGPT.app`` /
    ``Codex.app`` bundles and VS Code ChatGPT extension binaries.
    """
    env_map = os.environ if env is None else env
    home_dir = home if home is not None else os.path.expanduser("~")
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

    clean_provider = provider.strip().lower()
    env_override = env_map.get(f"ACTUATOR_{clean_provider.upper()}_BIN")
    chosen = (override or env_override or "").strip()
    if chosen:
        expanded = _expand_home(chosen, home_dir)
        if _is_abs_path(expanded, plat):
            return _first_runnable([expanded], plat, arch_name)
        if "/" in expanded or "\\" in expanded:
            return None
        names = _command_names(expanded, plat)
        path_candidates = [
            os.path.join(folder, name)
            for folder in _search_path(env_map, plat)
            for name in names
        ]
        return _first_runnable(path_candidates, plat, arch_name)

    standard = find_command(
        clean_provider,
        env=env_map,
        home=home_dir,
        platform=plat,
        arch=arch_name,
        system_bin_dirs=system_bin_dirs,
    )
    if standard:
        return standard
    if clean_provider != "codex":
        return None
    if plat == "darwin":
        bundled_candidates: list[str] = []
        for root in app_roots:
            for app in ("ChatGPT.app", "Codex.app"):
                bundled_candidates.extend(
                    [
                        os.path.join(root, app, "Contents", "Resources", "codex-cli", "bin", "codex"),
                        os.path.join(
                            root,
                            app,
                            "Contents",
                            "Resources",
                            "codex-cli",
                            "CodexCLI.app",
                            "Contents",
                            "MacOS",
                            "codex",
                        ),
                        os.path.join(root, app, "Contents", "Resources", "codex"),
                    ]
                )
        bundled = _first_runnable(bundled_candidates, plat, arch_name)
        if bundled:
            return bundled
    return _first_runnable(_extension_codex_executables(ext_roots, plat, arch_name), plat, arch_name)


def _probe_cli_version(
    binary: str,
    *,
    env: Mapping[str, str] | None = None,
    platform: str | None = None,
    timeout: float = 5.0,
) -> str | None:
    """Run ``<binary> --version`` with a short bounded timeout; never raises."""
    run_env = with_binary_path(binary, env, platform=platform)
    try:
        proc = subprocess.run(
            [binary, "--version"],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=run_env,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    output = (proc.stdout or proc.stderr or "").strip()
    if not output:
        return None
    first_line = output.splitlines()[0].strip()
    return first_line[:120] if first_line else None


def detect_local_clis(
    *,
    probe_version: bool = True,
    env: Mapping[str, str] | None = None,
    home: str | None = None,
    platform: str | None = None,
    arch: str | None = None,
) -> list[dict[str, Any]]:
    """Detect installed local user-subscription CLIs without reading credentials.

    Returns one dictionary per supported CLI with keys:
    ``id``, ``name``, ``command``, ``installed``, ``version``, ``spec_prefix``.
    """
    results: list[dict[str, Any]] = []
    for entry in CLI_PROVIDERS:
        cmd = resolve_cli_binary(
            entry["command"],
            env=env,
            home=home,
            platform=platform,
            arch=arch,
        )
        installed = cmd is not None
        ver = (
            _probe_cli_version(cmd, env=env, platform=platform)
            if (installed and probe_version and cmd is not None)
            else None
        )
        results.append(
            {
                "id": entry["id"],
                "name": entry["name"],
                "command": cmd,
                "installed": installed,
                "isolated": entry["id"] in ISOLATED_CLI_PROVIDERS,
                "version": ver,
                "spec_prefix": entry["spec_prefix"],
            }
        )
    return results


# ---------------------------------------------------------------------------
# Capabilities & Qwen3Guard-Gen guard
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProviderCapabilities:
    """Explicit capabilities declared by a judge or teacher provider/model."""

    safety_refusal: bool = True
    pairwise: bool = True
    rubric_facts: bool = True
    generation: bool = True

    def supports(self, capability: CapabilityName) -> bool:
        return bool(getattr(self, capability, False))

    def as_dict(self) -> dict[str, bool]:
        return {
            "safety_refusal": self.safety_refusal,
            "pairwise": self.pairwise,
            "rubric_facts": self.rubric_facts,
            "generation": self.generation,
        }


_QWEN3GUARD_RE = re.compile(r"qwen3[-_]?guard", re.IGNORECASE)
_GPT_OSS_SAFEGUARD_RE = re.compile(r"gpt[-_]?oss[-_]?safeguard", re.IGNORECASE)
_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+(?:@[A-Za-z0-9._/-]+)?$")


def is_qwen3guard_model(model_or_spec: str) -> bool:
    """Return True if ``model_or_spec`` names a ``Qwen3Guard`` classifier model."""
    return bool(_QWEN3GUARD_RE.search(model_or_spec or ""))


def is_known_local_hf_model(model_or_spec: str) -> bool:
    """Return True for built-in local Hugging Face guard models (Qwen3Guard, gpt-oss-safeguard)."""
    raw = (model_or_spec or "").strip()
    if not raw:
        return False
    return bool(_QWEN3GUARD_RE.search(raw) or _GPT_OSS_SAFEGUARD_RE.search(raw))


def _looks_like_local_path(value: str) -> bool:
    raw = (value or "").strip()
    if not raw:
        return False
    if raw.startswith(("/", "./", "../", "~/", "~\\")):
        return True
    if re.match(r"^[A-Za-z]:[\\/]", raw):
        return True
    try:
        return Path(raw).expanduser().exists()
    except OSError:
        return False


def detect_model_capabilities(model_or_spec: str) -> ProviderCapabilities:
    """Return declared :class:`ProviderCapabilities` for ``model_or_spec``.

    ``Qwen3Guard-Gen`` models are specialized safety/refusal classifiers and only
    declare ``safety_refusal=True``; general pairwise preference, rubric/fact
    checking, and teacher text generation are explicitly unsupported.
    """
    if is_qwen3guard_model(model_or_spec):
        return ProviderCapabilities(
            safety_refusal=True,
            pairwise=False,
            rubric_facts=False,
            generation=False,
        )
    return ProviderCapabilities(
        safety_refusal=True,
        pairwise=True,
        rubric_facts=True,
        generation=True,
    )


def require_capability(
    spec_or_model: str,
    capability: CapabilityName,
    *,
    context: str = "",
) -> None:
    """Refuse with a clear remedy if ``spec_or_model`` does not support ``capability``."""
    caps = detect_model_capabilities(spec_or_model)
    if caps.supports(capability):
        return
    where = f" for {context}" if context else ""
    if is_qwen3guard_model(spec_or_model):
        raise ActuatorRefusal(
            f"{spec_or_model!r} is a Qwen3Guard safety/refusal classifier and cannot be used"
            f"{where} (requested capability: {capability}; Qwen3Guard only supports "
            f"safety_refusal classification). Choose a general-purpose judge instead, such as "
            f"cli:claude, cli:codex, cli:agy, ollama/<model>, vllm/<model>, or an API model "
            f"(for example openai/gpt-4o-mini or anthropic/claude-sonnet-4-5).",
            code="refused",
            facts={
                "spec": spec_or_model,
                "requested_capability": capability,
                "capabilities": caps.as_dict(),
            },
        )
    raise ActuatorRefusal(
        f"Provider {spec_or_model!r} does not support capability {capability!r}{where}.",
        code="refused",
        facts={
            "spec": spec_or_model,
            "requested_capability": capability,
            "capabilities": caps.as_dict(),
        },
    )


# ---------------------------------------------------------------------------
# Judge-vs-policy safety guards (anti-same-family & parameter-count floor)
# ---------------------------------------------------------------------------

_HF_CACHE_MODELS_RE = re.compile(r"models--([^/\\]+)--([^/\\]+)")
_HF_CACHE_SINGLE_MODEL_RE = re.compile(r"(?:^|[/\\])models--([^/\\]+)(?:[/\\]|$)")
_VENDOR_MODEL_PREFIX_RE = re.compile(
    r"^(?:"
    r"(?:meta|nvidia)[-_]+(?=(?:llama)(?:[-_.\d]|$))"
    r"|google[-_]+(?=(?:gemma|gemini)(?:[-_.\d]|$))"
    r"|alibaba[-_]+(?=(?:qwen|qwq)(?:[-_.\d]|$))"
    r"|mistralai[-_]+(?=(?:mistral|mixtral|codestral|devstral|ministral|pixtral)(?:[-_.\d]|$))"
    r"|openai[-_]+(?=(?:gpt|chatgpt|o[134])(?:[-_.\d]|$))"
    r"|anthropic[-_]+(?=(?:claude)(?:[-_.\d]|$))"
    r"|microsoft[-_]+(?=(?:phi)(?:[-_.\d]|$))"
    r"|xai[-_]+(?=(?:grok)(?:[-_.\d]|$))"
    r"|cohere[-_]+(?=(?:command)(?:[-_.\d]|$))"
    r"|allenai[-_]+(?=(?:olmo)(?:[-_.\d]|$))"
    r")",
    re.IGNORECASE,
)
_MOE_PARAMS_RE = re.compile(r"(?<![A-Za-z0-9])(\d+)\s*[xX]\s*(\d+(?:\.\d+)?)\s*[bB](?![A-Za-z0-9])")
_BILLIONS_PARAMS_RE = re.compile(r"(?<![A-Za-z0-9])(\d+(?:\.\d+)?)\s*[bB](?![A-Za-z0-9])")
_MILLIONS_PARAMS_RE = re.compile(r"(?<![A-Za-z0-9])(\d{2,3}(?:\.\d+)?)\s*[mM](?![A-Za-z0-9])")


def _canonicalize_model_leaf(identifier: str) -> str:
    """Strip redundant vendor prefixes on model leaves (e.g. ``Meta-Llama-*`` -> ``Llama-*``)
    so family detection treats ``Meta-Llama`` and ``Llama`` identically."""
    cleaned = str(identifier or "").strip().replace("\\", "/").rstrip("/")
    if not cleaned:
        return ""
    org, sep, leaf = cleaned.rpartition("/")
    canon_leaf = _VENDOR_MODEL_PREFIX_RE.sub("", leaf.strip())
    return f"{org}{sep}{canon_leaf}" if sep else canon_leaf


def _extract_hf_cache_repo(raw: str) -> str | None:
    """Extract ``Org/ModelName`` (or ``ModelName``) from HF cache ``models--...`` paths."""
    cache_match = _HF_CACHE_MODELS_RE.search(raw)
    if cache_match:
        return f"{cache_match.group(1)}/{cache_match.group(2)}"
    single_match = _HF_CACHE_SINGLE_MODEL_RE.search(raw)
    if single_match:
        return single_match.group(1)
    return None


def _normalize_model_identifier(spec: str) -> str:
    """Extract a clean model identifier from provider specs, URLs, or HF snapshot paths.

    Pure stdlib; reads local ``config.json`` ``_name_or_path`` only when an existing local
    directory carries no recognizable model token in its own path.
    """
    raw = str(spec or "").strip()
    if not raw:
        return ""
    for prefix in ("judge:group:", "judge:"):
        if raw.lower().startswith(prefix):
            raw = raw[len(prefix) :].strip()
    if "?" in raw:
        raw = raw.split("?", 1)[0].strip()

    # Handle URL-bearing specs: vllm://http://host:port/model, http://host:port/v1#model,
    # or model@http://host:port/v1.
    lower = raw.lower()
    if "#" in raw and lower.startswith(("http://", "https://", "vllm://", "ollama://")):
        raw = raw.split("#", 1)[1].strip()
        lower = raw.lower()
    if "@http://" in lower or "@https://" in lower:
        at_idx = lower.find("@http")
        raw = raw[:at_idx].strip()
        lower = raw.lower()
    elif lower.startswith(("vllm://http://", "vllm://https://", "ollama://http://", "ollama://https://")):
        inner = raw.split("://", 1)[1]
        parsed_url = urllib.parse.urlparse(inner)
        path_tail = parsed_url.path.strip("/")
        if path_tail.startswith("v1/"):
            path_tail = path_tail[3:]
        if path_tail and path_tail != "v1":
            raw = path_tail
            lower = raw.lower()

    if lower.startswith("cli:"):
        tail = raw[4:].strip().rstrip("/\\")
        if "/" in tail:
            cli_id, model_part = tail.split("/", 1)
            cli_id = cli_id.strip().lower()
            model_part = model_part.strip().rstrip("/\\")
            if model_part:
                # Preserve CLI family when shorthand model aliases (sonnet/opus/haiku) are used.
                if cli_id == "claude" and "claude" not in model_part.lower():
                    return _canonicalize_model_leaf(f"claude-{model_part}")
                if cli_id == "gemini" and "gemini" not in model_part.lower():
                    return _canonicalize_model_leaf(f"gemini-{model_part}")
                return _canonicalize_model_leaf(model_part)
            return cli_id
        return _canonicalize_model_leaf(tail)

    for prefix in ("local:", "hf:", "ollama:", "ollama/", "vllm/", "openai/", "anthropic/", "openrouter/"):
        if lower.startswith(prefix):
            raw = raw[len(prefix) :].strip()
            lower = raw.lower()
            break

    raw = raw.rstrip("/\\")
    if not raw:
        return ""

    # Strip @revision on Hub repo specs (not local filesystem paths).
    if "@" in raw and not raw.startswith(("/", "./", "../", "~")):
        raw = raw.rpartition("@")[0].strip().rstrip("/\\")

    # Recognize Hugging Face cache layout: .../models--Org--ModelName/snapshots/<hash>
    cached_repo = _extract_hf_cache_repo(raw)
    if cached_repo:
        return _canonicalize_model_leaf(cached_repo)

    # If an existing local directory has a generic leaf (e.g. "checkpoint-100"), inspect config.json.
    if _looks_like_local_path(raw):
        p = Path(raw).expanduser()
        cfg_path = p / "config.json" if p.is_dir() else (p.parent / "config.json" if p.is_file() else None)
        if cfg_path is not None and cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                cfg = None
            if isinstance(cfg, Mapping):
                name_or_path = str(cfg.get("_name_or_path") or "").strip()
                if name_or_path:
                    nested_cached = _extract_hf_cache_repo(name_or_path)
                    if nested_cached:
                        return _canonicalize_model_leaf(nested_cached)
                    if not _looks_like_local_path(name_or_path):
                        leaf = p.name.lower()
                        if not _BILLIONS_PARAMS_RE.search(leaf) and not _MOE_PARAMS_RE.search(leaf):
                            return _canonicalize_model_leaf(name_or_path)
    return _canonicalize_model_leaf(raw)


def estimate_model_params_billions(model_or_spec: str) -> float | None:
    """Estimate a model's total parameter count in billions from its identifier (stdlib-only).

    Handles MoE shorthand (``8x7B`` -> ``56.0``, ``35B-A3B`` -> ``35.0``), standard billion
    tags (``1.5B`` -> ``1.5``, ``qwen3:8b`` -> ``8.0``), and sub-billion million tags
    (``135M`` -> ``0.135``, ``500M`` -> ``0.5`` while ignoring ``1M``/``4M`` context lengths).
    Returns ``None`` when no parameter count can be determined without loading weights.
    """
    cleaned = _normalize_model_identifier(model_or_spec).rstrip("/\\")
    if not cleaned:
        return None
    # Focus on the model name segment (after org/) when present.
    base = re.split(r"[/\\]", cleaned)[-1].strip() or cleaned

    moe_match = _MOE_PARAMS_RE.search(base)
    if moe_match:
        count = float(moe_match.group(1))
        per_expert = float(moe_match.group(2))
        total = count * per_expert
        if total > 0.0:
            return round(total, 4)

    # Strip active-parameter tags (e.g. "-A3B", "-A22B") so total parameters win on MoE names.
    without_active = re.sub(r"(?<![A-Za-z0-9])[aA]\d+(?:\.\d+)?[bB](?![A-Za-z0-9])", "", base)
    # Strip GGUF quantization suffixes such as Q4_K_M / IQ2_XS before matching M/B tags.
    without_quant = re.sub(
        r"(?<![A-Za-z0-9])(?:IQ|UD-Q|Q)\d+_[A-Za-z0-9_]+(?![A-Za-z0-9])",
        "",
        without_active,
        flags=re.IGNORECASE,
    )

    b_matches = [float(m.group(1)) for m in _BILLIONS_PARAMS_RE.finditer(without_quant) if float(m.group(1)) > 0.0]
    if b_matches:
        return round(max(b_matches), 4)

    m_matches = [
        float(m.group(1)) / 1000.0
        for m in _MILLIONS_PARAMS_RE.finditer(without_quant)
        if 10.0 <= float(m.group(1)) < 1000.0
    ]
    if m_matches:
        return round(max(m_matches), 4)

    return None


def validate_judge_against_policy(
    judge_model: str,
    policy_model: str,
    *,
    judge_params_b: float | None = None,
    policy_params_b: float | None = None,
    allow_smaller_judge: bool = False,
    context: str = "",
) -> None:
    """Refuse unsafe judge/policy pairings before loading weights or making network calls.

    Enforces two hard contracts:
    1. **Anti-same-family refusal:** refuses judging a policy with a model from the same
       model family (prevents self-judging reward bias and supervision collapse).
    2. **Judge-smaller-than-policy refusal:** refuses a judge whose parameter count is smaller
       than the policy being judged (e.g. a 1.5B judge grading a 35B policy), unless
       ``allow_smaller_judge=True`` is explicitly passed.
    """
    judge_raw = str(judge_model or "").strip()
    policy_raw = str(policy_model or "").strip()
    if not judge_raw or not policy_raw:
        return

    where = f" for {context}" if context else ""
    norm_judge = _normalize_model_identifier(judge_raw)
    norm_policy = _normalize_model_identifier(policy_raw)

    from actuator.probes.group_judge import _same_model_family

    same_family, family = _same_model_family(norm_judge, norm_policy)
    if same_family:
        plain_msg = (
            f"Refusing same-family judge {judge_raw!r} for policy {policy_raw!r}{where} "
            f"(both belong to model family {family!r}). Pick a judge from a different model "
            f"family than the policy being trained."
        )
        raise ActuatorRefusal(
            plain_msg,
            code="incompatible",
            facts={
                "reason": "judge_same_family_as_policy",
                "judge_model": judge_raw,
                "policy_model": policy_raw,
                "family": family,
                "plain": plain_msg,
            },
        )

    if not allow_smaller_judge:
        j_size = (
            float(judge_params_b)
            if judge_params_b is not None
            else estimate_model_params_billions(judge_raw)
        )
        p_size = (
            float(policy_params_b)
            if policy_params_b is not None
            else estimate_model_params_billions(policy_raw)
        )
        if j_size is not None and p_size is not None and j_size < p_size:
            plain_msg = (
                f"Refusing weaker judge {judge_raw!r} (~{j_size:g}B params) for larger policy "
                f"{policy_raw!r} (~{p_size:g}B params){where}: a judge smaller than the policy "
                f"causes weak-judge supervision inversion. Use a non-same-family judge at least "
                f"as large as the policy (or a frontier API/CLI judge)."
            )
            raise ActuatorRefusal(
                plain_msg,
                code="incompatible",
                facts={
                    "reason": "judge_smaller_than_policy",
                    "judge_model": judge_raw,
                    "policy_model": policy_raw,
                    "judge_params_b": j_size,
                    "policy_params_b": p_size,
                    "plain": plain_msg,
                },
            )


# ---------------------------------------------------------------------------
# Lightweight stdlib PII & secret redactor
# ---------------------------------------------------------------------------

_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [a-zA-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [a-zA-Z0-9 ]*PRIVATE KEY-----"
)
_API_SECRET_RE = re.compile(
    r"\b(?:"
    r"sk-(?:proj-|ant-|or-v1-)?[A-Za-z0-9_\-]{20,}"
    r"|hf_[A-Za-z0-9]{20,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|xox[baprs]-[A-Za-z0-9\-]{10,}"
    r")\b"
)
_BEARER_TOKEN_RE = re.compile(r"(?i)\b(Bearer\s+)[A-Za-z0-9\-._~+/]{20,}=*")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")
_CREDIT_CARD_RE = re.compile(r"\b\d(?:[ \-]?\d){12,18}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.\-]?)?(?:\(\d{3}\)|\d{3})[\s.\-]\d{3}[\s.\-]\d{4}(?!\w)"
)


def _passes_luhn(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        d = int(ch)
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def mask_pii_and_secrets(text: str) -> tuple[str, dict[str, int]]:
    """Redact common secrets and PII tokens using pure stdlib regexes.

    Returns ``(masked_text, redaction_counts)`` where ``redaction_counts`` maps each
    redacted category (``private_key``, ``api_secret``, ``bearer_token``, ``email``,
    ``ssn``, ``credit_card``, ``phone``) to the number of replacements performed.
    """
    if not text:
        return text, {}
    counts: dict[str, int] = {}

    def _sub(pattern: re.Pattern[str], label: str, repl: str, current: str) -> str:
        updated, n = pattern.subn(repl, current)
        if n:
            counts[label] = counts.get(label, 0) + n
        return updated

    out = _sub(_PRIVATE_KEY_RE, "private_key", "[REDACTED_PRIVATE_KEY]", text)
    out = _sub(_API_SECRET_RE, "api_secret", "[REDACTED_SECRET]", out)

    def _bearer_repl(match: re.Match[str]) -> str:
        counts["bearer_token"] = counts.get("bearer_token", 0) + 1
        return f"{match.group(1)}[REDACTED_TOKEN]"

    out = _BEARER_TOKEN_RE.sub(_bearer_repl, out)
    out = _sub(_EMAIL_RE, "email", "[REDACTED_EMAIL]", out)
    out = _sub(_SSN_RE, "ssn", "[REDACTED_SSN]", out)

    def _cc_repl(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = re.sub(r"\D", "", raw)
        if _passes_luhn(digits):
            counts["credit_card"] = counts.get("credit_card", 0) + 1
            return "[REDACTED_CARD]"
        return raw

    out = _CREDIT_CARD_RE.sub(_cc_repl, out)
    out = _sub(_PHONE_RE, "phone", "[REDACTED_PHONE]", out)
    return out, counts


# ---------------------------------------------------------------------------
# Provider spec parsing & egress notices
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParsedProvider:
    """Resolved provider backend specification."""

    raw_spec: str
    kind: Literal["local_hf", "cli", "ollama", "vllm", "anthropic", "openai_compat"]
    model: str
    cli_id: str | None = None
    base_url: str = ""
    api_key: str = ""
    capabilities: ProviderCapabilities = ProviderCapabilities()
    is_remote: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "raw_spec": self.raw_spec,
            "kind": self.kind,
            "model": self.model,
            "cli_id": self.cli_id,
            "base_url": self.base_url,
            "is_remote": self.is_remote,
            "capabilities": self.capabilities.as_dict(),
        }


def _strip_judge_prefix(spec: str) -> str:
    cleaned = (spec or "").strip()
    if cleaned.startswith("judge:"):
        cleaned = cleaned.removeprefix("judge:").strip()
    return cleaned


def _normalize_v1_url(url: str) -> str:
    base = url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(base)
    if parsed.path in ("", "/"):
        return f"{base}/v1"
    return base


def _is_loopback_url(url: str) -> bool:
    try:
        host = (urllib.parse.urlparse(url).hostname or "").strip().lower().rstrip(".")
    except ValueError:
        return False
    return host in _LOOPBACK_HOSTS


def _norm_base_url(url: str) -> str:
    cleaned = (url or "").strip().rstrip("/")
    try:
        parsed = urllib.parse.urlparse(cleaned)
    except ValueError:
        return cleaned.lower()
    if not parsed.scheme or not parsed.netloc:
        return cleaned.lower()
    return urllib.parse.urlunparse(
        (parsed.scheme.lower(), parsed.netloc.lower(), parsed.path.rstrip("/"), "", "", "")
    )


def _check_provider_ip(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
    *,
    allow_loopback: bool,
    raw_url: str,
) -> None:
    if isinstance(ip_obj, ipaddress.IPv6Address):
        if ip_obj.ipv4_mapped is not None:
            _check_provider_ip(ip_obj.ipv4_mapped, allow_loopback=allow_loopback, raw_url=raw_url)
            return
        if ip_obj.sixtofour is not None:
            _check_provider_ip(ip_obj.sixtofour, allow_loopback=allow_loopback, raw_url=raw_url)
            return
        if ip_obj.teredo is not None:
            _check_provider_ip(ip_obj.teredo[1], allow_loopback=allow_loopback, raw_url=raw_url)
            return
    if ip_obj.is_loopback:
        if allow_loopback:
            return
        raise ActuatorRefusal(
            f"Refusing loopback provider URL {raw_url!r} (resolved to {ip_obj}).",
            code="refused",
            facts={"url": raw_url, "ip": str(ip_obj)},
        )
    blocked_nets = _BLOCKED_NETS_FOUR if ip_obj.version == 4 else _BLOCKED_NETS_SIX
    if (
        ip_obj.is_unspecified
        or ip_obj.is_link_local
        or ip_obj.is_reserved
        or any(ip_obj in net for net in blocked_nets)
    ):
        raise ActuatorRefusal(
            f"Refusing provider URL {raw_url!r}: address {ip_obj} is blocked for outbound requests.",
            code="refused",
            facts={"url": raw_url, "ip": str(ip_obj)},
        )


def validate_provider_url(
    url: str,
    *,
    allow_loopback: bool = True,
    require_dns: bool = False,
) -> str:
    """Validate an outbound HTTP(S) provider URL against SSRF, bad schemes/ports, and blocked IP ranges."""
    if not isinstance(url, str) or not url.strip():
        raise ActuatorRefusal("Provider URL must be a non-empty http:// or https:// URL.", code="refused")
    cleaned = url.strip()
    if any(ch in cleaned for ch in ("\x00", "\r", "\n")):
        raise ActuatorRefusal("Provider URL contains forbidden control characters.", code="refused")
    try:
        parsed = urllib.parse.urlparse(cleaned)
    except ValueError as exc:
        raise ActuatorRefusal(f"Invalid provider URL {cleaned!r}: {exc}", code="refused") from None
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ActuatorRefusal(
            f"Unsupported provider URL scheme {parsed.scheme!r}; only http and https are allowed.",
            code="refused",
            facts={"url": cleaned, "scheme": parsed.scheme},
        )
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ActuatorRefusal(f"Provider URL {cleaned!r} is missing a hostname.", code="refused")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ActuatorRefusal(f"Invalid port in provider URL {cleaned!r}: {exc}", code="refused") from None
    if port is not None and not (1 <= port <= 65535):
        raise ActuatorRefusal(
            f"Port {port} in provider URL {cleaned!r} is out of range (1..65535).",
            code="refused",
            facts={"url": cleaned, "port": port},
        )

    bare_host = host.rstrip(".")
    if bare_host in _BLOCKED_METADATA_HOSTS:
        raise ActuatorRefusal(
            f"Refusing provider URL {cleaned!r}: host {host!r} is a blocked metadata hostname.",
            code="refused",
            facts={"url": cleaned, "host": host},
        )

    # Check literal IP addresses directly (including IPv6 zone-id forms like fe80::1%en0).
    ip_candidate = bare_host.split("%", 1)[0]
    try:
        literal_ip = ipaddress.ip_address(ip_candidate)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        _check_provider_ip(literal_ip, allow_loopback=allow_loopback, raw_url=cleaned)
        return cleaned

    if bare_host == "localhost" and not allow_loopback:
        raise ActuatorRefusal(
            f"Refusing loopback provider URL {cleaned!r}.",
            code="refused",
            facts={"url": cleaned, "host": host},
        )

    effective_port = port or (443 if scheme == "https" else 80)
    try:
        addr_infos = socket.getaddrinfo(bare_host, effective_port, type=socket.SOCK_STREAM)
    except OSError as exc:
        if require_dns:
            raise ActuatorRefusal(
                f"Could not resolve provider host {host!r} for {cleaned!r}: {exc}",
                code="refused",
                facts={"url": cleaned, "host": host},
            ) from None
        return cleaned

    seen_ips: set[str] = set()
    for _family, _socktype, _proto, _canonname, sockaddr in addr_infos:
        if not sockaddr:
            continue
        addr_str = str(sockaddr[0]).split("%", 1)[0]
        if addr_str in seen_ips:
            continue
        seen_ips.add(addr_str)
        try:
            resolved_ip = ipaddress.ip_address(addr_str)
        except ValueError:
            continue
        _check_provider_ip(resolved_ip, allow_loopback=allow_loopback, raw_url=cleaned)
    return cleaned


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse all HTTP 3xx redirects on outbound provider requests."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        raise ActuatorRefusal(
            f"Refusing HTTP {code} redirect from provider endpoint {req.full_url!r}.",
            code="refused",
            facts={"url": req.full_url, "status_code": code, "location": newurl},
        )


def _provider_urlopen(
    req: urllib.request.Request,
    *,
    timeout: float,
    allow_loopback: bool = True,
) -> Any:
    validate_provider_url(req.full_url, allow_loopback=allow_loopback, require_dns=True)
    handlers: list[Any] = [_NoRedirectHandler()]
    if _is_loopback_url(req.full_url):
        handlers.insert(0, urllib.request.ProxyHandler({}))
    opener = urllib.request.build_opener(*handlers)
    return opener.open(req, timeout=timeout)


def parse_provider_spec(
    spec: str,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
) -> ParsedProvider:
    """Parse any local CLI, local server, or BYO API provider specification.

    Accepted forms:
    - Local Hugging Face model: ``local:<model_or_path>``, ``hf:<owner/repo>``, known local guard
      models (``Qwen/Qwen3Guard-Gen-*``, ``openai/gpt-oss-safeguard-*``), local directories, or
      bare ``owner/repo`` Hugging Face IDs (never silently routed to OpenAI API)
    - Local subscription CLIs: ``cli:claude``, ``cli:claude/sonnet``, ``cli:codex``,
      ``cli:codex/o3``, ``cli:agy``, ``cli:gemini/gemini-2.5-pro``, ``cli:opencode``
    - Local Ollama: ``ollama/<model>``, ``ollama:<model>``, ``ollama://http://host:11434/<model>``
    - Local vLLM: ``vllm/<model>``, ``vllm://http://host:8000/<model>``
    - Explicit URL: ``model@http://host:port/v1`` or ``http://host:port/v1#model``
    - Anthropic API: ``anthropic/<model>`` (uses ``ANTHROPIC_API_KEY``)
    - OpenRouter API: ``openrouter/<model>`` (uses ``OPENROUTER_API_KEY``)
    - OpenAI / compatible API: ``openai/<model>`` or bare API model name (e.g. ``gpt-4o-mini``)
    """
    target = _strip_judge_prefix(spec)
    if not target:
        raise ActuatorRefusal(
            "Empty provider specification. Pass a local model (local:<model>, ollama/<model>, "
            "vllm/<model>), isolated CLI (cli:claude), or API model (openai/gpt-4o-mini)."
        )

    # 1. Local subscription CLI: cli:<provider>[/<model>]
    if target.startswith("cli:"):
        rest = target.removeprefix("cli:").strip()
        if not rest:
            raise ActuatorRefusal(
                "cli: must name a local CLI provider (cli:claude, cli:codex, cli:agy, "
                "cli:gemini, or cli:opencode)."
            )
        if "/" in rest:
            cli_id, cli_model = rest.split("/", 1)
        elif ":" in rest:
            cli_id, cli_model = rest.split(":", 1)
        else:
            cli_id, cli_model = rest, ""
        cli_id = cli_id.strip().lower()
        cli_model = cli_model.strip()
        if cli_id not in _CLI_PROVIDER_IDS:
            valid = ", ".join(f"cli:{item['id']}" for item in CLI_PROVIDERS)
            raise ActuatorRefusal(
                f"Unknown local CLI provider {cli_id!r}. Supported CLI providers: {valid}."
            )
        caps = detect_model_capabilities(cli_model or target)
        return ParsedProvider(
            raw_spec=spec,
            kind="cli",
            model=cli_model,
            cli_id=cli_id,
            base_url=f"cli://{cli_id}",
            api_key="",
            capabilities=caps,
            is_remote=True,
        )

    # 2. Explicit local Hugging Face model: local:<model_or_path> or hf:<model_or_path>
    if target.startswith(("local:", "hf:")):
        prefix = "local:" if target.startswith("local:") else "hf:"
        local_model = target.removeprefix(prefix).strip()
        if not local_model:
            raise ActuatorRefusal(
                f"{prefix} must name a Hugging Face repo ID or local model directory "
                f"(for example {prefix}Qwen/Qwen3Guard-Gen-0.6B)."
            )
        return ParsedProvider(
            raw_spec=spec,
            kind="local_hf",
            model=local_model,
            base_url="local://transformers",
            api_key="",
            capabilities=detect_model_capabilities(local_model),
            is_remote=False,
        )

    # 2. vllm://http://host:port[/model]
    if target.startswith("vllm://"):
        inner = target.removeprefix("vllm://").strip()
        has_inline_url = inner.startswith(("http://", "https://"))
        if has_inline_url:
            parsed = urllib.parse.urlparse(inner)
            origin = f"{parsed.scheme}://{parsed.netloc}"
            path_part = parsed.path.lstrip("/")
            if "#" in inner:
                url_part, model = inner.split("#", 1)
                resolved_url = _normalize_v1_url(base_url or url_part)
            elif path_part and not path_part.startswith("v1"):
                resolved_url = _normalize_v1_url(base_url or origin)
                model = path_part
            else:
                resolved_url = _normalize_v1_url(base_url or inner)
                model = ""
        else:
            resolved_url = _normalize_v1_url(
                base_url
                or os.environ.get("ACTUATOR_JUDGE_BASE_URL")
                or os.environ.get("VLLM_BASE_URL")
                or DEFAULT_VLLM_BASE_URL
            )
            model = inner
        if api_key is not None:
            resolved_key = api_key
        elif has_inline_url:
            norm_resolved = _norm_base_url(resolved_url)
            env_judge_url = (os.environ.get("ACTUATOR_JUDGE_BASE_URL") or "").strip()
            env_vllm_url = (os.environ.get("VLLM_BASE_URL") or "").strip()
            if (env_judge_url and norm_resolved == _norm_base_url(_normalize_v1_url(env_judge_url))) or (
                env_vllm_url and norm_resolved == _norm_base_url(_normalize_v1_url(env_vllm_url))
            ):
                resolved_key = os.environ.get("ACTUATOR_JUDGE_API_KEY") or "EMPTY"
            else:
                resolved_key = "EMPTY"
        else:
            resolved_key = os.environ.get("ACTUATOR_JUDGE_API_KEY") or "EMPTY"
        return ParsedProvider(
            raw_spec=spec,
            kind="vllm",
            model=model.strip(),
            base_url=resolved_url,
            api_key=resolved_key,
            capabilities=detect_model_capabilities(model or target),
            is_remote=not _is_loopback_url(resolved_url),
        )

    # 3. ollama://http://host:port[/model]
    if target.startswith("ollama://"):
        inner = target.removeprefix("ollama://").strip()
        if inner.startswith(("http://", "https://")):
            parsed = urllib.parse.urlparse(inner)
            origin = f"{parsed.scheme}://{parsed.netloc}"
            path_part = parsed.path.lstrip("/")
            if "#" in inner:
                url_part, model = inner.split("#", 1)
                resolved_url = _normalize_v1_url(base_url or url_part)
            elif path_part and not path_part.startswith("v1"):
                resolved_url = _normalize_v1_url(base_url or origin)
                model = path_part
            else:
                resolved_url = _normalize_v1_url(base_url or inner)
                model = ""
        else:
            host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
            resolved_url = _normalize_v1_url(base_url or os.environ.get("OLLAMA_BASE_URL") or host)
            model = inner
        resolved_key = api_key if api_key is not None else "ollama"
        return ParsedProvider(
            raw_spec=spec,
            kind="ollama",
            model=model.strip(),
            base_url=resolved_url,
            api_key=resolved_key,
            capabilities=detect_model_capabilities(model or target),
            is_remote=not _is_loopback_url(resolved_url),
        )

    # 4. ollama/<model> or ollama:<model>
    if target.startswith(("ollama/", "ollama:")):
        model = target[7:].strip()
        host = os.environ.get("OLLAMA_BASE_URL") or os.environ.get("OLLAMA_HOST") or DEFAULT_OLLAMA_BASE_URL
        resolved_url = _normalize_v1_url(base_url or host)
        resolved_key = api_key if api_key is not None else "ollama"
        return ParsedProvider(
            raw_spec=spec,
            kind="ollama",
            model=model,
            base_url=resolved_url,
            api_key=resolved_key,
            capabilities=detect_model_capabilities(model or target),
            is_remote=not _is_loopback_url(resolved_url),
        )

    # 5. vllm/<model>
    if target.startswith("vllm/"):
        model = target.removeprefix("vllm/").strip()
        resolved_url = _normalize_v1_url(
            base_url
            or os.environ.get("ACTUATOR_JUDGE_BASE_URL")
            or os.environ.get("VLLM_BASE_URL")
            or DEFAULT_VLLM_BASE_URL
        )
        resolved_key = (
            api_key
            if api_key is not None
            else (os.environ.get("ACTUATOR_JUDGE_API_KEY") or "EMPTY")
        )
        return ParsedProvider(
            raw_spec=spec,
            kind="vllm",
            model=model,
            base_url=resolved_url,
            api_key=resolved_key,
            capabilities=detect_model_capabilities(model or target),
            is_remote=not _is_loopback_url(resolved_url),
        )

    # 6. anthropic/<model>
    if target.startswith("anthropic/"):
        model = target.removeprefix("anthropic/").strip()
        resolved_url = (
            base_url
            or os.environ.get("ANTHROPIC_BASE_URL")
            or DEFAULT_ANTHROPIC_BASE_URL
        ).rstrip("/")
        resolved_key = (
            api_key
            if api_key is not None
            else (
                os.environ.get("ANTHROPIC_API_KEY")
                or os.environ.get("ACTUATOR_JUDGE_API_KEY")
                or ""
            )
        )
        return ParsedProvider(
            raw_spec=spec,
            kind="anthropic",
            model=model,
            base_url=resolved_url,
            api_key=resolved_key,
            capabilities=detect_model_capabilities(model or target),
            is_remote=not _is_loopback_url(resolved_url),
        )

    # 7. openrouter/<model>
    if target.startswith("openrouter/"):
        model = target.removeprefix("openrouter/").strip()
        resolved_url = (
            base_url
            or os.environ.get("OPENROUTER_BASE_URL")
            or DEFAULT_OPENROUTER_BASE_URL
        ).rstrip("/")
        resolved_key = (
            api_key
            if api_key is not None
            else (
                os.environ.get("OPENROUTER_API_KEY")
                or os.environ.get("ACTUATOR_JUDGE_API_KEY")
                or os.environ.get("OPENAI_API_KEY")
                or ""
            )
        )
        return ParsedProvider(
            raw_spec=spec,
            kind="openai_compat",
            model=model,
            base_url=resolved_url,
            api_key=resolved_key,
            capabilities=detect_model_capabilities(model or target),
            is_remote=not _is_loopback_url(resolved_url),
        )

    # 8. Explicit URL forms: http(s)://...[#model] or model@http(s)://...
    explicit_url = base_url.strip() if isinstance(base_url, str) and base_url.strip() else None
    resolved_url = explicit_url
    resolved_key = api_key
    model = target
    has_inline_url = False
    if target.startswith(("http://", "https://")):
        has_inline_url = True
        if "#" in target:
            resolved_url, model = target.split("#", 1)
        else:
            resolved_url, model = target, ""
    elif "@http://" in target or "@https://" in target:
        has_inline_url = True
        model, resolved_url = target.rsplit("@", 1)

    # 9. Without an explicit endpoint URL, local guard models (Qwen3Guard, gpt-oss-safeguard),
    # local paths, and bare Hugging Face `owner/repo` IDs MUST NEVER fall through to OpenAI API.
    if not has_inline_url and explicit_url is None:
        if is_known_local_hf_model(target):
            return ParsedProvider(
                raw_spec=spec,
                kind="local_hf",
                model=target,
                base_url="local://transformers",
                api_key="",
                capabilities=detect_model_capabilities(target),
                is_remote=False,
            )
        if _looks_like_local_path(target):
            local_path = str(Path(target).expanduser())
            return ParsedProvider(
                raw_spec=spec,
                kind="local_hf",
                model=local_path,
                base_url="local://transformers",
                api_key="",
                capabilities=detect_model_capabilities(target),
                is_remote=False,
            )
        if target.startswith("openai/"):
            model = target.removeprefix("openai/").strip()
        elif "/" in target:
            if _HF_REPO_ID_RE.fullmatch(target):
                return ParsedProvider(
                    raw_spec=spec,
                    kind="local_hf",
                    model=target,
                    base_url="local://transformers",
                    api_key="",
                    capabilities=detect_model_capabilities(target),
                    is_remote=False,
                )
            raise ActuatorRefusal(
                f"Unrecognized provider specification {spec!r}. Slash-separated specs without a "
                f"known provider prefix never default to OpenAI API. Pass local:<model>, "
                f"hf:<owner/repo>, ollama/<model>, vllm/<model>, openai/<model>, anthropic/<model>, "
                f"openrouter/<model>, cli:claude, or <model>@http://host:port/v1.",
                code="refused",
                facts={"spec": spec},
            )
    elif target.startswith("openai/") and not is_known_local_hf_model(target):
        model = target.removeprefix("openai/").strip()

    resolved_url = (
        resolved_url
        or os.environ.get("ACTUATOR_JUDGE_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or DEFAULT_OPENAI_BASE_URL
    ).rstrip("/")
    if resolved_key is None:
        if has_inline_url:
            norm_resolved = _norm_base_url(resolved_url)
            env_judge_url = (os.environ.get("ACTUATOR_JUDGE_BASE_URL") or "").strip()
            env_openai_url = (os.environ.get("OPENAI_BASE_URL") or "").strip()
            if env_judge_url and norm_resolved == _norm_base_url(env_judge_url):
                resolved_key = (
                    os.environ.get("ACTUATOR_JUDGE_API_KEY")
                    or os.environ.get("OPENAI_API_KEY")
                    or ""
                )
            elif norm_resolved == _norm_base_url(DEFAULT_OPENAI_BASE_URL) or (
                env_openai_url and norm_resolved == _norm_base_url(env_openai_url)
            ):
                resolved_key = os.environ.get("OPENAI_API_KEY") or ""
            else:
                resolved_key = ""
        else:
            resolved_key = (
                os.environ.get("ACTUATOR_JUDGE_API_KEY")
                or os.environ.get("OPENAI_API_KEY")
                or ""
            )
    return ParsedProvider(
        raw_spec=spec,
        kind="openai_compat",
        model=model.strip(),
        base_url=resolved_url,
        api_key=resolved_key,
        capabilities=detect_model_capabilities(model or target),
        is_remote=not _is_loopback_url(resolved_url),
    )


def provider_egress_notice(spec_or_provider: str | ParsedProvider) -> str | None:
    """Return a clear data-egress notice whenever a remote API or local CLI is selected."""
    parsed = (
        spec_or_provider
        if isinstance(spec_or_provider, ParsedProvider)
        else parse_provider_spec(spec_or_provider)
    )
    if parsed.kind == "cli":
        model_note = f" (model: {parsed.model})" if parsed.model else ""
        mode_note = (
            "headless zero-tool isolated mode"
            if parsed.cli_id in ISOLATED_CLI_PROVIDERS
            else "headless CLI mode (unisolated opt-in)"
        )
        return (
            f"Provider notice: prompts will be sent through your local CLI subscription "
            f"({parsed.cli_id}{model_note}, {mode_note}). Pass --mask-pii to "
            f"redact detected secrets/PII before sending."
        )
    if parsed.is_remote:
        host = urllib.parse.urlparse(parsed.base_url).netloc or parsed.base_url
        return (
            f"Provider notice: prompts will be sent to remote API endpoint {host} "
            f"(model: {parsed.model or 'server-default'}). Pass --mask-pii to redact detected "
            f"secrets/PII before sending."
        )
    return None


def emit_egress_notice(
    spec_or_provider: str | ParsedProvider,
    *,
    stream: TextIO | None = None,
    once: bool = True,
) -> str | None:
    """Print the egress notice (once per unique message by default) to stderr."""
    notice = provider_egress_notice(spec_or_provider)
    if notice is None:
        return None
    if once and notice in _EMITTED_NOTICES:
        return notice
    _EMITTED_NOTICES.add(notice)
    target_stream = sys.stderr if stream is None else stream
    print(f"  {notice}", file=target_stream)
    return notice


# ---------------------------------------------------------------------------
# Headless CLI, local Hugging Face, & HTTP completion execution
# ---------------------------------------------------------------------------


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
    """Refuse local CLI providers that lack enforceable zero-tool / zero-file-access flags.

    Untrusted evaluated model outputs embedded in judge prompts could otherwise trigger
    file reads or tool execution on the host machine. Only ``cli:claude`` currently exposes
    verified zero-tool isolation flags (``--tools ""``, ``--disable-slash-commands``,
    ``--no-session-persistence``, ``--strict-mcp-config``, ``--setting-sources ""``).
    """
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
            "universal `--tools \"\"` switch across versions"
        ),
        "agy": "`agy --print` does not expose a zero-tool / zero-file-access flag",
        "gemini": "`gemini` does not expose a verified zero-tool / zero-file-access flag",
        "opencode": "`opencode run` does not expose a zero-tool / zero-file-access flag",
    }
    why = detail_by_cli.get(
        parsed.cli_id,
        f"CLI provider {parsed.cli_id!r} does not expose a verified zero-tool / zero-file-access flag",
    )
    raise ActuatorRefusal(
        f"Refusing to run unisolated CLI provider cli:{parsed.cli_id}{where}: {why}, so "
        f"untrusted model outputs in prompts could trigger file reads or tool calls on this "
        f"machine. Use an isolated CLI ({safe_clis}), a local model/server (local:<model>, "
        f"ollama/<model>, vllm/<model>), or an HTTP API (openai/<model>, anthropic/<model>). "
        f"To opt in explicitly for trusted inputs, pass allow_unisolated_cli=True or set "
        f"ACTUATOR_ALLOW_UNISOLATED_CLI=1.",
        code="refused",
        facts={
            "cli_id": parsed.cli_id,
            "isolated_cli_providers": sorted(ISOLATED_CLI_PROVIDERS),
        },
    )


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
            f"Local CLI provider {parsed.cli_id!r} was not found on PATH or standard install "
            f"locations. Install {parsed.cli_id} (or set ACTUATOR_{parsed.cli_id.upper()}_BIN) "
            f"and run `actuator doctor` to confirm detection.",
            code="refused",
            facts={"cli_id": parsed.cli_id},
        )
    run_env = with_binary_path(binary)
    stdin_text = prompt
    combined_prompt = (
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
                cmd,
                stdin_text,
                run_env=run_env,
                timeout=timeout,
                cli_id="claude",
                cwd=sandbox_dir,
            )

        if parsed.cli_id == "codex":
            with tempfile.NamedTemporaryFile(
                mode="r+", encoding="utf-8", suffix=".txt", prefix="actuator-codex-", delete=True
            ) as out_file:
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
                cmd.extend(["--output-last-message", out_file.name, "-"])
                stdout_text, usage = _exec_cli_command(
                    cmd,
                    combined_prompt,
                    run_env=run_env,
                    timeout=timeout,
                    cli_id="codex",
                    cwd=sandbox_dir,
                )
                try:
                    last_msg = Path(out_file.name).read_text(encoding="utf-8").strip()
                except OSError:
                    last_msg = ""
                return (last_msg or stdout_text), usage

        if parsed.cli_id == "agy":
            cmd = [
                binary,
                "--print",
                "--output-format",
                "text",
                "--disable-slash-commands",
                "--sandbox",
            ]
            if parsed.model:
                cmd.extend(["--model", parsed.model])
            return _exec_cli_command(
                cmd,
                combined_prompt,
                run_env=run_env,
                timeout=timeout,
                cli_id="agy",
                cwd=sandbox_dir,
            )

        if parsed.cli_id == "gemini":
            cmd = [binary, "-p", ""]
            if parsed.model:
                cmd.extend(["-m", parsed.model])
            return _exec_cli_command(
                cmd,
                combined_prompt,
                run_env=run_env,
                timeout=timeout,
                cli_id="gemini",
                cwd=sandbox_dir,
            )

        if parsed.cli_id == "opencode":
            cmd = [binary, "run", "--archived"]
            if parsed.model:
                cmd.extend(["--model", parsed.model])
            return _exec_cli_command(
                cmd,
                combined_prompt,
                run_env=run_env,
                timeout=timeout,
                cli_id="opencode",
                cwd=sandbox_dir,
            )

    raise ActuatorRefusal(f"Unsupported local CLI provider {parsed.cli_id!r}.")


def _exec_cli_command(
    cmd: Sequence[str],
    stdin_text: str,
    *,
    run_env: Mapping[str, str],
    timeout: float,
    cli_id: str,
    cwd: str | None = None,
) -> tuple[str, dict[str, int]]:
    def _run_in(workdir: str) -> tuple[str, dict[str, int]]:
        try:
            proc = subprocess.run(
                list(cmd),
                input=stdin_text,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=dict(run_env),
                cwd=workdir,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"Local CLI {cli_id!r} timed out after {timeout:.1f}s."
            ) from exc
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

    if cwd is not None:
        return _run_in(cwd)
    with tempfile.TemporaryDirectory(prefix="actuator-cli-sandbox-") as sandbox_dir:
        return _run_in(sandbox_dir)


def unload_local_hf_models() -> None:
    """Release any cached local Hugging Face judge/teacher models from memory."""
    with _LOCAL_HF_LOCK:
        if not _LOCAL_HF_CACHE:
            return
        _LOCAL_HF_CACHE.clear()
    gc.collect()
    with contextlib.suppress(Exception):
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _split_hf_model_and_revision(model_ref: str) -> tuple[str, str | None]:
    raw = model_ref.strip()
    if Path(raw).expanduser().exists():
        return str(Path(raw).expanduser()), None
    if "@" in raw and not raw.startswith(("/", "./", "../")):
        repo, rev = raw.rsplit("@", 1)
        if repo and rev:
            return repo, rev
    return raw, None


def _complete_local_hf(
    parsed: ParsedProvider,
    prompt: str,
    *,
    system_prompt: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 512,
    reasoning_effort: str | None = None,
) -> tuple[str, dict[str, int]]:
    """Run local Hugging Face inference lazily via ``transformers`` (never calls OpenAI API)."""
    try:
        import torch  # type: ignore[import-not-found]
        from transformers import (  # type: ignore[import-not-found]
            AutoModelForCausalLM,
            AutoTokenizer,
        )
    except (ImportError, ModuleNotFoundError) as exc:
        missing = getattr(exc, "name", None) or "transformers/torch"
        raise ActuatorRefusal(
            f"Local model {parsed.model!r} requires PyTorch and transformers ({missing} is not "
            f"installed). Install the [trl] extra (`{install_command('trl')}`), or serve the "
            f"model locally via ollama/<model>, vllm/<model>, or {parsed.model}@http://host:port/v1.",
            code="engine_missing",
            facts={"model": parsed.model, "missing_module": missing},
        ) from exc

    model_id, revision = _split_hf_model_and_revision(parsed.model)
    cache_key = f"{model_id}@{revision or ''}"

    with _LOCAL_HF_LOCK:
        cached = _LOCAL_HF_CACHE.get(cache_key)
        if cached is None:
            if _LOCAL_HF_CACHE:
                _LOCAL_HF_CACHE.clear()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            if torch.cuda.is_available():
                device = "cuda"
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                device = "mps"
                dtype = torch.float32
            else:
                device = "cpu"
                dtype = torch.float32
            load_kwargs: dict[str, Any] = {}
            if revision:
                load_kwargs["revision"] = revision
            tokenizer = AutoTokenizer.from_pretrained(model_id, **load_kwargs)
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=dtype,
                **load_kwargs,
            )
            model.to(device)
            model.eval()
            cached = (model, tokenizer, device)
            _LOCAL_HF_CACHE[cache_key] = cached

        model, tokenizer, device = cached
        messages: list[dict[str, str]] = []
        if system_prompt and system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": prompt})

        if getattr(tokenizer, "chat_template", None):
            template_kwargs: dict[str, Any] = {
                "tokenize": False,
                "add_generation_prompt": True,
            }
            if reasoning_effort is not None and str(reasoning_effort).strip():
                effort_str = str(reasoning_effort).strip()
                effort_low = effort_str.lower()
                if effort_low in ("off", "none"):
                    template_kwargs["enable_thinking"] = False
                elif effort_low == "on":
                    template_kwargs["enable_thinking"] = True
                else:
                    template_kwargs["reasoning_effort"] = effort_str
            try:
                formatted = tokenizer.apply_chat_template(messages, **template_kwargs)
            except TypeError:
                template_kwargs.pop("reasoning_effort", None)
                template_kwargs.pop("enable_thinking", None)
                formatted = tokenizer.apply_chat_template(messages, **template_kwargs)
        else:
            formatted = (
                f"{system_prompt.strip()}\n\n{prompt}"
                if (system_prompt and system_prompt.strip())
                else prompt
            )

        encoded = tokenizer(formatted, return_tensors="pt")
        encoded = {k: v.to(device) for k, v in encoded.items()}
        input_len = int(encoded["input_ids"].shape[-1])
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_tokens),
            "do_sample": bool(temperature > 0.0),
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = float(temperature)
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            gen_kwargs["pad_token_id"] = tokenizer.eos_token_id

        with torch.inference_mode():
            out_ids = model.generate(**encoded, **gen_kwargs)
        new_ids = out_ids[0][input_len:]
        completion_tokens = int(new_ids.shape[-1])
        text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        return text, {
            "prompt_tokens": input_len,
            "completion_tokens": completion_tokens,
            "total_tokens": input_len + completion_tokens,
        }


def _discover_openai_model(parsed: ParsedProvider, timeout: float) -> str:
    url = f"{parsed.base_url.rstrip('/')}/models"
    headers = {"Accept": "application/json"}
    if parsed.api_key:
        headers["Authorization"] = f"Bearer {parsed.api_key}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with _provider_urlopen(req, timeout=timeout, allow_loopback=True) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except ActuatorRefusal:
        raise
    except Exception as exc:
        raise ActuatorRefusal(
            f"Could not discover a model from {url}: {exc}. Specify an explicit model name."
        ) from exc
    data = payload.get("data") or []
    if not data or not isinstance(data[0], Mapping) or not data[0].get("id"):
        raise ActuatorRefusal(f"Endpoint {url} returned no models. Specify an explicit model name.")
    return str(data[0]["id"])


def _complete_anthropic(
    parsed: ParsedProvider,
    prompt: str,
    *,
    system_prompt: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 512,
    timeout: float = 120.0,
    max_retries: int = 2,
) -> tuple[str, dict[str, int]]:
    if not parsed.api_key:
        raise ActuatorRefusal(
            "Anthropic provider requires ANTHROPIC_API_KEY (or pass cli:claude to use your "
            "local Claude CLI subscription)."
        )
    url = f"{parsed.base_url.rstrip('/')}/messages"
    payload: dict[str, Any] = {
        "model": parsed.model,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "messages": [{"role": "user", "content": prompt}],
    }
    if system_prompt and system_prompt.strip():
        payload["system"] = system_prompt.strip()
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "x-api-key": parsed.api_key,
        "anthropic-version": "-".join(("2023", "06", "01")),
    }
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with _provider_urlopen(req, timeout=timeout, allow_loopback=True) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            blocks = data.get("content") or []
            parts = [
                str(block.get("text") or "")
                for block in blocks
                if isinstance(block, Mapping) and block.get("type") == "text"
            ]
            raw_usage = data.get("usage") or {}
            p_tok = int(raw_usage.get("input_tokens") or 0)
            c_tok = int(raw_usage.get("output_tokens") or 0)
            return "\n".join(parts).strip(), {
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": p_tok + c_tok,
            }
        except ActuatorRefusal:
            raise
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in _RETRYABLE_HTTP_CODES and attempt < max_retries:
                time.sleep(min(4.0, 0.5 * (2**attempt)))
                continue
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(min(4.0, 0.5 * (2**attempt)))
                continue
            raise RuntimeError(f"Anthropic request to {url} failed: {exc}") from exc
    raise RuntimeError(f"Anthropic request failed: {last_exc}")


def _complete_openai_compat(
    parsed: ParsedProvider,
    prompt: str,
    *,
    system_prompt: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 512,
    timeout: float = 120.0,
    max_retries: int = 2,
    reasoning_effort: str | None = None,
) -> tuple[str, dict[str, int]]:
    model_name = parsed.model or _discover_openai_model(parsed, timeout)
    base = parsed.base_url.rstrip("/")
    url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    messages: list[dict[str, str]] = []
    if system_prompt and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    messages.append({"role": "user", "content": prompt})
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
    }
    if reasoning_effort is not None and str(reasoning_effort).strip():
        payload["reasoning_effort"] = str(reasoning_effort).strip()
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if parsed.api_key:
        headers["Authorization"] = f"Bearer {parsed.api_key}"

    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with _provider_urlopen(req, timeout=timeout, allow_loopback=True) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError(f"Endpoint {url} returned empty choices")
            msg = choices[0].get("message") or {}
            text = str(msg.get("content") or "")
            raw_usage = data.get("usage") or {}
            p_tok = int(raw_usage.get("prompt_tokens") or 0)
            c_tok = int(raw_usage.get("completion_tokens") or 0)
            t_tok = int(raw_usage.get("total_tokens") or (p_tok + c_tok))
            return text, {
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": t_tok,
            }
        except ActuatorRefusal:
            raise
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in _RETRYABLE_HTTP_CODES and attempt < max_retries:
                time.sleep(min(4.0, 0.5 * (2**attempt)))
                continue
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(min(4.0, 0.5 * (2**attempt)))
                continue
            raise RuntimeError(f"Request to {url} failed: {exc}") from exc
    raise RuntimeError(f"Request to {url} failed: {last_exc}")


def complete_text_with_usage(
    spec: str | ParsedProvider,
    prompt: str,
    *,
    system_prompt: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 512,
    timeout: float = 120.0,
    mask_pii: bool = False,
    emit_notice: bool = True,
    max_retries: int = 2,
    required_capability: CapabilityName | None = None,
    allow_unisolated_cli: bool = False,
    reasoning_effort: str | None = None,
) -> tuple[str, dict[str, int]]:
    """Complete ``prompt`` through any supported provider and return ``(text, usage)``."""
    parsed = spec if isinstance(spec, ParsedProvider) else parse_provider_spec(spec)
    if required_capability is not None:
        require_capability(parsed.raw_spec, required_capability)
    if parsed.kind == "cli":
        require_cli_isolation(parsed, allow_unisolated_cli=allow_unisolated_cli)
    if emit_notice:
        emit_egress_notice(parsed)

    final_prompt = prompt
    final_system = system_prompt
    if mask_pii:
        final_prompt, _ = mask_pii_and_secrets(final_prompt)
        if final_system:
            final_system, _ = mask_pii_and_secrets(final_system)

    from actuator.audit.spend import active_spend_ledger, is_local_endpoint

    ledger = active_spend_ledger()
    reservation = None
    est_input = max(1, (len(final_prompt) + len(final_system or "")) // 4 + 64)
    is_local_call = (
        parsed.kind in ("local_hf", "cli")
        or (not parsed.is_remote)
        or is_local_endpoint(parsed.raw_spec, base_url=parsed.base_url or None)
    )
    if ledger is not None:
        reservation = ledger.reserve(
            parsed.model or parsed.raw_spec,
            max_input_tokens=est_input,
            max_output_tokens=max(1, int(max_tokens)),
            is_local=is_local_call,
            base_url=parsed.base_url or None,
        )

    try:
        if parsed.kind == "local_hf":
            text, usage = _complete_local_hf(
                parsed,
                final_prompt,
                system_prompt=final_system,
                temperature=temperature,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
            )
        elif parsed.kind == "cli":
            text, usage = _run_local_cli(
                parsed,
                final_prompt,
                system_prompt=final_system,
                timeout=timeout,
                allow_unisolated_cli=allow_unisolated_cli,
            )
        elif parsed.kind == "anthropic":
            text, usage = _complete_anthropic(
                parsed,
                final_prompt,
                system_prompt=final_system,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                max_retries=max_retries,
            )
        else:
            text, usage = _complete_openai_compat(
                parsed,
                final_prompt,
                system_prompt=final_system,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                max_retries=max_retries,
                reasoning_effort=reasoning_effort,
            )
    except BaseException:
        if ledger is not None and reservation is not None:
            ledger.release(reservation)
        raise

    if ledger is not None and reservation is not None:
        in_tok = int(usage.get("prompt_tokens") or 0)
        out_tok = int(usage.get("completion_tokens") or 0)
        if not is_local_call and in_tok == 0 and out_tok == 0:
            in_tok = est_input
            out_tok = max(1, len(text) // 4)
        ledger.settle(
            reservation,
            actual_input_tokens=in_tok,
            actual_output_tokens=out_tok,
        )
    return text, usage


def complete_text(
    spec: str | ParsedProvider,
    prompt: str,
    *,
    system_prompt: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 512,
    timeout: float = 120.0,
    mask_pii: bool = False,
    emit_notice: bool = True,
    max_retries: int = 2,
    required_capability: CapabilityName | None = None,
    allow_unisolated_cli: bool = False,
    reasoning_effort: str | None = None,
) -> str:
    """Unified text completion across local models, local CLIs, local servers, and BYO HTTP APIs."""
    text, _usage = complete_text_with_usage(
        spec,
        prompt,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        mask_pii=mask_pii,
        emit_notice=emit_notice,
        max_retries=max_retries,
        required_capability=required_capability,
        allow_unisolated_cli=allow_unisolated_cli,
        reasoning_effort=reasoning_effort,
    )
    return text
