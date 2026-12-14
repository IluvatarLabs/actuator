"""Adaptive stdlib-only OpenAI-compatible long-context router and multi-turn solver.

Wraps any OpenAI-compatible chat completions server (vLLM, ``llama-server``, Ollama, or hosted
endpoints) and supports four execution modes:

- ``direct``: single-pass completion against ``/v1/chat/completions`` (automatic default when the
  estimated input fits within ``native_context_tokens``).
- ``hybrid``: externalized read-only ``CONTEXT`` loop (automatic default when the estimated input
  exceeds ``native_context_tokens``) with match-centered ``<archive_search query="..."/>`` lookups,
  an isolated subprocess read-only Python REPL, and a mandatory first-turn inspection guard that
  rejects unverified ``<final>`` answers emitted before inspecting ``CONTEXT``. When ``hybrid``
  ends in an abstention and ``server_context_tokens`` says the server can hold the whole prompt,
  one native pass is asked for the answer plus a word-for-word quote; its answer replaces the
  abstention only if every quote is found in the document and contains the answer.
- ``native_repl``: sends the full document and question natively on the first turn while making
  the isolated read-only Python REPL (with ``CONTEXT`` pre-loaded) strictly optional for
  arithmetic, date differences, counts, sorting, or table verification.
- ``auto_retrieve``: single-turn linear-time passage retrieval (with optional multi-hop
  associative expansion) that selects chronological excerpts within ``retrieve_max_chars`` and
  answers in one completion call, with optional quoted-evidence native fallback on abstention when
  ``server_context_tokens`` is set.

**Stdlib only.** Importing or running this module pulls zero third-party or ML dependencies.
:func:`exec_sandboxed_python` runs inside an isolated ``python -I`` child subprocess with a
stripped environment, temporary read-only context file, POSIX resource limits, process-group
``SIGKILL`` timeout, AST attribute/builtins guards, and fresh read-only module proxies.
"""

from __future__ import annotations

import argparse
import ast
import collections
import json
import math
import os
import re
import signal
import string
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from actuator.adapters.inference.episodic_memory import retrieve_passages

__all__ = [
    "LONG_CONTEXT_PRESETS",
    "LongContextClient",
    "LongContextConfig",
    "LongContextResult",
    "archive_search",
    "exec_sandboxed_python",
]

# Loopback servers must bypass environment HTTP(S)_PROXY settings.
_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)
_PY_BLOCK_RE = re.compile(
    r"```(?:python|py)?[ \t]*\r?\n(.*?)```|<python>\s*(.*?)\s*</python>",
    re.DOTALL | re.IGNORECASE,
)
_STRICT_PY_BLOCK_RE = re.compile(
    r"```(?:python|py)[ \t]*\r?\n(.*?)```|<python>\s*(.*?)\s*</python>",
    re.DOTALL | re.IGNORECASE,
)
_OUTER_PY_FENCE_RE = re.compile(
    r"^\s*```(?:python|py)?[ \t]*\r?\n(.*?)```\s*$",
    re.DOTALL | re.IGNORECASE,
)
_FINAL_RE = re.compile(r"<final>(.*?)</final>", re.DOTALL | re.IGNORECASE)
_SEARCH_RE = re.compile(
    r'<archive_search\b[^>]*?\bquery\s*=\s*(?:"([^"]+)"|\'([^\']+)\')[^>]*?(?:/>|>\s*</archive_search>)',
    re.IGNORECASE,
)
_TOOL_CALL_BLOCK_RE = re.compile(
    r"<tool_call\b[^>]*>(.*?)</tool_call>",
    re.DOTALL | re.IGNORECASE,
)
_TAG_ATTRS_PAT = r'(?:[^>"\'/]|"[^"]*"|\'[^\']*\'|/(?!>))*'
_ANY_SEARCH_TAG_RE = re.compile(
    rf"<archive_search\b{_TAG_ATTRS_PAT}(?:/>|>\s*</archive_search>)",
    re.IGNORECASE,
)
_SELF_CLOSING_TOOL_RE = re.compile(
    rf"<(?:tool_call|python|function_calls|function_results|invoke)\b{_TAG_ATTRS_PAT}/>",
    re.IGNORECASE,
)
# The ``<function_calls>`` wrapper around ``<invoke>`` calls, and a ``<function_results>`` block (in
# that format only the caller writes results, so one in a reply is made up), are removed whole, as a
# ``<tool_call>`` is.
_FUNCTION_WRAPPER_BLOCK_RE = re.compile(
    r"<(?P<wrap>function_calls|function_results)\b[^>]*>.*?</(?P=wrap)>",
    re.DOTALL | re.IGNORECASE,
)
_FUNC_NAME_PAT = r'(?:\s*=\s*(?:"([^"]+)"|\'([^\']+)\'|([^\s/>]+))|\s+name\s*=\s*(?:"([^"]+)"|\'([^\']+)\'))'
# ``<invoke name="...">`` is the same call shape as ``<function name="...">`` (models trained on the
# ``<function_calls><invoke>`` format emit it unprompted), so both parse as one tool call. The closing
# tag is a backreference to the opening one, so code that holds the other tag is not cut short.
_FUNC_BODY_RE = re.compile(
    rf"<(?P<tag>function|invoke){_FUNC_NAME_PAT}(?P<attrs>{_TAG_ATTRS_PAT})>(?P<body>.*?)</(?P=tag)>",
    re.DOTALL | re.IGNORECASE,
)
_FUNC_SELF_RE = re.compile(
    rf"<(?P<tag>function|invoke){_FUNC_NAME_PAT}(?P<attrs>{_TAG_ATTRS_PAT})/>",
    re.DOTALL | re.IGNORECASE,
)
_PARAM_RE = re.compile(
    r"""<parameter(?:\s*=\s*(?:"([^"]+)"|'([^']+)'|([^\s/>]+))|\s+name\s*=\s*(?:"([^"]+)"|'([^']+)'))\s*>(.*?)</parameter>""",
    re.DOTALL | re.IGNORECASE,
)
_PARAM_UNCLOSED_RE = re.compile(
    r"""<parameter(?:\s*=\s*(?:"([^"]+)"|'([^']+)'|([^\s/>]+))|\s+name\s*=\s*(?:"([^"]+)"|'([^']+)'))\s*>(.*)""",
    re.DOTALL | re.IGNORECASE,
)
_ATTR_KV_RE = re.compile(r"""([A-Za-z_][A-Za-z0-9_-]*)\s*=\s*(?:"([^"]*)"|'([^']*)')""")
_RAW_TOOL_MARKUP_RE = re.compile(
    r"</?tool_call\b|</?python\b|<archive_search\b|<function\s*(?:=|\bname\s*=)|</function>"
    r"|</?function_calls\b|</?function_results\b|</?invoke\b|```(?:python|py)[ \t]*\r?\n",
    re.IGNORECASE,
)
_UNCLOSED_TOOL_MARKUP_RE = re.compile(
    r"<tool_call\b|<python\b|<archive_search\b|<function\s*(?:=|\bname\s*=)|<function_calls\b"
    r"|<function_results\b|<invoke\b|```(?:python|py)[ \t]*\r?\n",
    re.IGNORECASE,
)
_STRAY_CLOSING_TOOL_RE = re.compile(
    r"</(?:tool_call|python|function|function_calls|function_results|invoke|archive_search)>",
    re.IGNORECASE,
)
_PYTHON_TOOL_NAMES = frozenset(
    {"python", "py", "python_repl", "repl", "run_python", "execute_python"}
)
_SEARCH_TOOL_NAMES = frozenset({"archive_search", "search"})
_PYTHON_PARAM_NAMES = ("code", "script", "source", "python", "command", "program")
_SEARCH_PARAM_NAMES = ("query", "pattern", "q", "search_query")

_DISALLOWED_ATTRS = frozenset(
    {
        "tb_frame",
        "tb_next",
        "tb_lasti",
        "tb_lineno",
        "f_back",
        "f_globals",
        "f_builtins",
        "f_locals",
        "f_code",
        "f_trace",
        "gi_frame",
        "gi_code",
        "gi_yieldfrom",
        "cr_frame",
        "cr_code",
        "cr_await",
        "ag_frame",
        "ag_code",
        "ag_await",
        "format",
        "format_map",
    }
)

_MAX_REGEX_LEN = 512
_MAX_VAR_QUANTIFIERS = 12
_SEARCH_CHUNK_CHARS = 4096
_SEARCH_CHUNK_OVERLAP = 512
_DEFAULT_MAX_SEARCH_SEC = 2.0
_BRACE_QUANT_RE = re.compile(r"\{(\d*)(?:,(\d*))?\}")
_INLINE_FLAG_RE = re.compile(r"\(\?([aiLmsux-]+)([:)])")

_NON_ASCII_BIT = 1 << 128
_ALL_CHAR_MASK = (1 << 129) - 1
_ESC_LITERALS = {"n": "\n", "r": "\r", "t": "\t", "f": "\f", "v": "\v"}


def _char_mask(ch: str) -> int:
    code = ord(ch)
    if code >= 128:
        return _NON_ASCII_BIT
    if "a" <= ch <= "z":
        return (1 << code) | (1 << (code - 32))
    if "A" <= ch <= "Z":
        return (1 << code) | (1 << (code + 32))
    return 1 << code


_SPACE_MASK = 0
for _ws_ch in " \t\n\r\f\v":
    _SPACE_MASK |= 1 << ord(_ws_ch)
_DIGIT_MASK = 0
for _d_code in range(ord("0"), ord("9") + 1):
    _DIGIT_MASK |= 1 << _d_code
_WORD_MASK = _DIGIT_MASK | (1 << ord("_")) | _NON_ASCII_BIT
for _a_code in range(ord("a"), ord("z") + 1):
    _WORD_MASK |= (1 << _a_code) | (1 << (_a_code - 32))
_DOT_MASK = _ALL_CHAR_MASK & ~(1 << ord("\n"))

_CHAT_TEMPLATE_SPECIFIC_MARKERS = ("chat_template_kwargs",)
_THINKING_BUDGET_SPECIFIC_MARKERS = ("thinking_token_budget", "reasoning_config")
_OTHER_NAMED_FIELD_MARKERS = ("reasoning_effort",)
_GENERIC_EXTRA_FIELD_MARKERS = (
    "extra inputs are not permitted",
    "additional properties are not allowed",
    "unrecognized request argument",
    "unknown field",
)
_RETRYABLE_HTTP_CODES = frozenset({429, 500, 502, 503, 504})
_MAX_RETRY_DELAY_SEC = 30.0
_UNSET: Any = object()


def _resolve_thinking_budget(budget: int | None, max_tokens: int) -> int | None:
    """Resolve an effective reasoning-token budget for a turn capped at ``max_tokens``.

    When ``budget`` fits strictly inside ``max_tokens``, it is returned verbatim. When a caller
    supplies a large budget sized for ``direct_max_tokens`` and a shorter turn runs (e.g.
    ``hybrid`` or native fallback), clamp below ``max_tokens`` leaving a small answer reserve so
    the forced end-of-thinking marker still triggers before ``max_tokens`` runs out.
    """
    if budget is None:
        return None
    if budget < max_tokens:
        return int(budget)
    reserve = min(512, max(64, max_tokens // 4))
    return max(0, int(max_tokens) - reserve)

LONG_CONTEXT_PRESETS: Mapping[str, Mapping[str, Any]] = MappingProxyType(
    {
        "direct": MappingProxyType(
            {
                "mode": "direct",
                "max_turns": 1,
            }
        ),
        "native_repl": MappingProxyType(
            {
                "mode": "native_repl",
                "max_turns": 4,
            }
        ),
        "hybrid": MappingProxyType(
            {
                "mode": "hybrid",
                "max_turns": 8,
            }
        ),
        "auto_retrieve": MappingProxyType(
            {
                "mode": "auto_retrieve",
                "max_turns": 1,
            }
        ),
    }
)


@dataclass
class LongContextConfig:
    """Configuration for :class:`LongContextClient`."""

    base_url: str
    model: str
    api_key: str | None = None
    native_context_tokens: int = 1_000_000
    chars_per_token: float = 3.8
    max_turns: int = 8
    native_repl_max_turns: int | None = None
    max_tokens: int = 1024
    direct_max_tokens: int = 512
    temperature: float | None = 0.0
    top_p: float | None = None
    timeout: float = 600.0
    reasoning_effort: str | None = None
    disable_thinking: bool = True
    repl_timeout_sec: float = 10
    max_snippet_chars: int = 3800
    user_agent: str = "actuator-long-context/1.0"
    max_retries: int = 3
    mode: Literal["auto", "direct", "hybrid", "native_repl", "auto_retrieve"] = "auto"
    max_tool_calls_per_turn: int = 16
    # Character budget and associative expansion hops for ``auto_retrieve`` mode.
    retrieve_max_chars: int = 12_000
    retrieve_expand_hops: int = 1
    # The server's real maximum context in tokens (prompt plus reply, e.g. vLLM --max-model-len).
    # ``native_context_tokens`` is where native reading is trusted; this is what the server accepts.
    # None means unknown: a hybrid abstention is then never retried natively.
    server_context_tokens: int | None = None
    # Optional reasoning-token cap sent as ``thinking_token_budget`` (e.g. vLLM with
    # ``--reasoning-parser``) and automatically dropped on servers that reject the field.
    thinking_token_budget: int | None = None
    # Optional model identifier used for the full-document native fallback pass (defaults to
    # ``model``), allowing a hybrid-specialized adapter to fall back to the base native model.
    fallback_model: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.base_url, str) or not self.base_url.strip():
            raise ValueError("base_url must be a non-empty URL string")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a non-empty string")
        if self.mode not in ("auto", "direct", "hybrid", "native_repl", "auto_retrieve"):
            raise ValueError(
                f"Unsupported mode {self.mode!r}; expected 'auto', 'direct', "
                "'hybrid', 'native_repl', or 'auto_retrieve'"
            )
        if self.native_context_tokens < 1:
            raise ValueError("native_context_tokens must be >= 1")
        if self.chars_per_token <= 0:
            raise ValueError("chars_per_token must be > 0")
        if isinstance(self.max_turns, bool) or self.max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        if self.native_repl_max_turns is not None and (
            isinstance(self.native_repl_max_turns, bool) or self.native_repl_max_turns < 1
        ):
            raise ValueError("native_repl_max_turns must be >= 1")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        if self.direct_max_tokens < 1:
            raise ValueError("direct_max_tokens must be >= 1")
        if self.temperature is not None and self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if self.top_p is not None and not (0.0 < self.top_p <= 1.0):
            raise ValueError("top_p must be in (0, 1]")
        if self.timeout <= 0:
            raise ValueError("timeout must be > 0")
        if self.repl_timeout_sec <= 0:
            raise ValueError("repl_timeout_sec must be > 0")
        if self.max_snippet_chars < 1:
            raise ValueError("max_snippet_chars must be >= 1")
        if isinstance(self.max_retries, bool) or self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if (
            isinstance(self.max_tool_calls_per_turn, bool)
            or self.max_tool_calls_per_turn < 1
        ):
            raise ValueError("max_tool_calls_per_turn must be >= 1")
        if (
            isinstance(self.retrieve_max_chars, bool)
            or not isinstance(self.retrieve_max_chars, int)
            or self.retrieve_max_chars < 1
        ):
            raise ValueError("retrieve_max_chars must be an integer >= 1")
        if (
            isinstance(self.retrieve_expand_hops, bool)
            or not isinstance(self.retrieve_expand_hops, int)
            or self.retrieve_expand_hops < 0
        ):
            raise ValueError("retrieve_expand_hops must be an integer >= 0")
        if self.server_context_tokens is not None and (
            isinstance(self.server_context_tokens, bool) or self.server_context_tokens < 1
        ):
            raise ValueError("server_context_tokens must be >= 1 or None")
        if self.thinking_token_budget is not None and (
            isinstance(self.thinking_token_budget, bool)
            or not isinstance(self.thinking_token_budget, int)
            or self.thinking_token_budget < 0
        ):
            raise ValueError("thinking_token_budget must be an integer >= 0 or None")
        if self.fallback_model is not None and (
            not isinstance(self.fallback_model, str) or not self.fallback_model.strip()
        ):
            raise ValueError("fallback_model must be a non-empty string or None")

    @classmethod
    def preset_names(cls) -> tuple[str, ...]:
        """Return preset names accepted by :meth:`preset`."""
        return tuple(LONG_CONTEXT_PRESETS)

    @classmethod
    def preset(
        cls,
        name: str,
        base_url: Any = _UNSET,
        model: Any = _UNSET,
        **overrides: Any,
    ) -> LongContextConfig:
        """Build a :class:`LongContextConfig` from a named preset with optional field overrides."""
        if not isinstance(name, str) or not name.strip():
            available = ", ".join(cls.preset_names())
            raise ValueError(
                f"Unknown LongContextConfig preset {name!r}; available presets: {available}"
            )
        key = name.strip().lower()
        if key not in LONG_CONTEXT_PRESETS:
            available = ", ".join(cls.preset_names())
            raise ValueError(
                f"Unknown LongContextConfig preset {name!r}; available presets: {available}"
            )
        valid_fields = {f.name for f in fields(cls)}
        unknown = sorted(set(overrides) - valid_fields)
        if unknown:
            raise TypeError(
                f"{cls.__name__}.preset() got unexpected keyword argument(s): {', '.join(unknown)}"
            )
        params: dict[str, Any] = {**LONG_CONTEXT_PRESETS[key], **overrides}
        if base_url is not _UNSET:
            params["base_url"] = base_url
        if model is not _UNSET:
            params["model"] = model
        missing = [req for req in ("base_url", "model") if req not in params]
        if missing:
            raise TypeError(
                f"{cls.__name__}.preset() missing required argument(s): {', '.join(missing)}"
            )
        return cls(**params)


@dataclass
class LongContextResult:
    """Structured result returned by :meth:`LongContextClient.complete` and :meth:`LongContextClient.ask`."""

    content: str
    mode: Literal["direct", "hybrid", "native_repl", "auto_retrieve"]
    turns: int
    prompt_tokens: int
    completion_tokens: int
    estimated_input_tokens: int
    tool_calls: int = 0
    python_calls: int = 0
    # None: no native pass was made. Otherwise "accepted" (the answer came from it),
    # "rejected: <why>" (the hybrid abstention was kept) or "failed: <error>" (likewise).
    native_fallback: str | None = None

    @property
    def answer(self) -> str:
        """Alias for :attr:`content` containing the clean final answer."""
        return self.content


@dataclass(frozen=True)
class _CompletionTurn:
    """Internal single-turn completion retaining reasoning metadata for multi-turn continuity."""

    content: str
    raw_content: str
    reasoning_content: str | None
    separate_reasoning: bool
    usage: dict[str, Any]
    finish_reason: str | None = None


# ---------------------------------------------------------------------------
# Read-Only Sandboxed Python REPL & Fast Archive Search
# ---------------------------------------------------------------------------


def _escape_info(ch: str) -> tuple[int, bool, bool]:
    if ch == "s":
        return (_SPACE_MASK, False, False)
    if ch == "d":
        return (_DIGIT_MASK, False, False)
    if ch == "w":
        return (_WORD_MASK, True, False)
    if ch == "S":
        return (_ALL_CHAR_MASK & ~_SPACE_MASK, True, True)
    if ch == "D":
        return (_ALL_CHAR_MASK & ~_DIGIT_MASK, True, True)
    if ch == "W":
        return (_ALL_CHAR_MASK & ~_WORD_MASK, True, True)
    return (_char_mask(_ESC_LITERALS.get(ch, ch)), False, False)


def _class_info(atom: str) -> tuple[int, bool, bool]:
    body = atom[1:-1] if atom.endswith("]") else atom[1:]
    negated = body.startswith("^")
    idx = 1 if negated else 0
    m = len(body)
    mask = 0
    prev_single: int | None = None
    while idx < m:
        ch = body[idx]
        if ch == "\\" and idx + 1 < m:
            esc = body[idx + 1]
            idx += 2
            em, _, _ = _escape_info(esc)
            mask |= em
            prev_single = ord(_ESC_LITERALS.get(esc, esc)) if esc not in "sSdDwW" else None
            continue
        if ch == "-" and prev_single is not None and idx + 1 < m:
            nxt_ch = body[idx + 1]
            if nxt_ch == "\\" and idx + 2 < m:
                end_esc = body[idx + 2]
                if end_esc not in "sSdDwW":
                    end_c = ord(_ESC_LITERALS.get(end_esc, end_esc))
                    idx += 3
                else:
                    mask |= _char_mask("-")
                    idx += 1
                    prev_single = None
                    continue
            else:
                end_c = ord(nxt_ch)
                idx += 2
            if prev_single <= end_c <= 127:
                for code in range(prev_single, end_c + 1):
                    mask |= _char_mask(chr(code))
            else:
                mask |= _NON_ASCII_BIT
            prev_single = None
            continue
        mask |= _char_mask(ch)
        prev_single = ord(ch) if ord(ch) < 128 else None
        idx += 1
    if negated:
        mask = _ALL_CHAR_MASK & ~mask
        return (mask, True, True)
    bits = mask.bit_count()
    return (mask, bits >= 32, bits >= 96)


def _atom_info(atom: str) -> tuple[int, bool, bool]:
    if atom == ".":
        return (_DOT_MASK, True, True)
    if atom.startswith("\\") and len(atom) >= 2:
        return _escape_info(atom[1])
    if atom.startswith("["):
        return _class_info(atom)
    return (_char_mask(atom[0]), False, False)


def _parse_quantifier(pattern: str, pos: int) -> tuple[bool, bool, bool, int, int | None, int] | None:
    """Parse a regex quantifier at ``pos``.

    Returns ``(is_repeat, is_unbounded, is_variable, min_count, max_count, next_pos)`` or ``None``.
    """
    n = len(pattern)
    if pos >= n:
        return None
    ch = pattern[pos]
    if ch == "*":
        nxt = pos + 1
        if nxt < n and pattern[nxt] in "?+":
            nxt += 1
        return (True, True, True, 0, None, nxt)
    if ch == "+":
        nxt = pos + 1
        if nxt < n and pattern[nxt] in "?+":
            nxt += 1
        return (True, True, True, 1, None, nxt)
    if ch == "?":
        nxt = pos + 1
        if nxt < n and pattern[nxt] in "?+":
            nxt += 1
        return (False, False, True, 0, 1, nxt)
    if ch == "{":
        match = _BRACE_QUANT_RE.match(pattern, pos)
        if match is None:
            return None
        low_s, high_s = match.group(1), match.group(2)
        has_comma = "," in match.group(0)
        if not low_s and not high_s:
            return None
        nxt = match.end()
        if nxt < n and pattern[nxt] in "?+":
            nxt += 1
        if not has_comma:
            count = int(low_s)
            return (count > 1, False, False, count, count, nxt)
        low_val = int(low_s) if low_s else 0
        if not high_s:
            return (True, True, True, low_val, None, nxt)
        high_val = int(high_s)
        return (high_val > 1, False, low_val != high_val, low_val, high_val, nxt)
    return None


def _has_catastrophic_regex(pattern: str) -> bool:
    """Detect regex constructs prone to catastrophic or superlinear backtracking (ReDoS)."""
    n = len(pattern)
    if n > _MAX_REGEX_LEN:
        return True

    stack: list[dict[str, Any]] = []
    var_quantifiers = 0
    at_start = True
    reachable: tuple[int, ...] = ()
    ws_sep_state = "none"
    ws_pair_used = False
    multiline = False
    i = 0

    def _record_atom_quant(
        atom: str, quant: tuple[bool, bool, bool, int, int | None, int] | None
    ) -> bool:
        nonlocal var_quantifiers, at_start, reachable, ws_sep_state, ws_pair_used
        mask, is_broad, is_super_broad = _atom_info(atom)
        if stack:
            stack[-1]["group_mask"] |= mask
        if quant is None:
            reachable = tuple(m for m in reachable if m & mask)
            at_start = False
            ws_sep_state = "none"
            return False
        is_repeat, is_unbounded, is_var, min_c, max_c, _nxt = quant
        if min_c > 1000 or (max_c is not None and (max_c > 1000 or min_c > max_c)):
            return True
        if is_var:
            var_quantifiers += 1
            if var_quantifiers > _MAX_VAR_QUANTIFIERS:
                return True
            if max_c is not None and is_broad and (max_c - min_c) > 128:
                return True
        if stack:
            stack[-1]["has_quantifier"] = True
        if is_unbounded:
            if is_super_broad:
                return True
            if at_start and mask != _DIGIT_MASK:
                return True
        if is_repeat and is_var:
            if at_start and is_broad:
                return True
            if any(m & mask for m in reachable):
                if (
                    not at_start
                    and not ws_pair_used
                    and ws_sep_state == "ws_opt"
                    and mask == _SPACE_MASK
                    and reachable == (_SPACE_MASK,)
                ):
                    ws_pair_used = True
                    ws_sep_state = "done"
                else:
                    return True
            else:
                if not at_start and not ws_pair_used and mask == _SPACE_MASK and is_unbounded:
                    ws_sep_state = "ws"
                else:
                    ws_sep_state = "none"
            if min_c >= 1:
                reachable = tuple(m for m in reachable if m & mask)
            if mask not in reachable:
                reachable = (*reachable, mask)
            if min_c >= 1:
                at_start = False
        elif min_c == 0:
            if ws_sep_state == "ws" and (mask & _SPACE_MASK) == 0:
                ws_sep_state = "ws_opt"
            elif ws_sep_state == "ws_opt":
                ws_sep_state = "none"
        else:
            reachable = tuple(m for m in reachable if m & mask)
            at_start = False
            ws_sep_state = "none"
        return False

    while i < n:
        ch = pattern[i]
        if ch == "\\":
            if i + 1 >= n:
                break
            nxt = pattern[i + 1]
            if nxt in "123456789":
                return True
            atom = pattern[i : i + 2]
            i += 2
            if nxt in "bBAZz":
                if nxt == "A":
                    at_start = False
                continue
            quant = _parse_quantifier(pattern, i)
            if quant is not None:
                i = quant[5]
            if _record_atom_quant(atom, quant):
                return True
            continue

        if ch == "[":
            start = i
            i += 1
            if i < n and pattern[i] == "^":
                i += 1
            if i < n and pattern[i] == "]":
                i += 1
            while i < n and pattern[i] != "]":
                if pattern[i] == "\\" and i + 1 < n:
                    i += 2
                else:
                    i += 1
            if i < n:
                i += 1
            atom = pattern[start:i]
            quant = _parse_quantifier(pattern, i)
            if quant is not None:
                i = quant[5]
            if _record_atom_quant(atom, quant):
                return True
            continue

        if ch == "(":
            is_lookaround = False
            if pattern.startswith("(?P=", i):
                return True
            if pattern.startswith("(?#", i):
                end_comment = pattern.find(")", i + 3)
                i = (end_comment + 1) if end_comment != -1 else n
                continue
            if pattern.startswith("(?P<", i):
                end_name = pattern.find(">", i + 4)
                i = (end_name + 1) if end_name != -1 else i + 4
            elif pattern.startswith(("(?<=", "(?<!"), i):
                is_lookaround = True
                i += 4
            elif pattern.startswith(("(?=", "(?!"), i):
                is_lookaround = True
                i += 3
            elif pattern.startswith(("(?:", "(?>"), i):
                i += 3
            else:
                flag_match = _INLINE_FLAG_RE.match(pattern, i)
                if flag_match is not None:
                    flags_part = flag_match.group(1).split("-", 1)[0]
                    if "m" in flags_part:
                        multiline = True
                    if flag_match.group(2) == ")":
                        i = flag_match.end()
                        continue
                    i = flag_match.end()
                elif pattern.startswith("(?", i):
                    i += 2
                else:
                    i += 1
            stack.append(
                {
                    "has_quantifier": False,
                    "has_alternation": False,
                    "is_lookaround": is_lookaround,
                    "group_mask": 0,
                    "entry": (at_start, reachable, ws_sep_state, ws_pair_used),
                    "exits": [],
                }
            )
            continue

        if ch == ")":
            i += 1
            if not stack:
                continue
            frame = stack.pop()
            quant = _parse_quantifier(pattern, i)
            group_optional = False
            group_rep_var = False
            if quant is not None:
                is_repeat, is_unbounded, is_var, min_c, max_c, i = quant
                if min_c > 1000 or (max_c is not None and (max_c > 1000 or min_c > max_c)):
                    return True
                if is_var:
                    var_quantifiers += 1
                    if var_quantifiers > _MAX_VAR_QUANTIFIERS:
                        return True
                if is_repeat and (
                    frame["has_quantifier"] or frame["has_alternation"] or frame["is_lookaround"]
                ):
                    return True
                if is_unbounded and frame["entry"][0]:
                    return True
                if is_repeat and is_var:
                    group_rep_var = True
                    gmask = frame["group_mask"]
                    if gmask and any(m & gmask for m in frame["entry"][1]):
                        return True
                if min_c == 0:
                    group_optional = True
                if stack:
                    stack[-1]["has_quantifier"] = True
            if frame["is_lookaround"]:
                at_start, reachable, ws_sep_state, ws_pair_used = frame["entry"]
            else:
                all_exits = [*frame["exits"], (at_start, reachable, ws_sep_state, ws_pair_used)]
                if group_optional:
                    all_exits.append(frame["entry"])
                at_start = any(e[0] for e in all_exits)
                merged: list[int] = []
                for e in all_exits:
                    for m in e[1]:
                        if m not in merged:
                            merged.append(m)
                if group_rep_var and frame["group_mask"] and frame["group_mask"] not in merged:
                    merged.append(frame["group_mask"])
                reachable = tuple(merged)
                ws_pair_used = any(e[3] for e in all_exits)
                ws_sep_state = all_exits[0][2] if len(all_exits) == 1 else "none"
            if stack:
                if frame["has_quantifier"]:
                    stack[-1]["has_quantifier"] = True
                if frame["has_alternation"]:
                    stack[-1]["has_alternation"] = True
                if frame["is_lookaround"]:
                    stack[-1]["is_lookaround"] = True
                stack[-1]["group_mask"] |= frame["group_mask"]
            continue

        if ch == "|":
            if stack:
                frame = stack[-1]
                frame["has_alternation"] = True
                frame["exits"].append((at_start, reachable, ws_sep_state, ws_pair_used))
                at_start, reachable, ws_sep_state, ws_pair_used = frame["entry"]
            else:
                at_start = True
                reachable = ()
                ws_sep_state = "none"
                ws_pair_used = False
            i += 1
            continue

        if ch in "^$":
            if ch == "^" and not multiline:
                at_start = False
            i += 1
            continue

        atom = ch
        i += 1
        quant = _parse_quantifier(pattern, i)
        if quant is not None:
            i = quant[5]
        if _record_atom_quant(atom, quant):
            return True

    return False


def _compile_pattern_with_mode(pattern: str) -> tuple[re.Pattern[str], bool]:
    """Compile a case-insensitive regex, returning ``(compiled, is_literal)``."""
    if _has_catastrophic_regex(pattern):
        return re.compile(re.escape(pattern), re.IGNORECASE), True
    try:
        compiled = re.compile(pattern, re.IGNORECASE)
    except re.error:
        return re.compile(re.escape(pattern), re.IGNORECASE), True
    if compiled.search("") is not None:
        return re.compile(re.escape(pattern), re.IGNORECASE), True
    return compiled, False


def _validate_sandbox_ast(code: str) -> ast.Module:
    """Parse code and reject disallowed attributes and ``__builtins__`` mutation."""
    tree = ast.parse(code, filename="<long_context_repl>", mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and (
            node.attr.startswith("_") or node.attr in _DISALLOWED_ATTRS
        ):
            raise PermissionError(
                f"Access to attribute {node.attr!r} is not allowed in the read-only REPL"
            )
        if (
            isinstance(node, ast.Name)
            and node.id == "__builtins__"
            and isinstance(node.ctx, (ast.Store, ast.Del))
        ):
            raise PermissionError("Mutating '__builtins__' is not allowed in the read-only REPL")
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == "__builtins__"
            and isinstance(node.ctx, (ast.Store, ast.Del))
        ):
            raise PermissionError("Mutating '__builtins__' is not allowed in the read-only REPL")
        if isinstance(node, ast.alias) and node.asname == "__builtins__":
            raise PermissionError("Mutating '__builtins__' is not allowed in the read-only REPL")
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and node.name == "__builtins__"
        ):
            raise PermissionError("Mutating '__builtins__' is not allowed in the read-only REPL")
        if isinstance(node, ast.ExceptHandler) and node.name == "__builtins__":
            raise PermissionError("Mutating '__builtins__' is not allowed in the read-only REPL")
        if isinstance(node, ast.arg) and node.arg == "__builtins__":
            raise PermissionError("Mutating '__builtins__' is not allowed in the read-only REPL")
        if isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name == "__builtins__":
            raise PermissionError("Mutating '__builtins__' is not allowed in the read-only REPL")
        if isinstance(node, ast.MatchMapping) and node.rest == "__builtins__":
            raise PermissionError("Mutating '__builtins__' is not allowed in the read-only REPL")
    return tree


_REPL_WORKER_SCRIPT = r'''
import _strptime
import ast
import calendar
import collections
import collections.abc
import csv
import datetime
import decimal
import fractions
import functools
import io
import itertools
import json
import math
import operator
import os
import re
import statistics
import string
import sys
import time
import types

_BRACE_QUANT_RE = re.compile(r"\{(\d*)(?:,(\d*))?\}")
_INLINE_FLAG_RE = re.compile(r"\(\?([aiLmsux-]+)([:)])")
_NON_ASCII_BIT = 1 << 128
_ALL_CHAR_MASK = (1 << 129) - 1
_ESC_LITERALS = {"n": "\n", "r": "\r", "t": "\t", "f": "\f", "v": "\v"}


def _char_mask(ch):
    code = ord(ch)
    if code >= 128:
        return _NON_ASCII_BIT
    if "a" <= ch <= "z":
        return (1 << code) | (1 << (code - 32))
    if "A" <= ch <= "Z":
        return (1 << code) | (1 << (code + 32))
    return 1 << code


_SPACE_MASK = 0
for _ws_ch in " \t\n\r\f\v":
    _SPACE_MASK |= 1 << ord(_ws_ch)
_DIGIT_MASK = 0
for _d_code in range(ord("0"), ord("9") + 1):
    _DIGIT_MASK |= 1 << _d_code
_WORD_MASK = _DIGIT_MASK | (1 << ord("_")) | _NON_ASCII_BIT
for _a_code in range(ord("a"), ord("z") + 1):
    _WORD_MASK |= (1 << _a_code) | (1 << (_a_code - 32))
_DOT_MASK = _ALL_CHAR_MASK & ~(1 << ord("\n"))


def _esc_info(ch):
    if ch == "s":
        return (_SPACE_MASK, False, False)
    if ch == "d":
        return (_DIGIT_MASK, False, False)
    if ch == "w":
        return (_WORD_MASK, True, False)
    if ch == "S":
        return (_ALL_CHAR_MASK & ~_SPACE_MASK, True, True)
    if ch == "D":
        return (_ALL_CHAR_MASK & ~_DIGIT_MASK, True, True)
    if ch == "W":
        return (_ALL_CHAR_MASK & ~_WORD_MASK, True, True)
    return (_char_mask(_ESC_LITERALS.get(ch, ch)), False, False)


def _cls_info(atom):
    body = atom[1:-1] if atom.endswith("]") else atom[1:]
    negated = body.startswith("^")
    idx = 1 if negated else 0
    m = len(body)
    mask = 0
    prev_single = None
    while idx < m:
        ch = body[idx]
        if ch == "\\" and idx + 1 < m:
            esc = body[idx + 1]
            idx += 2
            em, _, _ = _esc_info(esc)
            mask |= em
            prev_single = ord(_ESC_LITERALS.get(esc, esc)) if esc not in "sSdDwW" else None
            continue
        if ch == "-" and prev_single is not None and idx + 1 < m:
            nxt_ch = body[idx + 1]
            if nxt_ch == "\\" and idx + 2 < m:
                end_esc = body[idx + 2]
                if end_esc not in "sSdDwW":
                    end_c = ord(_ESC_LITERALS.get(end_esc, end_esc))
                    idx += 3
                else:
                    mask |= _char_mask("-")
                    idx += 1
                    prev_single = None
                    continue
            else:
                end_c = ord(nxt_ch)
                idx += 2
            if prev_single <= end_c <= 127:
                for code in range(prev_single, end_c + 1):
                    mask |= _char_mask(chr(code))
            else:
                mask |= _NON_ASCII_BIT
            prev_single = None
            continue
        mask |= _char_mask(ch)
        prev_single = ord(ch) if ord(ch) < 128 else None
        idx += 1
    if negated:
        mask = _ALL_CHAR_MASK & ~mask
        return (mask, True, True)
    bits = mask.bit_count()
    return (mask, bits >= 32, bits >= 96)


def _atom_info(atom):
    if atom == ".":
        return (_DOT_MASK, True, True)
    if atom.startswith("\\") and len(atom) >= 2:
        return _esc_info(atom[1])
    if atom.startswith("["):
        return _cls_info(atom)
    return (_char_mask(atom[0]), False, False)


def _parse_quant(pattern, pos):
    n = len(pattern)
    if pos >= n:
        return None
    ch = pattern[pos]
    if ch == "*":
        nxt = pos + 1
        if nxt < n and pattern[nxt] in "?+":
            nxt += 1
        return (True, True, True, 0, None, nxt)
    if ch == "+":
        nxt = pos + 1
        if nxt < n and pattern[nxt] in "?+":
            nxt += 1
        return (True, True, True, 1, None, nxt)
    if ch == "?":
        nxt = pos + 1
        if nxt < n and pattern[nxt] in "?+":
            nxt += 1
        return (False, False, True, 0, 1, nxt)
    if ch == "{":
        m = _BRACE_QUANT_RE.match(pattern, pos)
        if m is None:
            return None
        low_s, high_s = m.group(1), m.group(2)
        has_comma = "," in m.group(0)
        if not low_s and not high_s:
            return None
        nxt = m.end()
        if nxt < n and pattern[nxt] in "?+":
            nxt += 1
        if not has_comma:
            cnt = int(low_s)
            return (cnt > 1, False, False, cnt, cnt, nxt)
        low_v = int(low_s) if low_s else 0
        if not high_s:
            return (True, True, True, low_v, None, nxt)
        high_v = int(high_s)
        return (high_v > 1, False, low_v != high_v, low_v, high_v, nxt)
    return None


def _is_catastrophic(pattern):
    n = len(pattern)
    if n > 512:
        return True
    stack = []
    var_q = 0
    at_start = True
    reachable = ()
    ws_sep = "none"
    ws_used = False
    multiline = False
    i = 0

    def _rec(atom, q):
        nonlocal var_q, at_start, reachable, ws_sep, ws_used
        mask, is_broad, is_super = _atom_info(atom)
        if stack:
            stack[-1]["gmask"] |= mask
        if q is None:
            reachable = tuple(m for m in reachable if m & mask)
            at_start = False
            ws_sep = "none"
            return False
        rep, unb, var, min_c, max_c, _nxt = q
        if min_c > 1000 or (max_c is not None and (max_c > 1000 or min_c > max_c)):
            return True
        if var:
            var_q += 1
            if var_q > 12:
                return True
            if max_c is not None and is_broad and (max_c - min_c) > 128:
                return True
        if stack:
            stack[-1]["hq"] = True
        if unb:
            if is_super:
                return True
            if at_start and mask != _DIGIT_MASK:
                return True
        if rep and var:
            if at_start and is_broad:
                return True
            if any(m & mask for m in reachable):
                if (
                    not at_start
                    and not ws_used
                    and ws_sep == "ws_opt"
                    and mask == _SPACE_MASK
                    and reachable == (_SPACE_MASK,)
                ):
                    ws_used = True
                    ws_sep = "done"
                else:
                    return True
            else:
                if not at_start and not ws_used and mask == _SPACE_MASK and unb:
                    ws_sep = "ws"
                else:
                    ws_sep = "none"
            if min_c >= 1:
                reachable = tuple(m for m in reachable if m & mask)
            if mask not in reachable:
                reachable = (*reachable, mask)
            if min_c >= 1:
                at_start = False
        elif min_c == 0:
            if ws_sep == "ws" and (mask & _SPACE_MASK) == 0:
                ws_sep = "ws_opt"
            elif ws_sep == "ws_opt":
                ws_sep = "none"
        else:
            reachable = tuple(m for m in reachable if m & mask)
            at_start = False
            ws_sep = "none"
        return False

    while i < n:
        ch = pattern[i]
        if ch == "\\":
            if i + 1 >= n:
                break
            nxt = pattern[i + 1]
            if nxt in "123456789":
                return True
            atom = pattern[i : i + 2]
            i += 2
            if nxt in "bBAZz":
                if nxt == "A":
                    at_start = False
                continue
            q = _parse_quant(pattern, i)
            if q is not None:
                i = q[5]
            if _rec(atom, q):
                return True
            continue
        if ch == "[":
            start = i
            i += 1
            if i < n and pattern[i] == "^":
                i += 1
            if i < n and pattern[i] == "]":
                i += 1
            while i < n and pattern[i] != "]":
                if pattern[i] == "\\" and i + 1 < n:
                    i += 2
                else:
                    i += 1
            if i < n:
                i += 1
            atom = pattern[start:i]
            q = _parse_quant(pattern, i)
            if q is not None:
                i = q[5]
            if _rec(atom, q):
                return True
            continue
        if ch == "(":
            look = False
            if pattern.startswith("(?P=", i):
                return True
            if pattern.startswith("(?#", i):
                end_c = pattern.find(")", i + 3)
                i = (end_c + 1) if end_c != -1 else n
                continue
            if pattern.startswith("(?P<", i):
                end_n = pattern.find(">", i + 4)
                i = (end_n + 1) if end_n != -1 else i + 4
            elif pattern.startswith(("(?<=", "(?<!"), i):
                look = True
                i += 4
            elif pattern.startswith(("(?=", "(?!"), i):
                look = True
                i += 3
            elif pattern.startswith(("(?:", "(?>"), i):
                i += 3
            else:
                fm = _INLINE_FLAG_RE.match(pattern, i)
                if fm is not None:
                    if "m" in fm.group(1).split("-", 1)[0]:
                        multiline = True
                    if fm.group(2) == ")":
                        i = fm.end()
                        continue
                    i = fm.end()
                elif pattern.startswith("(?", i):
                    i += 2
                else:
                    i += 1
            stack.append({
                "hq": False,
                "ha": False,
                "look": look,
                "gmask": 0,
                "entry": (at_start, reachable, ws_sep, ws_used),
                "exits": [],
            })
            continue
        if ch == ")":
            i += 1
            if not stack:
                continue
            fr = stack.pop()
            q = _parse_quant(pattern, i)
            g_opt = False
            g_rv = False
            if q is not None:
                rep, unb, var, min_c, max_c, i = q
                if min_c > 1000 or (max_c is not None and (max_c > 1000 or min_c > max_c)):
                    return True
                if var:
                    var_q += 1
                    if var_q > 12:
                        return True
                if rep and (fr["hq"] or fr["ha"] or fr["look"]):
                    return True
                if unb and fr["entry"][0]:
                    return True
                if rep and var:
                    g_rv = True
                    gmask = fr["gmask"]
                    if gmask and any(m & gmask for m in fr["entry"][1]):
                        return True
                if min_c == 0:
                    g_opt = True
                if stack:
                    stack[-1]["hq"] = True
            if fr["look"]:
                at_start, reachable, ws_sep, ws_used = fr["entry"]
            else:
                all_ex = [*fr["exits"], (at_start, reachable, ws_sep, ws_used)]
                if g_opt:
                    all_ex.append(fr["entry"])
                at_start = any(e[0] for e in all_ex)
                merged = []
                for e in all_ex:
                    for m in e[1]:
                        if m not in merged:
                            merged.append(m)
                if g_rv and fr["gmask"] and fr["gmask"] not in merged:
                    merged.append(fr["gmask"])
                reachable = tuple(merged)
                ws_used = any(e[3] for e in all_ex)
                ws_sep = all_ex[0][2] if len(all_ex) == 1 else "none"
            if stack:
                if fr["hq"]:
                    stack[-1]["hq"] = True
                if fr["ha"]:
                    stack[-1]["ha"] = True
                if fr["look"]:
                    stack[-1]["look"] = True
                stack[-1]["gmask"] |= fr["gmask"]
            continue
        if ch == "|":
            if stack:
                fr = stack[-1]
                fr["ha"] = True
                fr["exits"].append((at_start, reachable, ws_sep, ws_used))
                at_start, reachable, ws_sep, ws_used = fr["entry"]
            else:
                at_start = True
                reachable = ()
                ws_sep = "none"
                ws_used = False
            i += 1
            continue
        if ch in "^$":
            if ch == "^" and not multiline:
                at_start = False
            i += 1
            continue
        atom = ch
        i += 1
        q = _parse_quant(pattern, i)
        if q is not None:
            i = q[5]
        if _rec(atom, q):
            return True
    return False


def _compile_pat(pattern):
    if _is_catastrophic(pattern):
        return re.compile(re.escape(pattern), re.IGNORECASE), True
    try:
        comp = re.compile(pattern, re.IGNORECASE)
    except re.error:
        return re.compile(re.escape(pattern), re.IGNORECASE), True
    if comp.search("") is not None:
        return re.compile(re.escape(pattern), re.IGNORECASE), True
    return comp, False


def _apply_rlimits(cpu_seconds):
    if os.name != "posix":
        return
    try:
        import resource
    except ImportError:
        return

    def _set_limit(res, val):
        try:
            _soft, hard = resource.getrlimit(res)
            if hard != resource.RLIM_INFINITY:
                val = min(val, hard)
            resource.setrlimit(res, (val, val))
        except (OSError, ValueError):
            pass

    _set_limit(resource.RLIMIT_CPU, max(1, int(cpu_seconds)))
    if sys.platform.startswith("linux"):
        _set_limit(resource.RLIMIT_AS, 2 * 1024 * 1024 * 1024)
    _set_limit(resource.RLIMIT_FSIZE, 0)
    _set_limit(resource.RLIMIT_NOFILE, 32)


def _run():
    disallowed_attrs = frozenset({
        "tb_frame", "tb_next", "tb_lasti", "tb_lineno",
        "f_back", "f_globals", "f_builtins", "f_locals", "f_code", "f_trace",
        "gi_frame", "gi_code", "gi_yieldfrom",
        "cr_frame", "cr_code", "cr_await",
        "ag_frame", "ag_code", "ag_await",
        "format", "format_map",
    })

    def _validate_ast(src):
        tree = ast.parse(src, filename="<long_context_repl>", mode="exec")
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and (
                node.attr.startswith("_") or node.attr in disallowed_attrs
            ):
                raise PermissionError(
                    f"Access to attribute {node.attr!r} is not allowed in the read-only REPL"
                )
            if (
                isinstance(node, ast.Name)
                and node.id == "__builtins__"
                and isinstance(node.ctx, (ast.Store, ast.Del))
            ):
                raise PermissionError("Mutating '__builtins__' is not allowed in the read-only REPL")
            if (
                isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name)
                and node.value.id == "__builtins__"
                and isinstance(node.ctx, (ast.Store, ast.Del))
            ):
                raise PermissionError("Mutating '__builtins__' is not allowed in the read-only REPL")
            if isinstance(node, ast.alias) and node.asname == "__builtins__":
                raise PermissionError("Mutating '__builtins__' is not allowed in the read-only REPL")
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and node.name == "__builtins__"
            ):
                raise PermissionError("Mutating '__builtins__' is not allowed in the read-only REPL")
            if isinstance(node, ast.ExceptHandler) and node.name == "__builtins__":
                raise PermissionError("Mutating '__builtins__' is not allowed in the read-only REPL")
            if isinstance(node, ast.arg) and node.arg == "__builtins__":
                raise PermissionError("Mutating '__builtins__' is not allowed in the read-only REPL")
            if isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name == "__builtins__":
                raise PermissionError("Mutating '__builtins__' is not allowed in the read-only REPL")
            if isinstance(node, ast.MatchMapping) and node.rest == "__builtins__":
                raise PermissionError("Mutating '__builtins__' is not allowed in the read-only REPL")
        return tree

    class _ReadOnlyModuleProxy:
        __slots__ = ("_name", "_attrs")

        def __init__(self, mod_name, attrs):
            object.__setattr__(self, "_name", mod_name)
            object.__setattr__(self, "_attrs", types.MappingProxyType(dict(attrs)))

        def __getattribute__(self, name):
            mod_name = object.__getattribute__(self, "_name")
            if name == "__name__":
                return mod_name
            if name.startswith("_") or name in disallowed_attrs:
                raise AttributeError(
                    f"Access to attribute {name!r} on module {mod_name!r} is not allowed"
                )
            attrs = object.__getattribute__(self, "_attrs")
            if name not in attrs:
                raise AttributeError(f"module {mod_name!r} has no attribute {name!r}")
            return attrs[name]

        def __setattr__(self, name, value):
            mod_name = object.__getattribute__(self, "_name")
            raise TypeError(f"module {mod_name!r} is read-only in the sandbox")

        def __delattr__(self, name):
            mod_name = object.__getattribute__(self, "_name")
            raise TypeError(f"module {mod_name!r} is read-only in the sandbox")

        def __dir__(self):
            return sorted(object.__getattribute__(self, "_attrs"))

        def __repr__(self):
            return f"<read-only module {object.__getattribute__(self, '_name')!r}>"

    class _StrptimeBridge:
        __slots__ = ("_fn",)

        def __init__(self, fn):
            object.__setattr__(self, "_fn", fn)

        def __getattribute__(self, name):
            if name == "_strptime_datetime":
                return object.__getattribute__(self, "_fn")
            raise AttributeError(f"module '_strptime' has no attribute {name!r}")

        def __setattr__(self, name, value):
            raise TypeError("module '_strptime' is read-only in the sandbox")

        def __delattr__(self, name):
            raise TypeError("module '_strptime' is read-only in the sandbox")

        def __dir__(self):
            return []

        def __repr__(self):
            return "<read-only module '_strptime'>"

    class _ReadOnlyBuiltins:
        __slots__ = ("_map",)

        def __init__(self, mapping):
            object.__setattr__(self, "_map", types.MappingProxyType(dict(mapping)))

        def __getitem__(self, key):
            return object.__getattribute__(self, "_map")[key]

        def __contains__(self, key):
            return key in object.__getattribute__(self, "_map")

        def __iter__(self):
            return iter(object.__getattribute__(self, "_map"))

        def __len__(self):
            return len(object.__getattribute__(self, "_map"))

        def __getattribute__(self, name):
            if name == "__import__":
                return object.__getattribute__(self, "_map")["__import__"]
            if name in ("get", "keys", "values", "items"):
                return getattr(object.__getattribute__(self, "_map"), name)
            raise AttributeError(f"builtins object has no attribute {name!r}")

        def __setattr__(self, name, value):
            raise TypeError("builtins are read-only in the sandbox")

        def __delattr__(self, name):
            raise TypeError("builtins are read-only in the sandbox")

        def __setitem__(self, name, value):
            raise TypeError("builtins are read-only in the sandbox")

        def __delitem__(self, name):
            raise TypeError("builtins are read-only in the sandbox")

        def __repr__(self):
            return "<read-only builtins>"

    class _TypeSentinel:
        __slots__ = ()

        def __repr__(self):
            return "<class 'type'>"

    type_sentinel = _TypeSentinel()

    def _make_proxy(mod, *, include=None, exclude=(), extras=None):
        excluded = set(exclude)
        included = set(include) if include is not None else None
        attrs = {
            k: v
            for k, v in vars(mod).items()
            if not k.startswith("_")
            and (included is None or k in included)
            and k not in excluded
            and k not in disallowed_attrs
            and not isinstance(v, types.ModuleType)
        }
        if extras:
            attrs.update(extras)
        return _ReadOnlyModuleProxy(mod.__name__, attrs)

    ctx_path = sys.argv[1]
    max_out_chars = int(sys.argv[2])
    cpu_seconds = int(sys.argv[3])

    with open(ctx_path, "r", encoding="utf-8", errors="replace", newline="") as fh:
        context_text = fh.read()
    code = sys.stdin.read()

    _apply_rlimits(cpu_seconds)

    buf = io.StringIO()
    written_chars = 0
    dropped_chars = 0

    def _append_out(text):
        nonlocal written_chars, dropped_chars
        remaining = max_out_chars - written_chars
        if remaining > 0:
            chunk = text[:remaining]
            buf.write(chunk)
            written_chars += len(chunk)
            dropped_chars += len(text) - len(chunk)
        else:
            dropped_chars += len(text)

    def _sandbox_print(*args, sep=" ", end="\n", file=None, flush=False):
        del flush
        if file is not None:
            raise ValueError("Custom file targets are not allowed in the read-only REPL")
        sep_str = " " if sep is None else sep
        end_str = "\n" if end is None else end
        _append_out(sep_str.join(str(a) for a in args) + end_str)

    def _search_helper(pattern, window=200, max_hits=25, max_search_sec=2.0):
        if not pattern:
            return []
        win = max(0, int(window))
        limit = max(1, int(max_hits))
        comp, is_lit = _compile_pat(pattern)
        text_len = len(context_text)

        def _lit_search():
            lit_comp = comp if is_lit else re.compile(re.escape(pattern), re.IGNORECASE)
            out_hits = []
            for idx_m, mm in enumerate(lit_comp.finditer(context_text)):
                if idx_m >= limit:
                    break
                lo = max(0, mm.start() - win)
                hi = min(text_len, mm.end() + win)
                out_hits.append(f"@{mm.start()}: {context_text[lo:hi]}")
            return out_hits

        if is_lit:
            return _lit_search()

        deadline = time.monotonic() + max(0.0, float(max_search_sec))
        hits = []
        chunk_sz = 4096
        stride = chunk_sz - 512
        chunk_start = 0
        last_end = 0
        timed_out = False
        while chunk_start < text_len and len(hits) < limit:
            if time.monotonic() > deadline:
                timed_out = True
                break
            chunk_end = min(text_len, chunk_start + chunk_sz)
            is_last = chunk_end >= text_len
            commit_limit = text_len if is_last else (chunk_start + stride)
            search_pos = max(chunk_start, last_end)
            if search_pos < chunk_end:
                for mm in comp.finditer(context_text, search_pos, chunk_end):
                    if time.monotonic() > deadline:
                        timed_out = True
                        break
                    start_i = mm.start()
                    end_i = mm.end()
                    if not is_last and start_i >= commit_limit:
                        break
                    if not is_last and end_i == chunk_end:
                        mm2 = comp.match(context_text, start_i, min(text_len, chunk_end + 2))
                        if mm2 is None:
                            continue
                        end_i = mm2.end()
                    lo = max(0, start_i - win)
                    hi = min(text_len, end_i + win)
                    hits.append(f"@{start_i}: {context_text[lo:hi]}")
                    last_end = max(last_end, end_i)
                    if len(hits) >= limit:
                        break
            if timed_out or is_last:
                break
            chunk_start += stride
        if timed_out:
            return _lit_search()
        return hits

    abc_proxy = _make_proxy(collections.abc)
    strptime_bridge = _StrptimeBridge(_strptime._strptime_datetime)
    safe_modules = {
        "re": _make_proxy(re),
        "collections": _make_proxy(collections, extras={"abc": abc_proxy}),
        "json": _make_proxy(json),
        "math": _make_proxy(math),
        "string": _make_proxy(string, exclude=("Formatter", "Template")),
        "itertools": _make_proxy(itertools),
        "functools": _make_proxy(
            functools,
            include=("cache", "cmp_to_key", "lru_cache", "partial", "reduce", "total_ordering"),
        ),
        "operator": _make_proxy(operator, exclude=("attrgetter", "methodcaller")),
        "datetime": _make_proxy(datetime, exclude=("datetime_CAPI",)),
        "calendar": _make_proxy(
            calendar,
            include=(
                "Calendar",
                "TextCalendar",
                "MONDAY",
                "TUESDAY",
                "WEDNESDAY",
                "THURSDAY",
                "FRIDAY",
                "SATURDAY",
                "SUNDAY",
                "day_abbr",
                "day_name",
                "isleap",
                "leapdays",
                "month_abbr",
                "month_name",
                "monthcalendar",
                "monthrange",
                "weekday",
            ),
        ),
        "time": _make_proxy(
            time,
            include=(
                "gmtime",
                "localtime",
                "mktime",
                "monotonic",
                "strftime",
                "strptime",
                "struct_time",
                "time",
            ),
        ),
        "decimal": _make_proxy(decimal),
        "fractions": _make_proxy(fractions),
        "statistics": _make_proxy(statistics),
        "csv": _make_proxy(csv),
    }

    def _safe_import(name, globals_=None, locals_=None, fromlist=(), level=0):
        del globals_, locals_
        if level != 0:
            raise ImportError("Relative imports are not allowed in the read-only REPL")
        if fromlist:
            for item in fromlist:
                if not isinstance(item, str) or item.startswith("_") or item in disallowed_attrs:
                    raise ImportError(
                        f"Importing attribute {item!r} from {name!r} is not allowed"
                    )
        if name == "_strptime":
            if fromlist:
                raise ImportError("Importing attributes from '_strptime' is not allowed")
            return strptime_bridge
        if name == "collections.abc":
            return abc_proxy if fromlist else safe_modules["collections"]
        if name in safe_modules:
            return safe_modules[name]
        raise ImportError(f"Module {name!r} is not allowed in the read-only REPL")

    def _safe_getattr(obj, name, *default):
        if not isinstance(name, str):
            raise TypeError("attribute name must be string")
        raw_name = str.__str__(name)
        if raw_name.startswith("_") or raw_name in disallowed_attrs:
            raise AttributeError(
                f"Access to attribute {raw_name!r} is not allowed in the read-only REPL"
            )
        if len(default) > 1:
            raise TypeError(f"getattr expected at most 3 arguments, got {2 + len(default)}")
        return getattr(obj, raw_name, *default)

    def _safe_hasattr(obj, name):
        if not isinstance(name, str):
            raise TypeError("attribute name must be string")
        raw_name = str.__str__(name)
        if raw_name.startswith("_") or raw_name in disallowed_attrs:
            return False
        return hasattr(obj, raw_name)

    def _safe_type(obj):
        if obj is _safe_type or obj is type_sentinel:
            return type_sentinel
        t = type(obj)
        if issubclass(t, type):
            return type_sentinel
        return t

    def _normalize_classinfo(info):
        if info is _safe_type or info is type_sentinel:
            return type
        if isinstance(info, tuple):
            return tuple(_normalize_classinfo(item) for item in info)
        return info

    def _safe_isinstance(obj, classinfo):
        return isinstance(obj, _normalize_classinfo(classinfo))

    def _safe_issubclass(cls, classinfo):
        return issubclass(_normalize_classinfo(cls), _normalize_classinfo(classinfo))

    builtins_env = _ReadOnlyBuiltins({
        "__import__": _safe_import,
        "ArithmeticError": ArithmeticError,
        "AttributeError": AttributeError,
        "Exception": Exception,
        "IndexError": IndexError,
        "KeyError": KeyError,
        "LookupError": LookupError,
        "PermissionError": PermissionError,
        "RuntimeError": RuntimeError,
        "StopIteration": StopIteration,
        "TypeError": TypeError,
        "ValueError": ValueError,
        "ZeroDivisionError": ZeroDivisionError,
        "abs": abs,
        "all": all,
        "any": any,
        "ascii": ascii,
        "bin": bin,
        "bool": bool,
        "bytes": bytes,
        "chr": chr,
        "complex": complex,
        "dict": dict,
        "divmod": divmod,
        "enumerate": enumerate,
        "filter": filter,
        "float": float,
        "format": format,
        "frozenset": frozenset,
        "getattr": _safe_getattr,
        "hasattr": _safe_hasattr,
        "hash": hash,
        "hex": hex,
        "int": int,
        "isinstance": _safe_isinstance,
        "issubclass": _safe_issubclass,
        "iter": iter,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "next": next,
        "oct": oct,
        "ord": ord,
        "pow": pow,
        "print": _sandbox_print,
        "range": range,
        "repr": repr,
        "reversed": reversed,
        "round": round,
        "set": set,
        "slice": slice,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "type": _safe_type,
        "zip": zip,
    })

    env = {
        "__builtins__": builtins_env,
        "CONTEXT": context_text,
        "search": _search_helper,
        "re": safe_modules["re"],
        "collections": safe_modules["collections"],
        "Counter": collections.Counter,
        "json": safe_modules["json"],
        "math": safe_modules["math"],
    }

    real_stdout = sys.stdout
    real_stderr = sys.stderr
    error_str = ""
    try:
        tree = _validate_ast(code)
        compiled = compile(tree, "<long_context_repl>", "exec")
        sys.stdout = io.StringIO()
        sys.stderr = io.StringIO()
        exec(compiled, env, env)
    except Exception as exc:
        error_str = f"ERROR: {type(exc).__name__}: {exc}"
    finally:
        sys.stdout = real_stdout
        sys.stderr = real_stderr
        real_stdout.write(
            json.dumps({"out": buf.getvalue(), "dropped": dropped_chars, "error": error_str})
            + "\n"
        )
        real_stdout.flush()


_run()
'''.strip()


def _kill_process_group(proc: subprocess.Popen[str]) -> None:
    """Force-terminate the child process and its entire POSIX process group."""
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
            return
        except ProcessLookupError:
            return
        except PermissionError:
            pass
    try:
        proc.kill()
    except OSError:
        pass


def exec_sandboxed_python(
    code: str,
    context_text: str,
    timeout_sec: float = 10,
    max_out_chars: int = 4000,
) -> str:
    """Execute read-only Python over ``CONTEXT`` inside an isolated child subprocess.

    Runs ``python -I`` in a temporary directory with a stripped environment, a temporary
    read-only context file (avoiding argv size limits on multi-megabyte contexts), POSIX
    resource caps, AST attribute/builtins validation, fresh read-only module proxies, and
    hard process-group ``SIGKILL`` on timeout so C-level hangs cannot block or leak workers.
    """
    if timeout_sec <= 0:
        raise ValueError("timeout_sec must be > 0")
    if max_out_chars < 1:
        raise ValueError("max_out_chars must be >= 1")

    try:
        tree = _validate_sandbox_ast(code)
        compile(tree, "<long_context_repl>", "exec")
    except Exception as exc:  # noqa: BLE001
        return f"ERROR: {type(exc).__name__}: {exc}"

    cpu_seconds = max(1, math.ceil(timeout_sec) + 1)
    clean_env: dict[str, str] = {
        "PATH": "",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if os.name == "nt" and "SYSTEMROOT" in os.environ:
        clean_env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]

    with tempfile.TemporaryDirectory(prefix="actuator-longctx-") as tmpdir:
        ctx_path = os.path.join(tmpdir, "context.txt")
        with open(ctx_path, "w", encoding="utf-8", errors="replace", newline="") as fh:
            fh.write(context_text)
        try:
            os.chmod(ctx_path, 0o400)
        except OSError:
            pass

        try:
            try:
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-I",
                        "-c",
                        _REPL_WORKER_SCRIPT,
                        ctx_path,
                        str(max_out_chars),
                        str(cpu_seconds),
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    cwd=tmpdir,
                    env=clean_env,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    start_new_session=(os.name == "posix"),
                )
            except OSError as exc:
                return f"ERROR: RuntimeError: REPL launch failed: {exc}"

            with proc:
                try:
                    stdout, stderr = proc.communicate(input=code, timeout=timeout_sec)
                except subprocess.TimeoutExpired:
                    _kill_process_group(proc)
                    try:
                        proc.communicate(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        _kill_process_group(proc)
                        proc.wait(timeout=2.0)
                    return f"ERROR: TimeoutError: REPL exceeded {timeout_sec}s"
                finally:
                    if proc.poll() is None:
                        _kill_process_group(proc)
                        try:
                            proc.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            pass
                returncode = proc.returncode
        finally:
            try:
                os.chmod(ctx_path, 0o600)
            except OSError:
                pass

    out = ""
    dropped = 0
    error_line = ""
    raw_stdout = (stdout or "").strip()
    payload: Any = None
    if raw_stdout:
        try:
            payload = json.loads(raw_stdout.splitlines()[-1])
        except ValueError:
            payload = None

    if isinstance(payload, dict):
        out = str(payload.get("out") or "")
        dropped = int(payload.get("dropped") or 0)
        error_line = str(payload.get("error") or "")
    else:
        sigxcpu = getattr(signal, "SIGXCPU", None)
        if os.name == "posix" and sigxcpu is not None and returncode == -sigxcpu:
            error_line = f"ERROR: TimeoutError: REPL exceeded {timeout_sec}s"
        elif returncode is not None and returncode < 0:
            error_line = f"ERROR: RuntimeError: REPL process terminated by signal {-returncode}"
        else:
            err_lines = [line.strip() for line in (stderr or "").splitlines() if line.strip()]
            detail = err_lines[-1] if err_lines else "REPL produced no output"
            error_line = f"ERROR: RuntimeError: {detail}"

    if error_line:
        if out and not out.endswith("\n"):
            out = f"{out}\n{error_line}"
        else:
            out = f"{out}{error_line}"

    if dropped > 0:
        out = out.rstrip("\n") + f"\n...(truncated {dropped} chars)"
    elif len(out) > max_out_chars:
        extra = len(out) - max_out_chars
        out = out[:max_out_chars] + f"\n...(truncated {extra} chars)"

    return out.strip() or "(no stdout; remember to print() what you inspect)"


def archive_search(
    context_text: str,
    query: str,
    window: int = 200,
    max_hits: int = 25,
    max_out_chars: int = 3800,
    max_search_sec: float = _DEFAULT_MAX_SEARCH_SEC,
) -> str:
    """Search ``context_text`` with regex (or literal fallback) and return centered snippets.

    Enforces static ReDoS filtering plus bounded-chunk scanning with a hard wall-clock
    deadline (``max_search_sec``), falling back to case-insensitive literal substring
    search if the pattern is unsafe, invalid, or exceeds the deadline.
    """
    q = query.strip()
    if not q:
        return f"[archive_search query={q!r} total_matches=0 showing=0]\nEmpty query."

    win = max(0, int(window))
    limit = max(1, int(max_hits))
    cap = max(1, int(max_out_chars))
    text_len = len(context_text)

    comp, is_literal = _compile_pattern_with_mode(q)

    def _run_literal_scan() -> tuple[collections.deque[str], int]:
        lit_comp = comp if is_literal else re.compile(re.escape(q), re.IGNORECASE)
        lit_hits: collections.deque[str] = collections.deque(maxlen=limit)
        lit_total = 0
        for mm in lit_comp.finditer(context_text):
            lit_total += 1
            lo = max(0, mm.start() - win)
            hi = min(text_len, mm.end() + win)
            lit_hits.append(f"[@{mm.start()}] {context_text[lo:hi]}")
        return lit_hits, lit_total

    if is_literal:
        hits, total = _run_literal_scan()
    else:
        deadline = time.monotonic() + max(0.0, float(max_search_sec))
        hits = collections.deque(maxlen=limit)
        total = 0
        stride = _SEARCH_CHUNK_CHARS - _SEARCH_CHUNK_OVERLAP
        chunk_start = 0
        last_end = 0
        timed_out = False

        while chunk_start < text_len:
            if time.monotonic() > deadline:
                timed_out = True
                break
            chunk_end = min(text_len, chunk_start + _SEARCH_CHUNK_CHARS)
            is_last = chunk_end >= text_len
            commit_limit = text_len if is_last else (chunk_start + stride)
            search_pos = max(chunk_start, last_end)
            if search_pos < chunk_end:
                for mm in comp.finditer(context_text, search_pos, chunk_end):
                    if time.monotonic() > deadline:
                        timed_out = True
                        break
                    start_i = mm.start()
                    end_i = mm.end()
                    if not is_last and start_i >= commit_limit:
                        break
                    if not is_last and end_i == chunk_end:
                        mm2 = comp.match(context_text, start_i, min(text_len, chunk_end + 2))
                        if mm2 is None:
                            continue
                        end_i = mm2.end()
                    total += 1
                    lo = max(0, start_i - win)
                    hi = min(text_len, end_i + win)
                    hits.append(f"[@{start_i}] {context_text[lo:hi]}")
                    last_end = max(last_end, end_i)
            if timed_out or is_last:
                break
            chunk_start += stride

        if timed_out:
            hits, total = _run_literal_scan()

    joined = "\n".join(hits)
    if len(joined) > cap:
        joined = "...(truncated)\n" + joined[-cap:]
    body = joined or "No matches."
    return f"[archive_search query={q!r} total_matches={total} showing={len(hits)}]\n{body}"


# ---------------------------------------------------------------------------
# Adaptive OpenAI-Compatible Client
# ---------------------------------------------------------------------------


def _completions_url(base_url: str) -> str:
    stripped = base_url.strip().rstrip("/")
    if stripped.endswith("/chat/completions"):
        return stripped
    if stripped.endswith("/v1"):
        return f"{stripped}/chat/completions"
    return f"{stripped}/v1/chat/completions"


def _strip_thinking(content: str) -> str:
    """Strip ``<think>...</think>`` blocks, prompt-opened ``...</think>``, or unclosed ``<think>``."""
    if not content:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", content)
    close_matches = list(_THINK_CLOSE_RE.finditer(cleaned))
    if close_matches:
        cleaned = cleaned[close_matches[-1].end() :]
    if _THINK_OPEN_RE.search(cleaned):
        return ""
    return cleaned.strip()


def _extract_inline_thinking(content: str) -> str | None:
    """Extract inline ``<think>...</think>``, prompt-opened ``...</think>``, or unclosed ``<think>``."""
    if not content:
        return None
    segments: list[str] = []
    for match in _THINK_BLOCK_RE.finditer(content):
        inner = match.group(1).strip()
        if inner:
            segments.append(inner)
    remainder = _THINK_BLOCK_RE.sub("", content)
    close_matches = list(_THINK_CLOSE_RE.finditer(remainder))
    if close_matches:
        prefix = remainder[: close_matches[-1].start()].strip()
        if prefix:
            segments.append(prefix)
        remainder = remainder[close_matches[-1].end() :]
    open_match = _THINK_OPEN_RE.search(remainder)
    if open_match is not None:
        tail = remainder[open_match.end() :].strip()
        if tail:
            segments.append(tail)
    joined = "\n\n".join(segments).strip()
    return joined or None


def _extract_structured_thinking(raw_content: Any) -> str | None:
    """Extract reasoning text from structured content-part lists (e.g. ``type='thinking'``)."""
    if not isinstance(raw_content, list):
        return None
    parts: list[str] = []
    for item in raw_content:
        if not isinstance(item, dict):
            continue
        if item.get("type") in ("thinking", "reasoning"):
            text = item.get("thinking") or item.get("reasoning") or item.get("text")
            if isinstance(text, str) and text.strip():
                parts.append(text.strip())
    joined = "\n\n".join(parts).strip()
    return joined or None


def _extract_message_reasoning(msg: dict[str, Any], raw_content: str) -> tuple[str | None, bool]:
    """Return ``(reasoning_text, separate_field)`` from a chat completion message object."""
    for field_name in ("reasoning_content", "reasoning"):
        raw_field = msg.get(field_name)
        if raw_field is not None:
            extracted = _extract_message_content(raw_field).strip()
            if extracted:
                return extracted, True
    structured = _extract_structured_thinking(msg.get("content"))
    if structured:
        return structured, True
    inline = _extract_inline_thinking(raw_content)
    if inline:
        return inline, False
    return None, False


def _assistant_history_message(turn: _CompletionTurn) -> dict[str, Any]:
    """Build an assistant message dict preserving multi-turn reasoning continuity."""
    if turn.separate_reasoning and turn.reasoning_content:
        return {
            "role": "assistant",
            "content": turn.content,
            "reasoning_content": turn.reasoning_content,
        }
    if turn.reasoning_content:
        return {"role": "assistant", "content": turn.raw_content.strip()}
    return {"role": "assistant", "content": turn.content}


def _extract_message_content(raw_content: Any) -> str:
    """Extract text from OpenAI string or structured content-part lists."""
    if raw_content is None:
        return ""
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts: list[str] = []
        for item in raw_content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                part_type = item.get("type")
                if part_type in (None, "text", "output_text"):
                    text = item.get("text")
                    if isinstance(text, str):
                        parts.append(text)
        return "".join(parts)
    return str(raw_content)


def _read_http_error(exc: urllib.error.HTTPError) -> str:
    try:
        return exc.read().decode("utf-8", errors="replace")[:1000]
    finally:
        exc.close()


def _retry_delay_sec(attempt: int, retry_after_header: str | None = None) -> float:
    if retry_after_header is not None:
        try:
            parsed = float(retry_after_header.strip())
            if math.isfinite(parsed) and parsed >= 0.0:
                return min(parsed, _MAX_RETRY_DELAY_SEC)
        except ValueError:
            pass
    return min(float(1 << attempt), _MAX_RETRY_DELAY_SEC)


def _first_group(match: re.Match[str], *indices: int) -> str:
    for idx in indices:
        val = match.group(idx)
        if val is not None:
            return val
    return ""


def _func_call_parts(match: re.Match[str]) -> tuple[str, str, str]:
    """Return the name, attribute text and body of a ``_FUNC_BODY_RE`` or ``_FUNC_SELF_RE`` match."""
    groups = match.groupdict()
    return _first_group(match, 2, 3, 4, 5, 6), groups["attrs"] or "", groups.get("body") or ""


def _clean_extracted_code(raw: str) -> str:
    """Normalize extracted Python code without breaking internal indentation."""
    trimmed = raw.strip("\r\n")
    outer_fence = _OUTER_PY_FENCE_RE.match(trimmed)
    if outer_fence is not None:
        trimmed = outer_fence.group(1).strip("\r\n")
    return textwrap.dedent(trimmed).strip()


def _parse_xml_function_call(
    func_name: str,
    attrs_str: str,
    inner_body: str,
    *,
    allow_search: bool,
) -> tuple[Literal["python", "search"], str] | None:
    fname = func_name.strip().lower()
    params: dict[str, str] = {}
    for attr_m in _ATTR_KV_RE.finditer(attrs_str):
        key = attr_m.group(1).strip().lower()
        val = attr_m.group(2) if attr_m.group(2) is not None else (attr_m.group(3) or "")
        params[key] = val

    param_matches = list(_PARAM_RE.finditer(inner_body))
    has_param_tag = "<parameter" in inner_body.lower()
    if param_matches:
        for pm in param_matches:
            pkey = _first_group(pm, 1, 2, 3, 4, 5).strip().lower()
            params[pkey] = pm.group(6)
    elif has_param_tag:
        unclosed = _PARAM_UNCLOSED_RE.search(inner_body)
        if unclosed is not None:
            pkey = _first_group(unclosed, 1, 2, 3, 4, 5).strip().lower()
            params[pkey] = unclosed.group(6)

    if fname in _PYTHON_TOOL_NAMES:
        raw_code = next((params[k] for k in _PYTHON_PARAM_NAMES if k in params), None)
        if raw_code is None and not has_param_tag and inner_body.strip():
            raw_code = inner_body
        if raw_code is not None:
            cleaned = _clean_extracted_code(raw_code)
            if cleaned:
                return ("python", cleaned)
        return None

    if allow_search and fname in _SEARCH_TOOL_NAMES:
        raw_query = next((params[k] for k in _SEARCH_PARAM_NAMES if k in params), None)
        if raw_query is None and not has_param_tag and inner_body.strip():
            raw_query = inner_body
        if raw_query is not None:
            cleaned_q = raw_query.strip()
            if cleaned_q:
                return ("search", cleaned_q)
        return None

    return None


def _parse_json_tool_call(
    body: str,
    *,
    allow_search: bool,
) -> tuple[Literal["python", "search"], str] | None:
    stripped = body.strip()
    if not stripped.startswith("{"):
        return None
    try:
        obj = json.loads(stripped)
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    raw_name = obj.get("name") or obj.get("function")
    if isinstance(raw_name, dict):
        args_obj: Any = (
            raw_name.get("arguments") or raw_name.get("parameters") or raw_name.get("args")
        )
        raw_name = raw_name.get("name")
    else:
        args_obj = obj.get("arguments")
        if args_obj is None:
            args_obj = obj.get("parameters")
        if args_obj is None:
            args_obj = obj.get("args")
    if not isinstance(raw_name, str) or not raw_name.strip():
        return None
    fname = raw_name.strip().lower()
    if isinstance(args_obj, str):
        try:
            args_obj = json.loads(args_obj)
        except ValueError:
            args_obj = {"code": args_obj} if fname in _PYTHON_TOOL_NAMES else {"query": args_obj}
    if not isinstance(args_obj, dict):
        args_obj = {}
    lower_args = {str(k).strip().lower(): v for k, v in args_obj.items()}

    if fname in _PYTHON_TOOL_NAMES:
        for key in _PYTHON_PARAM_NAMES:
            val = lower_args.get(key)
            if isinstance(val, str):
                cleaned = _clean_extracted_code(val)
                if cleaned:
                    return ("python", cleaned)
        return None

    if allow_search and fname in _SEARCH_TOOL_NAMES:
        for key in _SEARCH_PARAM_NAMES:
            val = lower_args.get(key)
            if isinstance(val, str) and val.strip():
                return ("search", val.strip())
        return None

    return None


def _parse_tool_call_body(
    body: str,
    *,
    allow_search: bool,
) -> list[tuple[Literal["python", "search"], str]]:
    """Parse one ``<tool_call>...</tool_call>`` block into executable tool actions."""
    found: list[tuple[int, Literal["python", "search"], str]] = []
    used_spans: list[tuple[int, int]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(start < u_end and end > u_start for u_start, u_end in used_spans)

    for m in _FUNC_BODY_RE.finditer(body):
        used_spans.append(m.span())
        parsed = _parse_xml_function_call(*_func_call_parts(m), allow_search=allow_search)
        if parsed is not None:
            found.append((m.start(), parsed[0], parsed[1]))

    for m in _FUNC_SELF_RE.finditer(body):
        if _overlaps(*m.span()):
            continue
        used_spans.append(m.span())
        parsed = _parse_xml_function_call(*_func_call_parts(m), allow_search=allow_search)
        if parsed is not None:
            found.append((m.start(), parsed[0], parsed[1]))

    if found or used_spans:
        found.sort(key=lambda item: item[0])
        return [(kind, payload) for _, kind, payload in found]

    json_parsed = _parse_json_tool_call(body, allow_search=allow_search)
    if json_parsed is not None:
        return [json_parsed]

    for m_py in _PY_BLOCK_RE.finditer(body):
        raw_code = m_py.group(1) if m_py.group(1) is not None else (m_py.group(2) or "")
        cleaned = _clean_extracted_code(raw_code)
        if cleaned:
            found.append((m_py.start(), "python", cleaned))
            used_spans.append(m_py.span())

    if allow_search:
        for m_search in _SEARCH_RE.finditer(body):
            if _overlaps(*m_search.span()):
                continue
            query = _first_group(m_search, 1, 2).strip()
            if query:
                found.append((m_search.start(), "search", query))

    found.sort(key=lambda item: item[0])
    return [(kind, payload) for _, kind, payload in found]


def _extract_tool_calls(
    text: str,
    *,
    allow_search: bool = True,
    allow_bare_fence: bool = True,
) -> list[tuple[Literal["python", "search"], str]]:
    """Extract executable Python and archive_search calls in left-to-right outer-block order."""
    if not text:
        return []

    py_re = _PY_BLOCK_RE if allow_bare_fence else _STRICT_PY_BLOCK_RE
    candidates: list[tuple[int, int, int, str, re.Match[str]]] = []

    for m_tc in _TOOL_CALL_BLOCK_RE.finditer(text):
        candidates.append((m_tc.start(), -m_tc.end(), 0, "tool_call", m_tc))
    for m_py in py_re.finditer(text):
        candidates.append((m_py.start(), -m_py.end(), 1, "python", m_py))
    for m_fn in _FUNC_BODY_RE.finditer(text):
        candidates.append((m_fn.start(), -m_fn.end(), 2, "func_body", m_fn))
    for m_fn_self in _FUNC_SELF_RE.finditer(text):
        candidates.append((m_fn_self.start(), -m_fn_self.end(), 3, "func_self", m_fn_self))
    if allow_search:
        for m_search in _SEARCH_RE.finditer(text):
            candidates.append((m_search.start(), -m_search.end(), 4, "search", m_search))

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))

    results: list[tuple[Literal["python", "search"], str]] = []
    cursor = 0
    for start, neg_end, _prio, block_kind, match in candidates:
        end = -neg_end
        if start < cursor:
            continue
        cursor = end
        if block_kind == "tool_call":
            results.extend(_parse_tool_call_body(match.group(1), allow_search=allow_search))
        elif block_kind == "python":
            raw_code = (
                match.group(1) if match.group(1) is not None else (match.group(2) or "")
            )
            cleaned = _clean_extracted_code(raw_code)
            if cleaned:
                results.append(("python", cleaned))
        elif block_kind in ("func_body", "func_self"):
            parsed = _parse_xml_function_call(*_func_call_parts(match), allow_search=allow_search)
            if parsed is not None:
                results.append(parsed)
        elif block_kind == "search":
            query = _first_group(match, 1, 2).strip()
            if query:
                results.append(("search", query))

    return results


def _has_raw_tool_markup(text: str) -> bool:
    """Return True if ``text`` contains raw tool-call, Python-block, or search markup."""
    return bool(text and _RAW_TOOL_MARKUP_RE.search(text))


def _extract_final_tag(text: str) -> str | None:
    """Return the last ``<final>...</final>`` inner text when present."""
    matches = list(_FINAL_RE.finditer(text))
    if not matches:
        return None
    return matches[-1].group(1).strip()


def _strip_raw_tool_markup(text: str) -> str:
    """Remove tool-call and code-block markup so raw calls never leak as a final answer."""
    cleaned = _TOOL_CALL_BLOCK_RE.sub("", text)
    cleaned = _FUNCTION_WRAPPER_BLOCK_RE.sub("", cleaned)
    cleaned = _STRICT_PY_BLOCK_RE.sub("", cleaned)
    cleaned = _FUNC_BODY_RE.sub("", cleaned)
    cleaned = _FUNC_SELF_RE.sub("", cleaned)
    cleaned = _ANY_SEARCH_TAG_RE.sub("", cleaned)
    cleaned = _SELF_CLOSING_TOOL_RE.sub("", cleaned)
    unclosed = _UNCLOSED_TOOL_MARKUP_RE.search(cleaned)
    if unclosed is not None:
        cleaned = cleaned[: unclosed.start()]
    cleaned = _STRAY_CLOSING_TOOL_RE.sub("", cleaned)
    return cleaned.strip()


def _extract_synthesis_answer(reply: str) -> str:
    """Extract the clean final answer from the post-limit synthesis turn."""
    final_val = _extract_final_tag(reply)
    if final_val is not None:
        return _strip_raw_tool_markup(final_val)
    return _strip_raw_tool_markup(reply)


# A hybrid answer is an abstention when it holds a published decline phrase: "unanswerable"
# (Self-Route, arXiv 2407.16833 section 4.2, which sends only the queries a model declares
# unanswerable to a full-context read), CRAG's missing answers "I don't know", "I'm sorry I can't
# find" and the empty response (arXiv 2406.04744 section 4.1), and "not found", the decline word of
# the long-context needle probes whose scorers count it as an abstention by substring.
_DECLINE_PHRASES = (
    "unanswerable",
    "not found",
    "i don't know",
    "i don\u2019t know",
    "i'm sorry i can't find",
    "i\u2019m sorry i can\u2019t find",
)
_QUOTE_RE = re.compile(r"<quote>(.*?)</quote>", re.DOTALL | re.IGNORECASE)
_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)


def _squad_normalize(text: str) -> str:
    """The SQuAD v2.0 evaluation script's ``normalize_answer``.

    Lower-case, drop ASCII punctuation, drop the articles a/an/the, collapse whitespace.
    """
    return " ".join(_ARTICLES_RE.sub(" ", text.lower().translate(_PUNCTUATION_TABLE)).split())


_NORMALIZED_DECLINES = tuple(_squad_normalize(p) for p in _DECLINE_PHRASES)


def _contains_tokens(haystack: str, needle: str) -> bool:
    """Whole-token containment of normalized text, as DPR's has-answer test (arXiv 2004.04906)."""
    return f" {needle} " in f" {haystack} "


def _is_abstention(answer: str) -> bool:
    """Return True when a final answer is empty or holds a published decline phrase.

    Emptiness is judged on the text itself: SQuAD's normalization is for comparison only, and it
    reduces real answers such as "A", "(A)" or "+" to nothing.
    """
    if not answer.strip():
        return True
    normalized = _squad_normalize(answer)
    return any(_contains_tokens(normalized, p) for p in _NORMALIZED_DECLINES)


def _check_native_answer(reply: str, document: str) -> tuple[str | None, str]:
    """Return ``(answer, "accepted")`` only when the reply's quoted evidence is in ``document``.

    Copies GopherCite's evidence (arXiv 2203.11147: a verbatim quote from the source; checked after
    generation, since constrained sampling is not available over an OpenAI-compatible API) and DPR's
    test that supporting text contains the answer (arXiv 2004.04906), on SQuAD-normalized text.
    The quote holding the answer must say more than the answer, so it carries the relation and not
    only the name: a wrong whole-document answer usually names another person the document holds.
    Otherwise return ``(None, reason)``.
    """
    final_val = _extract_final_tag(reply)
    if final_val is None:
        return None, "no <final> answer"
    answer = _strip_raw_tool_markup(final_val)
    if _is_abstention(answer):
        return None, "the native pass abstained"
    quotes = [q for q in map(_squad_normalize, _QUOTE_RE.findall(reply)) if q]
    if not quotes:
        return None, "no quoted evidence"
    normalized_document = _squad_normalize(document)
    if not all(_contains_tokens(normalized_document, q) for q in quotes):
        return None, "a quote is not in the document"
    key = _squad_normalize(answer)
    if not any(_contains_tokens(q, key) and len(q.split()) > len(key.split()) for q in quotes):
        return None, "the answer is not inside a longer quote"
    return answer, "accepted"


_FINAL_SYNTHESIS_PROMPT = (
    "You have reached the tool limit. Do NOT output code or tool calls. "
    "Based on what you have already read and computed, write your concise final "
    "answer inside <final>...</final> now."
)

_NATIVE_REPL_SYSTEM_PROMPT = (
    "If the question requires arithmetic, percentages, date differences, counts, sorting, "
    "or set operations across tables/documents, you MAY emit a single ```python ... ``` or "
    "<python>...</python> block (the full document text is also available as read-only string "
    "`CONTEXT` in Python) to verify your calculation before answering; otherwise answer directly. "
    "Put your final answer in `<final>...</final>` (or plain prose when no code block is emitted)."
)

_HYBRID_SYSTEM_PROMPT = (
    "You inspect long documents stored externally in the read-only string `CONTEXT` "
    "(only a short head and tail preview is shown in the prompt).\n"
    "You have two read-only inspection tools:\n"
    '1. `<archive_search query="SUBSTRING_OR_REGEX"/>` — searches all of `CONTEXT` and returns '
    "match-centered snippets around matching passages.\n"
    "2. A ```python\\n...\\n``` (or `<python>...</python>`) block executed in a read-only REPL "
    "over `CONTEXT`, with `re`, `collections`, `Counter`, `json`, `math`, and "
    "`search(pattern, window=200, max_hits=25)` pre-imported.\n"
    "Rules:\n"
    "- Inspect `CONTEXT` with `<archive_search>` or a Python block before answering; never guess "
    "or emit `<final>` before inspecting.\n"
    "- Use targeted searches or Python scripts for exact extraction, aggregation, or structured "
    "analysis across `CONTEXT`, and follow multi-hop entity or reference chains across passages "
    "when a lookup points to another section or identifier.\n"
    "- Verify the exact answer from tool output (do not confuse a lookup key with its associated "
    "value) and return only `<final>EXACT_ANSWER</final>` once confirmed."
)

# Appended after the question (not in the system prompt): at millions of tokens the instruction
# must sit next to the question to be followed.
_NATIVE_FALLBACK_PROMPT = (
    "Answer the question above from the document alone; do not call tools or write code. "
    "First copy, word for word, the sentence of the document that states the answer inside "
    "<quote>...</quote> (one <quote> block per sentence if the answer needs several). Then give "
    "the answer, in the form the question asks for, inside <final>...</final>. If the document "
    "does not state the answer, write no quote and say so inside <final>...</final>."
)


_TRAILING_HEADER_RE = re.compile(
    r"(?:^|\n)[ \t]*(?:question|query|task|prompt|instruction|answer the following[^:\n]{0,40})"
    r"[ \t]*:[ \t]*",
    re.IGNORECASE,
)
_QUESTION_HEADER_PREFIX_RE = re.compile(
    r"^\s*(?:question|query|task|prompt|instruction)\s*:\s*",
    re.IGNORECASE,
)
_TRAILING_QUESTION_START_RE = re.compile(
    r"^\s*(?:what|who|whom|whose|where|when|why|how|which|list|summarize|find|explain|"
    r"compare|identify|calculate|count|determine|name|give|tell|answer|based\s+on|"
    r"according\s+to|state|provide|extract|verify|check)\b",
    re.IGNORECASE,
)


def _split_document_and_question(
    full_prompt: str,
    context_text: str | None,
    context_separate: bool,
) -> tuple[str, str, bool]:
    """Split a prompt into ``(document_body, question_text, clean_split)``."""
    if context_text is not None:
        if context_separate:
            q = full_prompt.strip()
        elif context_text in full_prompt:
            q = full_prompt.replace(context_text, "", 1).strip()
        else:
            q = full_prompt.strip()
        return context_text, q, True

    total_len = len(full_prompt)
    if total_len == 0:
        return "", "", False

    tail_start = max(0, total_len - 4000)
    tail = full_prompt[tail_start:]
    matches = list(_TRAILING_HEADER_RE.finditer(tail))
    for match in reversed(matches):
        split_at = tail_start + match.start()
        if split_at < total_len and full_prompt[split_at] == "\n":
            split_at += 1
        body = full_prompt[:split_at].strip()
        question = full_prompt[split_at:].strip()
        if question and len(body) >= max(200, len(question)):
            return body, question, True

    sep = full_prompt.rfind("\n\n")
    if sep != -1:
        body = full_prompt[:sep].strip()
        tail_para = full_prompt[sep + 2 :].strip()
        if (
            tail_para
            and len(tail_para) <= 1500
            and len(body) > len(tail_para)
            and ("?" in tail_para or _TRAILING_QUESTION_START_RE.match(tail_para) is not None)
        ):
            return body, tail_para, True

    nl = full_prompt.rfind("\n")
    if nl != -1:
        body = full_prompt[:nl].strip()
        last_line = full_prompt[nl + 1 :].strip()
        if last_line and len(last_line) <= 1000 and last_line.endswith("?") and len(body) > len(last_line):
            return body, last_line, True

    return full_prompt, full_prompt[-min(total_len, 600) :].strip(), False


class LongContextClient:
    """Adaptive OpenAI-compatible client for direct, hybrid, native_repl, and auto_retrieve."""

    def __init__(self, config: LongContextConfig) -> None:
        self.config = config
        self._url = _completions_url(config.base_url)
        host = (urllib.parse.urlparse(self._url).hostname or "").lower()
        self._is_loopback = host in _LOOPBACK_HOSTS
        self._drop_chat_template_kwargs = False
        self._drop_thinking_token_budget = False

    def estimate_tokens(self, text: str) -> int:
        """Estimate token count conservatively from character length."""
        if not text:
            return 0
        return max(1, math.ceil(len(text) / self.config.chars_per_token))

    def _chat_completion_turn(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
        model: str | None = None,
        thinking_token_budget: Any = _UNSET,
        disable_thinking_override: bool = False,
    ) -> _CompletionTurn:
        payload: dict[str, Any] = {
            "model": model or self.config.model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "stream": False,
        }
        if self.config.temperature is not None:
            payload["temperature"] = float(self.config.temperature)
        if self.config.top_p is not None:
            payload["top_p"] = float(self.config.top_p)
        if disable_thinking_override:
            if not self._drop_chat_template_kwargs:
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            elif (
                self.config.thinking_token_budget is not None
                and not self._drop_thinking_token_budget
            ):
                payload["thinking_token_budget"] = 0
        else:
            raw_budget = (
                self.config.thinking_token_budget
                if thinking_token_budget is _UNSET
                else thinking_token_budget
            )
            eff_budget = _resolve_thinking_budget(raw_budget, int(max_tokens))
            if self.config.reasoning_effort is not None:
                payload["reasoning_effort"] = self.config.reasoning_effort
            elif (
                self.config.disable_thinking
                and not self._drop_chat_template_kwargs
                and not (eff_budget is not None and eff_budget > 0)
            ):
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            if eff_budget is not None and not self._drop_thinking_token_budget:
                payload["thinking_token_budget"] = eff_budget

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.config.user_agent:
            headers["User-Agent"] = self.config.user_agent
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        opener = _LOCAL_OPENER if self._is_loopback else urllib.request.build_opener()

        def _post(body_payload: dict[str, Any]) -> str:
            req = urllib.request.Request(
                self._url,
                data=json.dumps(body_payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with opener.open(req, timeout=self.config.timeout) as resp:
                return resp.read().decode("utf-8", errors="replace")

        active_payload = dict(payload)
        transient_attempt = 0
        while True:
            try:
                raw = _post(active_payload)
                break
            except urllib.error.HTTPError as exc:
                retry_after = exc.headers.get("Retry-After") if exc.headers is not None else None
                detail = _read_http_error(exc)
                detail_low = detail.lower()
                if exc.code in (400, 422):
                    dropped_any = False
                    mentions_ctk = any(
                        m in detail_low for m in _CHAT_TEMPLATE_SPECIFIC_MARKERS
                    )
                    mentions_tb = any(
                        m in detail_low for m in _THINKING_BUDGET_SPECIFIC_MARKERS
                    )
                    mentions_other = any(
                        m in detail_low for m in _OTHER_NAMED_FIELD_MARKERS
                    )
                    if mentions_ctk and "chat_template_kwargs" in active_payload:
                        self._drop_chat_template_kwargs = True
                        active_payload = dict(active_payload)
                        active_payload.pop("chat_template_kwargs", None)
                        if (
                            disable_thinking_override
                            and self.config.thinking_token_budget is not None
                            and not self._drop_thinking_token_budget
                            and not mentions_tb
                        ):
                            active_payload["thinking_token_budget"] = 0
                        dropped_any = True
                    if mentions_tb and "thinking_token_budget" in active_payload:
                        self._drop_thinking_token_budget = True
                        active_payload = dict(active_payload)
                        active_payload.pop("thinking_token_budget", None)
                        dropped_any = True
                    if dropped_any:
                        if (
                            disable_thinking_override
                            and "chat_template_kwargs" not in active_payload
                            and "thinking_token_budget" not in active_payload
                        ):
                            active_payload["max_tokens"] = max(
                                int(active_payload["max_tokens"]),
                                int(self.config.max_tokens),
                            )
                        continue
                    if (
                        not mentions_ctk
                        and not mentions_tb
                        and not mentions_other
                        and any(m in detail_low for m in _GENERIC_EXTRA_FIELD_MARKERS)
                    ):
                        if "chat_template_kwargs" in active_payload:
                            self._drop_chat_template_kwargs = True
                            active_payload = dict(active_payload)
                            active_payload.pop("chat_template_kwargs", None)
                            if (
                                disable_thinking_override
                                and self.config.thinking_token_budget is not None
                                and not self._drop_thinking_token_budget
                            ):
                                active_payload["thinking_token_budget"] = 0
                            elif disable_thinking_override:
                                active_payload["max_tokens"] = max(
                                    int(active_payload["max_tokens"]),
                                    int(self.config.max_tokens),
                                )
                            continue
                        if "thinking_token_budget" in active_payload:
                            self._drop_thinking_token_budget = True
                            active_payload = dict(active_payload)
                            active_payload.pop("thinking_token_budget", None)
                            if disable_thinking_override and "chat_template_kwargs" not in active_payload:
                                active_payload["max_tokens"] = max(
                                    int(active_payload["max_tokens"]),
                                    int(self.config.max_tokens),
                                )
                            continue
                if exc.code in _RETRYABLE_HTTP_CODES and transient_attempt < self.config.max_retries:
                    time.sleep(_retry_delay_sec(transient_attempt, retry_after))
                    transient_attempt += 1
                    continue
                raise RuntimeError(
                    f"Chat completion request to {self._url} failed with HTTP {exc.code}: {detail}"
                ) from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if transient_attempt < self.config.max_retries:
                    time.sleep(_retry_delay_sec(transient_attempt))
                    transient_attempt += 1
                    continue
                reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
                raise RuntimeError(
                    f"Chat completion request to {self._url} failed: {reason}"
                ) from exc

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Invalid JSON response from {self._url}: {raw[:300]}"
            ) from exc

        if not isinstance(data, dict):
            raise RuntimeError(  # noqa: TRY004
                f"OpenAI-compatible server at {self._url} returned non-object JSON "
                f"({type(data).__name__})"
            )
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError(
                f"OpenAI-compatible server at {self._url} returned no valid choices"
            )
        first_choice = choices[0]
        if not isinstance(first_choice, dict):
            raise RuntimeError(  # noqa: TRY004
                f"OpenAI-compatible server at {self._url} returned malformed choice entry"
            )
        msg = first_choice.get("message")
        if not isinstance(msg, dict):
            raise RuntimeError(  # noqa: TRY004
                f"OpenAI-compatible server at {self._url} returned malformed message object"
            )
        raw_content = _extract_message_content(msg.get("content"))
        content = _strip_thinking(raw_content)
        reasoning_content, separate_reasoning = _extract_message_reasoning(msg, raw_content)
        raw_usage = data.get("usage")
        usage = dict(raw_usage) if isinstance(raw_usage, dict) else {}
        finish_reason_raw = first_choice.get("finish_reason")
        finish_reason = str(finish_reason_raw) if finish_reason_raw is not None else None
        return _CompletionTurn(
            content=content,
            raw_content=raw_content,
            reasoning_content=reasoning_content,
            separate_reasoning=separate_reasoning,
            usage=usage,
            finish_reason=finish_reason,
        )

    def _chat_completion_with_reasoning(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
    ) -> tuple[str, str | None, dict[str, Any]]:
        turn = self._chat_completion_turn(messages, max_tokens=max_tokens)
        return turn.content, turn.reasoning_content, turn.usage

    def _chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
    ) -> tuple[str, dict[str, Any]]:
        content, _reasoning, usage = self._chat_completion_with_reasoning(
            messages, max_tokens=max_tokens
        )
        return content, usage

    def complete(
        self,
        prompt: str,
        *,
        force_mode: Literal["auto", "direct", "hybrid", "native_repl", "auto_retrieve"]
        | None = None,
        system_prompt: str | None = None,
        max_turns: int | None = None,
        context_text: str | None = None,
    ) -> LongContextResult:
        """Complete ``prompt`` in ``auto``, ``direct``, ``hybrid``, ``native_repl``, or ``auto_retrieve`` mode.

        A hybrid or auto_retrieve abstention is retried natively only when ``context_text`` holds
        the document: a bare ``prompt`` mixes the document with the question, and a quote copied
        from the question is not evidence.
        """
        return self._complete(
            prompt,
            force_mode=force_mode,
            system_prompt=system_prompt,
            max_turns=max_turns,
            context_text=context_text,
            document=context_text,
        )

    def _complete(
        self,
        prompt: str,
        *,
        force_mode: Literal["auto", "direct", "hybrid", "native_repl", "auto_retrieve"] | None,
        system_prompt: str | None,
        max_turns: int | None,
        context_text: str | None,
        document: str | None,
        context_separate: bool = False,
    ) -> LongContextResult:
        """``complete`` with ``document``: the text the native answer's quotes must come from."""
        if force_mode not in (None, "auto", "direct", "hybrid", "native_repl", "auto_retrieve"):
            raise ValueError(
                f"Unsupported force_mode {force_mode!r}; expected None, 'auto', 'direct', "
                "'hybrid', 'native_repl', or 'auto_retrieve'"
            )
        if max_turns is not None and (isinstance(max_turns, bool) or max_turns < 1):
            raise ValueError("max_turns must be >= 1")

        separate_context = context_text is not None and (
            context_separate or context_text not in prompt
        )
        estimated = (
            self.estimate_tokens(prompt) + self.estimate_tokens(context_text)
            if separate_context
            else self.estimate_tokens(prompt)
        )
        mode: Literal["direct", "hybrid", "native_repl", "auto_retrieve"]
        if force_mode == "auto":
            mode = "direct" if estimated <= self.config.native_context_tokens else "hybrid"
        elif force_mode is not None:
            mode = force_mode
        elif self.config.mode != "auto":
            mode = self.config.mode
        elif estimated <= self.config.native_context_tokens:
            mode = "direct"
        else:
            mode = "hybrid"

        if mode == "direct":
            direct_prompt = f"{context_text}\n\n{prompt}" if separate_context else prompt
            return self._solve_direct(direct_prompt, estimated, system_prompt=system_prompt)
        if mode == "auto_retrieve":
            return self._solve_auto_retrieve(
                prompt,
                estimated,
                system_prompt=system_prompt,
                context_text=context_text,
                context_separate=separate_context,
                document=document,
            )
        if mode == "native_repl":
            return self._solve_native_repl(
                prompt,
                estimated,
                system_prompt=system_prompt,
                max_turns=max_turns,
                context_text=context_text,
                context_separate=separate_context,
            )
        result = self._solve_hybrid(
            prompt,
            estimated,
            system_prompt=system_prompt,
            max_turns=max_turns,
            context_text=context_text,
            context_separate=separate_context,
        )
        if (
            self.config.server_context_tokens is None
            or document is None
            or not _is_abstention(result.content)
        ):
            return result
        native_user = f"{context_text}\n\n{prompt}" if separate_context else prompt
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": f"{native_user}\n\n{_NATIVE_FALLBACK_PROMPT}"})
        needed = sum(self.estimate_tokens(m["content"]) for m in messages) + self.config.max_tokens
        if needed > self.config.server_context_tokens:
            return result
        return self._native_fallback(result, messages, document)

    def _native_fallback(
        self,
        hybrid: LongContextResult,
        messages: list[dict[str, Any]],
        document: str,
    ) -> LongContextResult:
        """Ask once with the whole document; keep the abstention unless the evidence checks out."""
        try:
            turn = self._chat_completion_turn(
                messages,
                max_tokens=self.config.max_tokens,
                model=self.config.fallback_model,
            )
        except RuntimeError as exc:
            return replace(hybrid, native_fallback=f"failed: {exc}")
        ptok = int(turn.usage.get("prompt_tokens") or 0)
        ctok = int(turn.usage.get("completion_tokens") or 0)
        counted = replace(
            hybrid,
            turns=hybrid.turns + 1,
            prompt_tokens=hybrid.prompt_tokens + ptok,
            completion_tokens=hybrid.completion_tokens + ctok,
        )
        answer, reason = _check_native_answer(turn.content, document)
        if answer is None:
            return replace(counted, native_fallback=f"rejected: {reason}")
        return replace(counted, content=answer, native_fallback=reason)

    def ask(
        self,
        prompt: str,
        *,
        question: str | None = None,
        mode: Literal["auto", "direct", "hybrid", "native_repl", "auto_retrieve"] | None = None,
        force_hybrid: bool = False,
        system_prompt: str | None = None,
        max_turns: int | None = None,
        context_text: str | None = None,
    ) -> LongContextResult:
        """Ask a question over ``prompt`` using ``auto``, ``direct``, ``hybrid``, ``native_repl``, or ``auto_retrieve``.

        With ``question`` and no explicit ``context_text``, ``prompt`` stays strictly in
        ``CONTEXT`` (never mixed with ``question``) so search and Python tools never echo the
        question text and ``--- TASK / QUESTION ---`` shows the full unclipped question.
        """
        if mode not in (None, "auto", "direct", "hybrid", "native_repl", "auto_retrieve"):
            raise ValueError(
                f"Unsupported mode {mode!r}; expected None, 'auto', 'direct', 'hybrid', "
                "'native_repl', or 'auto_retrieve'"
            )
        if force_hybrid:
            if mode not in (None, "auto", "hybrid"):
                raise ValueError(
                    f"force_hybrid=True conflicts with explicit mode={mode!r}"
                )
            effective_mode: (
                Literal["auto", "direct", "hybrid", "native_repl", "auto_retrieve"] | None
            ) = "hybrid"
        else:
            effective_mode = mode

        if question is not None and context_text is None:
            return self._complete(
                f"Question:\n{question}",
                force_mode=effective_mode,
                system_prompt=system_prompt,
                max_turns=max_turns,
                context_text=prompt,
                document=prompt,
                context_separate=True,
            )

        full_prompt = f"{prompt}\n\nQuestion:\n{question}" if question is not None else prompt
        document: str | None = context_text if context_text is not None else None
        ctx_separate = (
            bool(context_text) and context_text not in prompt
            if (question is not None and context_text is not None)
            else False
        )
        return self._complete(
            full_prompt,
            force_mode=effective_mode,
            system_prompt=system_prompt,
            max_turns=max_turns,
            context_text=context_text,
            document=document,
            context_separate=ctx_separate,
        )

    def _run_final_synthesis_turn(
        self,
        messages: list[dict[str, Any]],
        *,
        mode: Literal["hybrid", "native_repl"],
        turns_used: int,
        total_ptok: int,
        total_ctok: int,
        estimated_tokens: int,
        tool_calls: int,
        python_calls: int,
    ) -> LongContextResult:
        """Execute one final synthesis turn after exhausting tool turns.

        If reasoning exhausts ``max_tokens`` or tool-call markup leaves an empty answer, retry once
        with thinking disabled so the model commits to a concise ``<final>...</final>`` answer.
        """
        synth_res = self._chat_completion_turn(messages, max_tokens=self.config.max_tokens)
        total_ptok += int(synth_res.usage.get("prompt_tokens") or 0)
        total_ctok += int(synth_res.usage.get("completion_tokens") or 0)
        turns_out = turns_used + 1
        answer = _extract_synthesis_answer(synth_res.content)
        if not answer and messages:
            nudge = (
                "Respond immediately with ONLY `<final>...</final>` "
                "(no reasoning, code, or tool calls)."
            )
            if messages[-1].get("role") == "user":
                retry_messages = [
                    *messages[:-1],
                    {"role": "user", "content": f"{messages[-1]['content']}\n\n{nudge}"},
                ]
            else:
                retry_messages = [*messages, {"role": "user", "content": nudge}]
            can_suppress_thinking = not self._drop_chat_template_kwargs or (
                self.config.thinking_token_budget is not None
                and not self._drop_thinking_token_budget
            )
            retry_max_tokens = (
                min(self.config.max_tokens, 512)
                if can_suppress_thinking
                else self.config.max_tokens
            )
            retry_res = self._chat_completion_turn(
                retry_messages,
                max_tokens=retry_max_tokens,
                disable_thinking_override=True,
            )
            total_ptok += int(retry_res.usage.get("prompt_tokens") or 0)
            total_ctok += int(retry_res.usage.get("completion_tokens") or 0)
            turns_out += 1
            answer = _extract_synthesis_answer(retry_res.content)
        return LongContextResult(
            content=answer,
            mode=mode,
            turns=turns_out,
            prompt_tokens=total_ptok,
            completion_tokens=total_ctok,
            estimated_input_tokens=estimated_tokens,
            tool_calls=tool_calls,
            python_calls=python_calls,
        )

    def _solve_direct(
        self,
        prompt: str,
        estimated_tokens: int,
        *,
        system_prompt: str | None = None,
    ) -> LongContextResult:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        reply, usage = self._chat_completion(messages, max_tokens=self.config.direct_max_tokens)
        return LongContextResult(
            content=reply,
            mode="direct",
            turns=1,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            estimated_input_tokens=estimated_tokens,
            tool_calls=0,
            python_calls=0,
        )

    def _solve_auto_retrieve(
        self,
        full_prompt: str,
        estimated_tokens: int,
        *,
        system_prompt: str | None = None,
        context_text: str | None = None,
        context_separate: bool = False,
        document: str | None = None,
    ) -> LongContextResult:
        """Retrieve relevant chronological excerpts and answer in one completion turn."""
        body, question_text, clean_split = _split_document_and_question(
            full_prompt,
            context_text,
            context_separate,
        )
        retrieval_query = _QUESTION_HEADER_PREFIX_RE.sub("", question_text).strip() or question_text
        passages, matched = retrieve_passages(
            body,
            retrieval_query,
            max_chars=self.config.retrieve_max_chars,
            expand_hops=self.config.retrieve_expand_hops,
        )

        excerpted = len(body) > self.config.retrieve_max_chars
        if not excerpted:
            if context_separate:
                user_content = f"{body}\n\n{question_text}" if question_text else body
            else:
                user_content = full_prompt
        else:
            sections: list[str] = []
            if matched:
                sections.append(
                    f"[Selected excerpts from a {len(body):,}-character document in "
                    "chronological order]"
                )
            else:
                sections.append(
                    f"[Representative excerpts from a {len(body):,}-character document "
                    "(no exact term match)]"
                )

            if not passages or passages[0].start > 0:
                head_cap = min(450, self.config.retrieve_max_chars // 12)
                head_end = min(head_cap, passages[0].start) if passages else min(head_cap, len(body))
                if 80 < head_end < len(body):
                    nl = body.rfind("\n", max(0, head_end - 60), head_end)
                    if nl > 0:
                        head_end = nl
                    else:
                        sp = body.rfind(" ", max(0, head_end - 60), head_end)
                        if sp > 0:
                            head_end = sp
                if head_end > 0:
                    sections.append(
                        f"[Document head preview | chars 0-{head_end:,}]\n{body[:head_end]}"
                    )

            for idx, passage in enumerate(passages, 1):
                sections.append(
                    f"[Excerpt {idx} | chars {passage.start:,}-{passage.end:,}]\n{passage.text}"
                )

            if not clean_split and (not passages or passages[-1].end < len(body)):
                tail_cap = min(
                    self.config.retrieve_max_chars,
                    min(600, max(120, self.config.retrieve_max_chars // 8)),
                )
                min_tail_start = passages[-1].end if passages else 0
                tail_start = max(min_tail_start, len(body) - tail_cap)
                if min_tail_start < tail_start < len(body) - 80:
                    nl = body.find("\n", tail_start, min(len(body), tail_start + 60))
                    if nl != -1 and nl + 1 < len(body):
                        tail_start = nl + 1
                    else:
                        sp = body.find(" ", tail_start, min(len(body), tail_start + 60))
                        if sp != -1 and sp + 1 < len(body):
                            tail_start = sp + 1
                if tail_start < len(body) and body[tail_start:].strip():
                    sections.append(
                        f"[Document tail preview | chars {tail_start:,}-{len(body):,}]\n"
                        f"{body[tail_start:]}"
                    )

            if clean_split and question_text:
                sections.append(
                    "Answer the question below using the document excerpts above. "
                    "If the excerpts do not contain the answer, state that it is not found "
                    "in the excerpts.\n\n"
                    f"{question_text}"
                )
            else:
                sections.append(
                    "Answer using the document excerpts above. "
                    "If the excerpts do not contain the answer, state that it is not found "
                    "in the excerpts."
                )
            user_content = "\n\n".join(sections)

        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_content})

        turn_res = self._chat_completion_turn(
            messages,
            max_tokens=self.config.direct_max_tokens,
        )
        result = LongContextResult(
            content=turn_res.content,
            mode="auto_retrieve",
            turns=1,
            prompt_tokens=int(turn_res.usage.get("prompt_tokens") or 0),
            completion_tokens=int(turn_res.usage.get("completion_tokens") or 0),
            estimated_input_tokens=estimated_tokens,
            tool_calls=0,
            python_calls=0,
        )

        if (
            not excerpted
            or self.config.server_context_tokens is None
            or document is None
            or not _is_abstention(result.content)
        ):
            return result

        native_user = (
            f"{context_text}\n\n{full_prompt}"
            if (context_text is not None and context_separate)
            else full_prompt
        )
        fallback_messages: list[dict[str, Any]] = []
        if system_prompt:
            fallback_messages.append({"role": "system", "content": system_prompt})
        fallback_messages.append(
            {"role": "user", "content": f"{native_user}\n\n{_NATIVE_FALLBACK_PROMPT}"}
        )
        needed = (
            sum(self.estimate_tokens(m["content"]) for m in fallback_messages)
            + self.config.max_tokens
        )
        if needed > self.config.server_context_tokens:
            return result
        return self._native_fallback(result, fallback_messages, document)

    def _solve_native_repl(
        self,
        full_prompt: str,
        estimated_tokens: int,
        *,
        system_prompt: str | None = None,
        max_turns: int | None = None,
        context_text: str | None = None,
        context_separate: bool = False,
    ) -> LongContextResult:
        """Send full prompt natively on Turn 1 with optional read-only Python verification."""
        if max_turns is not None:
            turns_limit = max_turns
        elif self.config.native_repl_max_turns is not None:
            turns_limit = self.config.native_repl_max_turns
        elif self.config.mode == "native_repl":
            turns_limit = self.config.max_turns
        else:
            turns_limit = min(self.config.max_turns, 4)

        effective_context = full_prompt if context_text is None else context_text
        turn1_user = (
            f"{context_text}\n\n{full_prompt}"
            if (context_text is not None and (context_separate or context_text not in full_prompt))
            else full_prompt
        )
        sys_msg = _NATIVE_REPL_SYSTEM_PROMPT
        if system_prompt:
            sys_msg = f"{system_prompt}\n\n{sys_msg}"

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": turn1_user},
        ]

        total_ptok = 0
        total_ctok = 0
        tool_calls = 0
        python_calls = 0
        turns_used = 0
        needs_synthesis = False
        last_reply = ""

        for turn in range(1, turns_limit + 1):
            turn_res = self._chat_completion_turn(messages, max_tokens=self.config.max_tokens)
            reply, usage = turn_res.content, turn_res.usage
            turns_used = turn
            total_ptok += int(usage.get("prompt_tokens") or 0)
            total_ctok += int(usage.get("completion_tokens") or 0)
            last_reply = reply

            calls = _extract_tool_calls(reply, allow_search=True, allow_bare_fence=False)
            if calls:
                total_emitted = len(calls)
                cap = self.config.max_tool_calls_per_turn
                truncated_calls = total_emitted > cap
                if truncated_calls:
                    calls = calls[:cap]
                outs: list[str] = []
                for kind, payload in calls:
                    tool_calls += 1
                    if kind == "python":
                        python_calls += 1
                        repl_out = exec_sandboxed_python(
                            payload,
                            effective_context,
                            timeout_sec=self.config.repl_timeout_sec,
                        )
                        outs.append("[PYTHON STDOUT]\n" + repl_out)
                    else:
                        outs.append(
                            archive_search(
                                effective_context,
                                payload,
                                max_out_chars=self.config.max_snippet_chars,
                            )
                        )
                if truncated_calls:
                    outs.append(
                        f"[Tool cap: executed first {len(calls)} of {total_emitted} "
                        "tool calls in this turn]"
                    )
                messages.append(_assistant_history_message(turn_res))
                if turn == turns_limit:
                    messages.append(
                        {
                            "role": "user",
                            "content": "\n\n".join(outs) + "\n\n" + _FINAL_SYNTHESIS_PROMPT,
                        }
                    )
                    needs_synthesis = True
                    break
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "\n\n".join(outs)
                            + "\n\nContinue verifying with Python if needed, or write your "
                            "concise final answer inside `<final>...</final>`."
                        ),
                    }
                )
                continue

            final_val = _extract_final_tag(reply)
            if final_val is not None:
                clean_final = _strip_raw_tool_markup(final_val)
                if clean_final:
                    return LongContextResult(
                        content=clean_final,
                        mode="native_repl",
                        turns=turns_used,
                        prompt_tokens=total_ptok,
                        completion_tokens=total_ctok,
                        estimated_input_tokens=estimated_tokens,
                        tool_calls=tool_calls,
                        python_calls=python_calls,
                    )
                reply = ""

            if _has_raw_tool_markup(reply):
                messages.append(_assistant_history_message(turn_res))
                if turn == turns_limit:
                    messages.append({"role": "user", "content": _FINAL_SYNTHESIS_PROMPT})
                    needs_synthesis = True
                    break
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous tool call could not be parsed. Emit a valid "
                            "```python ... ``` or <python>...</python> block, or write your "
                            "concise final answer inside `<final>...</final>`."
                        ),
                    }
                )
                continue

            if reply:
                return LongContextResult(
                    content=reply,
                    mode="native_repl",
                    turns=turns_used,
                    prompt_tokens=total_ptok,
                    completion_tokens=total_ctok,
                    estimated_input_tokens=estimated_tokens,
                    tool_calls=tool_calls,
                    python_calls=python_calls,
                )

            messages.append(_assistant_history_message(turn_res))
            if turn == turns_limit:
                messages.append({"role": "user", "content": _FINAL_SYNTHESIS_PROMPT})
                needs_synthesis = True
                break
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Write your concise final answer inside `<final>...</final>` "
                        "(or emit a ```python ... ``` block to compute it)."
                    ),
                }
            )

        if needs_synthesis:
            return self._run_final_synthesis_turn(
                messages,
                mode="native_repl",
                turns_used=turns_used,
                total_ptok=total_ptok,
                total_ctok=total_ctok,
                estimated_tokens=estimated_tokens,
                tool_calls=tool_calls,
                python_calls=python_calls,
            )

        return LongContextResult(
            content=_extract_synthesis_answer(last_reply),
            mode="native_repl",
            turns=turns_used,
            prompt_tokens=total_ptok,
            completion_tokens=total_ctok,
            estimated_input_tokens=estimated_tokens,
            tool_calls=tool_calls,
            python_calls=python_calls,
        )

    def _solve_hybrid(
        self,
        full_prompt: str,
        estimated_tokens: int,
        *,
        system_prompt: str | None = None,
        max_turns: int | None = None,
        context_text: str | None = None,
        context_separate: bool = False,
    ) -> LongContextResult:
        turns_limit = self.config.max_turns if max_turns is None else max_turns
        effective_context = full_prompt if context_text is None else context_text
        head_preview = effective_context[:900]
        tail_start = max(900, len(effective_context) - 1000)
        tail_preview = effective_context[tail_start:] if len(effective_context) > 900 else ""

        task_block = ""
        if context_text is not None:
            if context_separate:
                stripped = full_prompt.strip()
            else:
                stripped = (
                    full_prompt.replace(context_text, "", 1).strip()
                    if context_text in full_prompt
                    else full_prompt.strip()
                )
            if stripped:
                task_block = f"--- TASK / QUESTION ---\n{stripped}\n\n"

        sys_msg = _HYBRID_SYSTEM_PROMPT
        if system_prompt:
            sys_msg = f"{system_prompt}\n\n{sys_msg}"

        user_init = (
            f"[External Document: {len(effective_context):,} chars "
            f"(~{estimated_tokens:,} tokens) loaded in `CONTEXT`]\n"
            f"--- CONTEXT[:900] ---\n{head_preview}\n"
            f"--- CONTEXT[-1000:] ---\n{tail_preview}\n\n"
            f"{task_block}"
            'Step 1: Emit `<archive_search query="..."/>` or a ```python``` block to inspect '
            "`CONTEXT` (do NOT answer before inspecting)."
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_init},
        ]

        total_ptok = 0
        total_ctok = 0
        tool_calls = 0
        python_calls = 0
        turns_used = 0
        inspected = False
        needs_synthesis = False
        last_reply = ""

        for turn in range(1, turns_limit + 1):
            turn_res = self._chat_completion_turn(messages, max_tokens=self.config.max_tokens)
            reply, usage = turn_res.content, turn_res.usage
            turns_used = turn
            total_ptok += int(usage.get("prompt_tokens") or 0)
            total_ctok += int(usage.get("completion_tokens") or 0)
            last_reply = reply

            calls = _extract_tool_calls(reply, allow_search=True, allow_bare_fence=True)
            if calls:
                total_emitted = len(calls)
                cap = self.config.max_tool_calls_per_turn
                truncated_calls = total_emitted > cap
                if truncated_calls:
                    calls = calls[:cap]
                outs: list[str] = []
                for kind, payload in calls:
                    inspected = True
                    tool_calls += 1
                    if kind == "python":
                        python_calls += 1
                        repl_out = exec_sandboxed_python(
                            payload,
                            effective_context,
                            timeout_sec=self.config.repl_timeout_sec,
                        )
                        outs.append("[REPL output]\n" + repl_out)
                    else:
                        outs.append(
                            archive_search(
                                effective_context,
                                payload,
                                max_out_chars=self.config.max_snippet_chars,
                            )
                        )
                if truncated_calls:
                    outs.append(
                        f"[Tool cap: executed first {len(calls)} of {total_emitted} "
                        "tool calls in this turn]"
                    )
                messages.append(_assistant_history_message(turn_res))
                if turn == turns_limit:
                    messages.append(
                        {
                            "role": "user",
                            "content": "\n\n".join(outs) + "\n\n" + _FINAL_SYNTHESIS_PROMPT,
                        }
                    )
                    needs_synthesis = True
                    break
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "\n\n".join(outs)
                            + "\n\nContinue inspecting or output `<final>EXACT_ANSWER</final>`."
                        ),
                    }
                )
                continue

            # Mandatory first-turn inspection guard: reject unverified answers before inspecting CONTEXT.
            if not inspected and turn < turns_limit:
                messages.append(_assistant_history_message(turn_res))
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "You have NOT inspected `CONTEXT` yet! The answer is hidden inside "
                            "the external document, not in the short preview. Emit "
                            '`<archive_search query="KEY"/>` or a ```python``` block now.'
                        ),
                    }
                )
                continue

            final_val = _extract_final_tag(reply)
            if final_val is not None:
                clean_final = _strip_raw_tool_markup(final_val)
                if clean_final:
                    return LongContextResult(
                        content=clean_final,
                        mode="hybrid",
                        turns=turns_used,
                        prompt_tokens=total_ptok,
                        completion_tokens=total_ctok,
                        estimated_input_tokens=estimated_tokens,
                        tool_calls=tool_calls,
                        python_calls=python_calls,
                    )
                reply = ""

            if _has_raw_tool_markup(reply):
                messages.append(_assistant_history_message(turn_res))
                if turn == turns_limit:
                    messages.append({"role": "user", "content": _FINAL_SYNTHESIS_PROMPT})
                    needs_synthesis = True
                    break
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous tool call could not be parsed. Emit "
                            '`<archive_search query="..."/>`, ```python```, or '
                            "`<final>...</final>`."
                        ),
                    }
                )
                continue

            if turn >= 2 and inspected and reply:
                return LongContextResult(
                    content=reply,
                    mode="hybrid",
                    turns=turns_used,
                    prompt_tokens=total_ptok,
                    completion_tokens=total_ctok,
                    estimated_input_tokens=estimated_tokens,
                    tool_calls=tool_calls,
                    python_calls=python_calls,
                )

            messages.append(_assistant_history_message(turn_res))
            if turn == turns_limit:
                messages.append({"role": "user", "content": _FINAL_SYNTHESIS_PROMPT})
                needs_synthesis = True
                break
            messages.append(
                {
                    "role": "user",
                    "content": "Emit `<archive_search .../>`, ```python```, or `<final>...</final>`.",
                }
            )

        if needs_synthesis:
            return self._run_final_synthesis_turn(
                messages,
                mode="hybrid",
                turns_used=turns_used,
                total_ptok=total_ptok,
                total_ctok=total_ctok,
                estimated_tokens=estimated_tokens,
                tool_calls=tool_calls,
                python_calls=python_calls,
            )

        return LongContextResult(
            content=_extract_synthesis_answer(last_reply),
            mode="hybrid",
            turns=turns_used,
            prompt_tokens=total_ptok,
            completion_tokens=total_ctok,
            estimated_input_tokens=estimated_tokens,
            tool_calls=tool_calls,
            python_calls=python_calls,
        )


# ---------------------------------------------------------------------------
# Lightweight CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m actuator.adapters.inference.long_context",
        description="Run a prompt or document through the adaptive long-context OpenAI router.",
    )
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible server base URL.")
    parser.add_argument("--model", required=True, help="Model identifier served by the endpoint.")
    parser.add_argument("--api-key", default=None, help="Optional Bearer API key.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt", help="Inline prompt text.")
    source.add_argument("--file", help="Path to a UTF-8 text file (or '-' for stdin).")
    parser.add_argument(
        "--question",
        default=None,
        help="Optional question appended to the end of --file / --prompt.",
    )
    parser.add_argument(
        "--native-context-tokens",
        type=int,
        default=1_000_000,
        help="Threshold below which prompts run in single-pass direct mode (default: 1000000).",
    )
    parser.add_argument(
        "--server-context-tokens",
        type=int,
        default=None,
        help=(
            "The server's real maximum context in tokens (e.g. vLLM --max-model-len). When set "
            "and --question is given, a hybrid or auto_retrieve run that ends without an answer "
            "asks once with the whole document and keeps that answer only if its quoted evidence "
            "is in the document (default: unknown, off)."
        ),
    )
    parser.add_argument(
        "--force-mode",
        choices=("direct", "hybrid", "native_repl", "auto_retrieve"),
        default=None,
        help="Override automatic token-based routing.",
    )
    parser.add_argument(
        "--retrieve-max-chars",
        type=int,
        default=12_000,
        help="Character budget for retrieved excerpts in auto_retrieve mode (default: 12000).",
    )
    parser.add_argument(
        "--retrieve-expand-hops",
        type=int,
        default=1,
        help="Associative multi-hop expansion passes in auto_retrieve mode (default: 1; 0 disables).",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help="Max multi-turn iterations (default: 4 for native_repl, 8 for hybrid).",
    )
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--direct-max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--reasoning-effort", default=None)
    parser.add_argument(
        "--thinking-token-budget",
        type=int,
        default=None,
        help="Optional reasoning-token cap per turn (e.g. vLLM thinking_token_budget).",
    )
    parser.add_argument(
        "--fallback-model",
        default=None,
        help="Optional model ID for the full-document native fallback pass (defaults to --model).",
    )
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Do not send chat_template_kwargs.enable_thinking=False.",
    )
    parser.add_argument("--repl-timeout-sec", type=float, default=10.0)
    parser.add_argument("--max-snippet-chars", type=int, default=3800)
    parser.add_argument(
        "--max-tool-calls-per-turn",
        type=int,
        default=16,
        help="Maximum tool calls executed per assistant turn (default: 16).",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON result.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.prompt is not None:
        text = args.prompt
    elif args.file == "-":
        text = sys.stdin.read()
    else:
        text = Path(args.file).read_text(encoding="utf-8", errors="replace")

    resolved_max_turns = (
        args.max_turns
        if args.max_turns is not None
        else (
            1
            if args.force_mode == "auto_retrieve"
            else (4 if args.force_mode == "native_repl" else 8)
        )
    )
    if resolved_max_turns < 1:
        parser.error("--max-turns must be >= 1")

    cfg = LongContextConfig(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        native_context_tokens=args.native_context_tokens,
        max_turns=resolved_max_turns,
        native_repl_max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        direct_max_tokens=args.direct_max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        timeout=args.timeout,
        reasoning_effort=args.reasoning_effort,
        disable_thinking=not args.enable_thinking,
        repl_timeout_sec=args.repl_timeout_sec,
        max_snippet_chars=args.max_snippet_chars,
        max_tool_calls_per_turn=args.max_tool_calls_per_turn,
        retrieve_max_chars=args.retrieve_max_chars,
        retrieve_expand_hops=args.retrieve_expand_hops,
        server_context_tokens=args.server_context_tokens,
        thinking_token_budget=args.thinking_token_budget,
        fallback_model=args.fallback_model,
    )
    # ask() builds the same "Question:" prompt and keeps the document apart for the evidence check.
    result = LongContextClient(cfg).ask(
        text,
        question=args.question or None,
        mode=args.force_mode,
        max_turns=args.max_turns,
    )
    if args.as_json:
        print(json.dumps(asdict(result), indent=2))
    else:
        print(result.content)
        fallback = (
            "" if result.native_fallback is None else f" native_fallback={result.native_fallback!r}"
        )
        print(
            f"[long_context mode={result.mode} turns={result.turns} "
            f"tool_calls={result.tool_calls} est_tokens={result.estimated_input_tokens} "
            f"prompt_tokens={result.prompt_tokens} completion_tokens={result.completion_tokens}"
            f"{fallback}]",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
