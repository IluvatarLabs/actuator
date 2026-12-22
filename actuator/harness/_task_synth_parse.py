"""Operational trace parsing, safe virtual-FS replay, episode extraction, and Harbor bundle emission."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.harness._task_synth_parse_bundle import (
    _ATIF_ID_RE as _ATIF_ID_RE,
    _BASE_IMAGE_RE as _BASE_IMAGE_RE,
    _HOMEBREW_RE as _HOMEBREW_RE,
    _SAFE_PATH_SEGMENT_RE as _SAFE_PATH_SEGMENT_RE,
    _SLUG_RE as _SLUG_RE,
    _WINDOWS_DRIVE_RE as _WINDOWS_DRIVE_RE,
    _CandidateEpisode as _CandidateEpisode,
    _count_python_defs as _count_python_defs,
    _emit_task_bundle as _emit_task_bundle,
    _extract_episodes as _extract_episodes,
    _is_test_entrypoint_name as _is_test_entrypoint_name,
    _is_test_file as _is_test_file,
    _normalize_workspace_path,
    _rebase_project_path,
    _render_instruction as _render_instruction,
    _render_solution_script as _render_solution_script,
    _render_task_toml as _render_task_toml,
    _render_test_sh as _render_test_sh,
    _replay_trace_vfs as _replay_trace_vfs,
    _scan_trace_with_atif_scan as _scan_trace_with_atif_scan,
    _scrub_text as _scrub_text,
    _slugify as _slugify,
    _split_impl_and_tests as _split_impl_and_tests,
    _stable_source_trace,
    _synthesize_atif_from_trace as _synthesize_atif_from_trace,
    _synthesize_inline_verifier as _synthesize_inline_verifier,
    _validate_base_image as _validate_base_image,
)
from actuator.io.atomic import iter_jsonl_text

_EXIT_CODE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:exit\s+code|returncode|exit_code)\s*[:=]\s*(-?\d+)", re.IGNORECASE),
    re.compile(r"process\s+exited\s+with\s+code\s+(-?\d+)", re.IGNORECASE),
)
_TEST_CMD_RE = re.compile(
    r"(?:^|[;&|]\s*|\s)(?:pytest|py\.test|python3?\s+-m\s+(?:pytest|unittest)|unittest|nosetests|tox)\b"
    r"|python3?\s+(?:[^\s;&|]*/)?(?:test_[^\s;&|]+\.py|[^\s;&|]+_test\.py)\b",
    re.IGNORECASE,
)
_PYTEST_FAIL_RE = re.compile(
    r"\b\d+\s+failed\b|\bFAILED\b|ERROR collecting|AssertionError|Traceback \(most recent call last\)"
)
_PYTEST_PASS_RE = re.compile(r"\b(\d+)\s+passed\b")
_PYTEST_NO_TESTS_RE = re.compile(r"\bno tests ran\b|\bcollected 0 items\b", re.IGNORECASE)
_UNITTEST_OK_RE = re.compile(r"Ran\s+(\d+)\s+tests?\b.*\bOK\b", re.DOTALL)
_UNITTEST_FAIL_RE = re.compile(r"\bFAILED\s*\(")

# ---------------------------------------------------------------------------
# Multi-Format Operational Trace Parser
# ---------------------------------------------------------------------------


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                bt = str(item.get("type") or "").lower()
                if bt in ("", "text", "input_text", "output_text") and isinstance(
                    item.get("text"), str
                ):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
        return "\n".join(p for p in parts if p)
    if isinstance(content, Mapping):
        for k in ("text", "output", "stdout", "content"):
            if isinstance(content.get(k), str):
                return content[k]
    return ""


def _parse_json_obj(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith("{"):
            try:
                loaded = json.loads(s)
                if isinstance(loaded, Mapping):
                    return dict(loaded)
            except ValueError:
                pass
    return {}


def _extract_exit_code(
    raw_output: Any, *, explicit_exit_code: int | None = None, is_error: bool | None = None
) -> tuple[str, int | None]:
    ec = explicit_exit_code
    text = ""
    if isinstance(raw_output, Mapping):
        meta = raw_output.get("metadata") if isinstance(raw_output.get("metadata"), Mapping) else {}
        for box in (meta, raw_output):
            if ec is None:
                for k in ("exit_code", "exitCode", "returncode"):
                    v = box.get(k)
                    if isinstance(v, int) and not isinstance(v, bool):
                        ec = v
                        break
        text = _extract_text(raw_output)
    elif isinstance(raw_output, str):
        s = raw_output.strip()
        if (s.startswith("{")) and (s.endswith("}")):
            parsed = _parse_json_obj(s)
            if parsed and (any(k in parsed for k in ("output", "stdout", "metadata", "exit_code"))):
                return _extract_exit_code(parsed, explicit_exit_code=ec, is_error=is_error)
        text = raw_output
    elif raw_output is not None:
        text = _extract_text(raw_output)
    if ec is None and text:
        for pat in _EXIT_CODE_PATTERNS:
            m = pat.search(text)
            if m:
                try:
                    ec = int(m.group(1))
                    break
                except ValueError:
                    pass
    return text, (1 if (ec is None and is_error is True) else ec)


def _infer_test_signals(
    command: str, output: str, exit_code: int | None
) -> tuple[bool, int | None, bool | None]:
    if not _TEST_CMD_RE.search(command):
        return False, exit_code, None
    if _PYTEST_NO_TESTS_RE.search(output):
        return True, exit_code if exit_code is not None else 5, False
    if exit_code is not None:
        return True, exit_code, exit_code == 0
    if _PYTEST_FAIL_RE.search(output) or _UNITTEST_FAIL_RE.search(output):
        return True, 1, False
    if _PYTEST_PASS_RE.search(output) or _UNITTEST_OK_RE.search(output):
        return True, 0, True
    return True, None, None


def _normalize_bash_command(raw_cmd: Any) -> str:
    if isinstance(raw_cmd, str):
        return raw_cmd.strip()
    if isinstance(raw_cmd, Sequence) and not isinstance(raw_cmd, (bytes, bytearray)):
        parts = [str(p) for p in raw_cmd]
        if (
            len(parts) >= 3
            and parts[0] in ("bash", "/bin/bash", "sh", "/bin/sh", "zsh")
            and parts[1] in ("-c", "-lc")
        ):
            return parts[2].strip()
        return " ".join(parts).strip()
    return ""


def _make_event(
    *,
    kind: str,
    path: str | None = None,
    content: str | None = None,
    old_str: str | None = None,
    new_str: str | None = None,
    command: str | None = None,
    output: str | None = None,
    exit_code: int | None = None,
    is_test: bool = False,
    test_passed: bool | None = None,
) -> dict[str, Any]:
    return {
        "kind": kind,
        "path": path,
        "content": content,
        "old_str": old_str,
        "new_str": new_str,
        "command": command,
        "output": output,
        "exit_code": exit_code,
        "is_test": is_test,
        "test_passed": test_passed,
    }


def _parse_apply_patch(patch_text: str, *, project_dir: str | None = None) -> list[dict[str, Any]]:
    events = []
    lines = patch_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("*** Add File:"):
            path = _rebase_project_path(line.split(":", 1)[1].strip(), project_dir)
            i = i + 1
            body = []
            while i < len(lines) and not lines[i].startswith("*** "):
                body.append(lines[i].removeprefix("+"))
                i += 1
            events.append(
                _make_event(
                    kind="write", path=path, content="\n".join(body) + ("\n" if body else "")
                )
            )
        elif line.startswith("*** Delete File:"):
            events.append(
                _make_event(
                    kind="delete",
                    path=_rebase_project_path(line.split(":", 1)[1].strip(), project_dir),
                )
            )
            i += 1
        elif line.startswith("*** Update File:"):
            path = _rebase_project_path(line.split(":", 1)[1].strip(), project_dir)
            i = i + 1
            old_l = []
            new_l = []
            while i < len(lines) and not lines[i].startswith("*** "):
                cur = lines[i]
                if cur.startswith("@@"):
                    if old_l or new_l:
                        events.append(
                            _make_event(
                                kind="edit",
                                path=path,
                                old_str="\n".join(old_l),
                                new_str="\n".join(new_l),
                            )
                        )
                        old_l.clear()
                        new_l.clear()
                elif cur.startswith("-"):
                    old_l.append(cur[1:])
                elif cur.startswith("+"):
                    new_l.append(cur[1:])
                elif cur.startswith(" "):
                    old_l.append(cur[1:])
                    new_l.append(cur[1:])
                i += 1
            if old_l or new_l:
                events.append(
                    _make_event(
                        kind="edit", path=path, old_str="\n".join(old_l), new_str="\n".join(new_l)
                    )
                )
        else:
            i += 1
    return events


_READ_TOOLS = ("read", "read_file", "view_file", "cat", "file_read")


def _extract_result_status(
    record: Mapping[str, Any] | None,
    raw_output: Any = None,
    *,
    fallback_record: Mapping[str, Any] | None = None,
    parse_str: bool = False,
) -> tuple[bool | None, int | None]:
    is_err = None
    ec = None
    parsed_out = (
        _parse_json_obj(raw_output)
        if (isinstance(raw_output, Mapping) or (parse_str and isinstance(raw_output, str)))
        else {}
    )
    boxes = [
        b
        for src in (record, fallback_record, parsed_out)
        if isinstance(src, Mapping) and src
        for b in (src, src.get("metadata"), src.get("details"))
        if isinstance(b, Mapping)
    ]
    for box in boxes:
        if is_err is None:
            for k in ("is_error", "isError"):
                if k in box and box[k] is not None:
                    is_err = bool(box[k])
                    break
        if ec is None:
            for k in ("exit_code", "exitCode", "returncode"):
                v = box.get(k)
                if isinstance(v, int) and not isinstance(v, bool):
                    ec = v
                    break
    return is_err, ec


def _tool_call_to_events(
    tool_name: str,
    raw_args: Any,
    raw_result: Any,
    *,
    explicit_exit_code: int | None = None,
    is_error: bool | None = None,
    initial_files: dict[str, str] | None = None,
    project_dir: str | None = None,
) -> list[dict[str, Any]]:
    lname = tool_name.strip().lower()
    args = _parse_json_obj(raw_args)
    res_err, res_ec = _extract_result_status(None, raw_result, parse_str=lname not in _READ_TOOLS)
    eff_err = is_error if is_error is not None else res_err
    eff_ec = explicit_exit_code if explicit_exit_code is not None else res_ec
    failed = bool(eff_err) or (eff_ec is not None and eff_ec != 0)
    if lname in ("apply_patch", "patch"):
        return (
            []
            if failed
            else _parse_apply_patch(
                str(
                    args.get("patch")
                    or args.get("input")
                    or args.get("diff")
                    or (raw_args if isinstance(raw_args, str) else "")
                ),
                project_dir=project_dir,
            )
        )
    if lname in _READ_TOOLS:
        path = str(args.get("file_path") or args.get("filePath") or args.get("path") or "").strip()
        if (path) and (initial_files is not None) and (not failed):
            norm = _normalize_workspace_path(path, project_dir=project_dir)
            if norm:
                txt = _extract_text(raw_result)
                if txt and (norm not in initial_files):
                    initial_files[norm] = txt
        return []
    if lname in ("write", "write_file", "create_file", "file_write", "write_to_file", "save_file"):
        path = _rebase_project_path(
            str(
                args.get("file_path")
                or args.get("filePath")
                or args.get("path")
                or args.get("target_file")
                or ""
            ).strip(),
            project_dir,
        )
        content = args.get("content", args.get("file_text", args.get("text")))
        return (
            []
            if failed
            else (
                [_make_event(kind="write", path=path, content=content)]
                if (path and isinstance(content, str))
                else []
            )
        )
    if lname in ("multiedit", "multi_edit"):
        path = _rebase_project_path(
            str(args.get("file_path") or args.get("filePath") or args.get("path") or "").strip(),
            project_dir,
        )
        edits = args.get("edits")
        if failed or not path or not isinstance(edits, list):
            return []
        return [
            _make_event(kind="edit", path=path, old_str=os_s, new_str=ns)
            for ed in edits
            if isinstance(ed, Mapping)
            and isinstance(
                (
                    os_s := ed.get(
                        "old_string", ed.get("oldString", ed.get("old_str", ed.get("oldText")))
                    )
                ),
                str,
            )
            and isinstance(
                (
                    ns := ed.get(
                        "new_string", ed.get("newString", ed.get("new_str", ed.get("newText")))
                    )
                ),
                str,
            )
        ]
    if lname in (
        "edit",
        "edit_file",
        "str_replace",
        "str_replace_editor",
        "str_replace_based_edit_tool",
        "file_edit",
        "replace_file_content",
    ):
        if failed:
            return []
        path = _rebase_project_path(
            str(
                args.get("file_path")
                or args.get("filePath")
                or args.get("path")
                or args.get("target_file")
                or ""
            ).strip(),
            project_dir,
        )
        if str(args.get("command") or "").strip().lower() == "create":
            ft = args.get("file_text", args.get("content"))
            return (
                [_make_event(kind="write", path=path, content=ft)]
                if (path and isinstance(ft, str))
                else []
            )
        os_s = args.get(
            "old_string",
            args.get(
                "oldString", args.get("old_str", args.get("oldText", args.get("target_content")))
            ),
        )
        ns = args.get(
            "new_string",
            args.get(
                "newString",
                args.get("new_str", args.get("newText", args.get("replacement_content"))),
            ),
        )
        return (
            [_make_event(kind="edit", path=path, old_str=os_s, new_str=ns)]
            if (path and isinstance(os_s, str) and isinstance(ns, str))
            else []
        )
    if lname in ("delete", "delete_file", "remove_file", "rm"):
        p = _rebase_project_path(
            str(args.get("file_path") or args.get("filePath") or args.get("path") or "").strip(),
            project_dir,
        )
        return [_make_event(kind="delete", path=p)] if (not failed and p) else []
    if lname in (
        "bash",
        "shell",
        "shell_command",
        "exec_command",
        "run_command",
        "execute_command",
        "terminal",
        "run_shell_command",
        "local_shell_call",
    ):
        cmd = _normalize_bash_command(args.get("command", args.get("cmd", args.get("script"))))
        if not (cmd):
            return []
        out_text, ec = _extract_exit_code(raw_result, explicit_exit_code=eff_ec, is_error=eff_err)
        is_test, inf_ec, test_ok = _infer_test_signals(cmd, out_text, ec)
        return [
            _make_event(
                kind="bash",
                command=cmd,
                output=out_text,
                exit_code=inf_ec,
                is_test=is_test,
                test_passed=test_ok,
            )
        ]
    return []


def _events_from_calls(
    pending_calls: Sequence[tuple[str, str, Any]],
    call_results: Mapping[str, tuple[Any, bool | None, int | None]],
    initial_files: dict[str, str],
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for cid, name, raw_args in pending_calls:
        res_val, is_err, ec = call_results.get(cid, (None, None, None))
        events.extend(
            _tool_call_to_events(
                name,
                raw_args,
                res_val,
                explicit_exit_code=ec,
                is_error=is_err,
                initial_files=initial_files,
            )
        )
    return events


def _parse_atif_doc(doc: Mapping[str, Any], file_name: str, idx: int = 0) -> dict[str, Any]:
    sid = str(doc.get("session_id") or f"{Path(file_name).stem}-{idx}")
    user_prompt = ""
    events = []
    init_files = {}
    for step in doc.get("steps") if isinstance(doc.get("steps"), list) else ():
        if not isinstance(step, Mapping):
            continue
        if str(step.get("source") or "").strip().lower() in ("user", "human") and not user_prompt:
            user_prompt = _extract_text(step.get("message")).strip()
        obs = step.get("observation") if isinstance(step.get("observation"), Mapping) else {}
        by_id = {}
        pos_res = []
        for r in obs.get("results") if isinstance(obs.get("results"), list) else ():
            if not isinstance(r, Mapping):
                continue
            raw_out = r.get("content", r)
            ie, ec = _extract_result_status(r, raw_out)
            entry = (raw_out, ec, ie)
            cid = r.get("source_call_id") or r.get("tool_call_id")
            if cid:
                by_id[str(cid)] = entry
            pos_res.append(entry)
        for ci, tc in enumerate(
            step.get("tool_calls") if isinstance(step.get("tool_calls"), list) else ()
        ):
            if isinstance(tc, Mapping):
                entry = by_id.get(str(tc.get("tool_call_id") or tc.get("id") or "")) or (
                    pos_res[ci] if ci < len(pos_res) else (None, None, None)
                )
                events.extend(
                    _tool_call_to_events(
                        str(tc.get("function_name") or tc.get("name") or ""),
                        tc.get("arguments", tc.get("input", {})),
                        entry[0],
                        explicit_exit_code=entry[1],
                        is_error=entry[2],
                        initial_files=init_files,
                    )
                )
    return {
        "source_trace": _stable_source_trace(file_name, sid),
        "format": "atif",
        "user_prompt": user_prompt,
        "events": events,
        "initial_files": init_files,
        "raw_atif": dict(doc),
    }


def _parse_message_sequence(
    records: Sequence[Mapping[str, Any]], *, file_name: str, session_key: str, fmt: str
) -> dict[str, Any]:
    """Unified operational-event extractor for generic, Claude Code, Codex, and Pi message streams."""
    user_prompt = ""
    pending = []
    results = {}
    init_files = {}
    for rec in records:
        if fmt == "codex":
            p = (
                rec.get("payload")
                if rec.get("type") == "response_item" and isinstance(rec.get("payload"), Mapping)
                else rec
            )
            pt = str(p.get("type") or "").strip().lower()
            if (
                pt == "message"
                and str(p.get("role") or "").strip().lower() == "user"
                and not user_prompt
            ):
                user_prompt = _extract_text(p.get("content")).strip()
            elif pt in ("function_call", "custom_tool_call", "local_shell_call"):
                cid = str(p.get("call_id") or p.get("id") or f"call-{len(pending)}")
                pending.append(
                    (
                        cid,
                        str(
                            p.get("name")
                            or ("local_shell_call" if pt == "local_shell_call" else "")
                        ),
                        p.get("arguments", p.get("input", p.get("action", {}))),
                    )
                )
            else:
                if pt in (
                    "function_call_output",
                    "custom_tool_call_output",
                    "local_shell_call_output",
                ):
                    cid = str(p.get("call_id") or p.get("id") or "")
                    if cid:
                        out_val = p.get("output", p)
                        ie, ec = _extract_result_status(
                            p, out_val, fallback_record=rec if p is not rec else None
                        )
                        results[cid] = (out_val, ie, ec)
            continue

        msg = (
            rec.get("message")
            if isinstance(rec.get("message"), Mapping)
            else (None if fmt == "claude_code" else rec)
        )
        if not isinstance(msg, Mapping):
            continue
        role = (
            str(msg.get("role") or (rec.get("type") if fmt == "claude_code" else "") or "")
            .strip()
            .lower()
        )
        content = msg.get("content")
        if role in ("user", "human"):
            if isinstance(content, list):
                bits = []
                for blk in content:
                    if isinstance(blk, Mapping) and str(blk.get("type") or "") == "tool_result":
                        cid = str(blk.get("tool_use_id") or blk.get("id") or "")
                        if cid:
                            ie, ec = _extract_result_status(blk, blk.get("content"))
                            results[cid] = (blk.get("content"), ie, ec)
                    else:
                        t = _extract_text(blk).strip()
                        if t:
                            bits.append(t)
                if not user_prompt and bits:
                    user_prompt = "\n".join(bits)
            else:
                if not user_prompt:
                    t = _extract_text(content).strip()
                    if t:
                        user_prompt = t
        elif role in ("assistant", "model"):
            for tc in (
                *((msg.get("tool_calls") or ()) if isinstance(msg.get("tool_calls"), list) else ()),
                *((msg.get("toolCalls") or ()) if isinstance(msg.get("toolCalls"), list) else ()),
            ):
                if isinstance(tc, Mapping):
                    cid = str(tc.get("id") or f"call-{len(pending)}")
                    fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
                    name = str(fn.get("name") or "")
                    if name:
                        pending.append((cid, name, fn.get("arguments", fn.get("input", {}))))
            if isinstance(content, list):
                for blk in content:
                    if isinstance(blk, Mapping) and str(blk.get("type") or "") in (
                        "tool_use",
                        "toolCall",
                    ):
                        pending.append(
                            (
                                str(blk.get("id") or f"call-{len(pending)}"),
                                str(blk.get("name") or ""),
                                blk.get("input", blk.get("arguments", {})),
                            )
                        )
        elif role in ("tool", "function", "toolresult"):
            cid = str(msg.get("tool_call_id") or msg.get("toolCallId") or msg.get("id") or "")
            if cid:
                ie, ec = _extract_result_status(msg, content)
                results[cid] = (content, ie, ec)

    return {
        "source_trace": _stable_source_trace(file_name, session_key),
        "format": fmt,
        "user_prompt": user_prompt,
        "events": _events_from_calls(pending, results, init_files),
        "initial_files": init_files,
        "raw_atif": None,
    }


def _is_opencode_doc(item: Mapping[str, Any]) -> bool:
    msgs = item.get("messages")
    if not isinstance(msgs, list):
        return False
    first = msgs[0] if msgs and isinstance(msgs[0], Mapping) else None
    return (
        isinstance(item.get("info"), Mapping)
        and (not msgs or (first is not None and ("parts" in first or "info" in first)))
    ) or (first is not None and "parts" in first and isinstance(first.get("info"), Mapping))


def _parse_opencode_doc(item: Mapping[str, Any], file_name: str, idx: int = 0) -> dict[str, Any]:
    from actuator.harness._traces_parsers import _parse_opencode

    parsed = _parse_opencode(
        [item], Path(file_name), default_acl_scope="org", default_weight_eligible=False
    )
    info = item.get("info") if isinstance(item.get("info"), Mapping) else {}
    sid = str(info.get("id") or item.get("id") or f"{Path(file_name).stem}-{idx}")
    project_dir = (
        str(
            (parsed[0].metadata.get("cwd") if parsed else None) or info.get("directory") or ""
        ).strip()
        or None
    )
    user_prompt = ""
    events = []
    init_files = {}
    for turn in parsed[0].turns if parsed else ():
        if turn.role == "user" and not user_prompt and turn.content.strip():
            user_prompt = turn.content.strip()
        for tc in turn.tool_calls:
            raw_args = tc.arguments["raw"] if set(tc.arguments) == {"raw"} else tc.arguments
            events.extend(
                _tool_call_to_events(
                    tc.name,
                    raw_args,
                    tc.output,
                    explicit_exit_code=tc.exit_code,
                    is_error=tc.is_error,
                    initial_files=init_files,
                    project_dir=project_dir,
                )
            )
    return {
        "source_trace": _stable_source_trace(file_name, sid),
        "format": "opencode",
        "user_prompt": user_prompt,
        "events": events,
        "initial_files": init_files,
        "raw_atif": None,
    }


def _parse_doc_item(item: Mapping[str, Any], file_name: str, idx: int = 0) -> dict[str, Any] | None:
    if str(item.get("schema_version") or "").upper().startswith("ATIF"):
        return _parse_atif_doc(item, file_name, idx)
    if _is_opencode_doc(item):
        return _parse_opencode_doc(item, file_name, idx)
    if any(k in item for k in ("messages", "conversation", "turns")):
        msgs = (
            item.get("messages")
            if isinstance(item.get("messages"), list)
            else (item.get("conversation") or item.get("turns") or [])
        )
        sid = str(
            item.get("session_id")
            or item.get("sessionId")
            or item.get("id")
            or item.get("trace_id")
            or f"{Path(file_name).stem}-{idx}"
        )
        return _parse_message_sequence(msgs, file_name=file_name, session_key=sid, fmt="generic")
    return None


def _detect_jsonl_stream_format(records: Sequence[Mapping[str, Any]]) -> str:
    for rec in records:
        rt = str(rec.get("type") or "")
        if (
            rt == "response_item"
            or "payload" in rec
            or rt
            in (
                "function_call",
                "function_call_output",
                "custom_tool_call",
                "custom_tool_call_output",
            )
        ):
            return "codex"
        if rt == "session":
            return "pi"
        msg = rec.get("message")
        if isinstance(msg, Mapping):
            if "toolCalls" in msg or msg.get("role") == "toolResult":
                return "pi"
            if rt in ("user", "assistant"):
                return "claude_code"
    return "claude_code"


def _parse_single_trace_file(path: Path) -> list[dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return []
    if not text.strip():
        return []
    if path.suffix.lower() == ".json":
        try:
            doc = json.loads(text)
        except ValueError:
            return []
        items: Sequence[Any] = ()
        if isinstance(doc, Mapping):
            parsed = _parse_doc_item(doc, path.name)
            if parsed:
                return [parsed]
            items = next(
                (
                    doc[k]
                    for k in ("traces", "sessions", "episodes", "items", "records")
                    if isinstance(doc.get(k), list)
                ),
                (),
            )
        elif isinstance(doc, list):
            items = doc
        return [
            p
            for idx, it in enumerate(items)
            if isinstance(it, Mapping) and (p := _parse_doc_item(it, path.name, idx)) is not None
        ]

    parsed_lines: list[dict[str, Any]] = []
    for raw_line in iter_jsonl_text(text):
        try:
            obj = json.loads(raw_line.strip())
            if isinstance(obj, Mapping):
                parsed_lines.append(dict(obj))
        except ValueError:
            continue
    if not parsed_lines:
        return []
    if all(
        str(r.get("schema_version") or "").upper().startswith("ATIF")
        or any(k in r for k in ("messages", "conversation", "turns"))
        for r in parsed_lines
    ):
        return [
            p
            for idx, r in enumerate(parsed_lines)
            if (p := _parse_doc_item(r, path.name, idx)) is not None
        ]

    fmt = _detect_jsonl_stream_format(parsed_lines)
    default_sess = path.stem
    for r in parsed_lines:
        if (
            r.get("type") == "session_meta"
            and isinstance(r.get("payload"), Mapping)
            and r["payload"].get("id")
        ):
            default_sess = str(r["payload"]["id"])
            break
        if (r.get("type") == "session" and r.get("id")) or (
            c := r.get("sessionId") or r.get("session_id") or r.get("conversation_id")
        ):
            default_sess = str(r["id"] if r.get("type") == "session" and r.get("id") else c)
            break
    sessions: dict[str, list[dict[str, Any]]] = {}
    cur_sess = default_sess
    for r in parsed_lines:
        if r.get("type") == "session" and r.get("id"):
            cur_sess = str(r["id"])
        elif (
            r.get("type") == "session_meta"
            and isinstance(r.get("payload"), Mapping)
            and r["payload"].get("id")
        ):
            cur_sess = str(r["payload"]["id"])
        sessions.setdefault(
            str(r.get("sessionId") or r.get("session_id") or r.get("conversation_id") or cur_sess),
            [],
        ).append(r)
    return [
        _parse_message_sequence(recs, file_name=path.name, session_key=sk, fmt=fmt)
        for sk, recs in sessions.items()
    ]


def _collect_safe_trace_files(root: Path) -> list[Path]:
    root_res = root.resolve()
    files = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        cur = Path(dirpath)
        kept = []
        for dn in sorted(dirnames):
            dp = cur / dn
            if not dn.startswith(".") and not dp.is_symlink():
                try:
                    if dp.resolve(strict=True).is_relative_to(root_res):
                        kept.append(dn)
                except OSError:
                    continue
        dirnames[:] = kept
        for fn in sorted(filenames):
            fp = cur / fn
            if (
                fn.startswith(".")
                or fp.is_symlink()
                or fp.suffix.lower() not in (".jsonl", ".json")
                or not fp.is_file()
            ):
                continue
            try:
                if fp.resolve(strict=True).is_relative_to(root_res):
                    files.append(fp)
            except OSError:
                continue
    return sorted(files)


def parse_operational_traces(traces_path: str | Path) -> list[dict[str, Any]]:
    """Parse operational agent traces from a ``.jsonl``/``.json`` file or directory."""
    root = Path(traces_path).expanduser()
    if not root.exists():
        raise ActuatorRefusal(
            f"Traces path does not exist: {root}. Provide a .jsonl/.json file or directory.",
            code="refused",
        )
    if root.is_file():
        if root.suffix.lower() not in (".jsonl", ".json"):
            raise ActuatorRefusal(
                (
                    "Expected a .jsonl or .json trace file, got "
                    f"{root.suffix or 'no extension'}: {root}"
                ),
                code="refused",
            )
        files = [root]
    elif root.is_dir():
        files = _collect_safe_trace_files(root)
    else:
        raise ActuatorRefusal(
            f"Traces path is not a readable file or directory: {root}", code="refused"
        )
    return [tr for fp in files for tr in _parse_single_trace_file(fp)]
