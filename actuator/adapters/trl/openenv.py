"""``openenv:`` environments over the OpenEnv wire protocol, with ``httpx`` and ``websockets`` only."""

from __future__ import annotations

import atexit
import contextlib
import dataclasses
import functools
import importlib.util
import inspect
import json
import logging
import math
import os
import re
import shutil
import sys
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from urllib.parse import parse_qsl, quote, urlencode, urlsplit, urlunsplit

from actuator.adapters.trl._methods_rewards import EnvironmentReward, TrainingEnvironment
from actuator.errors import ActuatorRefusal, install_command
from actuator.net.ssrf import is_loopback_host, unwrap_ip, validate_url_target
from actuator.probes.envs.base import (
    EnvironmentTask,
    StepResult,
    ToolCall,
    ToolResult,
    completion_text,
    extract_fenced_block,
    task_row,
)
from actuator.probes.envs.tool_call import parse_tool_calls
from actuator.runtime._process import find_free_local_port
from actuator.runtime.docker import docker

logger = logging.getLogger(__name__)
OPENENV = "openenv:"
_SCHEMES = ("ws", "wss", "http", "https")
_READY_S = 60.0
_FULL_S = 10.0
_MOST_BYTES = 100 << 20
_FENCES = {"code": ("python", "py", ""), "command": ("bash", "sh", "shell", "")}
_TEXT_FIELDS = ("prompt", "instruction", "text", "content", "observation", "message", "output")
_PYTHON_TYPES = {
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list,
    "object": dict,
}


class OpenEnvError(RuntimeError):
    """The environment's server failed, refused a request or could not be reached."""


class OpenEnvFull(OpenEnvError):
    """The server already plays as many episodes as it allows."""


def _refuse(message: str) -> ActuatorRefusal:
    from actuator.recipes.pipeline import FlowError

    return FlowError(f"transform.environment: {message}")


def _check_url(url: str, *, resolve: bool = True) -> None:
    validate_url_target(
        url, allow_loopback=True, allow_private=False, allowed_schemes=_SCHEMES, resolve_dns=resolve
    )


@dataclasses.dataclass(frozen=True)
class OpenEnvSpec:
    """An ``openenv:`` address: a running server's two URLs, or the image to start one from."""

    raw: str
    transport_kind: str  # "ws", "http" or "docker"
    ws_url: str = ""
    http_base_url: str = ""
    docker_image: str = ""
    container_port: int = 8000
    env_name: str | None = None
    split: str | None = None
    is_hf_space: bool = False

    @property
    def display_name(self) -> str:
        if self.env_name:
            return self.env_name
        if self.docker_image:
            return self.docker_image.rsplit("/", 1)[-1].partition(":")[0] or "docker"
        parts = urlsplit(self.http_base_url)
        host = parts.hostname or "openenv"
        last = parts.path.strip("/").rsplit("/", 1)[-1]
        if last or not unwrap_ip(host):
            return last or host.partition(".")[0]
        return f"{host}:{parts.port}" if parts.port else host

    @property
    def run_name(self) -> str:
        name = self.display_name
        if not (self.env_name or self.docker_image or self.is_hf_space):
            parts = urlsplit(self.http_base_url)
            host = parts.hostname or "openenv"
            host = "localhost" if is_loopback_host(host) else host.lower()
            name = f"{host}-{parts.port}" if parts.port else host
        slug = re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-") or "server"
        return slug if slug.startswith("openenv") else f"openenv-{slug}"


def parse_openenv_spec(spec: str) -> OpenEnvSpec:
    raw = (spec or "").strip()
    target = raw.removeprefix(OPENENV).strip()
    if not target:
        raise _refuse("openenv: specification is empty.")
    if target.startswith("docker://"):
        image, _, query = target.removeprefix("docker://").strip().partition("?")
        asked = dict(parse_qsl(query))
        port = asked.get("port", "8000")
        if not re.fullmatch(r"\S+", image) or not port.isdigit() or not 1 <= int(port) <= 65535:
            raise _refuse(f"invalid Docker target in {raw!r}.")
        return OpenEnvSpec(
            raw,
            "docker",
            docker_image=image,
            container_port=int(port),
            env_name=asked.get("env_name"),
            split=asked.get("split"),
            is_hf_space=image.startswith("registry.hf.space/"),
        )
    parts = urlsplit(target)
    scheme = parts.scheme.lower()
    if scheme not in _SCHEMES or not parts.netloc:
        raise _refuse(f"unsupported openenv target {raw!r}.")
    _check_url(target, resolve=False)
    host = (parts.hostname or "").lower()
    place = parts.netloc
    path = parts.path
    page = re.fullmatch(r"/spaces/([^/]+)/([^/]+)(/.*)?", path)
    if host in ("huggingface.co", "www.huggingface.co") and page:  # a Space's page, not its server
        host = re.sub(r"[^a-z0-9]", "-", f"{page[1]}-{page[2]}".lower()) + ".hf.space"
        place = host
        path = page[3] or ""
        scheme = "https"
    query = parse_qsl(parts.query, keep_blank_values=True)
    asked = dict(query)
    rest = urlencode([pair for pair in query if pair[0] not in ("env_name", "split")])
    path = path.rstrip("/").removesuffix("/ws")
    secure = "s" if scheme in ("https", "wss") else ""
    return OpenEnvSpec(
        raw,
        "ws" if scheme.startswith("ws") else "http",
        ws_url=urlunsplit((f"ws{secure}", place, f"{path}/ws", rest, "")),
        http_base_url=urlunsplit((f"http{secure}", place, path, "", "")).rstrip("/"),
        env_name=asked.get("env_name"),
        split=asked.get("split"),
        is_hf_space=host.endswith(".hf.space"),
    )


_CONTAINERS: set[str] = set()


@atexit.register
def _remove_containers() -> None:
    for container in list(_CONTAINERS):
        docker("rm", "-f", container, timeout=15.0)
        _CONTAINERS.discard(container)


class _Server:
    """One OpenEnv server: its REST and MCP routes, and a WebSocket per episode."""

    def __init__(self, http_url: str, ws_url: str, headers: dict[str, str], timeout: float) -> None:
        self.http_url = http_url
        self.ws_url = ws_url
        self.headers = headers
        self.timeout = timeout

    def request(self, method: str, path: str, body: Any = None) -> Any:
        """A route's JSON answer; ``None`` where the server does not have the route."""
        import httpx

        _check_url(self.http_url)
        try:
            answer = httpx.request(
                method,
                f"{self.http_url}{path}",
                json=body,
                headers=self.headers,
                timeout=self.timeout,
                trust_env=not is_loopback_host(urlsplit(self.http_url).hostname or ""),
                follow_redirects=False,
            )
            if answer.status_code in (404, 405, 501):
                return None
            answer.raise_for_status()
            return answer.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise OpenEnvError(f"{method} {self.http_url}{path}: {exc}") from exc

    def mcp(self, method: str, params: Mapping[str, Any] | None = None) -> Any:
        call = {"jsonrpc": "2.0", "method": method, "params": dict(params or {}), "id": 1}
        answer = self.request("POST", "/mcp", call) or {}
        if answer.get("error"):
            raise OpenEnvError(f"MCP {method} failed: {answer['error']}")
        return answer.get("result") or {}

    def connect(self, session: str | None = None) -> Any:
        from websockets.sync.client import connect

        url = self.ws_url
        if session:
            url += f"{'&' if '?' in url else '?'}session_id={session}"
        _check_url(url)
        local = is_loopback_host(urlsplit(url).hostname or "")
        return connect(
            url,
            open_timeout=min(self.timeout, 10.0),
            close_timeout=5.0,
            max_size=_MOST_BYTES,
            additional_headers=self.headers or None,
            **({"proxy": None} if local else {}),
        )

    def exchange(self, socket: Any, kind: str, data: Mapping[str, Any]) -> dict[str, Any]:
        """Send a ``reset`` or a ``step`` and return the observation, reward and ``done`` it gets."""
        from websockets.exceptions import ConnectionClosed

        with contextlib.suppress(ConnectionClosed):  # a full server says so, then closes
            socket.send(json.dumps({"type": kind, "data": dict(data)}))
        answer = json.loads(socket.recv(timeout=self.timeout))
        said = answer.get("data") or {}
        if answer.get("type") == "error":
            full = said.get("code") == "CAPACITY_REACHED"
            raise (OpenEnvFull if full else OpenEnvError)(said.get("message") or str(said))
        return said


def _start_container(spec: OpenEnvSpec, env: Mapping[str, str]) -> str:
    """Start the server's image on a free local port and return the address it answers at."""
    from actuator.runtime.launch import OPENENV_RUN_LABEL

    if shutil.which("docker") is None:
        raise _refuse(f"{spec.raw}: docker is not on PATH.")
    port = find_free_local_port("127.0.0.1")
    name = f"actuator-openenv-{uuid.uuid4().hex[:12]}"
    tag = os.environ.get("ACTUATOR_RUN_ID") or str(os.getpid())
    given = [part for key, value in env.items() for part in ("-e", f"{key}={value}")]
    _CONTAINERS.add(name)
    named = ["--name", name, "--label", f"{OPENENV_RUN_LABEL}={tag}"]
    reached = ["-p", f"127.0.0.1:{port}:{spec.container_port}"]
    started = docker("run", "-d", *named, *reached, *given, spec.docker_image, timeout=120.0)
    if started is None or started.returncode != 0:
        said = started.stderr.strip() if started is not None else "docker timed out"
        raise _refuse(f"failed to start {spec.docker_image!r}: {said}")
    server = _Server(f"http://127.0.0.1:{port}", "", {}, timeout=2.0)
    end = time.monotonic() + _READY_S
    while time.monotonic() < end:
        try:
            server.request("GET", "/health")
            return f"127.0.0.1:{port}"
        except OpenEnvError as exc:
            logger.debug("OpenEnv readiness pending: %s", exc)
        time.sleep(0.25)
    raise _refuse(f"Docker {spec.docker_image!r} did not become ready.")


def _shown(observation: Any) -> str:
    """What the model reads of an observation."""
    if not isinstance(observation, dict):
        return "" if observation is None else str(observation)
    for field in _TEXT_FIELDS:
        if isinstance(observation.get(field), str) and observation[field].strip():
            return observation[field]
    kept = {k: v for k, v in observation.items() if k not in ("done", "reward", "metadata")}
    return json.dumps(kept, ensure_ascii=False, sort_keys=True) if kept else ""


def _tool(listed: Mapping[str, Any]) -> dict[str, Any]:
    """An MCP tool as the function schema chat templates read."""
    schema = listed.get("inputSchema") or listed.get("input_schema") or listed.get("parameters")
    function = {
        "name": str(listed["name"]),
        "description": str(listed.get("description") or ""),
        "parameters": schema or {"type": "object", "properties": {}},
    }
    return {"type": "function", "function": function}


class OpenEnvAdapter(TrainingEnvironment):
    """Any OpenEnv server. An episode it drops scores NaN; one in which no tool is called, 0."""

    multi_turn = True

    def __init__(
        self,
        spec: str,
        *,
        max_turns: int = 8,
        num_episodes: int = 64,
        seed: int = 42,
        use_http_mcp: bool = False,
        message_timeout_s: float = 60.0,
        headers: Mapping[str, str] | None = None,
        docker_env_vars: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__()
        self.spec = parse_openenv_spec(spec)
        self.name = self.spec.display_name
        self.description = f"OpenEnv ({self.spec.raw})"
        self.max_turns = max_turns
        self._episodes = range(seed, seed + num_episodes)
        self._http_mcp = use_http_mcp
        self._timeout = message_timeout_s
        self._headers = dict(headers or {})
        self._container_env = dict(docker_env_vars or {})

    @functools.cached_property
    def _server(self) -> _Server:
        """The server, started first where the spec names an image."""
        headers = self._headers
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if self.spec.is_hf_space and token and "authorization" not in map(str.lower, headers):
            headers = {**headers, "Authorization": f"Bearer {token}"}
        urls = (self.spec.http_base_url, self.spec.ws_url)
        if self.spec.docker_image:
            address = _start_container(self.spec, self._container_env)
            urls = (f"http://{address}", f"ws://{address}/ws")
        return _Server(*urls, headers, self._timeout)

    @functools.cached_property
    def _about(self) -> dict[str, Any]:
        """What the server reports of itself: name, description, action schema and tools."""
        about: dict[str, Any] = {}
        try:
            about.update(self._server.request("GET", "/metadata") or {})
            about.update(self._server.request("GET", "/schema") or {})
            about.update(self._server.mcp("tools/list"))
        except OpenEnvError as exc:  # an episode says so again if it matters
            logger.debug("OpenEnv server says little about itself: %s", exc)
        return about

    @functools.cached_property
    def tools_schema(self) -> list[dict[str, Any]]:
        return [_tool(tool) for tool in self._about.get("tools", ())]

    @functools.cached_property
    def _tasks(self) -> list[EnvironmentTask]:
        try:
            listed = self._listed_tasks()
        except OpenEnvError as exc:
            raise _refuse(
                f"can't read the tasks of the environment at {self._server.http_url}. "
                f"Check the address, or that its server is running. ({exc})"
            ) from None
        return listed or [
            EnvironmentTask(
                str(self._about.get("description") or self.description),
                metadata={"seed": seed, "openenv_enumerable": False},
                task_id=f"episode_{number}",
            )
            for number, seed in enumerate(self._episodes)
        ]

    def tasks(self) -> list[EnvironmentTask]:
        return list(self._tasks)

    def _listed_tasks(self) -> list[EnvironmentTask]:
        """The tasks of the split asked for (else ``train``), where the server lists them."""
        server = self._server
        names = [self.spec.env_name] if self.spec.env_name else None
        names = names or server.request("GET", "/list_environments")
        if not names:
            return []
        place = f"/{quote(str(names[0]), safe='')}"
        splits = [
            str(split.get("name") or split.get("split") if isinstance(split, dict) else split)
            for split in server.request("GET", f"{place}/splits") or ()
        ]
        if not splits:
            return []
        split = next((name for name in (self.spec.split, "train") if name in splits), splits[0])
        found = (server.request("POST", f"{place}/tasks", {"split": split}) or {}).get("tasks")
        tasks = []
        for number, task in enumerate(found or ()):
            row = task if isinstance(task, dict) else {"prompt": str(task)}
            where = {
                "openenv_split": split,
                "openenv_task_index": row.get("index", number),
                "openenv_enumerable": True,
            }
            tasks.append(
                EnvironmentTask(
                    row.get("prompt") or row.get("instruction") or "",
                    row.get("answer", row.get("solution")),
                    {**row, **where},
                    str(row.get("task_id") or row.get("id") or f"{split}_{number}"),
                    row.get("system_prompt"),
                )
            )
        return tasks

    def _open(self, wanted: Mapping[str, Any]) -> tuple[Any, dict[str, Any]]:
        """A new episode's socket and first observation. Waits a little while the server is full."""
        server = self._server
        session = server.mcp("openenv/session/create").get("session_id") if self._http_mcp else None
        end = time.monotonic() + _FULL_S
        while True:
            socket = server.connect(session)
            try:
                return socket, server.exchange(socket, "reset", wanted)
            except BaseException as exc:
                socket.close()
                if not isinstance(exc, OpenEnvFull):
                    raise
                if time.monotonic() >= end:
                    raise _refuse(
                        f"the environment server at {server.http_url} is full. {exc}"
                    ) from None
            time.sleep(1.0)

    def reset(self, task: EnvironmentTask | Mapping[str, Any]) -> dict[str, Any]:
        from websockets.exceptions import WebSocketException

        about = task.metadata if isinstance(task, EnvironmentTask) else task
        wanted = {
            "seed": about.get("seed"),
            "episode_id": about.get("episode_id"),
            "split": about.get("openenv_split"),
            "index": about.get("openenv_task_index"),
        }
        state: dict[str, Any] = {"task": task, "turns": 0, "calls": 0, "socket": None}
        state.update(done=False, reward=None, error=None, shown="", initial_messages=None)
        try:
            state["socket"], first = self._open({k: v for k, v in wanted.items() if v is not None})
        except (OpenEnvError, WebSocketException, OSError, ValueError) as exc:
            self._lose(state, exc)
            return state
        shown = state["shown"] = self._take(state, first)
        if shown:
            row = task_row(task)
            prompt = row.get("prompt") or ""
            asked = (
                [{"role": "user", "content": prompt}] if isinstance(prompt, str) else list(prompt)
            )
            if not row.get("openenv_enumerable") or not asked:
                state["initial_messages"] = [
                    *[m for m in asked if m["role"] == "system"],
                    {"role": "user", "content": shown},
                ]
            else:
                said = str(asked[-1].get("content") or "")
                state["initial_messages"] = (
                    asked
                    if shown.strip() in said
                    else [*asked[:-1], {**asked[-1], "content": f"{said}\n\n{shown}".strip()}]
                )
        return state

    def _lose(self, state: dict[str, Any], exc: Exception) -> StepResult:
        """End an episode the server dropped."""
        state.update(done=True, error=str(exc) or type(exc).__name__)
        self.causes[type(exc).__name__] += 1
        self.advice = f"The server said: {state['error']}"
        return StepResult("", math.nan, True, info={"error": state["error"]})

    def _take(self, state: dict[str, Any], answer: Mapping[str, Any]) -> str:
        """Keep what an answer says of the episode, and return what it shows the model."""
        if answer.get("reward") is not None:
            state["reward"] = float(answer["reward"])
        state["done"] = bool(answer.get("done"))
        return _shown(answer.get("observation", answer))

    def _reward(self, state: Mapping[str, Any]) -> float:
        return math.nan if state["reward"] is None else state["reward"]

    def step(
        self, state: dict[str, Any], response: str, tool_calls: Sequence[ToolCall] | None = None
    ) -> StepResult:
        from websockets.exceptions import WebSocketException

        state["turns"] += 1
        if state["error"] is not None or state["done"]:
            return StepResult("", self.score(state, response), True)
        calls = list(tool_calls or ()) or parse_tool_calls(response)
        has_tools = bool(self.tools_schema) or self._http_mcp
        if has_tools and not calls:  # the model has given its answer
            state["done"] = True
            untouched = state["reward"] is None and not state["calls"]
            return StepResult("", 0.0 if untouched else self._reward(state), True)
        state["calls"] += 1
        results: list[ToolResult] = []
        try:
            if has_tools:
                results = self._call_tools(state, calls)
                said = "\n".join(
                    f'<tool_response name="{r.name}">{r.content}</tool_response>' for r in results
                )
            else:
                if len(calls) == 1 and calls[0].name in ("step", "act"):
                    action = calls[0].arguments
                else:
                    text = response.strip()
                    written = (
                        text if text.startswith("{") else extract_fenced_block(text, ("json",))
                    )
                    action = None
                    with contextlib.suppress(json.JSONDecodeError):
                        parsed = json.loads(written or "null")
                        if isinstance(parsed, dict) and parsed:
                            action = parsed
                    if action is None:
                        fields = (self._about.get("action") or {}).get("properties") or {}
                        usual = [
                            n
                            for n in ("code", "command", "message", "action", "text")
                            if n in fields
                        ]
                        field = next(iter([*usual, *fields]), "message")
                        fenced = (
                            extract_fenced_block(text, _FENCES[field]) if field in _FENCES else None
                        )
                        action = {field: fenced or text}
                said = self._take(state, self._server.exchange(state["socket"], "step", action))
        except (OpenEnvError, WebSocketException, OSError, ValueError) as exc:
            return self._lose(state, exc)
        over = state["done"] or state["turns"] >= self.max_turns
        return StepResult(said, self._reward(state), over, tool_results=results)

    def _call_tools(self, state: dict[str, Any], calls: Sequence[ToolCall]) -> list[ToolResult]:
        results = []
        for call in calls:
            if self._http_mcp:
                named = {"name": call.name, "arguments": call.arguments}
                answer = self._server.mcp("tools/call", named)
            else:
                action = {"type": "call_tool", "tool_name": call.name, "arguments": call.arguments}
                answer = self._server.exchange(state["socket"], "step", action)
            self._take(state, answer)
            said = answer.get("observation", answer)
            said = said if isinstance(said, str) else json.dumps(said, ensure_ascii=False)
            results.append(ToolResult(call.call_id, call.name, said))
            if state["done"]:
                break
        return results

    def score(self, state: Any, completion: Any, task: Any = None) -> float:
        if state["error"] is not None:
            return math.nan
        if state["turns"] == 0 and not state["done"]:  # the answer is the episode's only action
            return self.step(state, completion_text(completion)).reward
        if state["reward"] is None:
            self.causes["NoReward"] += 1
            self.advice = "The server gave its episodes no reward."
        return self._reward(state)

    def close_episode(self, state: Any) -> None:
        socket = state["socket"]
        state["socket"] = None
        if socket is not None:
            with contextlib.suppress(OSError, RuntimeError):
                socket.close()

    def close(self) -> None:
        _remove_containers()

    def reward_func(self) -> EnvironmentReward:
        name = str(self._about.get("name") or self.name)
        return EnvironmentReward(self, f"openenv_{re.sub(r'[^A-Za-z0-9_]', '_', name)}")

    def scores(
        self,
        completions: Sequence[Any],
        *,
        environments: Sequence[Any] | None = None,
        **columns: Any,
    ) -> list[float]:
        if environments is None:
            return super().scores(completions, **columns)
        return [env._score(said) for env, said in zip(environments, completions, strict=True)]

    def trl_environment_factory(self) -> type:
        """The class TRL plays episodes with. Each of the server's tools is a method of it."""
        tools = [_tool_method(tool["function"]) for tool in self.tools_schema]
        members = {"_env": self, **{tool.__name__: tool for tool in tools}}
        return type("OpenEnvEpisode", (_Episode if tools else _ActEpisode,), members)


class _Episode:
    """One episode as TRL plays it. Its public methods are the model's tools."""

    _env: OpenEnvAdapter
    _state: dict[str, Any] | None = None

    def reset(self, **row: Any) -> str:
        self._end()
        self._state = self._env.reset(row)
        if self._state["error"] is not None:
            return f"Reset failed: {self._state['error']}"
        shown = self._state["shown"]
        return f"\n\n{shown}" if shown and row.get("prompt") else shown  # TRL adds it to the prompt

    def _use(self, reply: str, calls: Sequence[ToolCall] | None = None) -> str:
        done = self._env.step(self._state, reply, calls)
        return f"Error: {done.info['error']}" if "error" in done.info else done.observation

    def _score(self, completion: Any) -> float:
        if self._state is None:
            return math.nan
        reward = self._env.score(self._state, completion)
        self._end()
        return reward

    def _end(self) -> None:
        if self._state is not None:
            self._env.close_episode(self._state)
            self._state = None

    def __del__(self) -> None:
        if not sys.is_finalizing():
            self._end()


class _ActEpisode(_Episode):
    """The episode of a server without tools of its own."""

    def act(self, action: str) -> str:
        """Send an action string or JSON payload to the OpenEnv server.

        Args:
            action: Text, code, or JSON action payload.
        """
        return self._use(action)


def _tool_method(tool: Mapping[str, Any]) -> Callable[..., str]:
    """A server's tool as a method with the signature and docstring TRL describes it by."""
    fields = tool["parameters"].get("properties") or {}
    required = set(tool["parameters"].get("required") or ())
    params = [inspect.Parameter("self", inspect.Parameter.POSITIONAL_ONLY)]
    lines = [tool["description"].strip() or f"Invoke the {tool['name']} tool.", ""]
    if fields:
        lines.append("Args:")
    for name in sorted(fields, key=lambda name: name not in required):
        about = fields[name]
        kinds = about.get("type", "string")
        kinds = [kinds] if isinstance(kinds, str) else [kind for kind in kinds if kind != "null"]
        kind = _PYTHON_TYPES.get(kinds[0] if kinds else "string", str)
        default = inspect.Parameter.empty if name in required else about.get("default")
        params.append(
            inspect.Parameter(
                name,
                inspect.Parameter.KEYWORD_ONLY,
                default=default,
                annotation=kind if name in required else kind | None,
            )
        )
        lines.append(f"    {name}: {about.get('description') or f'The {name} parameter.'}")

    def call(self: _Episode, /, **arguments: Any) -> str:
        given = {k: v for k, v in arguments.items() if v is not None or k in required}
        return self._use("", [ToolCall(tool["name"], given)])

    safe = re.sub(r"\W", "_", tool["name"]).lstrip("_")
    call.__name__ = safe if safe.isidentifier() and safe != "reset" else f"tool_{safe}"
    call.__doc__ = "\n".join(lines)
    call.__signature__ = inspect.Signature(params, return_annotation=str)
    call.__annotations__ = {param.name: param.annotation for param in params[1:]} | {"return": str}
    return call


def openenv_unavailable(spec: str) -> str | None:
    try:
        parsed = parse_openenv_spec(spec)
    except ActuatorRefusal as exc:
        return str(exc)
    missing = [name for name in ("websockets", "httpx") if importlib.util.find_spec(name) is None]
    if missing:
        return (
            f"transform.environment: {spec} requires {' and '.join(missing)}: "
            f"{install_command('openenv')}."
        )
    if parsed.docker_image and shutil.which("docker") is None:
        return f"transform.environment: {spec}: docker is not on PATH."
    return None


def load_openenv_environment(spec: str, **options: Any) -> OpenEnvAdapter:
    return OpenEnvAdapter(spec, **options)
