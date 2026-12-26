"""The proxy an external agent plays its episodes through, recorded token by token."""

from __future__ import annotations

import copy
import dataclasses
import json
import math
from collections.abc import AsyncIterator, Callable, Mapping
from datetime import UTC, datetime
from typing import Any

from actuator.proxy.dialects import sse_block
from actuator.proxy.policy import CAPTURE_POLICY, CHAT_PATH, MODELS_PATH
from actuator.proxy.relay import json_response, raw_response
from actuator.proxy.server import DEFAULT_MAX_REQUEST_BYTES, CaptureProxyServer, ProxyRefusal
from actuator.proxy.store import TurnRecord

ROLLOUT_STREAM_SCHEMA = "benchflow.rollout-stream.v1"
_COMPLETIONS = "/v1/completions"


@dataclasses.dataclass(frozen=True)
class Turn:
    """One model reply: the exact tokens it read and wrote."""

    prompt_ids: list[int]
    output_ids: list[int]
    logprobs: list[float]
    text: str
    policy_version: int

    @property
    def exact(self) -> bool:
        """Whether the server reported every token this turn would train on."""
        return bool(
            self.prompt_ids
            and self.output_ids
            and len(self.output_ids) == len(self.logprobs)
            and all(map(math.isfinite, self.logprobs))
        )


class Episode:
    """The turns of one episode, in the order they were answered."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.model: str | None = None
        self.turns: list[Turn] = []

    @property
    def trained(self) -> list[Turn]:
        return [turn for turn in self.turns if turn.exact]

    @property
    def last_text(self) -> str:
        return self.turns[-1].text if self.turns else ""

    def _sequences(self) -> list[dict[str, Any]]:
        """The turns as training sequences: one continues while each prompt extends the last."""
        made: list[dict[str, Any]] = []
        seen: list[int] | None = None
        for number, turn in enumerate(self.turns):
            if not turn.exact:
                continue
            if seen is None or turn.prompt_ids[: len(seen)] != seen:
                made.append(
                    {
                        "prompt_ids": turn.prompt_ids,
                        "completion_ids": [],
                        "completion_mask": [],
                        "completion_logprobs": [],
                        "calls": [],
                        "policy_version": turn.policy_version,
                    }
                )
                read = []
            else:
                read = turn.prompt_ids[len(seen) :]
            row = made[-1]
            row["completion_ids"] += read + turn.output_ids
            row["completion_mask"] += [0] * len(read) + [1] * len(turn.output_ids)
            row["completion_logprobs"] += [0.0] * len(read) + turn.logprobs
            row["calls"].append(number)
            row.update(end_policy_version=turn.policy_version, text=turn.text)
            seen = turn.prompt_ids + turn.output_ids
        return made

    def record(self, task: Any, reward: float | None) -> dict[str, Any]:
        """The episode as a line of the run's ``rollouts.jsonl``."""
        sequences = self._sequences()
        outcome = "unscored" if reward is None else "pass" if reward > 0 else "fail"
        return {
            "schema": ROLLOUT_STREAM_SCHEMA,
            "rollout": self.name,
            "task": task,
            "model": self.model,
            "reward": reward,
            "scored": reward is not None,
            "outcome": outcome,
            "finished_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "training_grade": len(sequences) == 1 and all(turn.exact for turn in self.turns),
            "sequences": sequences,
        }


class EpisodeStore:
    """The episodes being played: where the proxy stores its turns, instead of a database."""

    def __init__(self) -> None:
        self.playing: dict[str, Episode] = {}

    def enqueue_turn(self, turn: TurnRecord) -> bool:
        episode = self.playing.get(turn.session_id)
        if episode is None or turn.status_code != 200:
            return False
        given = turn.logprobs or {}
        logprobs = given.get("token_logprobs") or [
            token.get("logprob") for token in given.get("content") or ()
        ]
        known = all(value is not None for value in logprobs)
        asked = turn.request_body.get("prompt")
        episode.turns.append(
            Turn(
                turn.prompt_token_ids or (asked if isinstance(asked, list) else []),
                turn.completion_token_ids or [],
                [float(value) for value in logprobs] if known else [],
                turn.assistant_text,
                turn.metadata["policy_version"],
            )
        )
        return True

    def flush(self, timeout_s: float = 0.0) -> bool:
        return True

    def stats(self) -> dict[str, int]:
        return {"playing": len(self.playing)}


class _Translated:
    """A call in the words of another API, asked as a chat completion: only that route of vLLM
    reports every token. OpenEnv translates it there and back."""

    def __init__(self, path: str, asked: dict[str, Any], model: str, level: str) -> None:
        from openenv.core.harness.capture import detection, dialects, server, upstream

        self.asked = copy.deepcopy(asked)
        self.kind = detection.detect(path, {}, asked)
        self._words = dialects.TransformManager().get(self.kind)
        self.chat = self._words.transform_request({**asked, "_served_model": model})
        server.normalise_for_capture(self.chat)
        upstream.prepare_request(self.chat, capture_level=level)

    async def answer(self, reply: dict[str, Any]) -> Any:
        from openenv.core.harness.capture import server, sse

        if self.asked.get("stream"):
            events = sse.replay(self.kind, self._words, reply, self.asked)
            return raw_response((e.encode() async for e in events), media_type="text/event-stream")
        body = self._words.transform_response(reply, self.asked)
        server.normalise_client_payload(body, self.kind)
        return json_response(body)


def _refused(status: int, message: str) -> ProxyRefusal:
    return ProxyRefusal(status, {"error": {"message": message}})


class AgentProxy(CaptureProxyServer):
    """The capture proxy in front of the policy being trained.

    Each episode has its own key. The run, not the agent, decides the model, the sampling and how
    many tokens an episode may write, and every reply's token ids are kept to train on.
    """

    policy = dataclasses.replace(CAPTURE_POLICY, name="agent", label="Agent proxy")

    level = "tokens"

    def __init__(
        self,
        upstream_url: str,
        *,
        model: str,
        sampling: Mapping[str, Any],
        max_completion_tokens: int,
        run_id: str,
        policy_version: Callable[[], int],
        timeout: float,
    ) -> None:
        episodes = EpisodeStore()
        super().__init__(
            upstream_url,
            port=0,
            store=episodes,
            upstream_timeout_s=timeout,
            max_capture_bytes=DEFAULT_MAX_REQUEST_BYTES,
        )
        self.model = model
        self._playing = episodes.playing
        self._sampling = {key: value for key, value in sampling.items() if value is not None}
        self._max_tokens = max_completion_tokens
        self._run_id = run_id
        self._policy_version = policy_version
        self._salted = True

    def open_session(self, name: str) -> str:
        """Start recording the episode ``name``; the key its agent must use."""
        self._playing[name] = Episode(name)
        return self.auth.issue_session_token(name)

    def close_session(self, name: str) -> Episode:
        return self._playing.pop(name)

    def _left(self, episode: Any) -> int:
        """How many tokens the episode's next reply may have."""
        return self._max_tokens - sum(len(turn.output_ids) for turn in episode.turns)

    async def accept_request(self, request: Any) -> Any:
        call = await super().accept_request(request)
        call.asked = call.turn.request_body
        call.translated = None
        if call.path == MODELS_PATH:
            return call
        episode = self._playing.get(call.turn.session_id)
        if episode is None:
            raise _refused(404, "this episode is over")
        asked = call.asked
        if call.turn.dialect != "openai_chat":
            call.translated = _Translated(call.path, asked, self.model, self.level)
            call.path = CHAT_PATH
            call.turn.dialect = "openai_chat"
            asked = call.turn.request_body = call.translated.chat
        if asked.get("n") not in (None, 1):
            raise _refused(400, "n=1 only")
        left = self._left(episode)
        if left <= 0:
            raise _refused(400, "this episode has used up its completion tokens")
        limit = asked.get("max_completion_tokens") or asked.get("max_tokens") or left
        version = self._policy_version()
        dropped = ("max_completion_tokens", "stream", "stream_options", "cache_salt")
        body = {
            **{key: value for key, value in asked.items() if key not in dropped},
            **self._sampling,
            "model": self.model,
            "max_tokens": min(int(limit), left),
            "return_token_ids": True,
            "logprobs": 1 if call.path == _COMPLETIONS else True,
        }
        if self._salted:  # vLLM must not answer from the prefix cache of an earlier policy
            body["cache_salt"] = f"{self._run_id}:v{version}"
        call.turn.request_body = body
        call.body = json.dumps(body, separators=(",", ":")).encode()
        call.streaming = False
        call.turn.model = episode.model = self.model
        call.turn.metadata["policy_version"] = version
        return call

    async def _ask(self, call: Any, pool: Any) -> Any:
        """The server's own reply, before it is put in the agent's words."""
        answer = await super().forward_request(call, pool)
        if answer.status_code in (400, 422) and call.path != MODELS_PATH:
            body = json.loads(call.body)
            if body.pop("cache_salt", None) is not None:  # not every server knows the field
                call.body = json.dumps(body, separators=(",", ":")).encode()
                answer = await super().forward_request(call, pool)
                self._salted = answer.status_code in (400, 422)
        return answer

    async def forward_request(self, call: Any, pool: Any) -> Any:
        answer = await self._ask(call, pool)
        if answer.status_code != 200 or call.path == MODELS_PATH:
            return answer
        reply = json.loads(answer.body)
        if call.translated:
            return await call.translated.answer(reply)
        extra = {"return_token_ids": ("prompt_token_ids", "token_ids"), "logprobs": ("logprobs",)}
        unasked = {f for k, fs in extra.items() if not call.asked.get(k) for f in fs}
        reply = {
            **{k: v for k, v in reply.items() if k not in unasked},
            "choices": [{k: v for k, v in c.items() if k not in unasked} for c in reply["choices"]],
        }
        if call.turn.streamed:
            for choice in reply["choices"]:
                if "message" in choice:
                    reply["object"] = "chat.completion.chunk"
                    choice["delta"] = choice.pop("message")
                    for index, tc in enumerate(choice["delta"].get("tool_calls") or ()):
                        tc["index"] = index

            async def one_chunk() -> AsyncIterator[bytes]:
                yield f"{sse_block(reply)}data: [DONE]\n\n".encode()

            return raw_response(one_chunk(), media_type="text/event-stream")
        return json_response(reply)
