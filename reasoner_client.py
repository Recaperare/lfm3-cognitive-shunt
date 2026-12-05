from __future__ import annotations

import json
import logging
import re
from collections import deque
from dataclasses import dataclass
from typing import AsyncGenerator, Deque, Dict, List, Tuple

import httpx

from config import ReasonerConfig, ReasoningModeConfig

logger = logging.getLogger("LFM3-Reasoner")

_OPEN_TAG = "<think>"
_CLOSE_TAG = "</think>"

_ABBREVIATIONS = {
    "dr", "mr", "mrs", "ms", "prof", "sr", "jr", "st", "vs", "etc",
    "fig", "no", "inc", "ltd", "est", "approx", "e.g", "i.e",
    "u.s", "u.k", "a.m", "p.m", "gen", "col", "lt", "sgt",
}

# Never matches end-of-buffer ($) during streaming — only real whitespace/newline boundaries
_CANDIDATE_BOUNDARY_RE = re.compile(r'([.!?]+["\')\]]*\s+|\n+)')


def _trailing_tag_prefix_len(text: str, tag: str) -> int:
    max_k = min(len(text), len(tag) - 1)
    for k in range(max_k, 0, -1):
        if text.endswith(tag[:k]):
            return k
    return 0


class ThinkStreamDemuxer:
    """
    Tag-safe state machine that separates inline <think>...</think> blocks from
    spoken content even when tags are split across SSE token boundaries.
    """

    def __init__(self) -> None:
        self.in_think = False
        self._pending = ""

    def feed(self, text: str) -> List[Tuple[str, str]]:
        events: List[Tuple[str, str]] = []
        if not text:
            return events

        self._pending += text
        while self._pending:
            if not self.in_think:
                idx = self._pending.find(_OPEN_TAG)
                if idx != -1:
                    if idx > 0:
                        events.append(("content", self._pending[:idx]))
                    self._pending = self._pending[idx + len(_OPEN_TAG):]
                    self.in_think = True
                    continue

                hold = _trailing_tag_prefix_len(self._pending, _OPEN_TAG)
                emit_len = len(self._pending) - hold
                if emit_len > 0:
                    events.append(("content", self._pending[:emit_len]))
                    self._pending = self._pending[emit_len:]
                break
            else:
                idx = self._pending.find(_CLOSE_TAG)
                if idx != -1:
                    if idx > 0:
                        events.append(("thought", self._pending[:idx]))
                    self._pending = self._pending[idx + len(_CLOSE_TAG):]
                    self.in_think = False
                    continue

                hold = _trailing_tag_prefix_len(self._pending, _CLOSE_TAG)
                emit_len = len(self._pending) - hold
                if emit_len > 0:
                    events.append(("thought", self._pending[:emit_len]))
                    self._pending = self._pending[emit_len:]
                break

        return events

    def flush(self) -> List[Tuple[str, str]]:
        if not self._pending:
            return []
        kind = "thought" if self.in_think else "content"
        out = [(kind, self._pending)]
        self._pending = ""
        return out


class StreamingSentenceSplitter:
    """
    Abbreviation- and number-safe clause splitter for live SSE token streams.
    Protects decimals (3.14), versions (v1.5), initials (J. Smith), and titles (Dr.).
    """

    def __init__(self, min_chars: int = 14) -> None:
        self.min_chars = min_chars
        self._buf = ""

    @staticmethod
    def _is_false_period_boundary(prefix: str, punct: str) -> bool:
        if not punct.startswith("."):
            return False
        if punct.startswith(".."):
            # Ellipsis mid-sentence ("Well... okay")
            return True
        stripped = prefix.rstrip()
        if not stripped:
            return True
        last_token = stripped.split()[-1].strip("\"'([{").lower()
        if last_token in _ABBREVIATIONS:
            return True
        if len(last_token) == 1 and last_token.isalpha():
            return True
        if last_token.isdigit():
            # Protects numbered list prefixes ("1. First...")
            return True
        return False

    def feed(self, text: str) -> List[str]:
        if not text:
            return []
        self._buf += text
        sentences: List[str] = []
        search_from = 0

        while True:
            match = _CANDIDATE_BOUNDARY_RE.search(self._buf, pos=search_from)
            if not match:
                break

            token = match.group(1)
            punct = token.strip()
            candidate_raw = self._buf[:match.end()]
            prefix_before_punct = self._buf[:match.start()]

            if "\n" not in token and self._is_false_period_boundary(prefix_before_punct, punct):
                search_from = match.end()
                continue

            sentence = candidate_raw.strip()
            if len(sentence) < self.min_chars and "\n" not in token:
                search_from = match.end()
                continue

            if sentence:
                sentences.append(sentence)
            self._buf = self._buf[match.end():]
            search_from = 0

        return sentences

    def flush(self) -> List[str]:
        tail = self._buf.strip()
        self._buf = ""
        return [tail] if tail else []


class ConversationHistory:
    """Rolling FIFO multi-turn memory bounded by approximate token count (~4 chars/token)."""

    def __init__(self, max_tokens: int = 2200) -> None:
        self.max_tokens = max_tokens
        self._turns: Deque[Tuple[str, str]] = deque()

    @staticmethod
    def _est_tokens(text: str) -> int:
        return max(1, len(text) // 4 + 4)

    def add_turn(self, user_content: str, assistant_reply: str) -> None:
        if not user_content.strip() or not assistant_reply.strip():
            return
        self._turns.append((user_content.strip(), assistant_reply.strip()))
        self._trim()

    def _trim(self) -> None:
        while len(self._turns) > 1 and self.estimated_tokens > self.max_tokens:
            self._turns.popleft()

    @property
    def turn_count(self) -> int:
        return len(self._turns)

    @property
    def estimated_tokens(self) -> int:
        return sum(self._est_tokens(u) + self._est_tokens(a) for u, a in self._turns)

    def clear(self) -> None:
        self._turns.clear()

    def build_messages(self, system_prompt: str, current_user_prompt: str) -> List[Dict[str, str]]:
        msgs: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for u, a in self._turns:
            msgs.append({"role": "user", "content": u})
            msgs.append({"role": "assistant", "content": a})
        msgs.append({"role": "user", "content": current_user_prompt})
        return msgs


@dataclass
class StreamEvent:
    kind: str       # "thought" | "sentence" | "meta" | "error"
    text: str = ""
    finish_reason: str | None = None


class ReasonerClient:
    """Persistent async HTTP client for standalone llama-server.exe on port 8083."""

    def __init__(self, cfg: ReasonerConfig) -> None:
        self.cfg = cfg
        self._client: httpx.AsyncClient | None = None

    async def start(self) -> None:
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(self.cfg.timeout_seconds, connect=5.0),
            limits=httpx.Limits(max_keepalive_connections=4, max_connections=8),
        )

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def get_mode(self, mode_name: str) -> Tuple[str, ReasoningModeConfig]:
        if mode_name in self.cfg.modes:
            return mode_name, self.cfg.modes[mode_name]
        fallback = self.cfg.default_mode if self.cfg.default_mode in self.cfg.modes else next(iter(self.cfg.modes))
        return fallback, self.cfg.modes[fallback]

    async def check_health(self) -> Dict[str, object]:
        if self._client is None:
            return {"reachable": False, "status": "client_not_started"}
        try:
            r = await self._client.get(self.cfg.health_url, timeout=2.0)
            return {"reachable": r.status_code == 200, "http_status": r.status_code, "body": r.text[:120]}
        except Exception as exc:
            return {"reachable": False, "error": str(exc)}

    async def stream_turn(
        self,
        messages: List[Dict[str, str]],
        mode_name: str,
    ) -> AsyncGenerator[StreamEvent, None]:
        if self._client is None:
            raise RuntimeError("ReasonerClient not started")

        _, mode_cfg = self.get_mode(mode_name)
        payload = {
            "model": self.cfg.model_name,
            "messages": messages,
            "max_tokens": mode_cfg.max_tokens,
            "stream": True,
            "temperature": self.cfg.temperature,
            "cache_prompt": True,
            "chat_template_kwargs": {
                "enable_thinking": mode_cfg.enable_thinking,
            },
        }

        demuxer = ThinkStreamDemuxer()
        splitter = StreamingSentenceSplitter(min_chars=self.cfg.min_clause_chars)
        finish_reason: str | None = None

        try:
            async with self._client.stream("POST", self.cfg.completions_url, json=payload) as response:
                if response.status_code != 200:
                    body = (await response.aread()).decode("utf-8", errors="replace")[:300]
                    yield StreamEvent(kind="error", text=f"Reasoner HTTP {response.status_code}: {body}")
                    return

                async for raw_line in response.aiter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data: "):
                        continue

                    data_str = line[6:]
                    if data_str == "[DONE]":
                        break

                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    choices = chunk.get("choices")
                    if not choices:
                        continue

                    choice = choices[0]
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]

                    delta = choice.get("delta", {})

                    # Channel 1: Native llama-server separated reasoning field
                    reasoning_chunk = delta.get("reasoning_content") or delta.get("thinking")
                    if reasoning_chunk:
                        yield StreamEvent(kind="thought", text=reasoning_chunk)

                    # Channel 2: Content field (still demuxed for inline <think> tags)
                    content = delta.get("content")
                    if content:
                        for ev_kind, ev_text in demuxer.feed(content):
                            if ev_kind == "thought":
                                yield StreamEvent(kind="thought", text=ev_text)
                            else:
                                for sentence in splitter.feed(ev_text):
                                    yield StreamEvent(kind="sentence", text=sentence)

        except httpx.ConnectError:
            yield StreamEvent(
                kind="error",
                text=f"Cannot reach llama-server at {self.cfg.base_url}. Is the reasoner running?",
            )
            return
        except httpx.ReadTimeout:
            yield StreamEvent(kind="error", text="Reasoner stream timed out.")
            return

        # Flush demuxer + clause tail on clean EOF
        for ev_kind, ev_text in demuxer.flush():
            if ev_kind == "thought":
                yield StreamEvent(kind="thought", text=ev_text)
            else:
                for sentence in splitter.feed(ev_text):
                    yield StreamEvent(kind="sentence", text=sentence)

        for tail_sentence in splitter.flush():
            yield StreamEvent(kind="sentence", text=tail_sentence)

        yield StreamEvent(kind="meta", finish_reason=finish_reason)