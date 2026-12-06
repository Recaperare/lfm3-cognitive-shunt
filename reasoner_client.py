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

_CANDIDATE_BOUNDARY_RE = re.compile(r'([.!?]+["\')\]]*\s+|\n+)')
_CLAUSE_BOUNDARY_RE = re.compile(r'([,;:]\s+|\s+—\s+|\s+--\s+)')
_PHATIC_CLEAN_RE = re.compile(r"[^a-z0-9'\s]+")

# Phatic / social utterance catalog for fast deliberation bypass.
# Intentionally excludes bare "yes"/"no"/"sure"/"go ahead" so greenlighting a
# substantive follow-up still receives full reasoning.
_PHATIC_GREETING_QUESTIONS = (
    "how are you",
    "how are you doing",
    "how ya doing",
    "how you doing",
    "how's it going",
    "hows it going",
    "how is it going",
    "how's everything",
    "hows everything",
    "how is everything",
    "how's everything going",
    "how is everything going",
    "how have you been",
    "how've you been",
    "how's your day",
    "how is your day",
    "how's your day going",
    "how is your day going",
    "how's your morning",
    "how's your afternoon",
    "how's your evening",
    "how's your night",
    "what's up",
    "whats up",
    "what is up",
    "what's new",
    "whats new",
    "you there",
    "are you there",
)

_PHATIC_CORE_PHRASES = (
    # Greetings & openers
    "hi", "hey", "hello", "hiya", "howdy", "yo",
    "hi there", "hey there", "hello there",
    "good morning", "good afternoon", "good evening", "morning",
    "nice to see you", "good to see you", "great to see you",
    "good to hear from you", "nice to hear from you",
    "good to talk to you", "nice talking to you", "good talking to you",
    "welcome back", "i'm back", "im back",
    # Acknowledgments, gratitude & conversational backchannels
    "thanks", "thank you", "thank you so much", "thank you very much",
    "thanks so much", "thanks a lot", "thanks a ton", "thanks a bunch",
    "many thanks", "thanks again", "thank you again",
    "appreciate it", "i appreciate it", "i appreciate that",
    "really appreciate it", "really appreciate that", "much appreciated", "appreciated",
    "sounds good", "sounds great", "sounds good to me",
    "that sounds good", "that sounds great",
    "looks good", "that looks good",
    "works for me", "that works", "that works for me",
    "got it", "gotcha", "i got it", "understood", "copy that", "roger", "roger that",
    "noted", "good to know",
    "makes sense", "that makes sense", "totally makes sense", "fair enough",
    "that's helpful", "thats helpful", "very helpful", "super helpful", "really helpful", "helpful",
    "all good", "we're good", "were good", "i'm good", "im good",
    "all set", "i'm all set", "im all set", "we're all set", "were all set",
    "okay", "ok", "okey dokey", "alright", "all right", "alrighty", "right on",
    "cool", "awesome", "great", "nice", "perfect", "wonderful", "fantastic", "lovely", "sweet",
    "sure thing", "for sure", "of course",
    "no problem", "no worries", "you're welcome", "youre welcome", "my pleasure", "anytime",
    "good point", "good call", "good idea", "agreed", "i agree", "definitely", "absolutely", "totally", "exactly",
    # Closings & sign-offs
    "bye", "bye bye", "goodbye", "good bye",
    "see you", "see ya", "see you later", "see ya later", "see you soon",
    "see you tomorrow", "see you next time",
    "talk to you later", "talk to you soon", "talk later", "talk soon",
    "catch you later", "catch ya later", "until next time", "later",
    "good night", "goodnight", "night", "night night",
    "take care", "be well", "stay safe", "stay well",
    "have a good one", "have a great one",
    "have a good day", "have a great day", "have a nice day",
    "have a good night", "have a great night",
    "have a good evening", "have a great evening",
    "have a good weekend", "have a great weekend",
    "cheers", "peace", "signing off",
    "that's all", "thats all", "that's it", "thats it",
    "that's all for now", "thats all for now", "nothing else",
)

# Softeners allowed ONLY when paired with at least one core phatic phrase or greeting question.
_PHATIC_SOFTENERS = (
    "oh", "ah", "aha", "well", "so", "and", "yeah", "yep", "yup", "yes",
    "um", "uh", "hmm", "really", "very", "too", "again", "now", "then",
    "there", "here", "man", "friend", "buddy", "pal", "mate", "my",
    "today", "tonight", "anyway", "anyways",
)


def _build_phatic_index() -> Dict[str, List[Tuple[Tuple[str, ...], str]]]:
    index: Dict[str, List[Tuple[Tuple[str, ...], str]]] = {}

    def _add_group(phrases: Tuple[str, ...], category: str) -> None:
        for phrase in phrases:
            toks = tuple(phrase.split())
            if toks:
                index.setdefault(toks[0], []).append((toks, category))

    _add_group(_PHATIC_GREETING_QUESTIONS, "greeting_q")
    _add_group(_PHATIC_CORE_PHRASES, "core")
    _add_group(_PHATIC_SOFTENERS, "softener")

    for first_tok in index:
        index[first_tok].sort(key=lambda item: len(item[0]), reverse=True)
    return index


_PHATIC_INDEX = _build_phatic_index()


def is_phatic_turn(text: str, max_words: int = 10) -> bool:
    """
    Return True when `text` consists exclusively of short social acknowledgments,
    greetings, or closings that do not benefit from multi-second deliberation.
    """
    raw = text.strip()
    if not raw:
        return False

    has_question_mark = "?" in raw
    normalized = (
        raw.lower()
        .replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u2014", " ")
        .replace("\u2013", " ")
        .replace("-", " ")
    )
    cleaned = _PHATIC_CLEAN_RE.sub(" ", normalized)
    tokens = tuple(tok.strip("'") for tok in cleaned.split() if tok.strip("'"))

    n = len(tokens)
    if n == 0 or n > max_words:
        return False

    memo: Dict[Tuple[int, bool, bool], bool] = {}

    def _dfs(idx: int, saw_core: bool, saw_greeting_q: bool) -> bool:
        if idx == n:
            if has_question_mark:
                return saw_greeting_q
            return saw_core or saw_greeting_q

        state = (idx, saw_core, saw_greeting_q)
        if state in memo:
            return memo[state]

        for phrase, category in _PHATIC_INDEX.get(tokens[idx], ()):
            end = idx + len(phrase)
            if end <= n and tokens[idx:end] == phrase:
                if _dfs(
                    end,
                    saw_core or category == "core",
                    saw_greeting_q or category == "greeting_q",
                ):
                    memo[state] = True
                    return True

        memo[state] = False
        return False

    return _dfs(0, False, False)


def _trailing_tag_prefix_len(text: str, tag: str) -> int:
    max_k = min(len(text), len(tag) - 1)
    for k in range(max_k, 0, -1):
        if text.endswith(tag[:k]):
            return k
    return 0


class ThinkStreamDemuxer:
    """Separates inline <think>...</think> blocks from spoken content across SSE chunk boundaries."""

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
    """Abbreviation- and number-safe clause splitter for low-latency live TTS."""

    def __init__(
        self,
        min_chars: int = 12,
        first_clause_chars: int = 24,
        clause_chars: int = 65,
    ) -> None:
        self.min_chars = min_chars
        self.first_clause_chars = first_clause_chars
        self.clause_chars = clause_chars
        self._buf = ""
        self._emitted_count = 0

    @staticmethod
    def _is_false_period_boundary(prefix: str, punct: str) -> bool:
        if not punct.startswith("."):
            return False
        if punct.startswith(".."):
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
            return True
        return False

    def _active_clause_threshold(self) -> int:
        return self.first_clause_chars if self._emitted_count == 0 else self.clause_chars

    def feed(self, text: str) -> List[str]:
        if not text:
            return []
        self._buf += text
        chunks: List[str] = []
        search_from = 0

        while True:
            match = _CANDIDATE_BOUNDARY_RE.search(self._buf, pos=search_from)
            if match:
                token = match.group(1)
                punct = token.strip()
                prefix_before_punct = self._buf[:match.start()]

                if "\n" not in token and self._is_false_period_boundary(prefix_before_punct, punct):
                    search_from = match.end()
                    continue

                sentence = self._buf[:match.end()].strip()
                if len(sentence) < self.min_chars and "\n" not in token:
                    search_from = match.end()
                    continue

                if sentence:
                    chunks.append(sentence)
                    self._emitted_count += 1
                self._buf = self._buf[match.end():]
                search_from = 0
                continue

            threshold = self._active_clause_threshold()
            if len(self._buf) >= threshold:
                clause_match = _CLAUSE_BOUNDARY_RE.search(self._buf, pos=max(0, threshold - 10))
                if clause_match:
                    clause = self._buf[:clause_match.end()].strip()
                    if len(clause) >= self.min_chars:
                        chunks.append(clause)
                        self._emitted_count += 1
                        self._buf = self._buf[clause_match.end():]
                        search_from = 0
                        continue

            break

        return chunks

    def flush(self) -> List[str]:
        tail = self._buf.strip()
        self._buf = ""
        if tail:
            self._emitted_count += 1
            return [tail]
        return []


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

    def recent_assistant_lengths(self, window: int = 2) -> List[int]:
        """Read-only character lengths of the most recent `window` assistant replies."""
        if window <= 0 or not self._turns:
            return []
        recent = list(self._turns)[-window:]
        return [len(assistant_reply) for _, assistant_reply in recent]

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

    def should_bypass_deliberation(
        self,
        mode_cfg: ReasoningModeConfig,
        user_text: str,
        has_vision: bool = False,
    ) -> bool:
        """Skip thinking on short phatic greetings, acknowledgments, and sign-offs."""
        if not self.cfg.social_bypass_enabled:
            return False
        if not mode_cfg.enable_thinking or has_vision:
            return False
        return is_phatic_turn(user_text, max_words=self.cfg.social_bypass_max_words)

    def should_apply_length_nudge(
        self,
        mode_name: str,
        history: ConversationHistory,
        user_text: str,
        has_vision: bool = False,
    ) -> bool:
        """
        Detect sustained multi-turn reply-length creep in conversational modes
        without interfering with deep mode, visual grounding, or long user prompts.
        """
        if not self.cfg.length_creep_guard or has_vision:
            return False
        if mode_name not in self.cfg.length_creep_modes:
            return False
        if len(user_text.strip()) > 240:
            return False

        window = max(1, self.cfg.length_creep_window)
        recent_lens = history.recent_assistant_lengths(window)
        if len(recent_lens) < window:
            return False

        trigger = self.cfg.length_creep_trigger_chars
        avg_len = sum(recent_lens) / len(recent_lens)
        min_len = min(recent_lens)
        return avg_len >= trigger and min_len >= int(trigger * 0.65)

    @staticmethod
    def attach_cadence_nudge(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """
        Append a gentle, positive-steered spoken-cadence reminder to the tail of the
        outgoing user turn only. Leaves ConversationHistory pure and KV prefix intact.
        """
        if not messages:
            return []
        out = list(messages)
        nudge = (
            "[Pace note: Let this reply breathe—a couple of relaxed, clear spoken "
            "sentences is plenty here.]"
        )
        last = out[-1]
        if last.get("role") == "user":
            out[-1] = {
                "role": "user",
                "content": f"{last['content']}\n\n{nudge}",
            }
        else:
            out.append({"role": "user", "content": nudge})
        return out

    async def check_health(self) -> Dict[str, object]:
        if self._client is None:
            return {"reachable": False, "status": "client_not_started"}
        try:
            r = await self._client.get(self.cfg.health_url, timeout=2.0)
            return {"reachable": r.status_code == 200, "http_status": r.status_code, "body": r.text[:120]}
        except Exception as exc:
            return {"reachable": False, "error": str(exc)}

    @staticmethod
    def _build_carry_forward_messages(
        messages: List[Dict[str, str]],
        scratchpad: str,
    ) -> List[Dict[str, str]]:
        """
        Shallow-copy messages and attach the capped scratchpad at the tail of the
        latest user turn so llama-server keeps ~99% KV-cache prefix reuse while
        the direct completion pass actually uses the deliberation.
        """
        if not scratchpad or not messages:
            return list(messages)

        cleaned = scratchpad
        if len(cleaned) > 80 and not cleaned[-1].isspace() and cleaned[-1] not in ".!?":
            last_space = cleaned.rfind(" ")
            if last_space > len(cleaned) - 30:
                cleaned = cleaned[:last_space].rstrip()

        fallback = list(messages)
        last = fallback[-1]
        note_block = (
            "[Working notes for your spoken reply—use the key takeaways naturally "
            f"without referencing or repeating these notes:]\n{cleaned}"
        )
        if last.get("role") == "user":
            fallback[-1] = {
                "role": "user",
                "content": f"{last['content']}\n\n{note_block}",
            }
        else:
            fallback.append({"role": "user", "content": note_block})
        return fallback

    async def _stream_once(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int,
        enable_thinking: bool,
        reasoning_budget: int,
        max_thought_chars: int,
    ) -> AsyncGenerator[Tuple[str, StreamEvent], None]:
        """
        Internal single-pass SSE streamer.
        Yields ("event", StreamEvent) or ("capped", StreamEvent) if deliberation hits max_thought_chars.
        """
        assert self._client is not None
        payload = {
            "model": self.cfg.model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": True,
            "temperature": self.cfg.temperature,
            "presence_penalty": self.cfg.presence_penalty,
            "cache_prompt": True,
            "chat_template_kwargs": {
                "enable_thinking": enable_thinking,
            },
        }
        if reasoning_budget >= 0:
            payload["reasoning_budget"] = reasoning_budget

        demuxer = ThinkStreamDemuxer()
        splitter = StreamingSentenceSplitter(
            min_chars=self.cfg.min_clause_chars,
            first_clause_chars=self.cfg.first_clause_split_chars,
            clause_chars=self.cfg.clause_split_chars,
        )
        finish_reason: str | None = None
        thought_chars = 0
        saw_content = False
        capped = False

        try:
            async with self._client.stream("POST", self.cfg.completions_url, json=payload) as response:
                if response.status_code != 200:
                    body = (await response.aread()).decode("utf-8", errors="replace")[:300]
                    yield ("event", StreamEvent(kind="error", text=f"Reasoner HTTP {response.status_code}: {body}"))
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

                    reasoning_chunk = delta.get("reasoning_content") or delta.get("thinking")
                    if reasoning_chunk:
                        thought_chars += len(reasoning_chunk)
                        yield ("event", StreamEvent(kind="thought", text=reasoning_chunk))
                        if not saw_content and max_thought_chars > 0 and thought_chars >= max_thought_chars:
                            capped = True
                            break

                    content = delta.get("content")
                    if content:
                        for ev_kind, ev_text in demuxer.feed(content):
                            if ev_kind == "thought":
                                thought_chars += len(ev_text)
                                yield ("event", StreamEvent(kind="thought", text=ev_text))
                                if not saw_content and max_thought_chars > 0 and thought_chars >= max_thought_chars:
                                    capped = True
                                    break
                            else:
                                saw_content = True
                                for sentence in splitter.feed(ev_text):
                                    yield ("event", StreamEvent(kind="sentence", text=sentence))
                        if capped:
                            break

        except httpx.ConnectError:
            yield ("event", StreamEvent(
                kind="error",
                text=f"Cannot reach llama-server at {self.cfg.base_url}. Is the reasoner running?",
            ))
            return
        except httpx.ReadTimeout:
            yield ("event", StreamEvent(kind="error", text="Reasoner stream timed out."))
            return

        if capped:
            yield ("capped", StreamEvent(kind="thought", text="\n[Deliberation cap reached — synthesizing reply from notes]"))
            return

        for ev_kind, ev_text in demuxer.flush():
            if ev_kind == "thought":
                yield ("event", StreamEvent(kind="thought", text=ev_text))
            else:
                for sentence in splitter.feed(ev_text):
                    yield ("event", StreamEvent(kind="sentence", text=sentence))

        for tail_sentence in splitter.flush():
            yield ("event", StreamEvent(kind="sentence", text=tail_sentence))

        yield ("event", StreamEvent(kind="meta", finish_reason=finish_reason))

    async def stream_turn(
        self,
        messages: List[Dict[str, str]],
        mode_name: str,
        bypass_deliberation: bool = False,
    ) -> AsyncGenerator[StreamEvent, None]:
        if self._client is None:
            raise RuntimeError("ReasonerClient not started")

        _, mode_cfg = self.get_mode(mode_name)
        if bypass_deliberation:
            direct_cfg = self.cfg.modes.get("direct")
            max_tokens = (
                min(mode_cfg.max_tokens, direct_cfg.max_tokens)
                if direct_cfg is not None
                else min(mode_cfg.max_tokens, 1024)
            )
            enable_thinking = False
            reasoning_budget = 0
            max_thought_chars = 0
        else:
            max_tokens = mode_cfg.max_tokens
            enable_thinking = mode_cfg.enable_thinking
            reasoning_budget = mode_cfg.reasoning_budget
            max_thought_chars = mode_cfg.max_thought_chars

        was_capped = False
        captured_thought: List[str] = []

        async for tag, ev in self._stream_once(
            messages=messages,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
            reasoning_budget=reasoning_budget,
            max_thought_chars=max_thought_chars,
        ):
            if tag == "capped":
                was_capped = True
                yield ev
                break
            if ev.kind == "thought" and ev.text:
                captured_thought.append(ev.text)
            yield ev

        # Bridge-enforced fallback: preserve KV prefix cache while carrying capped notes forward
        if was_capped:
            scratchpad = "".join(captured_thought).strip()
            fallback_messages = self._build_carry_forward_messages(messages, scratchpad)
            logger.info(
                "Deliberation capped at %d chars in '%s' mode; synthesizing reply with %d chars of carried notes.",
                max_thought_chars,
                mode_name,
                len(scratchpad),
            )
            fallback_max_tokens = min(max_tokens, 768)
            async for _, ev in self._stream_once(
                messages=fallback_messages,
                max_tokens=fallback_max_tokens,
                enable_thinking=False,
                reasoning_budget=0,
                max_thought_chars=0,
            ):
                yield ev