from __future__ import annotations

import inspect
import json
import logging
import re
from collections import deque
from dataclasses import dataclass
from typing import Any, AsyncGenerator, Awaitable, Callable, Deque, Dict, List, Optional, Tuple

import httpx

from config import ReasonerConfig, ReasoningModeConfig, RoleLensConfig
from memory_store import (
    PROFILE_CATEGORIES,
    normalize_category,
    normalize_fact_key,
    normalize_fact_value,
)

logger = logging.getLogger("LFM3-Reasoner")

_OPEN_TAG = "<think>"
_CLOSE_TAG = "</think>"
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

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

ToolExecutor = Callable[[str, str], Awaitable[Tuple[str, float]] | Tuple[str, float]]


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

    def get_turns(self, max_turns: Optional[int] = None) -> List[Tuple[str, str]]:
        """Return a read-only list of (user_text, assistant_reply) pairs."""
        all_turns = list(self._turns)
        if max_turns is not None and max_turns > 0:
            return all_turns[-max_turns:]
        return all_turns

    def recent_assistant_lengths(self, window: int = 2) -> List[int]:
        """Read-only character lengths of the most recent `window` assistant replies."""
        if window <= 0 or not self._turns:
            return []
        recent = list(self._turns)[-window:]
        return [len(assistant_reply) for _, assistant_reply in recent]

    def clear(self) -> None:
        self._turns.clear()

    def build_messages(self, system_prompt: str, current_user_prompt: str) -> List[Dict[str, Any]]:
        msgs: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for u, a in self._turns:
            msgs.append({"role": "user", "content": u})
            msgs.append({"role": "assistant", "content": a})
        msgs.append({"role": "user", "content": current_user_prompt})
        return msgs


@dataclass
class StreamEvent:
    kind: str       # "thought" | "sentence" | "tool_call" | "tool_result" | "meta" | "error"
    text: str = ""
    finish_reason: str | None = None
    tool_name: str | None = None
    tool_call_id: str | None = None
    tool_args: str | None = None
    tool_result: str | None = None
    tool_ms: float | None = None


def _parse_distill_response(
    raw_text: str,
    existing_entries: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Parse and normalize the reasoner's JSON distillation output into clean, deduplicated
    Review & Approve proposal items annotated with any existing value diffs.
    """
    cleaned = _THINK_BLOCK_RE.sub("", raw_text or "").strip()
    fence = _CODE_FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()

    parsed: Any = None
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        obj_start = cleaned.find("{")
        obj_end = cleaned.rfind("}")
        arr_start = cleaned.find("[")
        arr_end = cleaned.rfind("]")
        candidates: List[str] = []
        if obj_start != -1 and obj_end > obj_start:
            candidates.append(cleaned[obj_start:obj_end + 1])
        if arr_start != -1 and arr_end > arr_start:
            candidates.append(cleaned[arr_start:arr_end + 1])
        for cand in candidates:
            try:
                parsed = json.loads(cand)
                break
            except json.JSONDecodeError:
                continue

    if isinstance(parsed, dict):
        raw_items = parsed.get("proposals")
        if not isinstance(raw_items, list):
            raw_items = parsed.get("items") if isinstance(parsed.get("items"), list) else []
    elif isinstance(parsed, list):
        raw_items = parsed
    else:
        return []

    existing_map: Dict[Tuple[str, str], str] = {
        (normalize_category(e.get("category")), normalize_fact_key(e.get("fact_key"))): str(e.get("fact_value", ""))
        for e in (existing_entries or [])
        if e.get("fact_key")
    }

    seen: set[Tuple[str, str, str]] = set()
    proposals: List[Dict[str, Any]] = []

    for item in raw_items:
        if not isinstance(item, dict):
            continue
        action = str(item.get("action", "upsert")).strip().lower()
        if action not in ("upsert", "delete"):
            action = "upsert"

        cat = normalize_category(item.get("category"))
        key = normalize_fact_key(item.get("fact_key"))
        if not key:
            continue

        reason = str(item.get("reason", "")).strip()[:160]
        existing_val = existing_map.get((cat, key))

        if action == "delete":
            if existing_val is None:
                continue
            dedup_key = ("delete", cat, key)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            proposals.append({
                "action": "delete",
                "category": cat,
                "fact_key": key,
                "fact_value": "",
                "existing_value": existing_val,
                "reason": reason or "Retracted or invalidated during session",
            })
        else:
            val = normalize_fact_value(item.get("fact_value"))
            if not val:
                continue
            if existing_val is not None and existing_val.strip().lower() == val.strip().lower():
                continue
            dedup_key = ("upsert", cat, key)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            proposals.append({
                "action": "upsert",
                "category": cat,
                "fact_key": key,
                "fact_value": val,
                "existing_value": existing_val,
                "reason": reason or "Durable personal detail stated by user",
            })

    return proposals


class ReasonerClient:
    """Persistent async HTTP client for standalone llama-server.exe on port 8083."""

    def __init__(self, cfg: ReasonerConfig) -> None:
        self.cfg = cfg
        self._client: httpx.AsyncClient | None = None
        self._detected_n_ctx: int = 8192
        self._n_ctx_probed: bool = False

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

    def get_lens(self, lens_name: Optional[str] = None) -> Tuple[str, RoleLensConfig]:
        if lens_name and lens_name in self.cfg.lenses:
            return lens_name, self.cfg.lenses[lens_name]
        fallback = self.cfg.default_lens if self.cfg.default_lens in self.cfg.lenses else next(iter(self.cfg.lenses))
        return fallback, self.cfg.lenses[fallback]

    def compose_system_prompt(
        self,
        mode_name: str,
        lens_name: Optional[str] = None,
        speak_reply: bool = True,
        memory_profile_block: str = "",
        use_epistemic_base: bool = True,
        custom_lens_prompt: str = "",
    ) -> str:
        """
        Compose the active system prompt in KV-prefix-optimal order:
          1. base_epistemic_prompt (optional toggle; shared across all turns & lenses)
          2. Tier 1 Core Profile block (optional toggle; stable across turns & lens switches)
          3. Active Role Lens (or per-session Custom prompt; blank = neutral pass-through)
          4. Spoken or Desk delivery cadence
        """
        _, mode_cfg = self.get_mode(mode_name)
        resolved_lens, lens_cfg = self.get_lens(lens_name)

        parts: List[str] = []
        if use_epistemic_base and self.cfg.base_epistemic_prompt:
            parts.append(self.cfg.base_epistemic_prompt)

        profile_text = (memory_profile_block or "").strip()
        if profile_text:
            parts.append(profile_text)

        if resolved_lens == "custom":
            custom_text = (custom_lens_prompt or "").strip()
            if custom_text:
                parts.append(custom_text)
        elif lens_cfg.prompt:
            parts.append(lens_cfg.prompt)

        if speak_reply:
            if mode_cfg.spoken_cadence:
                parts.append(mode_cfg.spoken_cadence)
        else:
            if self.cfg.desk_cadence:
                parts.append(self.cfg.desk_cadence)
            elif mode_cfg.spoken_cadence:
                parts.append(mode_cfg.spoken_cadence)

        if not parts and resolved_lens != "custom" and use_epistemic_base and mode_cfg.system_prompt:
            parts.append(mode_cfg.system_prompt)

        return "\n\n".join(parts)

    def should_bypass_deliberation(
        self,
        mode_cfg: ReasoningModeConfig,
        user_text: str,
        has_vision: bool = False,
    ) -> bool:
        """Skip thinking on short phatic greetings, acknowledgments, and sign-offs."""
        if not self.cfg.social_bypass_enabled or not self.cfg.supports_thinking:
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
        speak_reply: bool = True,
        lens_cfg: Optional[RoleLensConfig] = None,
    ) -> bool:
        """
        Detect sustained multi-turn reply-length creep in spoken conversational modes
        without interfering with deep mode, silent Desk Mode, long-form lenses,
        visual grounding, or long user prompts.
        """
        if not self.cfg.length_creep_guard or has_vision or not speak_reply:
            return False
        if lens_cfg is not None and lens_cfg.allow_long_form:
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
    def attach_cadence_nudge(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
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

    @staticmethod
    def attach_lens_switch_cue(
        messages: List[Dict[str, Any]],
        lens_cfg: RoleLensConfig,
        custom_lens_prompt: str = "",
    ) -> List[Dict[str, Any]]:
        """
        Append a one-turn transient cue when switching Role Lenses mid-conversation
        so prior turns in an earlier lens do not override the newly selected stance.
        Leaves ConversationHistory pure and KV prefix intact.
        """
        if not messages:
            return []
        out = list(messages)
        if lens_cfg.name == "custom":
            if (custom_lens_prompt or "").strip():
                cue = (
                    "[Active Role Lens switched to Custom. "
                    "Drop earlier lens personas and follow the active Custom instructions immediately for this reply.]"
                )
            else:
                cue = (
                    "[Active Role Lens switched to Custom (Neutral). "
                    "Drop earlier lens personas and reply naturally without adopting any prior persona.]"
                )
        else:
            desc = f" — {lens_cfg.description}" if lens_cfg.description else ""
            cue = (
                f"[Active Role Lens switched to {lens_cfg.label}{desc}. "
                "Adopt this lens's stance and style immediately for this reply regardless of earlier turns.]"
            )
        last = out[-1]
        if last.get("role") == "user":
            out[-1] = {
                "role": "user",
                "content": f"{last['content']}\n\n{cue}",
            }
        else:
            out.append({"role": "user", "content": cue})
        return out

    async def check_health(self) -> Dict[str, object]:
        if self._client is None:
            return {"reachable": False, "status": "client_not_started"}
        try:
            r = await self._client.get(self.cfg.health_url, timeout=2.0)
            return {"reachable": r.status_code == 200, "http_status": r.status_code, "body": r.text[:120]}
        except Exception as exc:
            return {"reachable": False, "error": str(exc)}

    async def distill_core_profile(
        self,
        turns: List[Tuple[str, str]],
        existing_entries: List[Dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
        max_transcript_chars: int = 6500,
    ) -> Dict[str, Any]:
        """
        Schema-constrained end-of-session distillation for Review & Approve.
        Proposes only net-new or updated durable Tier 1 Core Profile facts
        explicitly stated by the user.
        """
        if self._client is None:
            raise RuntimeError("ReasonerClient not started")

        if not turns:
            return {
                "ok": True,
                "proposals": [],
                "turns_analyzed": 0,
                "note": "No conversation turns in this session yet.",
            }

        # Build a context-budgeted transcript favoring recent turns and full user statements
        transcript_blocks: List[str] = []
        used_chars = 0
        for idx in range(len(turns) - 1, -1, -1):
            u_raw, a_raw = turns[idx]
            u_text = u_raw.strip()
            a_text = a_raw.strip()
            if len(u_text) > 650:
                u_text = u_text[:649].rstrip() + "…"
            if len(a_text) > 450:
                a_text = a_text[:449].rstrip() + "…"
            block = f"Turn {idx + 1}\nUser: {u_text}\nAssistant: {a_text}"
            if transcript_blocks and (used_chars + len(block) + 2) > max_transcript_chars:
                break
            transcript_blocks.append(block)
            used_chars += len(block) + 2

        transcript_blocks.reverse()
        transcript_str = "\n\n".join(transcript_blocks)

        if existing_entries:
            existing_lines = [
                f"- {e.get('category', 'general')} / {e.get('fact_key', '')} = {e.get('fact_value', '')}"
                for e in existing_entries
            ]
            existing_str = "\n".join(existing_lines)
        else:
            existing_str = "(empty)"

        categories_str = ", ".join(PROFILE_CATEGORIES)
        system_prompt = (
            "You extract ONLY durable, slow-changing Tier 1 User Core Profile facts from a conversation transcript.\n"
            f"Allowed categories: {categories_str}.\n"
            "Strict rules:\n"
            "1. Only include facts explicitly stated by the USER (identity, location, family, work, baseline health context, recurring routines/habits, lasting interests, explicit preferences).\n"
            "2. Do NOT include one-off events, temporary moods, passing questions, assistant claims, or speculation.\n"
            "3. Do NOT repeat facts already in the Existing Core Profile unless the user explicitly changed or corrected them.\n"
            "4. Use action='upsert' for new or updated facts, or action='delete' ONLY if the user explicitly retracted/invalidated an existing profile entry.\n"
            "5. If no durable profile changes exist, return {\"proposals\": []}.\n"
            "6. Respond with valid JSON ONLY and no markdown prose:\n"
            "{\"proposals\": [{\"action\": \"upsert\", \"category\": \"routines\", \"fact_key\": \"snake_case_key\", \"fact_value\": \"concise value\", \"reason\": \"short basis\"}]}"
        )

        user_prompt = (
            f"Existing Core Profile:\n{existing_str}\n\n"
            f"Session Transcript ({len(transcript_blocks)} turns):\n{transcript_str}\n\n"
            "Return JSON with proposed Core Profile updates only."
        )

        payload: Dict[str, Any] = {
            "model": self.cfg.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max(128, int(max_tokens)),
            "stream": False,
            "temperature": float(temperature),
            "cache_prompt": False,
        }
        if self.cfg.supports_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
            payload["reasoning_budget"] = 0

        try:
            r = await self._client.post(self.cfg.completions_url, json=payload)
            if r.status_code != 200:
                return {
                    "ok": False,
                    "proposals": [],
                    "turns_analyzed": len(transcript_blocks),
                    "error": f"Reasoner HTTP {r.status_code}: {r.text[:240]}",
                }
            data = r.json()
            raw_content = (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
            proposals = _parse_distill_response(raw_content, existing_entries)
            return {
                "ok": True,
                "proposals": proposals,
                "turns_analyzed": len(transcript_blocks),
            }
        except httpx.ConnectError:
            return {
                "ok": False,
                "proposals": [],
                "turns_analyzed": len(transcript_blocks),
                "error": f"Cannot reach llama-server at {self.cfg.base_url}.",
            }
        except Exception as exc:
            logger.error("Session distillation failed: %s", exc, exc_info=True)
            return {
                "ok": False,
                "proposals": [],
                "turns_analyzed": len(transcript_blocks),
                "error": str(exc),
            }

    @staticmethod
    def _build_carry_forward_messages(
        messages: List[Dict[str, Any]],
        scratchpad: str,
    ) -> List[Dict[str, Any]]:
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
        messages: List[Dict[str, Any]],
        max_tokens: int,
        enable_thinking: bool,
        reasoning_budget: int,
        max_thought_chars: int,
        tools: Optional[List[Dict[str, Any]]] = None,
        round_idx: int = 0,
        temperature_override: Optional[float] = None,
    ) -> AsyncGenerator[Tuple[str, Any], None]:
        """
        Internal single-pass SSE streamer.
        Yields:
          - ("event", StreamEvent)
          - ("capped", StreamEvent) if deliberation hits max_thought_chars
          - ("tool_calls", dict) if the model emitted one or more tool calls
        """
        assert self._client is not None
        effective_temp = self.cfg.temperature if temperature_override is None else temperature_override
        payload: Dict[str, Any] = {
            "model": self.cfg.model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": True,
            "temperature": effective_temp,
            "presence_penalty": self.cfg.presence_penalty,
            "cache_prompt": True,
        }
        if self.cfg.supports_thinking:
            payload["chat_template_kwargs"] = {
                "enable_thinking": enable_thinking,
            }
            if reasoning_budget >= 0:
                payload["reasoning_budget"] = reasoning_budget

        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        demuxer = ThinkStreamDemuxer()
        splitter = StreamingSentenceSplitter(
            min_chars=self.cfg.min_clause_chars,
            first_clause_chars=self.cfg.first_clause_split_chars,
            clause_chars=self.cfg.clause_split_chars,
        )
        finish_reason: str | None = None
        thought_chars = 0
        saw_output = False
        capped = False
        raw_content_parts: List[str] = []
        tool_calls_by_index: Dict[int, Dict[str, str]] = {}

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
                        if not saw_output and max_thought_chars > 0 and thought_chars >= max_thought_chars:
                            capped = True
                            break

                    tc_deltas = delta.get("tool_calls")
                    if tc_deltas:
                        saw_output = True
                        for tc_delta in tc_deltas:
                            idx = tc_delta.get("index")
                            if not isinstance(idx, int):
                                idx = len(tool_calls_by_index)
                            entry = tool_calls_by_index.setdefault(
                                idx,
                                {"id": "", "name": "", "arguments": ""},
                            )
                            if tc_delta.get("id"):
                                entry["id"] = str(tc_delta["id"])
                            fn = tc_delta.get("function") or {}
                            if fn.get("name"):
                                entry["name"] += str(fn["name"])
                            if fn.get("arguments"):
                                entry["arguments"] += str(fn["arguments"])

                    content = delta.get("content")
                    if content:
                        for ev_kind, ev_text in demuxer.feed(content):
                            if ev_kind == "thought":
                                thought_chars += len(ev_text)
                                yield ("event", StreamEvent(kind="thought", text=ev_text))
                                if not saw_output and max_thought_chars > 0 and thought_chars >= max_thought_chars:
                                    capped = True
                                    break
                            else:
                                saw_output = True
                                raw_content_parts.append(ev_text)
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

        collected_tool_calls: List[Dict[str, str]] = []
        for idx in sorted(tool_calls_by_index):
            entry = tool_calls_by_index[idx]
            name = entry["name"].strip()
            if not name:
                continue
            call_id = entry["id"].strip() or f"call_r{round_idx}_{idx}"
            args_str = entry["arguments"].strip() or "{}"
            collected_tool_calls.append({
                "id": call_id,
                "name": name,
                "arguments": args_str,
            })

        if collected_tool_calls:
            yield (
                "tool_calls",
                {
                    "tool_calls": collected_tool_calls,
                    "content": "".join(raw_content_parts).strip(),
                    "finish_reason": finish_reason,
                },
            )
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

    async def _ensure_n_ctx(self) -> int:
        if not self._n_ctx_probed and self._client is not None:
            try:
                r = await self._client.get(f"{self.cfg.base_url.rstrip('/')}/props", timeout=1.5)
                if r.status_code == 200:
                    data = r.json()
                    val = (data.get("default_generation_settings") or {}).get("n_ctx") or data.get("n_ctx")
                    if isinstance(val, int) and val >= 1024:
                        self._detected_n_ctx = val
                        self._n_ctx_probed = True
                        logger.info("Reasoner live context size detected via /props: n_ctx=%d", val)
            except Exception as exc:
                logger.debug("Reasoner /props probe skipped: %s", exc)
        return self._detected_n_ctx

    @staticmethod
    def _est_msg_tokens(msg: Dict[str, Any]) -> int:
        n = len(str(msg.get("content") or ""))
        if msg.get("tool_calls"):
            n += len(json.dumps(msg["tool_calls"], ensure_ascii=False, separators=(",", ":")))
        return max(4, int(n / 3.2) + 10)

    def _fit_messages_to_context(
        self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]], max_tokens: int, n_ctx: int
    ) -> List[Dict[str, Any]]:
        tools_tok = int(len(json.dumps(tools, ensure_ascii=False, separators=(",", ":"))) / 3.2) + 40 if tools else 0
        budget = max(1024, n_ctx - min(max_tokens, max(768, n_ctx // 6)))
        msgs = [dict(m) for m in messages]
        est = lambda ms: 120 + tools_tok + sum(self._est_msg_tokens(m) for m in ms)
        before = est(msgs)
        if before <= budget:
            return msgs
        last_u = max((i for i, m in enumerate(msgs) if i >= 1 and m.get("role") == "user"), default=1)
        t_hist, t_tools = 0, 0
        while est(msgs) > budget and last_u > 1:
            if last_u >= 3 and msgs[1].get("role") == "user" and msgs[2].get("role") == "assistant":
                del msgs[1:3]; last_u -= 2
            else:
                del msgs[1]; last_u -= 1
            t_hist += 1
        while est(msgs) > budget:
            cand = [(len(str(m.get("content") or "")), i) for i, m in enumerate(msgs) if i >= last_u and m.get("role") == "tool" and len(str(m.get("content") or "")) > 800]
            if not cand: break
            c_len, idx = max(cand)
            keep = max(600, c_len - max(400, int((est(msgs) - budget) * 3.4) + 120))
            msgs[idx]["content"] = str(msgs[idx]["content"])[:keep] + "...[truncated to fit context]"
            t_tools += 1
        logger.info("Context guard trimmed %d history turn(s), %d tool output(s) (est %d -> %d tok, budget %d/%d)", t_hist, t_tools, before, est(msgs), budget, n_ctx)
        return msgs

    async def stream_turn(
        self,
        messages: List[Dict[str, Any]],
        mode_name: str,
        bypass_deliberation: bool = False,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_executor: Optional[ToolExecutor] = None,
        lens_name: Optional[str] = None,
        temperature_override: Optional[float] = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        if self._client is None:
            raise RuntimeError("ReasonerClient not started")

        _, mode_cfg = self.get_mode(mode_name)
        _, lens_cfg = self.get_lens(lens_name)
        if temperature_override is not None:
            temp_override = max(0.0, min(1.5, float(temperature_override)))
        else:
            temp_override = lens_cfg.temperature

        if bypass_deliberation or not self.cfg.supports_thinking:
            direct_cfg = self.cfg.modes.get("direct")
            max_tokens = (
                min(mode_cfg.max_tokens, direct_cfg.max_tokens)
                if (bypass_deliberation and direct_cfg is not None)
                else mode_cfg.max_tokens
            )
            enable_thinking = False
            reasoning_budget = 0
            max_thought_chars = 0
        else:
            max_tokens = mode_cfg.max_tokens
            enable_thinking = mode_cfg.enable_thinking
            reasoning_budget = mode_cfg.reasoning_budget
            max_thought_chars = mode_cfg.max_thought_chars

        active_tools = tools if (self.cfg.tools_enabled and tools and tool_executor is not None) else None
        max_rounds = self.cfg.max_tool_rounds if active_tools else 0
        working_messages: List[Dict[str, Any]] = list(messages)
        total_thought_chars = 0
        n_ctx = await self._ensure_n_ctx()

        for round_idx in range(max_rounds + 1):
            is_final_forced_round = active_tools is not None and round_idx >= max_rounds
            round_tools = None if is_final_forced_round else active_tools

            if enable_thinking and max_thought_chars > 0:
                remaining_thought = max_thought_chars - total_thought_chars
                round_enable_thinking = remaining_thought > 100
                round_max_thought = remaining_thought if round_enable_thinking else 0
                round_budget = reasoning_budget if round_enable_thinking else 0
            else:
                round_enable_thinking = enable_thinking
                round_max_thought = max_thought_chars
                round_budget = reasoning_budget

            if is_final_forced_round:
                round_enable_thinking = False
                round_max_thought = 0
                round_budget = 0
                working_messages.append({
                    "role": "user",
                    "content": (
                        "[Tool call limit reached for this turn. Do NOT output tool calls, JSON, or function syntax. "
                        "Answer the user directly in plain prose using the tool results already gathered, "
                        "and briefly note if additional items or folders remain uninspected.]"
                    ),
                })

            was_capped = False
            pending_tool_payload: Optional[Dict[str, Any]] = None
            captured_thought: List[str] = []

            working_messages = self._fit_messages_to_context(working_messages, round_tools, max_tokens, n_ctx)
            async for tag, payload in self._stream_once(
                messages=working_messages,
                max_tokens=max_tokens,
                enable_thinking=round_enable_thinking,
                reasoning_budget=round_budget,
                max_thought_chars=round_max_thought,
                tools=round_tools,
                round_idx=round_idx,
                temperature_override=temp_override,
            ):
                if tag == "capped":
                    was_capped = True
                    yield payload
                    break
                if tag == "tool_calls":
                    pending_tool_payload = payload
                    break
                if payload.kind == "thought" and payload.text:
                    captured_thought.append(payload.text)
                    total_thought_chars += len(payload.text)
                yield payload

            # Bridge-enforced fallback: preserve KV prefix cache while carrying capped notes forward
            if was_capped:
                scratchpad = "".join(captured_thought).strip()
                fallback_messages = self._build_carry_forward_messages(working_messages, scratchpad)
                fallback_messages = self._fit_messages_to_context(fallback_messages, round_tools, min(max_tokens, 768), n_ctx)
                logger.info(
                    "Deliberation capped at %d chars in '%s' mode (round %d); synthesizing reply with %d chars of notes.",
                    max_thought_chars,
                    mode_name,
                    round_idx,
                    len(scratchpad),
                )
                fallback_max_tokens = min(max_tokens, 768)
                async for tag, payload in self._stream_once(
                    messages=fallback_messages,
                    max_tokens=fallback_max_tokens,
                    enable_thinking=False,
                    reasoning_budget=0,
                    max_thought_chars=0,
                    tools=round_tools,
                    round_idx=round_idx,
                    temperature_override=temp_override,
                ):
                    if tag == "tool_calls":
                        pending_tool_payload = payload
                        break
                    yield payload

                if pending_tool_payload is None:
                    return

            if pending_tool_payload is None:
                return

            # Execute requested tool calls and continue to the next round
            tool_calls = pending_tool_payload["tool_calls"]
            working_messages.append({
                "role": "assistant",
                "content": pending_tool_payload.get("content", ""),
                "tool_calls": [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": tc["arguments"],
                        },
                    }
                    for tc in tool_calls
                ],
            })

            assert tool_executor is not None
            for tc in tool_calls:
                tc_id = tc["id"]
                tc_name = tc["name"]
                tc_args = tc["arguments"]

                yield StreamEvent(
                    kind="tool_call",
                    tool_name=tc_name,
                    tool_call_id=tc_id,
                    tool_args=tc_args,
                )

                exec_res = tool_executor(tc_name, tc_args)
                if inspect.isawaitable(exec_res):
                    result_json, elapsed_ms = await exec_res
                else:
                    result_json, elapsed_ms = exec_res

                yield StreamEvent(
                    kind="tool_result",
                    tool_name=tc_name,
                    tool_call_id=tc_id,
                    tool_result=result_json,
                    tool_ms=elapsed_ms,
                )

                working_messages.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": tc_name,
                    "content": result_json,
                })