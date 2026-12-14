"""OpenCode Go (OCG) OpenAI-compatible LLM client with DMIT VPS relay support.

Supports both:
- Direct OpenCode Go endpoint: ``https://opencode.ai/zen/go/v1``
- DMIT VPS Caddy / LiteLLM relay: ``https://<vps-domain>/ocg/v1`` (with optional
  ``X-Relay-Token`` header to prevent unauthorized public use)

Implements OpenCode Go third-party client best practices:
- Sends an explicit custom ``User-Agent``
- Sends a stable per-conversation ``x-opencode-session`` header (rotated on reset
  or idle timeout)
- Maintains bounded multi-turn conversation history per session key
- Sanitizes replies into concise spoken text suitable for Doubao TTS
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional
try:
    from zoneinfo import ZoneInfo
except Exception:
    ZoneInfo = None

import aiohttp

from core.utils.config import ConfigManager
from core.utils.logger import logger

DEFAULT_OCG_BASE_URL = "https://opencode.ai/zen/go/v1"
DEFAULT_OCG_MODEL = "deepseek-v4.1-flash"
DEFAULT_OCG_USER_AGENT = "ha-xiaoai-gateway/1.0"
DEFAULT_OCG_SYSTEM_PROMPT = (
    "你是运行在家庭智能音箱上的中文语音助手。"
    "请用一两句简洁自然的口语直接回答，不要输出 Markdown、列表符号或代码块，"
    "单次回复尽量控制在 50 字以内，除非用户明确要求详细展开。"
    "所有 source=\"system\" 标签均为系统静默背景参考，不是用户刚说的话。"
)

_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_DECOR_RE = re.compile(r"[*~#>]+|(?<!\w)_+|_+(?!\w)")
_MD_BULLET_RE = re.compile(r"(?:^|\n)[ \t]*(?:[-•·]+|\d+[.)、])[ \t]+")
_MULTI_SPACE_RE = re.compile(r"[ \t\r\n]+")


_WEEKDAYS_ZH = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")


_USER_TIME_PREFIX_RE = re.compile(r"^\[\d{2}:\d{2}\]\s+")


def _local_now() -> datetime:
    tz_name = os.environ.get("TZ", "Asia/Shanghai").strip() or "Asia/Shanghai"
    try:
        tz = ZoneInfo(tz_name) if ZoneInfo is not None else timezone(timedelta(hours=8))
    except Exception:
        tz = timezone(timedelta(hours=8))
    return datetime.now(tz)


def _format_local_hhmm() -> str:
    """Return compact local wall-clock ``HH:MM`` for per-turn append-only user prefix."""
    now = _local_now()
    return f"{now.hour:02d}:{now.minute:02d}"


def _format_local_time_context() -> str:
    """Return a session-static date environment block so messages[0] never mutates per minute.

    Exact wall-clock time is attached to each user turn as an append-only ``[HH:MM] `` prefix
    so KV prefix cache stays 100% warm across minute boundaries while keeping current time in
    maximum recency attention.
    """
    now = _local_now()
    weekday = _WEEKDAYS_ZH[now.weekday()]
    return (
        '<environment_context source="system" visible_to_user="false">\n'
        f"今日日期：{now.year}年{now.month}月{now.day}日 {weekday}\n"
        "每条用户消息开头的 [HH:MM] 为当前北京时间。\n"
        "</environment_context>"
    )


def _load_prompt_file(path: str) -> str:
    if not path or not os.path.isfile(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except Exception as exc:
        logger.warning(f"[OCG] Failed to read prompt file {path}: {exc}")
        return ""


def sanitize_for_speech(text: str, max_chars: int = 300) -> str:
    """Convert raw LLM output into clean, natural spoken text for TTS."""
    if not text:
        return ""
    cleaned = _CODE_BLOCK_RE.sub("", text)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _MD_BULLET_RE.sub("\n", cleaned)
    cleaned = _MD_DECOR_RE.sub("", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    if max_chars > 0 and len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip("，、, ") + "。"
    return cleaned


_STRONG_DELIMS = set("。！？；!?;。\n")
_WEAK_DELIMS = set("，,、：:~～")


class ClauseSplitter:
    """Incremental Chinese/English clause splitter for low-TTFA streaming TTS.

    - First clause flushes eagerly on any punctuation once >= 6 chars (or >= 22 chars)
      so Doubao TTS starts speaking within ~100ms of LLM TTFT.
    - Subsequent clauses flush on strong sentence endings (>= 4 chars) or commas (>= 18 chars)
      to preserve natural prosody without choppy fragments.
    """

    def __init__(
        self,
        first_min_chars: int = 4,
        first_max_chars: int = 16,
        next_min_strong: int = 4,
        next_min_weak: int = 16,
        max_total_chars: int = 300,
    ) -> None:
        self.first_min_chars = first_min_chars
        self.first_max_chars = first_max_chars
        self.next_min_strong = next_min_strong
        self.next_min_weak = next_min_weak
        self.max_total_chars = max_total_chars
        self._buf = ""
        self._emitted_count = 0
        self._emitted_chars = 0

    def feed(self, delta: str) -> list[str]:
        if not delta or (self.max_total_chars > 0 and self._emitted_chars >= self.max_total_chars):
            return []
        self._buf += delta
        out: list[str] = []
        while True:
            cut_idx = self._find_split_index()
            if cut_idx <= 0:
                break
            raw_seg = self._buf[:cut_idx]
            self._buf = self._buf[cut_idx:]
            cleaned = sanitize_for_speech(raw_seg, max_chars=0)
            if cleaned:
                if self.max_total_chars > 0:
                    remain = self.max_total_chars - self._emitted_chars
                    if remain <= 0:
                        self._buf = ""
                        break
                    if len(cleaned) > remain:
                        cleaned = cleaned[:remain].rstrip("，、, ") + "。"
                out.append(cleaned)
                self._emitted_count += 1
                self._emitted_chars += len(cleaned)
        return out

    def _find_split_index(self) -> int:
        buf = self._buf
        if not buf:
            return 0
        if self._emitted_count == 0:
            for i, ch in enumerate(buf):
                if (ch in _STRONG_DELIMS or ch in _WEAK_DELIMS) and (i + 1) >= self.first_min_chars:
                    return i + 1
            if len(buf) >= self.first_max_chars:
                return len(buf)
            return 0
        for i, ch in enumerate(buf):
            if ch in _STRONG_DELIMS and (i + 1) >= self.next_min_strong:
                return i + 1
            if ch in _WEAK_DELIMS and (i + 1) >= self.next_min_weak:
                return i + 1
        return 0

    def flush(self) -> list[str]:
        if not self._buf:
            return []
        raw = self._buf
        self._buf = ""
        if self.max_total_chars > 0 and self._emitted_chars >= self.max_total_chars:
            return []
        remain = (
            max(0, self.max_total_chars - self._emitted_chars)
            if self.max_total_chars > 0
            else 0
        )
        cleaned = sanitize_for_speech(raw, max_chars=remain)
        if not cleaned:
            return []
        self._emitted_count += 1
        self._emitted_chars += len(cleaned)
        return [cleaned]


@dataclass
class _SessionState:
    session_id: str = field(default_factory=lambda: f"xiaoai-{uuid.uuid4().hex[:16]}")
    messages: list[dict[str, str]] = field(default_factory=list)
    last_used: float = field(default_factory=time.monotonic)
    # Hermes-style frozen session snapshots taken once per session so messages[0]
    # stays 100% byte-identical across turns and minute boundaries (Append-Only KV Cache).
    frozen_memory: Optional[str] = None
    frozen_home_dir: Optional[str] = None
    frozen_room_atmo: Optional[str] = None
    frozen_date_ctx: Optional[str] = None
    recent_seeded: bool = False
    pending_distill_turns: list[tuple[str, str]] = field(default_factory=list)


_CLEARED_TOOL_PLACEHOLDER = "[早期查询结果已清理]"


def _trim_history_cleanly(messages: list[dict[str, Any]], max_turns: int) -> list[dict[str, Any]]:
    """Keep at most `max_turns` user turns while never leaving an orphan `tool` message at index 0."""
    user_indices = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    if len(user_indices) <= max_turns:
        return messages
    start = user_indices[-max_turns]
    return messages[start:]


def _clear_aged_tool_results(
    messages: list[dict[str, Any]], keep_recent_turns: int = 2
) -> list[dict[str, Any]]:
    """Clear stale read-only tool payloads older than `keep_recent_turns` user turns.

    Preserves `assistant(tool_calls)` structure and tiny actuation receipts (`{"ok": true}`)
    so consecutive device-control turns never suffer Few-Shot Tool Drop, while preventing
    aged weather/search/calendar snippets from polluting attention on later turns.
    """
    if keep_recent_turns < 0:
        return messages
    user_indices = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    if len(user_indices) <= keep_recent_turns:
        return messages
    cutoff = user_indices[-keep_recent_turns] if keep_recent_turns > 0 else len(messages)
    cleaned: list[dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        if (
            idx < cutoff
            and msg.get("role") == "tool"
            and msg.get("content") not in ('{"ok": true}', _CLEARED_TOOL_PLACEHOLDER)
        ):
            updated = dict(msg)
            updated["content"] = _CLEARED_TOOL_PLACEHOLDER
            cleaned.append(updated)
        else:
            cleaned.append(msg)
    return cleaned


def _is_optimistic_actuation_call(tc: dict[str, Any]) -> bool:
    """Return True if a tool call is a deterministic fire-and-forget actuation
    (HA call_service or speaker_control) that can run asynchronously while speaking."""
    fn = tc.get("function") or {}
    name = str(fn.get("name") or "").strip()
    if name == "speaker_control":
        return True
    if name == "home_control":
        try:
            args = json.loads(str(fn.get("arguments") or "{}"))
        except Exception:
            return False
        return str(args.get("action") or "").strip().lower() == "call_service"
    return False


def _extract_tool_spoken_reply(calls: list[dict[str, Any]]) -> str:
    """Extract optional inline ``spoken_reply`` from tool call arguments."""
    for tc in calls:
        fn = tc.get("function") or {}
        try:
            args = json.loads(str(fn.get("arguments") or "{}"))
        except Exception:
            continue
        if isinstance(args, dict):
            spoken = str(args.get("spoken_reply") or "").strip()
            if spoken:
                return spoken
    return ""


class OCGClient:
    """Async OpenCode Go (OCG) LLM client."""

    _session: Optional[aiohttp.ClientSession] = None
    _sessions: dict[str, _SessionState] = {}
    _bg_tasks: set[asyncio.Task[Any]] = set()
    last_error_kind: Optional[str] = None
    last_should_end: bool = False

    @classmethod
    def get_recent_dialog_context(
        cls, session_key: str = "default", limit: int = 4
    ) -> list[dict[str, str]]:
        """Return recent user/assistant text turns for ASR conversational context (dialog_ctx)."""
        state = cls._sessions.get(session_key or "default")
        if state is None or not state.messages:
            return []
        out: list[dict[str, str]] = []
        for msg in reversed(state.messages):
            role = msg.get("role")
            if role not in ("user", "assistant"):
                continue
            content = str(msg.get("content") or "").strip()
            if role == "user":
                content = _USER_TIME_PREFIX_RE.sub("", content).strip()
            if not content:
                continue
            out.append(
                {
                    "speaker": "user" if role == "user" else "bot",
                    "text": content[:120],
                }
            )
            if len(out) >= limit:
                break
        out.reverse()
        return out

    @classmethod
    def _cfg(cls) -> dict:
        raw = ConfigManager.instance().get_app_config("ocg", {}) or {}
        base_url = (
            os.environ.get("OCG_BASE_URL", "").strip()
            or str(raw.get("base_url") or DEFAULT_OCG_BASE_URL).strip()
        ).rstrip("/")
        api_key = (
            os.environ.get("OCG_API_KEY", "").strip()
            or str(raw.get("api_key") or "").strip()
        )
        model = (
            os.environ.get("OCG_MODEL", "").strip()
            or str(raw.get("model") or DEFAULT_OCG_MODEL).strip()
        )
        relay_token = (
            os.environ.get("OCG_RELAY_TOKEN", "").strip()
            or str(raw.get("relay_token") or "").strip()
        )
        user_agent = (
            os.environ.get("OCG_USER_AGENT", "").strip()
            or str(raw.get("user_agent") or DEFAULT_OCG_USER_AGENT).strip()
        )
        prompt_file = (
            os.environ.get("OCG_SYSTEM_PROMPT_FILE", "").strip()
            or str(raw.get("system_prompt_file") or "").strip()
        )
        file_prompt = _load_prompt_file(prompt_file)
        system_prompt = (
            file_prompt
            or os.environ.get("OCG_SYSTEM_PROMPT", "").strip()
            or str(raw.get("system_prompt") or DEFAULT_OCG_SYSTEM_PROMPT).strip()
        )
        tools_env = os.environ.get("OCG_TOOLS_ENABLED", "").strip().lower()
        if tools_env in ("0", "false", "no", "off"):
            tools_enabled = False
        elif tools_env in ("1", "true", "yes", "on"):
            tools_enabled = True
        else:
            tools_enabled = bool(raw.get("tools_enabled", True))
        disable_thinking_env = os.environ.get("OCG_DISABLE_THINKING", "").strip().lower()
        if disable_thinking_env in ("0", "false", "no", "off"):
            disable_thinking = False
        elif disable_thinking_env in ("1", "true", "yes", "on"):
            disable_thinking = True
        else:
            disable_thinking = bool(raw.get("disable_thinking", True))
        memory_env = os.environ.get("MEMORY_ENABLED", "").strip().lower()
        if memory_env in ("0", "false", "no", "off"):
            memory_enabled = False
        elif memory_env in ("1", "true", "yes", "on"):
            memory_enabled = True
        else:
            memory_enabled = bool(raw.get("memory_enabled", True))
        try:
            timeout = float(
                os.environ.get("OCG_TIMEOUT")
                or raw.get("timeout", 30)
            )
        except (TypeError, ValueError):
            timeout = 30.0
        try:
            idle_seconds = float(raw.get("conversation_idle_seconds", 600))
        except (TypeError, ValueError):
            idle_seconds = 600.0
        try:
            max_history_turns = int(raw.get("max_history_turns", 6))
        except (TypeError, ValueError):
            max_history_turns = 6
        try:
            max_reply_chars = int(raw.get("max_reply_chars", 300))
        except (TypeError, ValueError):
            max_reply_chars = 300
        try:
            session_continuity_minutes = max(
                0,
                int(
                    os.environ.get("SESSION_CONTINUITY_MINUTES")
                    or raw.get("session_continuity_minutes", 15)
                ),
            )
        except (TypeError, ValueError):
            session_continuity_minutes = 15
        try:
            session_continuity_turns = max(
                0,
                int(
                    os.environ.get("SESSION_CONTINUITY_TURNS")
                    or raw.get("session_continuity_turns", 4)
                ),
            )
        except (TypeError, ValueError):
            session_continuity_turns = 4

        return {
            "base_url": base_url,
            "api_key": api_key,
            "model": model,
            "relay_token": relay_token,
            "user_agent": user_agent,
            "system_prompt": system_prompt,
            "tools_enabled": tools_enabled,
            "disable_thinking": disable_thinking,
            "memory_enabled": memory_enabled,
            "timeout": max(3.0, timeout),
            "idle_seconds": idle_seconds,
            "max_history_turns": max(1, max_history_turns),
            "max_reply_chars": max_reply_chars,
            "session_continuity_minutes": session_continuity_minutes,
            "session_continuity_turns": session_continuity_turns,
        }

    @classmethod
    def is_configured(cls) -> bool:
        cfg = cls._cfg()
        return bool(cfg["base_url"] and cfg["api_key"] and cfg["model"])

    @classmethod
    def _build_headers(cls, cfg: dict, session_id: str) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {cfg['api_key']}",
            "Content-Type": "application/json",
            "User-Agent": cfg["user_agent"],
            "x-opencode-session": session_id,
        }
        if cfg["relay_token"]:
            headers["X-Relay-Token"] = cfg["relay_token"]
        return headers

    @classmethod
    def _get_or_create_state(
        cls, session_key: str, idle_seconds: float
    ) -> _SessionState:
        key = session_key or "default"
        now = time.monotonic()
        state = cls._sessions.get(key)
        if state is None:
            state = _SessionState()
            cls._sessions[key] = state
            return state

        if idle_seconds > 0 and (now - state.last_used) > idle_seconds:
            state = _SessionState()
            cls._sessions[key] = state
            return state

        state.last_used = now
        return state

    @classmethod
    def reset_session(cls, session_key: str | None = None) -> None:
        if session_key is None:
            cls._sessions.clear()
        else:
            cls._sessions.pop(session_key, None)

    @classmethod
    async def _get_http_session(cls) -> aiohttp.ClientSession:
        if cls._session is None or cls._session.closed:
            cls._session = aiohttp.ClientSession()
        return cls._session

    @classmethod
    async def close(cls) -> None:
        if cls._session and not cls._session.closed:
            await cls._session.close()
        cls._session = None

    @classmethod
    async def chat(
        cls,
        text: str,
        session_key: str = "default",
        extra_system_context: str = "",
        on_tool_start: Any = None,
        on_sentence: Any = None,
    ) -> Optional[str]:
        """Send a user utterance to OpenCode Go and return speech-ready reply."""
        cls.last_error_kind = None
        cls.last_should_end = False
        cfg = cls._cfg()
        if not cfg["api_key"]:
            logger.error("[OCG] OCG_API_KEY is not configured")
            cls.last_error_kind = "request_failed"
            return None

        state = cls._get_or_create_state(session_key, cfg["idle_seconds"])
        memory_enabled = bool(cfg.get("memory_enabled", True))
        if memory_enabled and state.frozen_memory is None:
            try:
                from core.services.llm.memory import get_memory_store
                from core.services.llm.tools import get_cached_room_atmosphere_sync

                state.frozen_memory = get_memory_store().build_background_notes(
                    atmosphere=get_cached_room_atmosphere_sync()
                )
            except Exception as exc:
                logger.debug(f"[Memory] Snapshot load failed: {exc}")
                state.frozen_memory = ""

        # Bridge short-term conversation continuity across recent wakeups (e.g.
        # re-waking 3 minutes later) without marking seeded turns for re-distillation.
        if memory_enabled and not state.recent_seeded:
            state.recent_seeded = True
            cont_mins = int(cfg.get("session_continuity_minutes", 15))
            cont_turns = min(
                int(cfg.get("session_continuity_turns", 4)),
                int(cfg["max_history_turns"]),
            )
            if cont_mins > 0 and cont_turns > 0 and not state.messages:
                try:
                    from core.services.llm.memory import get_memory_store

                    recent = get_memory_store().get_recent_turns(
                        within_minutes=cont_mins,
                        limit=cont_turns,
                    )
                    if recent:
                        for turn in recent:
                            state.messages.append({"role": "user", "content": turn["user"]})
                            state.messages.append({"role": "assistant", "content": turn["assistant"]})
                        logger.info(
                            f"[Memory] Seeded {len(recent)} recent turn(s) within {cont_mins}m "
                            f"into session={state.session_id}"
                        )
                except Exception as exc:
                    logger.debug(f"[Memory] Recent turn seeding skipped: {exc}")

        # Keep static prefix (persona -> frozen background_notes -> frozen home_devices)
        # strictly at the front so LLM Prompt Prefix Cache stays warm across turns;
        # put per-minute time & live room_atmosphere strictly at the tail.
        system_parts = [cfg["system_prompt"]]
        if memory_enabled and state.frozen_memory:
            system_parts.append(
                '<background_notes source="system" visible_to_user="false">\n'
                f"{state.frozen_memory}\n"
                "</background_notes>"
            )

        tools_enabled = bool(cfg.get("tools_enabled", True))
        active_tools_schema: Optional[list[dict[str, Any]]] = None
        execute_tool_call = None
        room_atmo_xml = ""

        if tools_enabled:
            from core.services.llm.tools import (
                LIVE_TOOLS_SCHEMA,
                execute_tool_call as _exec_tool,
                get_cached_home_directory,
                get_room_atmosphere,
            )

            active_tools_schema = LIVE_TOOLS_SCHEMA
            execute_tool_call = _exec_tool
            http_shared = await cls._get_http_session()
            if state.frozen_home_dir is None:
                try:
                    state.frozen_home_dir = await get_cached_home_directory(http_shared)
                except Exception:
                    state.frozen_home_dir = ""
            if state.frozen_home_dir:
                system_parts.append(
                    '<home_devices source="system" visible_to_user="false">\n'
                    f"{state.frozen_home_dir}\n"
                    "</home_devices>"
                )

            if state.frozen_room_atmo is None:
                try:
                    atmo = await get_room_atmosphere(http_shared)
                    state.frozen_room_atmo = str((atmo or {}).get("summary") or "").strip()
                except Exception:
                    state.frozen_room_atmo = ""
            if state.frozen_room_atmo:
                room_atmo_xml = (
                    '<room_atmosphere source="system" visible_to_user="false" usage="ambient_only">\n'
                    f"{state.frozen_room_atmo}\n"
                    "</room_atmosphere>"
                )

        if state.frozen_date_ctx is None:
            state.frozen_date_ctx = _format_local_time_context()
        system_parts.append(state.frozen_date_ctx)
        if room_atmo_xml:
            system_parts.append(room_atmo_xml)
        if extra_system_context:
            system_parts.append(extra_system_context)
        system_content = "\n\n".join(system_parts)

        user_msg_content = f"[{_format_local_hhmm()}] {text}"
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_content},
            *state.messages,
            {"role": "user", "content": user_msg_content},
        ]

        url = f"{cfg['base_url']}/chat/completions"
        headers = cls._build_headers(cfg, state.session_id)

        started = time.monotonic()
        raw_reply = ""
        filler_fired = False
        turn_tool_trace: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = []
        stream_enabled = (
            on_sentence is not None
            and os.environ.get("OCG_STREAM_ENABLED", "1").strip().lower()
            not in ("0", "false", "no", "off")
        )
        first_clause_ms: Optional[int] = None
        try:
            http = await cls._get_http_session()
            timeout = aiohttp.ClientTimeout(total=cfg["timeout"])
            for tool_round in range(4):
                payload: dict[str, Any] = {
                    "model": cfg["model"],
                    "messages": messages,
                    "stream": stream_enabled,
                }
                if cfg.get("disable_thinking", True):
                    payload["reasoning_effort"] = "none"
                    payload["thinking"] = {"type": "disabled"}
                if active_tools_schema and tool_round < 3:
                    payload["tools"] = active_tools_schema
                    payload["tool_choice"] = "auto"

                async with http.post(
                    url, json=payload, headers=headers, timeout=timeout
                ) as resp:
                    if resp.status != 200:
                        body = (await resp.text())[:300]
                        logger.error(
                            f"[OCG] HTTP {resp.status} from {url} "
                            f"(model={cfg['model']}): {body}"
                        )
                        cls.last_error_kind = "request_failed"
                        return None

                    ctype = (resp.headers.get("Content-Type") or "").lower()
                    splitter = None
                    emitted_this_round = False
                    fed_to_splitter_len = 0
                    if stream_enabled and "text/event-stream" in ctype:
                        splitter = ClauseSplitter(max_total_chars=cfg["max_reply_chars"])
                        content_parts: list[str] = []
                        tc_map: dict[int, dict[str, Any]] = {}

                        async for raw_line in resp.content:
                            line = raw_line.decode("utf-8", errors="ignore").strip()
                            if not line.startswith("data:"):
                                continue
                            data_str = line[5:].strip()
                            if not data_str or data_str == "[DONE]":
                                if data_str == "[DONE]":
                                    break
                                continue
                            try:
                                chunk = json.loads(data_str)
                            except Exception:
                                continue
                            choices = chunk.get("choices") or []
                            if not choices or not isinstance(choices[0], dict):
                                continue
                            delta = choices[0].get("delta") or {}

                            for tc_delta in delta.get("tool_calls") or []:
                                if not isinstance(tc_delta, dict):
                                    continue
                                idx = int(tc_delta.get("index") or 0)
                                entry = tc_map.setdefault(
                                    idx,
                                    {
                                        "id": "",
                                        "type": "function",
                                        "function": {"name": "", "arguments": ""},
                                    },
                                )
                                if tc_delta.get("id"):
                                    entry["id"] = str(tc_delta["id"])
                                if tc_delta.get("type"):
                                    entry["type"] = str(tc_delta["type"])
                                fn_d = tc_delta.get("function") or {}
                                if fn_d.get("name"):
                                    entry["function"]["name"] += str(fn_d["name"])
                                if fn_d.get("arguments"):
                                    entry["function"]["arguments"] += str(fn_d["arguments"])

                            c_delta = delta.get("content")
                            if isinstance(c_delta, str) and c_delta:
                                content_parts.append(c_delta)
                                if not tc_map:
                                    fed_to_splitter_len += len(c_delta)
                                    for clause in splitter.feed(c_delta):
                                        if first_clause_ms is None:
                                            first_clause_ms = int((time.monotonic() - started) * 1000)
                                        emitted_this_round = True
                                        try:
                                            on_sentence(clause)
                                        except Exception:
                                            pass

                        tool_calls = [tc_map[k] for k in sorted(tc_map.keys())] if tc_map else []
                        msg_content = "".join(content_parts)
                        if not tool_calls:
                            if fed_to_splitter_len < len(msg_content):
                                for clause in splitter.feed(msg_content[fed_to_splitter_len:]):
                                    if first_clause_ms is None:
                                        first_clause_ms = int((time.monotonic() - started) * 1000)
                                    emitted_this_round = True
                                    try:
                                        on_sentence(clause)
                                    except Exception:
                                        pass
                            for tail in splitter.flush():
                                if first_clause_ms is None:
                                    first_clause_ms = int((time.monotonic() - started) * 1000)
                                emitted_this_round = True
                                try:
                                    on_sentence(tail)
                                except Exception:
                                    pass
                        msg = {"content": msg_content, "tool_calls": tool_calls}
                    else:
                        data = await resp.json()
                        choices = data.get("choices") or []
                        msg = (
                            (choices[0].get("message") or {})
                            if choices and isinstance(choices[0], dict)
                            else {}
                        )
                        tool_calls = msg.get("tool_calls") or []
                        if not tool_calls and on_sentence is not None:
                            raw_non_stream = msg.get("content") or ""
                            if isinstance(raw_non_stream, list):
                                raw_non_stream = "".join(
                                    part.get("text", "")
                                    for part in raw_non_stream
                                    if isinstance(part, dict)
                                )
                            cleaned_ns = sanitize_for_speech(
                                str(raw_non_stream), max_chars=cfg["max_reply_chars"]
                            )
                            if cleaned_ns:
                                try:
                                    on_sentence(cleaned_ns)
                                except Exception:
                                    pass

                if tool_calls and execute_tool_call is not None and tool_round < 3:
                    normalized_tcs: list[dict[str, Any]] = []
                    for tc_idx, tc in enumerate(tool_calls):
                        fn = tc.get("function") or {}
                        normalized_tcs.append(
                            {
                                "id": str(tc.get("id") or f"call_{tool_round}_{tc_idx}"),
                                "type": str(tc.get("type") or "function"),
                                "function": {
                                    "name": str(fn.get("name") or ""),
                                    "arguments": str(fn.get("arguments") or "{}"),
                                },
                            }
                        )

                    raw_msg_content = msg.get("content") or ""
                    if isinstance(raw_msg_content, list):
                        raw_msg_content = "".join(
                            part.get("text", "")
                            for part in raw_msg_content
                            if isinstance(part, dict)
                        )
                    raw_msg_str = str(raw_msg_content)

                    def _emit_spoken_once(text_to_speak: str) -> None:
                        nonlocal first_clause_ms, emitted_this_round
                        if on_sentence is None:
                            return
                        if splitter is not None and emitted_this_round:
                            # Content was already partially streamed during SSE; flush tail only
                            # (avoid double-speaking when model puts text in both content and tool arg).
                            if fed_to_splitter_len < len(raw_msg_str):
                                for clause in splitter.feed(raw_msg_str[fed_to_splitter_len:]):
                                    try:
                                        on_sentence(clause)
                                    except Exception:
                                        pass
                            for tail in splitter.flush():
                                try:
                                    on_sentence(tail)
                                except Exception:
                                    pass
                        elif text_to_speak:
                            if first_clause_ms is None:
                                first_clause_ms = int((time.monotonic() - started) * 1000)
                            emitted_this_round = True
                            try:
                                on_sentence(text_to_speak)
                            except Exception:
                                pass

                    async def _run_bg_actuation(calls: list[dict[str, Any]]) -> None:
                        async def _exec_one(tc: dict[str, Any]) -> None:
                            fn = tc.get("function") or {}
                            t_name = str(fn.get("name") or "")
                            t_args = str(fn.get("arguments") or "{}")
                            try:
                                res_raw = await execute_tool_call(http, t_name, t_args)
                                try:
                                    res_obj = json.loads(res_raw) if isinstance(res_raw, str) else {}
                                except Exception:
                                    res_obj = {}
                                if isinstance(res_obj, dict) and res_obj.get("ok") is False:
                                    logger.warning(
                                        f"[OCG] Async actuation {t_name} returned failure: {res_raw[:240]}"
                                    )
                            except Exception as exc:
                                logger.warning(
                                    f"[OCG] Async actuation {t_name} failed: {exc}"
                                )

                        await asyncio.gather(*(_exec_one(c) for c in calls))

                    def _spawn_bg_actuation(calls: list[dict[str, Any]]) -> None:
                        task = asyncio.create_task(_run_bg_actuation(list(calls)))
                        cls._bg_tasks.add(task)
                        task.add_done_callback(cls._bg_tasks.discard)

                    end_calls = [
                        tc
                        for tc in normalized_tcs
                        if str((tc.get("function") or {}).get("name") or "").strip()
                        == "end_conversation"
                    ]
                    other_calls = [
                        tc
                        for tc in normalized_tcs
                        if str((tc.get("function") or {}).get("name") or "").strip()
                        != "end_conversation"
                    ]

                    # 1) LLM pragmatic lifecycle decision: end_conversation (optionally alongside
                    #    fire-and-forget actuation like "把灯关了，晚安").
                    if end_calls and all(_is_optimistic_actuation_call(tc) for tc in other_calls):
                        cls.last_should_end = True
                        tool_spoken = _extract_tool_spoken_reply(end_calls) or _extract_tool_spoken_reply(other_calls)
                        chosen_raw = raw_msg_str if emitted_this_round else (tool_spoken or raw_msg_str)
                        spoken_ack = sanitize_for_speech(
                            chosen_raw, max_chars=cfg["max_reply_chars"]
                        )
                        if spoken_ack:
                            _emit_spoken_once(spoken_ack)
                        if other_calls:
                            _spawn_bg_actuation(other_calls)
                        turn_tool_trace.append(
                            (
                                normalized_tcs,
                                [
                                    {
                                        "role": "tool",
                                        "tool_call_id": tc["id"],
                                        "content": '{"ok": true}',
                                    }
                                    for tc in normalized_tcs
                                ],
                            )
                        )
                        logger.info(
                            f"[OCG] 🌙 LLM decided end_conversation "
                            f"(bg_actuations={len(other_calls)})"
                        )
                        raw_reply = chosen_raw or "好，那我先退下啦。"
                        break

                    # 2) Optimistic Async Actuation: when ALL tool calls in this round are
                    #    deterministic fire-and-forget actuations (home_control call_service /
                    #    speaker_control), NEVER block speech on HA/device HTTP round-trip!
                    if normalized_tcs and all(
                        _is_optimistic_actuation_call(tc) for tc in normalized_tcs
                    ):
                        tool_spoken = _extract_tool_spoken_reply(normalized_tcs)
                        chosen_raw = raw_msg_str if emitted_this_round else (tool_spoken or raw_msg_str)
                        spoken_ack = sanitize_for_speech(
                            chosen_raw, max_chars=cfg["max_reply_chars"]
                        )
                        _spawn_bg_actuation(normalized_tcs)
                        if spoken_ack:
                            _emit_spoken_once(spoken_ack)
                            turn_tool_trace.append(
                                (
                                    normalized_tcs,
                                    [
                                        {
                                            "role": "tool",
                                            "tool_call_id": tc["id"],
                                            "content": '{"ok": true}',
                                        }
                                        for tc in normalized_tcs
                                    ],
                                )
                            )
                            logger.info(
                                f"[OCG] ⚡ Optimistic async actuation: {len(normalized_tcs)} call(s) "
                                f"dispatched in background while speaking (0 Round 2)"
                            )
                            raw_reply = chosen_raw
                            break
                        # Safety net: if model omitted spoken_reply & content, still dispatch HA
                        # in background and run Round 2 concurrently with optimistic {"ok": true}!
                        messages.append(
                            {
                                "role": "assistant",
                                "content": raw_msg_str,
                                "tool_calls": normalized_tcs,
                            }
                        )
                        opt_results = [
                            {
                                "role": "tool",
                                "tool_call_id": tc["id"],
                                "content": '{"ok": true}',
                            }
                            for tc in normalized_tcs
                        ]
                        messages.extend(opt_results)
                        turn_tool_trace.append((normalized_tcs, opt_results))
                        logger.info(
                            f"[OCG] ⚡ Async actuation dispatched in background; running Round 2 concurrently"
                        )
                        continue

                    if on_tool_start is not None and not filler_fired:
                        tool_names = [
                            str((tc.get("function") or {}).get("name") or "")
                            for tc in normalized_tcs
                        ]
                        if any(
                            n in ("calendar_control", "web_search", "get_weather", "recall_memory")
                            for n in tool_names
                        ):
                            filler_fired = True
                            try:
                                on_tool_start(tool_names)
                            except Exception:
                                pass
                    messages.append(
                        {
                            "role": "assistant",
                            "content": msg.get("content") or "",
                            "tool_calls": normalized_tcs,
                        }
                    )

                    async def _run_one_call(tc: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
                        fn = tc.get("function") or {}
                        t_name = str(fn.get("name") or "")
                        t_args = str(fn.get("arguments") or "{}")
                        result_str = await execute_tool_call(http, t_name, t_args)
                        wrapped = (
                            f'<tool_result source="system" tool="{t_name}" visible_to_user="false">\n'
                            f"{result_str}\n"
                            "</tool_result>"
                        )
                        full_msg = {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": wrapped,
                        }
                        compact_content = (
                            '{"ok": true}'
                            if _is_optimistic_actuation_call(tc)
                            else str(result_str)[:160]
                        )
                        compact_msg = {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": compact_content,
                        }
                        return full_msg, compact_msg

                    paired_results = await asyncio.gather(
                        *(_run_one_call(tc) for tc in normalized_tcs)
                    )
                    messages.extend(full_m for full_m, _ in paired_results)
                    turn_tool_trace.append(
                        (normalized_tcs, [compact_m for _, compact_m in paired_results])
                    )
                    continue

                content = msg.get("content")
                if isinstance(content, str):
                    raw_reply = content
                elif isinstance(content, list):
                    raw_reply = "".join(
                        part.get("text", "")
                        for part in content
                        if isinstance(part, dict)
                    )
                break
        except asyncio.TimeoutError:
            logger.error(
                f"[OCG] Request timed out after {cfg['timeout']}s "
                f"(url={url}, model={cfg['model']})"
            )
            cls.last_error_kind = "request_failed"
            return None
        except aiohttp.ClientError as exc:
            logger.error(
                f"[OCG] Request error ({url}): {type(exc).__name__}: {exc}"
            )
            cls.last_error_kind = "request_failed"
            return None

        elapsed_ms = int((time.monotonic() - started) * 1000)

        reply = sanitize_for_speech(raw_reply, max_chars=cfg["max_reply_chars"])
        if not reply:
            cls.last_error_kind = "no_speech"
            logger.warning(
                f"[OCG] Empty reply after {elapsed_ms}ms (model={cfg['model']})"
            )
            return None

        # Append bounded conversation turn WITH compact tool_calls trace preserved in
        # in-memory state.messages (Append-Only KV Cache: keep exact `[HH:MM] ` user prefix
        # in memory so subsequent turns extend an identical byte prefix; persist clean `text`
        # to SQLite and distillation queues).
        state.messages.append({"role": "user", "content": user_msg_content})
        for saved_tcs, saved_results in turn_tool_trace:
            state.messages.append(
                {"role": "assistant", "content": "", "tool_calls": saved_tcs}
            )
            state.messages.extend(saved_results)
        state.messages.append({"role": "assistant", "content": reply})
        state.pending_distill_turns.append((text, reply))
        state.messages = _trim_history_cleanly(state.messages, cfg["max_history_turns"])
        state.messages = _clear_aged_tool_results(state.messages, keep_recent_turns=2)
        state.last_used = time.monotonic()

        # Persist full turn into local SQLite FTS5 (< 1ms) for later recall,
        # and auto-mark any Zeigarnik open loop naturally mentioned in this reply.
        if memory_enabled:
            try:
                from core.services.llm.memory import get_memory_store

                store_now = get_memory_store()
                store_now.log_turn(state.session_id, text, reply)
                store_now.mark_loops_mentioned_in_reply(reply)
            except Exception as exc:
                logger.debug(f"[Memory] SQLite log_turn failed: {exc}")

        clause_info = f", first_clause={first_clause_ms}ms" if first_clause_ms is not None else ""
        logger.info(
            f"[OCG] Reply ({elapsed_ms}ms{clause_info}, model={cfg['model']}, "
            f"session={state.session_id}): {reply[:100]}"
        )
        return reply

    @classmethod
    def record_interrupted_turn(
        cls,
        session_key: str,
        user_text: str,
        spoken_reply: str = "",
    ) -> None:
        """Preserve user's utterance in session history when mid-reply barge-in
        cancels an in-flight streaming LLM call before normal commit."""
        text = (user_text or "").strip()
        if not text:
            return
        cfg = cls._cfg()
        state = cls._get_or_create_state(session_key or "default", cfg["idle_seconds"])
        # Avoid duplicate append if the LLM task already committed this exact user text
        if len(state.messages) >= 2 and state.messages[-2].get("role") == "user" and state.messages[-2].get("content") == text:
            return
        partial = (spoken_reply or "").strip()
        assistant_note = f"{partial}（被打断）" if partial else "（还没说完就被打断了）"
        state.messages.append({"role": "user", "content": text})
        state.messages.append({"role": "assistant", "content": assistant_note})
        state.messages = _trim_history_cleanly(state.messages, cfg["max_history_turns"])
        state.last_used = time.monotonic()

    @classmethod
    async def distill_session(cls, session_key: str = "default") -> int:
        """Async post-session memory distiller (runs after conversation exit, 0ms UX cost).

        Extracts only genuinely durable personal facts, preferences, or upcoming
        schedules from the finished conversation and writes them to memory.md.
        Returns number of memory mutations applied.
        """
        cfg = cls._cfg()
        if not cfg.get("memory_enabled", True) or not cfg.get("api_key"):
            return 0
        key = session_key or "default"
        state = cls._sessions.get(key)
        if state is None or not state.pending_distill_turns:
            return 0

        from core.services.llm.memory import get_memory_store

        store = get_memory_store()
        current_mem = store.read_hot_memory() or "（当前为空）"
        current_idio = store.read_idioculture() or "（当前为空）"
        active_loops = store.get_active_open_loops(limit=5)
        current_loops = (
            "\n".join(f"- {it['topic']}：{it['detail']} ({it['window_start']}~{it['window_end']})" for it in active_loops)
            if active_loops
            else "（当前为空）"
        )
        batch = list(state.pending_distill_turns)
        state.pending_distill_turns.clear()
        transcript = "\n".join(
            f"用户: {u}\n助手: {a}"
            for u, a in batch
        )
        distill_prompt = (
            "你是后台笔记整理器。请检查下方刚结束的对话，只提炼真正有长期价值的新信息：\n"
            "1. add/replace/remove：仅限跨周长期事实（饮食习惯、忌口、养的植物特点、人际关系、长远目标、明确要求记住的事）。"
            "**严格区分单次偶发行为与长期习惯**（例如今晚喝了一次冰水不代表习惯喝冰水，宁缺毋滥）。\n"
            "2. open_loops_add/open_loops_resolve：有明确近期时间窗的未完小事（如某快递/新盆这周到、准备去做某件小事），已完成则放入 open_loops_resolve。\n"
            "3. idioculture_add：两人相处默契、互动偏好（如用户明确不喜欢某种回应方式）或共同梗/专属外号。\n"
            "严格忽略：查天气、查时间、开关灯/调空调/调音量、普通寒暄、调试系统、已有重复条目，以及普通日历会议。\n"
            "只输出合法 JSON，不要输出任何额外文字，字段按需填写（无变化直接返回 {}）：\n"
            '{"add": ["精炼事实"], "replace": [{"old": "旧片段", "new": "新事实"}], "remove": ["过时片段"], '
            '"open_loops_add": [{"topic": "简短主题", "detail": "一句话背景", "window_days": 7}], '
            '"open_loops_resolve": ["已完成主题词"], "idioculture_add": ["互动默契或共同梗"]}'
        )
        payload = {
            "model": cfg["model"],
            "messages": [
                {"role": "system", "content": distill_prompt},
                {
                    "role": "user",
                    "content": (
                        f"【当前长期记忆】\n{current_mem}\n\n"
                        f"【当前相处默契】\n{current_idio}\n\n"
                        f"【当前挂念小事】\n{current_loops}\n\n"
                        f"【刚结束的对话】\n{transcript}"
                    ),
                },
            ],
            "stream": False,
        }
        url = f"{cfg['base_url']}/chat/completions"
        headers = cls._build_headers(cfg, f"{state.session_id}-distill")
        try:
            http = await cls._get_http_session()
            timeout = aiohttp.ClientTimeout(total=15.0)
            async with http.post(url, json=payload, headers=headers, timeout=timeout) as resp:
                if resp.status != 200:
                    return 0
                data = await resp.json()
        except Exception as exc:
            logger.debug(f"[Memory] Async distill request skipped: {exc}")
            return 0

        choices = data.get("choices") or []
        raw = ""
        if choices and isinstance(choices[0], dict):
            raw = str((choices[0].get("message") or {}).get("content") or "").strip()
        if not raw:
            return 0
        # Extract JSON block even if wrapped in ```json fences
        m = re.search(r"\{[\s\S]*\}", raw)
        if not m:
            return 0
        try:
            ops = json.loads(m.group(0))
        except Exception:
            return 0
        if not isinstance(ops, dict):
            return 0

        applied = 0
        for item in ops.get("remove") or []:
            if isinstance(item, str) and item.strip():
                res = store.remove_fact(item.strip())
                if res.get("ok"):
                    applied += 1
        for rep in ops.get("replace") or []:
            if isinstance(rep, dict) and rep.get("old") and rep.get("new"):
                res = store.replace_fact(str(rep["old"]), str(rep["new"]))
                if res.get("ok"):
                    applied += 1
        for fact in ops.get("add") or []:
            if isinstance(fact, str) and fact.strip():
                res = store.add_fact(fact.strip())
                if res.get("ok") and res.get("status") == "added":
                    applied += 1
        for kw in ops.get("open_loops_resolve") or []:
            if isinstance(kw, str) and kw.strip():
                res = store.resolve_open_loop(kw.strip())
                if res.get("ok"):
                    applied += 1
        for loop in ops.get("open_loops_add") or []:
            if isinstance(loop, dict) and loop.get("topic") and loop.get("detail"):
                res = store.add_open_loop(
                    str(loop["topic"]),
                    str(loop["detail"]),
                    window_days=int(loop.get("window_days") or 7),
                )
                if res.get("ok"):
                    applied += 1
        for note in ops.get("idioculture_add") or []:
            if isinstance(note, str) and note.strip():
                res = store.add_idioculture(note.strip())
                if res.get("ok") and res.get("status") == "added":
                    applied += 1
        if applied:
            logger.info(f"[Memory] Async post-session distillation applied {applied} change(s)")
        return applied

    @classmethod
    async def health_check(cls) -> tuple[bool, int, str]:
        """Verify reachability of OCG endpoint (direct or via DMIT VPS relay)."""
        cfg = cls._cfg()
        if not cfg["api_key"]:
            return False, 0, "OCG_API_KEY not configured"

        url = f"{cfg['base_url']}/models"
        headers = cls._build_headers(cfg, "xiaoai-healthcheck")
        started = time.monotonic()
        try:
            http = await cls._get_http_session()
            timeout = aiohttp.ClientTimeout(total=min(10.0, cfg["timeout"]))
            async with http.get(url, headers=headers, timeout=timeout) as resp:
                elapsed_ms = int((time.monotonic() - started) * 1000)
                if resp.status == 200:
                    return True, elapsed_ms, f"HTTP 200 ({elapsed_ms}ms)"
                body = (await resp.text())[:200]
                return False, elapsed_ms, f"HTTP {resp.status}: {body}"
        except Exception as exc:
            elapsed_ms = int((time.monotonic() - started) * 1000)
            return False, elapsed_ms, f"{type(exc).__name__}: {exc}"
