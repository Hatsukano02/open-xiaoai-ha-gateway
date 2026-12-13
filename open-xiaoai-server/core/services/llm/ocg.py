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
)

_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_DECOR_RE = re.compile(r"[*~#>]+|(?<!\w)_+|_+(?!\w)")
_MULTI_SPACE_RE = re.compile(r"[ \t\r\n]+")


_WEEKDAYS_ZH = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")


def _format_local_time_context() -> str:
    """Return a clearly delimited system-only environment block (not user speech)."""
    tz_name = os.environ.get("TZ", "Asia/Shanghai").strip() or "Asia/Shanghai"
    try:
        tz = ZoneInfo(tz_name) if ZoneInfo is not None else timezone(timedelta(hours=8))
    except Exception:
        tz = timezone(timedelta(hours=8))
    now = datetime.now(tz)
    weekday = _WEEKDAYS_ZH[now.weekday()]
    return (
        '<environment_context source="system" visible_to_user="false">\n'
        f"当前北京时间：{now.year}年{now.month}月{now.day}日 {weekday} {now.hour:02d}:{now.minute:02d}\n"
        "说明：以上仅为系统静默时钟，不是用户说的话；除非用户问及时间/日期或话题直接相关，否则不要主动提起时间。\n"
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
    cleaned = _MD_DECOR_RE.sub("", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    if max_chars > 0 and len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip("，、, ") + "。"
    return cleaned


@dataclass
class _SessionState:
    session_id: str = field(default_factory=lambda: f"xiaoai-{uuid.uuid4().hex[:16]}")
    messages: list[dict[str, str]] = field(default_factory=list)
    last_used: float = field(default_factory=time.monotonic)


class OCGClient:
    """Async OpenCode Go (OCG) LLM client."""

    _session: Optional[aiohttp.ClientSession] = None
    _sessions: dict[str, _SessionState] = {}
    last_error_kind: Optional[str] = None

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

        return {
            "base_url": base_url,
            "api_key": api_key,
            "model": model,
            "relay_token": relay_token,
            "user_agent": user_agent,
            "system_prompt": system_prompt,
            "tools_enabled": tools_enabled,
            "timeout": max(3.0, timeout),
            "idle_seconds": idle_seconds,
            "max_history_turns": max(1, max_history_turns),
            "max_reply_chars": max_reply_chars,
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
    ) -> Optional[str]:
        """Send a user utterance to OpenCode Go and return speech-ready reply."""
        cls.last_error_kind = None
        cfg = cls._cfg()
        if not cfg["api_key"]:
            logger.error("[OCG] OCG_API_KEY is not configured")
            cls.last_error_kind = "request_failed"
            return None

        state = cls._get_or_create_state(session_key, cfg["idle_seconds"])
        system_content = f"{cfg['system_prompt']}\n\n{_format_local_time_context()}"
        if extra_system_context:
            system_content = f"{system_content}\n{extra_system_context}"

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_content},
            *state.messages,
            {"role": "user", "content": text},
        ]

        url = f"{cfg['base_url']}/chat/completions"
        headers = cls._build_headers(cfg, state.session_id)
        tools_enabled = bool(cfg.get("tools_enabled", True))
        if tools_enabled:
            from core.services.llm.tools import LIVE_TOOLS_SCHEMA, execute_tool_call
        else:
            LIVE_TOOLS_SCHEMA = None
            execute_tool_call = None

        started = time.monotonic()
        raw_reply = ""
        try:
            http = await cls._get_http_session()
            timeout = aiohttp.ClientTimeout(total=cfg["timeout"])
            for tool_round in range(4):
                payload: dict[str, Any] = {
                    "model": cfg["model"],
                    "messages": messages,
                    "stream": False,
                }
                if tools_enabled and LIVE_TOOLS_SCHEMA and tool_round < 3:
                    payload["tools"] = LIVE_TOOLS_SCHEMA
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
                    data = await resp.json()

                choices = data.get("choices") or []
                msg = (choices[0].get("message") or {}) if choices and isinstance(choices[0], dict) else {}
                tool_calls = msg.get("tool_calls") or []

                if tool_calls and execute_tool_call is not None and tool_round < 3:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": msg.get("content") or "",
                            "tool_calls": tool_calls,
                        }
                    )

                    async def _run_one_call(tc: dict[str, Any]) -> dict[str, Any]:
                        fn = tc.get("function") or {}
                        t_name = str(fn.get("name") or "")
                        t_args = str(fn.get("arguments") or "{}")
                        result_str = await execute_tool_call(http, t_name, t_args)
                        wrapped = (
                            f'<tool_result source="system" tool="{t_name}" visible_to_user="false">\n'
                            f"{result_str}\n"
                            "</tool_result>"
                        )
                        return {
                            "role": "tool",
                            "tool_call_id": str(tc.get("id") or f"call_{tool_round}"),
                            "content": wrapped,
                        }

                    tool_results = await asyncio.gather(
                        *(_run_one_call(tc) for tc in tool_calls)
                    )
                    messages.extend(tool_results)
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

        # Append bounded conversation turn
        state.messages.append({"role": "user", "content": text})
        state.messages.append({"role": "assistant", "content": reply})
        max_msgs = cfg["max_history_turns"] * 2
        if len(state.messages) > max_msgs:
            state.messages = state.messages[-max_msgs:]
        state.last_used = time.monotonic()

        logger.info(
            f"[OCG] Reply ({elapsed_ms}ms, model={cfg['model']}, "
            f"session={state.session_id}): {reply[:100]}"
        )
        return reply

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
