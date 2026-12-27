"""Thin HTTP/NDJSON client delegating cognition to the host-native Hybrid Home Hub.

Keeps Fork #2 focused strictly on the hard real-time Audio Plane (OH2P 2ch AEC3,
KWS, Smart Turn, Doubao ASR 2.0, Doubao TTS 3.0 Bidi WS, AirPlay ducking).
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Optional

import aiohttp

from core.utils.logger import logger


class ExternalHubClient:
    """Async streaming client for the host-native 3-track hybrid hub (default :9100)."""

    _session: Optional[aiohttp.ClientSession] = None
    last_error_kind: Optional[str] = None
    last_should_end: bool = False
    last_track: str = ""
    last_tts_mood: str = ""
    last_turn_action: str = "speak"
    last_extend_timeout_s: Optional[int] = None
    last_atmosphere: dict[str, Any] = {}

    @classmethod
    def base_url(cls) -> str:
        return os.environ.get("HUB_BASE_URL", "").strip().rstrip("/")

    @classmethod
    def token(cls) -> str:
        return (
            os.environ.get("HUB_API_TOKEN", "").strip()
            or os.environ.get("VOICE_IPC_TOKEN", "").strip()
            or os.environ.get("OPEN_XIAOAI_TOKEN", "").strip()
        )

    @classmethod
    def is_configured(cls) -> bool:
        return bool(cls.base_url())

    @classmethod
    def _headers(cls) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        tok = cls.token()
        if tok:
            h["Authorization"] = f"Bearer {tok}"
        return h

    @classmethod
    async def _get_session(cls) -> aiohttp.ClientSession:
        if cls._session is None or cls._session.closed:
            cls._session = aiohttp.ClientSession()
        return cls._session

    @classmethod
    async def close(cls) -> None:
        if cls._session and not cls._session.closed:
            await cls._session.close()
        cls._session = None

    @classmethod
    def get_cached_atmosphere(cls) -> dict[str, Any]:
        """Return latest room atmosphere pushed from Hub WorldState (0ms, zero stale tools cache)."""
        return dict(cls.last_atmosphere) if isinstance(cls.last_atmosphere, dict) else {}

    @classmethod
    async def chat_stream(
        cls,
        text: str,
        session_key: str = "default",
        on_tool_start: Any = None,
        on_bridge: Any = None,
        on_sentence: Any = None,
        on_mood: Any = None,
        upstream_ms: float = 0.0,
    ) -> Optional[str]:
        """Stream a voice turn from the host hub over NDJSON."""
        cls.last_error_kind = None
        cls.last_should_end = False
        cls.last_track = ""
        cls.last_tts_mood = ""
        cls.last_turn_action = "speak"
        cls.last_extend_timeout_s = None
        url = cls.base_url()
        if not url:
            cls.last_error_kind = "request_failed"
            return None

        payload: dict[str, Any] = {"text": text, "session_key": session_key or "default"}
        if upstream_ms and upstream_ms > 0:
            payload["upstream_ms"] = round(float(upstream_ms), 1)
        final_reply = ""
        try:
            http = await cls._get_session()
            timeout = aiohttp.ClientTimeout(total=45)
            async with http.post(
                f"{url}/v1/voice/stream",
                json=payload,
                headers=cls._headers(),
                timeout=timeout,
            ) as resp:
                if resp.status != 200:
                    body = (await resp.text())[:240]
                    logger.error(f"[ExternalHub] HTTP {resp.status}: {body}")
                    cls.last_error_kind = "request_failed"
                    return None

                async for raw in resp.content:
                    line = raw.decode("utf-8", errors="ignore").strip()
                    if not line:
                        continue
                    try:
                        ev = json.loads(line)
                    except Exception:
                        continue
                    etype = ev.get("type")
                    if etype == "bridge" and on_bridge is not None:
                        b_txt = str(ev.get("text") or "").strip()
                        if b_txt:
                            try:
                                on_bridge(b_txt)
                            except Exception:
                                pass
                    elif etype == "filler" and on_tool_start is not None:
                        tools_val = ev.get("tools") or []
                        cat_val = str(ev.get("category") or "").strip().lower()
                        try:
                            if cat_val:
                                try:
                                    on_tool_start(tools_val, cat_val)
                                except TypeError:
                                    on_tool_start(tools_val)
                            else:
                                on_tool_start(tools_val)
                        except Exception:
                            pass
                    elif etype == "tts_mood":
                        cls.last_tts_mood = str(ev.get("mood") or "").strip()
                        ins = [str(x).strip() for x in (ev.get("instructions") or []) if str(x).strip()]
                        if ins and on_mood is not None:
                            try:
                                on_mood(cls.last_tts_mood, ins)
                            except Exception:
                                pass
                    elif etype == "turn_action":
                        act = str(ev.get("action") or "speak").strip().lower()
                        if act:
                            cls.last_turn_action = act
                        ext_t = ev.get("extend_timeout_s")
                        if ext_t is not None:
                            try:
                                cls.last_extend_timeout_s = max(3, int(ext_t))
                            except Exception:
                                pass
                    elif etype == "clause":
                        cl = str(ev.get("text") or "").strip()
                        if cl and on_sentence is not None:
                            try:
                                on_sentence(cl)
                            except Exception:
                                pass
                    elif etype == "done":
                        final_reply = str(ev.get("reply") or "").strip()
                        cls.last_should_end = not bool(ev.get("continue_conversation", True))
                        cls.last_track = str(ev.get("track") or "")
                        if ev.get("turn_action"):
                            cls.last_turn_action = str(ev.get("turn_action")).strip().lower()
                        if ev.get("extend_timeout_s") is not None:
                            try:
                                cls.last_extend_timeout_s = max(3, int(ev.get("extend_timeout_s")))
                            except Exception:
                                pass
                        logger.info(
                            f"[ExternalHub] track={cls.last_track} act={cls.last_turn_action} "
                            f"edge={ev.get('edge_ms', 0)}ms tool={ev.get('tool_ms', 0)}ms "
                            f"1st={ev.get('first_speak_ms')}ms total={ev.get('total_ms')}ms "
                            f"pt={ev.get('prompt_tokens', 0)} cache={ev.get('cached_tokens', 0)} "
                            f"end={cls.last_should_end}: {final_reply[:80]}"
                        )
                    elif etype == "error":
                        logger.error(f"[ExternalHub] Stream error: {ev.get('error')}")
                        cls.last_error_kind = "request_failed"
                        return None
        except Exception as exc:
            logger.error(f"[ExternalHub] Request failed ({url}): {type(exc).__name__}: {exc}")
            cls.last_error_kind = "request_failed"
            return None

        if not final_reply:
            # First-class non-speaking TurnActions (SILENCE / LISTEN / BACKCHANNEL) are valid 0-audio outputs!
            if cls.last_turn_action in ("silence", "listen", "backchannel"):
                return ""
            cls.last_error_kind = "no_speech"
            return None
        return final_reply

    @classmethod
    async def get_recent_dialog_context(cls, session_key: str = "default", limit: int = 4) -> list[dict[str, str]]:
        url = cls.base_url()
        if not url:
            return []
        try:
            http = await cls._get_session()
            async with http.get(
                f"{url}/v1/voice/context",
                params={"session_key": session_key or "default", "limit": str(limit)},
                headers=cls._headers(),
                timeout=aiohttp.ClientTimeout(total=1.5),
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    atmo = data.get("atmosphere")
                    if isinstance(atmo, dict):
                        cls.last_atmosphere = dict(atmo)
                    return list(data.get("dialog_ctx") or [])
        except Exception:
            pass
        return []

    @classmethod
    async def record_interrupted_turn(cls, session_key: str, user_text: str, spoken_reply: str = "") -> None:
        url = cls.base_url()
        if not url:
            return
        try:
            http = await cls._get_session()
            async with http.post(
                f"{url}/v1/voice/interrupted",
                json={"session_key": session_key or "default", "user_text": user_text, "spoken_reply": spoken_reply},
                headers=cls._headers(),
                timeout=aiohttp.ClientTimeout(total=2.0),
            ) as resp:
                await resp.read()
        except Exception:
            pass

    @classmethod
    async def notify_session_end(cls, session_key: str = "default") -> None:
        url = cls.base_url()
        if not url:
            return
        try:
            http = await cls._get_session()
            async with http.post(
                f"{url}/v1/voice/session_end",
                json={"session_key": session_key or "default"},
                headers=cls._headers(),
                timeout=aiohttp.ClientTimeout(total=5.0),
            ) as resp:
                await resp.read()
        except Exception:
            pass
