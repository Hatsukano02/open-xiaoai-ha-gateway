"""Doubao Seed-TTS 3.0 Bidirectional WebSocket (`stream-input`) streaming client.

Protocol verified live against `voice.cn-beijing.volces.com`:
  - Connect: wss://voice.cn-beijing.volces.com/api/v3/text-to-speech/{voice}/stream-input
    Headers: X-Api-Key: <DOUBAO_TTS_API_KEY>
  - Client -> Server:
      {"event": "init", "model_id": "doubao-seed-tts-3.0",
       "output_format": {"format": "pcm", "sample_rate": 24000},
       "voice_settings": {"speed": 1.0, "volume": 1.0, "pitch": 0, "instructions": [...]}}
  - Server -> Client:
      {"session_id": "...", "event": "ready"}
  - Client -> Server (incremental as LLM SSE yields chunks):
      {"event": "text", "content": "..."}
  - Client -> Server (when LLM stream finishes):
      {"event": "close"}
  - Server -> Client:
      {"event": "audio", "audio": "<base64 pcm>"} ... {"event": "final"}
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import aiohttp

from core.utils.logger import logger


def _scale_pcm16(pcm: bytes, gain: float) -> bytes:
    """Apply real-time linear gain (e.g. 0.32 for -10 dB attentive duck) to int16 PCM."""
    if not pcm or 0.99 <= gain <= 1.01:
        return pcm
    even = len(pcm) - (len(pcm) % 2)
    if even <= 0:
        return pcm
    arr = np.frombuffer(pcm[:even], dtype=np.int16).astype(np.float32)
    np.multiply(arr, gain, out=arr)
    np.clip(arr, -32768.0, 32767.0, out=arr)
    return arr.astype(np.int16).tobytes()

TTS3_WS_URL_PREFIX = "wss://voice.cn-beijing.volces.com/api/v3/text-to-speech"
TTS3_HTTP_URL_PREFIX = "https://voice.cn-beijing.volces.com/api/v3/text-to-speech"


@dataclass(frozen=True)
class CachedPcmChunk:
    """Pre-synthesized 24kHz mono int16 PCM played inline on the active PcmStreamPlayer (0ms, bypasses WS buffering)."""

    text: str
    pcm: bytes


async def synthesize_v3_pcm_bytes(
    text: str,
    *,
    api_key: str,
    speaker: str,
    sample_rate: int = 24000,
    speed: float = 1.0,
    volume: float = 1.0,
    instructions: list[str] | None = None,
    timeout: float = 10.0,
) -> Optional[bytes]:
    """Silently synthesize a short phrase via Doubao TTS 3.0 HTTP streaming into raw PCM bytes (for cache prewarm)."""
    cleaned = (text or "").strip()
    if not cleaned or not api_key or not is_doubao_v3_voice(speaker):
        return None
    url = f"{TTS3_HTTP_URL_PREFIX}/{speaker}/streaming"
    voice_settings: dict[str, Any] = {
        "speed": max(0.5, min(2.0, float(speed))),
        "volume": max(0.2, min(2.0, float(volume))),
        "pitch": 0,
    }
    clean_ins = [s.strip() for s in (instructions or []) if s and s.strip()]
    if clean_ins:
        voice_settings["instructions"] = clean_ins
    payload = {
        "model_id": "doubao-seed-tts-3.0",
        "text": cleaned,
        "output_format": {"format": "pcm", "sample_rate": int(sample_rate)},
        "voice_settings": voice_settings,
        "enable_inline_tag": True,
        "text_normalization": True,
        "fidelity_boost": False,
    }
    try:
        http = await DoubaoBidiSession._get_http_session()
        async with http.post(
            url,
            json=payload,
            headers={"X-Api-Key": api_key, "Content-Type": "application/json"},
            timeout=aiohttp.ClientTimeout(total=timeout),
        ) as resp:
            if resp.status != 200:
                logger.debug(f"[TTS-Prewarm] HTTP {resp.status} for {cleaned!r}")
                return None
            chunks: list[bytes] = []
            async for raw_line in resp.content:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line:
                    continue
                if line.startswith("data:"):
                    line = line[5:].strip()
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                b64 = ev.get("audio") or ev.get("data") or ""
                if b64:
                    chunks.append(base64.b64decode(b64))
            pcm = b"".join(chunks)
            return pcm if pcm else None
    except Exception as exc:
        logger.debug(f"[TTS-Prewarm] Failed for {cleaned!r}: {exc}")
        return None


def is_doubao_v3_voice(speaker: str | None) -> bool:
    s = (speaker or "").strip()
    return bool(s) and ("_v3_" in s or s == "seed-tts-3.0")


def bidi_tts_enabled() -> bool:
    return os.environ.get("DOUBAO_TTS_BIDI_WS", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


class DoubaoBidiSession:
    """One turn's pre-warmed bidirectional TTS 3.0 WebSocket session."""

    _http_session: Optional[aiohttp.ClientSession] = None

    def __init__(
        self,
        *,
        api_key: str,
        speaker: str,
        sample_rate: int = 24000,
        speed: float = 1.0,
        volume: float = 1.0,
        instructions: list[str] | None = None,
    ) -> None:
        self.api_key = api_key
        self.speaker = speaker
        self.sample_rate = sample_rate
        self.speed = max(0.5, min(2.0, float(speed)))
        self.volume = max(0.2, min(2.0, float(volume)))
        self.instructions = [s.strip() for s in (instructions or []) if s and s.strip()]

        self._ws: Optional[aiohttp.ClientWebSocketResponse] = None
        self._ready_event = asyncio.Event()
        self._ready_ok = False
        self._connect_task: Optional[asyncio.Task] = None
        self._closed = False
        self.first_audio_ms: Optional[int] = None
        self.audio_bytes: int = 0
        self._first_text_sent_at: Optional[float] = None

    @classmethod
    async def _get_http_session(cls) -> aiohttp.ClientSession:
        if cls._http_session is None or cls._http_session.closed:
            connector = aiohttp.TCPConnector(limit=8, keepalive_timeout=60)
            cls._http_session = aiohttp.ClientSession(connector=connector)
        return cls._http_session

    @classmethod
    async def close_shared_session(cls) -> None:
        if cls._http_session and not cls._http_session.closed:
            await cls._http_session.close()
        cls._http_session = None

    def start_warmup(self) -> None:
        """Fire WebSocket connect + init concurrently while LLM TTFT runs."""
        if self._connect_task is None:
            self._connect_task = asyncio.create_task(self._connect_and_init())

    async def _connect_and_init(self) -> None:
        url = f"{TTS3_WS_URL_PREFIX}/{self.speaker}/stream-input"
        t0 = time.monotonic()
        try:
            http = await self._get_http_session()
            ws = await http.ws_connect(
                url,
                headers={"X-Api-Key": self.api_key},
                timeout=8.0,
                heartbeat=20.0,
            )
            self._ws = ws
            voice_settings: dict[str, Any] = {
                "speed": self.speed,
                "volume": self.volume,
                "pitch": 0,
            }
            if self.instructions:
                voice_settings["instructions"] = self.instructions
            await ws.send_json(
                {
                    "event": "init",
                    "model_id": "doubao-seed-tts-3.0",
                    "output_format": {
                        "format": "pcm",
                        "sample_rate": self.sample_rate,
                    },
                    "voice_settings": voice_settings,
                    "enable_inline_tag": True,
                    "text_normalization": True,
                }
            )
            msg = await asyncio.wait_for(ws.receive(), timeout=5.0)
            if msg.type == aiohttp.WSMsgType.TEXT:
                data = json.loads(msg.data)
                if data.get("event") == "ready":
                    self._ready_ok = True
                    ms = int((time.monotonic() - t0) * 1000)
                    logger.debug(
                        f"[TTS-Bidi] Pre-warmed WS ready in {ms}ms "
                        f"(speaker={self.speaker}, speed={self.speed:.2f}, vol={self.volume:.2f})"
                    )
                    return
                logger.warning(f"[TTS-Bidi] Init rejected: {str(data)[:200]}")
            await self.abort()
        except asyncio.CancelledError:
            await self.abort()
            raise
        except Exception as exc:
            logger.warning(f"[TTS-Bidi] Warmup failed: {type(exc).__name__}: {exc}")
            await self.abort()
        finally:
            self._ready_event.set()

    async def wait_ready(self, timeout: float = 5.0) -> bool:
        if self._connect_task is None:
            self.start_warmup()
        try:
            await asyncio.wait_for(self._ready_event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            return False
        return self._ready_ok and self._ws is not None and not self._ws.closed

    async def send_text(self, text: str) -> bool:
        chunk = (text or "").strip()
        if not chunk:
            return True
        if not await self.wait_ready():
            return False
        assert self._ws is not None
        try:
            if self._first_text_sent_at is None:
                self._first_text_sent_at = time.monotonic()
            await self._ws.send_json({"event": "text", "content": chunk})
            return True
        except Exception as exc:
            logger.warning(f"[TTS-Bidi] send_text failed: {exc}")
            return False

    async def finish_input(self) -> None:
        if self._ws is not None and not self._ws.closed and self._ready_ok:
            try:
                await self._ws.send_json({"event": "close"})
            except Exception:
                pass

    async def stream_to_player(
        self,
        sentence_queue: asyncio.Queue[str | None],
        *,
        playback_token: int,
        barge_in_event: asyncio.Event,
        on_first_audio=None,
        on_chunk_sent=None,
        gain_provider=None,
    ) -> bool:
        """Consume text chunks from `sentence_queue` and pipe PCM live to Rust PcmStreamPlayer.

        Returns True if any audio was played (or cleanly cancelled via barge-in),
        False if WS could not start so caller should fall back to standard TTS.
        """
        import open_xiaoai_server

        if not await self.wait_ready():
            return False

        player = open_xiaoai_server.PcmStreamPlayer(
            sample_rate=self.sample_rate,
            playback_token=playback_token,
        )
        sent_any_text = False
        ws = self._ws
        assert ws is not None

        async def _sender() -> None:
            nonlocal sent_any_text
            try:
                while not barge_in_event.is_set():
                    get_task = asyncio.create_task(sentence_queue.get())
                    barge_task = asyncio.create_task(barge_in_event.wait())
                    done, pending = await asyncio.wait(
                        {get_task, barge_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for p in pending:
                        p.cancel()
                    if barge_in_event.is_set():
                        break
                    chunk = get_task.result()
                    if chunk is None:
                        break
                    if isinstance(chunk, CachedPcmChunk):
                        pcm = chunk.pcm
                        if pcm:
                            if self.audio_bytes == 0 and on_first_audio is not None:
                                try:
                                    on_first_audio()
                                except Exception:
                                    pass
                            # Push pre-cached 24kHz PCM directly onto the SAME PcmStreamPlayer
                            # track (0ms latency, zero WS buffering, full AEC3 barge-in & live ducking!).
                            step = 4800  # 100ms @ 24kHz int16 mono for responsive ducking
                            for off in range(0, len(pcm), step):
                                if barge_in_event.is_set():
                                    break
                                seg = pcm[off : off + step]
                                cur_gain = float(gain_provider()) if gain_provider is not None else 1.0
                                self.audio_bytes += len(seg)
                                await player.push(_scale_pcm16(seg, cur_gain))
                            logger.info(
                                f"[TTS-Bidi] 0ms cached filler pushed ({len(pcm)} bytes): {chunk.text}"
                            )
                            if on_chunk_sent is not None and chunk.text:
                                try:
                                    on_chunk_sent(chunk.text)
                                except Exception:
                                    pass
                        continue
                    if isinstance(chunk, str) and chunk.strip():
                        ok = await self.send_text(chunk)
                        if not ok:
                            break
                        sent_any_text = True
                        if on_chunk_sent is not None:
                            try:
                                on_chunk_sent(chunk)
                            except Exception:
                                pass
            finally:
                if sent_any_text and not barge_in_event.is_set():
                    await self.finish_input()
                else:
                    await self.abort()

        async def _receiver() -> None:
            try:
                while not barge_in_event.is_set():
                    recv_task = asyncio.create_task(ws.receive())
                    barge_task = asyncio.create_task(barge_in_event.wait())
                    done, pending = await asyncio.wait(
                        {recv_task, barge_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for p in pending:
                        p.cancel()
                    if barge_in_event.is_set():
                        break
                    msg = recv_task.result()
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        data = json.loads(msg.data)
                        ev = data.get("event")
                        if ev == "audio":
                            b64 = data.get("audio") or data.get("data") or ""
                            if b64:
                                pcm = base64.b64decode(b64)
                                if pcm:
                                    if self.first_audio_ms is None and self._first_text_sent_at:
                                        self.first_audio_ms = int(
                                            (time.monotonic() - self._first_text_sent_at) * 1000
                                        )
                                        logger.info(
                                            f"[TTS-Bidi] First PCM chunk in {self.first_audio_ms}ms "
                                            f"(vol={self.volume:.2f}, speed={self.speed:.2f})"
                                        )
                                    if self.audio_bytes == 0 and on_first_audio is not None:
                                        try:
                                            on_first_audio()
                                        except Exception:
                                            pass
                                    step = 4800  # 100ms slices @ 24kHz so -10dB duck/recover responds promptly
                                    for off in range(0, len(pcm), step):
                                        if barge_in_event.is_set():
                                            break
                                        seg = pcm[off : off + step]
                                        cur_gain = float(gain_provider()) if gain_provider is not None else 1.0
                                        self.audio_bytes += len(seg)
                                        await player.push(_scale_pcm16(seg, cur_gain))
                        elif ev == "final":
                            break
                        elif ev == "error":
                            logger.warning(f"[TTS-Bidi] Server error: {str(data)[:200]}")
                            break
                    elif msg.type in (
                        aiohttp.WSMsgType.CLOSE,
                        aiohttp.WSMsgType.CLOSED,
                        aiohttp.WSMsgType.ERROR,
                    ):
                        break
            finally:
                player.close_input()

        sender_task = asyncio.create_task(_sender())
        receiver_task = asyncio.create_task(_receiver())
        try:
            await asyncio.gather(sender_task, receiver_task, return_exceptions=True)
            if barge_in_event.is_set():
                player.close_input()
            else:
                await player.finish()
        finally:
            await self.abort()

        return self.audio_bytes > 0 or barge_in_event.is_set()

    async def abort(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._ws is not None and not self._ws.closed:
            try:
                await self._ws.close()
            except Exception:
                pass
        self._ws = None
