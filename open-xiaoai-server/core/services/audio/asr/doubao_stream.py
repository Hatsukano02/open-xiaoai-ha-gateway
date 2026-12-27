"""Doubao Seed-ASR 2.0 Streaming WebSocket client (`api/v3/sauc/bigmodel_nostream`).

Protocol verified live against Volcengine official SAUC v3 specification:
  - Endpoint: wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_nostream
    (supports real-time 200ms PCM chunk upload during speech and returns the
    highest-accuracy sentence-level result ~340ms after the final audio packet).
  - Auth Headers:
      X-Api-Key: <DOUBAO_ASR_API_KEY or DOUBAO_TTS_API_KEY>
      X-Api-Resource-Id: volc.seedasr.sauc.duration
      X-Api-Request-Id: <uuid4>
  - Direct LAN -> CN connection (never routed via VPS).
  - Automatic fallback to local Sherpa-ONNX Paraformer on any error/offline state.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import os
import struct
import time
import uuid
from typing import Any, Optional

import aiohttp
import numpy as np

from core.utils.logger import logger

DEFAULT_DOUBAO_ASR_URL = "wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_nostream"
DEFAULT_DOUBAO_ASR_RESOURCE_ID = "volc.seedasr.sauc.duration"

# 200ms @ 16kHz, 16-bit mono PCM = 6400 bytes
_CHUNK_BYTES = 6400


def _resolve_asr_api_key() -> str:
    explicit = os.environ.get("DOUBAO_ASR_API_KEY", "").strip()
    if explicit and not explicit.startswith(("YOUR_", "replace-with-")):
        return explicit
    tts_key = os.environ.get("DOUBAO_TTS_API_KEY", "").strip()
    if tts_key and not tts_key.startswith(("YOUR_", "replace-with-")):
        return tts_key
    return ""


def doubao_asr_enabled() -> bool:
    """Return True when Doubao Streaming ASR 2.0 is enabled and has an API key."""
    flag = os.environ.get("DOUBAO_ASR_ENABLED", "1").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    return bool(_resolve_asr_api_key())


def normalize_pcm_chunk(pcm: bytes) -> bytes:
    """Gently lift quiet far-field speech toward Volcengine's -27.6 dBFS sweet spot
    without amplifying silence (< 180 RMS) or clipping peaks (<= -1 dBFS)."""
    if not pcm or len(pcm) < 64:
        return pcm
    even = len(pcm) - (len(pcm) % 2)
    arr = np.frombuffer(pcm[:even], dtype=np.int16).astype(np.float32)
    rms = float(np.sqrt(np.mean(arr * arr)))
    # Target ~1360 RMS (-27.6 dBFS for int16 full-scale 32768).
    if rms < 180.0 or rms >= 1200.0:
        return pcm
    peak = float(np.max(np.abs(arr)))
    if peak < 1.0:
        return pcm
    desired_gain = min(2.5, 1360.0 / rms)
    safe_gain = min(desired_gain, 29000.0 / peak)
    if safe_gain <= 1.05:
        return pcm
    boosted = np.clip(arr * safe_gain, -32767.0, 32767.0).astype(np.int16)
    return boosted.tobytes()


def _make_header(msg_type: int, flags: int, serial: int, compress: int) -> bytes:
    return bytes(
        [
            (0x1 << 4) | 0x1,  # version=1, header_size=1 (4 bytes)
            ((msg_type & 0x0F) << 4) | (flags & 0x0F),
            ((serial & 0x0F) << 4) | (compress & 0x0F),
            0x00,
        ]
    )


def _pack_full_client_request(payload: dict[str, Any]) -> bytes:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    comp = gzip.compress(raw)
    return _make_header(0x01, 0x00, 0x01, 0x01) + struct.pack(">I", len(comp)) + comp


def _pack_audio_chunk(pcm_chunk: bytes, *, is_last: bool) -> bytes:
    comp = gzip.compress(pcm_chunk)
    flags = 0x02 if is_last else 0x00
    return _make_header(0x02, flags, 0x00, 0x01) + struct.pack(">I", len(comp)) + comp


def parse_sauc_response(data: bytes) -> dict[str, Any]:
    """Decode a Volcengine SAUC v3 binary WebSocket response frame."""
    if not data or len(data) < 8:
        return {"type": "invalid", "is_last": True}
    hdr_size = (data[0] & 0x0F) * 4
    msg_type = (data[1] >> 4) & 0x0F
    flags = data[1] & 0x0F
    serial = (data[2] >> 4) & 0x0F
    compress = data[2] & 0x0F
    offset = hdr_size

    if msg_type == 0x09:  # Full server response
        seq = None
        if (flags & 0x01) or (flags & 0x03):
            if offset + 4 > len(data):
                return {"type": "invalid", "is_last": True}
            seq = struct.unpack(">i", data[offset : offset + 4])[0]
            offset += 4
        if offset + 4 > len(data):
            return {"type": "invalid", "is_last": True}
        payload_size = struct.unpack(">I", data[offset : offset + 4])[0]
        offset += 4
        payload = data[offset : offset + payload_size]
        if compress == 0x01 and payload:
            try:
                payload = gzip.decompress(payload)
            except Exception:
                return {"type": "invalid", "is_last": True}
        obj: Any = {}
        if serial == 0x01 and payload:
            try:
                obj = json.loads(payload.decode("utf-8"))
            except Exception:
                obj = {}
        return {
            "type": "server_response",
            "flags": flags,
            "seq": seq,
            "is_last": bool(flags & 0x02),
            "msg": obj,
        }

    if msg_type == 0x0F:  # Server error
        code = 0
        err_text = ""
        if offset + 8 <= len(data):
            code = struct.unpack(">I", data[offset : offset + 4])[0]
            offset += 4
            size = struct.unpack(">I", data[offset : offset + 4])[0]
            offset += 4
            payload = data[offset : offset + size]
            if compress == 0x01 and payload:
                try:
                    payload = gzip.decompress(payload)
                except Exception:
                    pass
            err_text = payload.decode("utf-8", errors="replace")
        return {"type": "error", "code": code, "msg": err_text, "is_last": True}

    return {"type": f"unknown_{msg_type}", "is_last": False}


def _build_init_payload(
    *,
    dialog_ctx: list[dict[str, str]] | None = None,
    url: str = DEFAULT_DOUBAO_ASR_URL,
) -> dict[str, Any]:
    req: dict[str, Any] = {
        "model_name": "bigmodel",
        "enable_itn": True,
        "enable_punc": True,
        "enable_ddc": False,
    }
    if "bigmodel_async" in url:
        req["enable_nonstream"] = True

    if dialog_ctx:
        ctx_items = [
            {"speaker": str(item.get("speaker") or "user"), "text": str(item.get("text") or "")[:120]}
            for item in dialog_ctx[-4:]
            if item.get("text")
        ]
        if ctx_items:
            req["corpus"] = {
                "context": json.dumps(
                    {"context_type": "dialog_ctx", "context_data": ctx_items},
                    ensure_ascii=False,
                )
            }

    return {
        "user": {"uid": "ha-xiaoai-lab"},
        "audio": {
            "format": "pcm",
            "codec": "raw",
            "rate": 16000,
            "bits": 16,
            "channel": 1,
        },
        "request": req,
    }


class DoubaoASRSession:
    """One live utterance's streaming ASR session (uploads 200ms chunks while user speaks)."""

    _http_session: Optional[aiohttp.ClientSession] = None

    def __init__(
        self,
        *,
        api_key: str,
        url: str = DEFAULT_DOUBAO_ASR_URL,
        resource_id: str = DEFAULT_DOUBAO_ASR_RESOURCE_ID,
        dialog_ctx: list[dict[str, str]] | None = None,
    ) -> None:
        self.api_key = api_key
        self.url = url
        self.resource_id = resource_id
        self.dialog_ctx = dialog_ctx
        self._queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._task: Optional[asyncio.Task[Optional[str]]] = None
        self._ws: Optional[aiohttp.ClientWebSocketResponse] = None
        self._aborted = False
        self._finished = False
        self._finish_requested_at: Optional[float] = None
        self.last_error: Optional[str] = None
        self.final_latency_ms: Optional[int] = None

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

    def start(self) -> None:
        """Start the background WebSocket upload + receive task."""
        if self._task is None:
            self._task = asyncio.create_task(self._run())

    def feed_pcm(self, pcm: bytes) -> None:
        """Enqueue raw 16kHz int16 mono PCM bytes from the event loop thread."""
        if not pcm or self._aborted or self._finished:
            return
        self._queue.put_nowait(pcm)

    async def finish(self, timeout: float = 4.5) -> Optional[str]:
        """Signal end-of-speech and wait for the final transcript (or None on error/timeout)."""
        if self._aborted:
            return None
        if not self._finished:
            self._finished = True
            self._finish_requested_at = time.monotonic()
            self._queue.put_nowait(None)
        if self._task is None:
            return None
        try:
            text = await asyncio.wait_for(self._task, timeout=timeout)
            return text
        except asyncio.TimeoutError:
            self.last_error = f"timeout ({timeout}s)"
            logger.warning(f"[ASR-Doubao] Finish timed out after {timeout}s; falling back to local ASR")
            await self.abort()
            return None
        except asyncio.CancelledError:
            await self.abort()
            raise
        except Exception as exc:
            self.last_error = str(exc)
            logger.warning(f"[ASR-Doubao] Session error: {exc}; falling back to local ASR")
            await self.abort()
            return None

    async def abort(self) -> None:
        """Cancel streaming and close WebSocket cleanly without waiting for result."""
        self._aborted = True
        if not self._finished:
            self._finished = True
            try:
                self._queue.put_nowait(None)
            except Exception:
                pass
        if self._ws is not None and not self._ws.closed:
            try:
                await self._ws.close()
            except Exception:
                pass
        self._ws = None
        cur_task = asyncio.current_task()
        if self._task is not None and not self._task.done() and self._task is not cur_task:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass

    async def _run(self) -> Optional[str]:
        headers = {
            "X-Api-Key": self.api_key,
            "X-Api-Resource-Id": self.resource_id,
            "X-Api-Request-Id": str(uuid.uuid4()),
            "X-Api-Connect-Id": str(uuid.uuid4()),
        }
        payload = _build_init_payload(dialog_ctx=self.dialog_ctx, url=self.url)
        final_text = ""
        server_error: Optional[str] = None
        last_sent_at: Optional[float] = None

        try:
            http = await self._get_http_session()
            ws = await http.ws_connect(
                self.url,
                headers=headers,
                timeout=6.0,
                heartbeat=20.0,
            )
            if self._aborted:
                await ws.close()
                return None
            self._ws = ws
            await ws.send_bytes(_pack_full_client_request(payload))

            async def _sender() -> None:
                nonlocal last_sent_at
                buf = bytearray()
                while not self._aborted:
                    item = await self._queue.get()
                    if item is None:
                        # Flush tail bytes with is_last=True (even if empty)
                        tail = normalize_pcm_chunk(bytes(buf)) if buf else b""
                        buf.clear()
                        await ws.send_bytes(_pack_audio_chunk(tail, is_last=True))
                        last_sent_at = time.monotonic()
                        return
                    buf.extend(item)
                    while len(buf) >= _CHUNK_BYTES and not self._aborted:
                        piece = normalize_pcm_chunk(bytes(buf[:_CHUNK_BYTES]))
                        del buf[:_CHUNK_BYTES]
                        await ws.send_bytes(_pack_audio_chunk(piece, is_last=False))

            async def _receiver() -> None:
                nonlocal final_text, server_error
                async for msg in ws:
                    if self._aborted:
                        break
                    if msg.type == aiohttp.WSMsgType.BINARY:
                        res = parse_sauc_response(msg.data)
                        if res.get("type") == "error":
                            server_error = f"code={res.get('code')} {res.get('msg', '')[:160]}"
                            break
                        if res.get("type") == "server_response":
                            body = res.get("msg") or {}
                            txt = str(((body.get("result") or {}).get("text")) or "").strip()
                            if txt:
                                final_text = txt
                            if res.get("is_last"):
                                break
                    elif msg.type in (
                        aiohttp.WSMsgType.CLOSE,
                        aiohttp.WSMsgType.CLOSED,
                        aiohttp.WSMsgType.ERROR,
                    ):
                        break

            sender_task = asyncio.create_task(_sender())
            receiver_task = asyncio.create_task(_receiver())
            try:
                done, pending = await asyncio.wait(
                    {sender_task, receiver_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if receiver_task in done:
                    # Server closed, errored, or already returned final result: stop sender immediately
                    for p in pending:
                        p.cancel()
                    if pending:
                        await asyncio.gather(*pending, return_exceptions=True)
                    receiver_task.result()
                else:
                    # Sender finished (flushed final audio chunk); raise if sender failed, else await receiver
                    sender_task.result()
                    await receiver_task
            finally:
                for t in (sender_task, receiver_task):
                    if not t.done():
                        t.cancel()
                await asyncio.gather(sender_task, receiver_task, return_exceptions=True)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            logger.warning(f"[ASR-Doubao] Stream failed: {self.last_error}")
            return None
        finally:
            if self._ws is not None and not self._ws.closed:
                try:
                    await self._ws.close()
                except Exception:
                    pass
            self._ws = None

        if server_error:
            self.last_error = server_error
            logger.warning(f"[ASR-Doubao] Server error: {server_error}")
            return None

        ref_t = self._finish_requested_at or last_sent_at
        if ref_t is not None:
            self.final_latency_ms = int((time.monotonic() - ref_t) * 1000)
        if final_text:
            logger.info(
                f"[ASR-Doubao] 识别完成 ({self.final_latency_ms or 0}ms): {final_text}",
                module="ASR",
            )
        return final_text


class DoubaoStreamingASR:
    """Factory & single-shot helper for Doubao Seed-ASR 2.0."""

    @classmethod
    def create_session(
        cls, *, dialog_ctx: list[dict[str, str]] | None = None
    ) -> Optional[DoubaoASRSession]:
        if not doubao_asr_enabled():
            return None
        api_key = _resolve_asr_api_key()
        url = os.environ.get("DOUBAO_ASR_URL", "").strip() or DEFAULT_DOUBAO_ASR_URL
        resource_id = (
            os.environ.get("DOUBAO_ASR_RESOURCE_ID", "").strip()
            or DEFAULT_DOUBAO_ASR_RESOURCE_ID
        )
        return DoubaoASRSession(
            api_key=api_key,
            url=url,
            resource_id=resource_id,
            dialog_ctx=dialog_ctx,
        )

    @classmethod
    async def transcribe_pcm(
        cls,
        pcm_bytes: bytes,
        *,
        dialog_ctx: list[dict[str, str]] | None = None,
        timeout: float = 5.0,
    ) -> Optional[str]:
        """Single-shot transcription for already-captured audio (e.g. One-Shot wakeup)."""
        if not pcm_bytes:
            return ""
        sess = cls.create_session(dialog_ctx=dialog_ctx)
        if sess is None:
            return None
        sess.start()
        sess.feed_pcm(pcm_bytes)
        return await sess.finish(timeout=timeout)
