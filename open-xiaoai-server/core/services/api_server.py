"""
HTTP API Server for the XiaoAI speaker
Provides endpoints to play text/audio remotely
"""

import asyncio
from collections import deque
from datetime import datetime
import json
import os
import tempfile
import time
from collections.abc import Coroutine
from typing import Any

import open_xiaoai_server
from aiohttp import web
from core.ref import get_speaker, get_xiaoai
from core.services.tts.doubao import DoubaoTTS
from core.utils.config import ConfigManager
from core.utils.logger import logger


def _parse_hhmm(raw: str, default: tuple[int, int]) -> tuple[int, int]:
    try:
        h, m = str(raw).strip().split(":")
        return int(h), int(m)
    except Exception:
        return default


def is_in_quiet_hours(now: datetime | None = None) -> bool:
    """Return True during configured quiet hours (default 23:30-07:30)."""
    dt = now or datetime.now()
    cur = dt.hour * 60 + dt.minute
    sh, sm = _parse_hhmm(os.environ.get("ANNOUNCE_QUIET_START", "23:30"), (23, 30))
    eh, em = _parse_hhmm(os.environ.get("ANNOUNCE_QUIET_END", "07:30"), (7, 30))
    start_m = sh * 60 + sm
    end_m = eh * 60 + em
    if start_m > end_m:
        return cur >= start_m or cur < end_m
    return start_m <= cur < end_m


class APIServer:
    """HTTP API Server to control the XiaoAI speaker remotely (Bearer-authenticated)."""

    def __init__(self, host: str = "0.0.0.0", port: int = 8080):
        self.host = host
        self.port = port
        self.config = ConfigManager.instance()
        self._announce_lock = asyncio.Lock()
        self._bg_tasks: set[asyncio.Task] = set()
        self.app = web.Application(middlewares=[self._auth_middleware])
        self.runner = None
        self.site = None
        self._setup_routes()

    def _spawn_bg(self, coro: Coroutine[Any, Any, Any]) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)

        def _done(t: asyncio.Task) -> None:
            self._bg_tasks.discard(t)
            if not t.cancelled():
                try:
                    t.exception()
                except Exception:
                    pass

        task.add_done_callback(_done)
        return task

    @staticmethod
    def _expected_token() -> str:
        return (
            os.environ.get("VOICE_IPC_TOKEN", "").strip()
            or os.environ.get("OPEN_XIAOAI_TOKEN", "").strip()
        )

    @web.middleware
    async def _auth_middleware(self, request: web.Request, handler):
        if request.path == "/api/health":
            return await handler(request)
        expected = self._expected_token()
        if expected:
            auth = request.headers.get("Authorization", "")
            tok = auth[7:].strip() if auth.startswith("Bearer ") else request.headers.get("X-Voice-Token", "").strip()
            if tok != expected:
                return web.json_response({"success": False, "error": "Unauthorized"}, status=401)
        return await handler(request)

    def _setup_routes(self):
        """Setup API routes"""
        self.app.router.add_post("/api/play/text", self.handle_play_text)
        self.app.router.add_post("/api/play/url", self.handle_play_url)
        self.app.router.add_post("/api/play/file", self.handle_play_file)
        self.app.router.add_get("/api/status", self.handle_get_status)
        self.app.router.add_post("/api/wakeup", self.handle_wakeup)
        self.app.router.add_post("/api/interrupt", self.handle_stop)
        self.app.router.add_get("/api/health", self.handle_health)
        # Synchronous closed-loop hardware speaker state & control endpoints
        self.app.router.add_get("/api/speaker/state", self.handle_speaker_state)
        self.app.router.add_post("/api/speaker/control", self.handle_speaker_control)
        # Synchronous closed-loop proactive announcement endpoint (stateless audio floor)
        self.app.router.add_post("/api/announce", self.handle_announce)
        # TTS endpoints
        self.app.router.add_post("/api/tts/doubao", self.handle_tts_doubao)
        self.app.router.add_get("/api/tts/doubao_voices", self.handle_tts_voices)

    def _create_background_task(
        self,
        coro: Coroutine[Any, Any, Any],
        name: str,
    ) -> asyncio.Task:
        """Create a background task and log any unhandled exception."""
        task = asyncio.create_task(coro)

        def _log_task_result(done_task: asyncio.Task):
            try:
                done_task.result()
            except Exception as exc:
                logger.error(f"[APIServer] Background task failed ({name}): {exc}")

        task.add_done_callback(_log_task_result)
        return task

    async def start(self):
        """Start the HTTP server"""
        self.runner = web.AppRunner(self.app)
        await self.runner.setup()
        self.site = web.TCPSite(self.runner, self.host, self.port)
        await self.site.start()
        logger.info(f"[APIServer] HTTP server started at http://{self.host}:{self.port}")

    async def stop(self):
        """Stop the HTTP server"""
        if self.runner:
            await self.runner.cleanup()
            logger.info("[APIServer] HTTP server stopped")

    # ============ Handlers ============

    async def handle_play_text(self, request: web.Request) -> web.Response:
        """
        POST /api/play/text
        Play text via TTS

        Request body:
            {
                "text": "你好",           # required
                "blocking": false,        # optional, default false
                "timeout": 60000          # optional, timeout in ms
            }
        """
        try:
            data = await request.json()
            text = data.get("text")

            if not text:
                return web.json_response(
                    {"success": False, "error": "Missing required field: text"},
                    status=400
                )

            blocking = data.get("blocking", False)
            timeout = data.get("timeout", 10 * 60 * 1000)

            speaker = get_speaker()
            if not speaker:
                return web.json_response(
                    {"success": False, "error": "Speaker not initialized"},
                    status=503
                )

            # Run in background to not block the response
            if blocking:
                result = await speaker.play(text=text, blocking=True, timeout=timeout)
                return web.json_response({"success": result})
            else:
                self._spawn_bg(speaker.play(text=text, blocking=False, timeout=timeout))
                return web.json_response({"success": True, "message": "Playing text in background"})

        except json.JSONDecodeError:
            return web.json_response(
                {"success": False, "error": "Invalid JSON"},
                status=400
            )
        except Exception as e:
            logger.error(f"[APIServer] Error playing text: {e}")
            return web.json_response(
                {"success": False, "error": str(e)},
                status=500
            )

    async def handle_play_url(self, request: web.Request) -> web.Response:
        """
        POST /api/play/url
        Play audio from URL

        Request body:
            {
                "url": "http://example.com/audio.mp3",  # required
                "blocking": false,                       # optional, default false
                "timeout": 60000                         # optional, timeout in ms
            }
        """
        try:
            data = await request.json()
            url = data.get("url")

            if not url:
                return web.json_response(
                    {"success": False, "error": "Missing required field: url"},
                    status=400
                )

            blocking = data.get("blocking", False)
            timeout = data.get("timeout", 10 * 60 * 1000)

            speaker = get_speaker()
            if not speaker:
                return web.json_response(
                    {"success": False, "error": "Speaker not initialized"},
                    status=503
                )

            if blocking:
                result = await speaker.play(url=url, blocking=True, timeout=timeout)
                return web.json_response({"success": result})
            else:
                self._spawn_bg(speaker.play(url=url, blocking=False, timeout=timeout))
                return web.json_response({"success": True, "message": "Playing URL in background"})

        except json.JSONDecodeError:
            return web.json_response(
                {"success": False, "error": "Invalid JSON"},
                status=400
            )
        except Exception as e:
            logger.error(f"[APIServer] Error playing URL: {e}")
            return web.json_response(
                {"success": False, "error": str(e)},
                status=500
            )

    async def handle_play_file(self, request: web.Request) -> web.Response:
        """
        POST /api/play/file
        Upload and play audio file directly via audio buffer

        Request: multipart/form-data
            - file: audio file (required, mp3/wav/opus etc.)

        Query params:
            - blocking: true/false (optional, default false)
            - sample_rate: target sample rate in Hz (optional, default 24000, can be 48000, 44100, etc.)

        Response:
            {
                "success": true,
                "message": "File played"
            }
        """
        try:
            # Parse query params
            blocking = request.query.get("blocking", "false").lower() == "true"
            sample_rate = int(request.query.get("sample_rate", "24000"))

            reader = await request.multipart()

            # Get the file field
            field = await reader.next()
            if not field or field.name != "file":
                return web.json_response(
                    {"success": False, "error": "Missing required field: file"},
                    status=400
                )

            # Check filename
            filename = field.filename
            if not filename:
                return web.json_response(
                    {"success": False, "error": "No filename provided"},
                    status=400
                )

            speaker = get_speaker()
            if not speaker:
                return web.json_response(
                    {"success": False, "error": "Speaker not initialized"},
                    status=503
                )

            suffix = os.path.splitext(filename)[1] or ".mp3"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
                total_size = 0
                while True:
                    chunk = await field.read_chunk(size=8192)
                    if not chunk:
                        break
                    temp_file.write(chunk)
                    total_size += len(chunk)
                temp_path = temp_file.name

            logger.info(f"[APIServer] Received file: {filename}, size: {total_size} bytes, blocking={blocking}, sample_rate={sample_rate}")
            logger.info(f"[APIServer] Saved upload to temp file: {temp_path}")

            async def play_audio():
                try:
                    success = await speaker.play_server_file(
                        temp_path,
                        blocking=True,
                        sample_rate=sample_rate,
                    )
                    if success:
                        logger.info(f"[APIServer] Finished playing: {filename}")
                    else:
                        logger.error(f"[APIServer] Error playing file: {filename}")
                    return success
                finally:
                    if os.path.exists(temp_path):
                        os.unlink(temp_path)

            if blocking:
                # Wait for playback to complete
                success = await play_audio()
                return web.json_response({
                    "success": success,
                    "message": f"Finished playing: {filename}",
                    "filename": filename,
                    "size": total_size,
                    "sample_rate": sample_rate
                })
            else:
                # Run in background
                self._spawn_bg(play_audio())
                return web.json_response({
                    "success": True,
                    "message": f"Playing file: {filename}",
                    "filename": filename,
                    "size": total_size,
                    "sample_rate": sample_rate
                })

        except Exception as e:
            logger.error(f"[APIServer] Error handling file upload: {e}")
            return web.json_response(
                {"success": False, "error": str(e)},
                status=500
            )

    async def handle_get_status(self, request: web.Request) -> web.Response:
        """
        GET /api/status
        Get current speaker status
        """
        try:
            speaker = get_speaker()

            if not speaker:
                return web.json_response(
                    {"success": False, "error": "Speaker not initialized"},
                    status=503
                )

            status = await speaker.get_playing()

            return web.json_response({
                "success": True,
                "data": {
                    "status": status  # "playing", "paused", "idle"
                }
            })

        except Exception as e:
            logger.error(f"[APIServer] Error getting status: {e}")
            return web.json_response(
                {"success": False, "error": str(e)},
                status=500
            )

    async def handle_wakeup(self, request: web.Request) -> web.Response:
        """
        POST /api/wakeup
        Wake up the speaker

        Request body:
            {
                "silent": false   # optional, default false (audible wakeup)
            }
        """
        try:
            data = await request.json() if request.can_read_body else {}
            silent = data.get("silent", False)

            speaker = get_speaker()
            if not speaker:
                return web.json_response(
                    {"success": False, "error": "Speaker not initialized"},
                    status=503
                )

            result = await speaker.wake_up(awake=True, silent=silent)
            return web.json_response({"success": result})

        except Exception as e:
            logger.error(f"[APIServer] Error waking up: {e}")
            return web.json_response(
                {"success": False, "error": str(e)},
                status=500
            )

    async def handle_stop(self, request: web.Request) -> web.Response:
        """
        POST /api/interrupt
        Interrupt current playback
        """
        try:
            speaker = get_speaker()
            xiaoai = get_xiaoai()
            if not speaker:
                return web.json_response(
                    {"success": False, "error": "Speaker not initialized"},
                    status=503
                )

            await speaker.stop_device_audio()
            # 停止连续对话
            if xiaoai:
                xiaoai.stop_conversation()

            return web.json_response({"success": True})

        except Exception as e:
            logger.error(f"[APIServer] Error interrupting: {e}")
            return web.json_response(
                {"success": False, "error": str(e)},
                status=500
            )

    async def handle_health(self, request: web.Request) -> web.Response:
        """
        GET /api/health
        Health check endpoint
        """
        return web.json_response({
            "success": True,
            "data": {
                "status": "healthy",
                "speaker_ready": get_speaker() is not None,
            }
        })

    async def handle_speaker_state(self, request: web.Request) -> web.Response:
        """GET /api/speaker/state — synchronous live OH2P hardware state snapshot."""
        speaker = get_speaker()
        if not speaker:
            return web.json_response(
                {"ok": False, "connected": False, "error": "speaker_not_connected"},
                status=503,
            )
        state = await speaker.get_state()
        return web.json_response(state)

    async def handle_speaker_control(self, request: web.Request) -> web.Response:
        """POST /api/speaker/control — synchronous closed-loop OH2P hardware control."""
        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"ok": False, "error": "Invalid JSON"}, status=400)

        action = str(data.get("action") or "").strip().lower()
        if not action:
            return web.json_response({"ok": False, "error": "Missing required field: action"}, status=400)

        speaker = get_speaker()
        if not speaker:
            return web.json_response(
                {"ok": False, "action": action, "error": "speaker_not_connected"},
                status=503,
            )

        res = await speaker.execute_control(action, data.get("value"))
        status_code = 200 if res.get("ok") else (400 if "unsupported" in str(res.get("error", "")) or "requires" in str(res.get("error", "")) or "invalid" in str(res.get("error", "")) else 502)
        return web.json_response(res, status=status_code)

    async def handle_announce(self, request: web.Request) -> web.Response:
        """POST /api/announce — synchronous closed-loop proactive Doubao 3.0 announcement.

        Stateless audio floor: NEVER swallows deferred alerts into a dead local queue.
        Returns explicit non-2xx refusal (`409` busy/quiet_hours, `503` disconnected, `502`
        playback error) so Hub's single unified arbiter can deterministically failover to
        Telegram or store into Hub's pending_tips.
        """
        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"ok": False, "success": False, "error": "Invalid JSON"}, status=400)

        text = str(data.get("text") or "").strip()
        if not text:
            return web.json_response({"ok": False, "success": False, "error": "Missing required field: text"}, status=400)

        if get_speaker() is None:
            return web.json_response(
                {"ok": False, "success": False, "status": "disconnected", "error": "speaker_not_connected"},
                status=503,
            )

        priority = str(data.get("priority") or "normal").strip().lower()
        bypass_quiet = bool(data.get("bypass_quiet", False))
        source = str(data.get("source") or "external").strip()
        job_id = str(data.get("job_id") or "").strip()

        # Policy 1: Quiet hours guard (explicit refusal so Hub arbitrates failover)
        if priority != "urgent" and not bypass_quiet and is_in_quiet_hours():
            logger.info(f"[Announce] Rejected during quiet hours (job={job_id}): {text[:50]}")
            return web.json_response(
                {"ok": False, "success": False, "status": "quiet_hours", "deferred_reason": "quiet_hours"},
                status=409,
            )

        # Policy 2: Active conversation guard — refuse immediately so Hub defers or fails over
        from core.wakeup_session import EventManager

        xiaoai = get_xiaoai()
        conv_active = bool(
            (getattr(xiaoai, "is_conversation_active", lambda: False)() if xiaoai else False)
            or EventManager.is_ha_conversation_active()
            or self._announce_lock.locked()
        )
        if conv_active and priority != "urgent":
            logger.info(f"[Announce] Rejected while conversation active (job={job_id}): {text[:50]}")
            return web.json_response(
                {"ok": False, "success": False, "status": "conversation_active", "deferred_reason": "conversation_active"},
                status=409,
            )

        open_followup = bool(data.get("open_followup_mic", True))
        raw_mode = str(data.get("mode") or "").strip().lower()
        mode = raw_mode if raw_mode in ("announce", "start_conversation") else ("start_conversation" if open_followup else "announce")
        followup_timeout = max(3, int(data.get("followup_timeout", 8) or 8))
        raw_ins = data.get("tts_instructions")
        tts_instructions = (
            [str(x).strip() for x in raw_ins if str(x).strip()]
            if isinstance(raw_ins, list)
            else None
        )

        # Synchronous playback-start handshake: wait until first PCM chunk plays (or immediate failure)
        # while allowing the optional follow-up mic window to continue asynchronously after HTTP returns.
        loop = asyncio.get_running_loop()
        started_fut: asyncio.Future[dict[str, Any]] = loop.create_future()

        def _resolve_start(payload: dict[str, Any]) -> None:
            if not started_fut.done():
                started_fut.set_result(payload)

        async def _deliver() -> None:
            async with self._announce_lock:
                try:
                    res = await EventManager.start_proactive_conversation(
                        text,
                        mode=mode,
                        open_followup_mic=open_followup,
                        followup_timeout=followup_timeout,
                        tts_instructions=tts_instructions,
                        on_playback_started=lambda: _resolve_start({"ok": True, "status": "playing"}),
                    )
                    if not started_fut.done():
                        if isinstance(res, dict) and res.get("ok"):
                            _resolve_start({"ok": True, "status": "played"})
                        else:
                            reason = str((res or {}).get("reason") or "playback_failed")
                            _resolve_start({"ok": False, "status": reason, "error": reason})
                except Exception as exc:
                    _resolve_start({"ok": False, "status": "error", "error": str(exc)})

        self._create_background_task(_deliver(), name=f"announce:{job_id or source}")
        try:
            handshake = await asyncio.wait_for(started_fut, timeout=8.0)
        except asyncio.TimeoutError:
            handshake = {"ok": False, "status": "timeout", "error": "tts_start_timeout"}

        if handshake.get("ok"):
            return web.json_response(
                {
                    "ok": True,
                    "success": True,
                    "status": handshake.get("status", "playing"),
                    "mode": mode,
                    "followup_timeout": followup_timeout,
                },
                status=200,
            )
        reason = str(handshake.get("status") or handshake.get("error") or "playback_failed")
        http_code = 409 if reason in ("conversation_active", "quiet_hours") else 502
        return web.json_response(
            {"ok": False, "success": False, "status": reason, "error": str(handshake.get("error") or reason)},
            status=http_code,
        )

    async def handle_tts_doubao(self, request: web.Request) -> web.Response:
        """
        POST /api/tts/doubao
        Synthesize text using Doubao (ByteDance Volcano) TTS and play it

        Request body:
            {
                "text": "你好",                    # required
                "api_key": "your_api_key",         # optional (uses config if not provided)
                "resource_id": "your_resource_id", # optional (auto-detected based on speaker_id)
                "speaker_id": "zh_female_cancan_mars_bigtts",  # optional, default voice
                "speed": 1.0,                       # optional, 0.8-2.0
                "blocking": true,                   # optional, default false
                "emotion": "happy",                 # optional, emotion for multi-emotion speakers
                "context_texts": [                   # optional, only for 2.0 speakers (only first value effective)
                    "你可以说慢一点吗？",
                    "你可以用特别痛心的语气说话吗？",
                    "你能用骄傲的语气来说话吗？"
                ]
            }
        """
        speaker_id = "<unknown>"
        resource_id_for_log = "<unknown>"
        resolved_format = "<unknown>"
        blocking = False
        use_stream = False

        try:
            data = await request.json()
            text = data.get("text")

            if not text:
                return web.json_response(
                    {"success": False, "error": "Missing required field: text"},
                    status=400
                )

            # Get API Key from request or config (new-console auth)
            tts_config = self.config.get_app_config("tts.doubao", {})

            api_key = str(data.get("api_key") or tts_config.get("api_key") or "")
            # resource_id is now optional - will be auto-detected based on speaker
            resource_id = data.get("resource_id") or tts_config.get("resource_id")
            resource_id_for_log = resource_id or "<auto>"

            if not api_key:
                return web.json_response(
                    {"success": False, "error": "Doubao API Key not configured. Provide api_key in request or config.py"},
                    status=400
                )

            speaker_id = data.get("speaker_id") or data.get("speaker") or tts_config.get("default_speaker") or "zh_female_shuangkuaisisi_moon_bigtts"
            speed = float(data.get("speed", 1.0))
            blocking = data.get("blocking", False)
            context_texts = data.get("context_texts")  # Only supported for 2.0 speakers
            emotion = data.get("emotion")  # Emotion parameter for multi-emotion speakers

            speaker = get_speaker()
            if not speaker:
                return web.json_response(
                    {"success": False, "error": "Speaker not initialized"},
                    status=503
                )

            # Create TTS instance (auto-detects resource_id if not provided)
            tts = DoubaoTTS(
                resource_id=resource_id,
                speaker=speaker_id,
            )
            resolved_format = tts.resolve_audio_format(text)
            resource_id_for_log = tts.resource_id
            logger.info(
                f"[APIServer] Doubao TTS: speaker={speaker_id}, resource_id={tts.resource_id}, format={resolved_format}"
            )

            use_stream = tts_config.get("stream", False)
            if use_stream:
                async def play_tts_stream():
                    play_fn = (
                        open_xiaoai_server.tts_stream_play
                        if blocking
                        else open_xiaoai_server.tts_stream_play_background
                    )
                    await play_fn(
                        text,
                        api_key=api_key,
                        resource_id=tts.resource_id,
                        speaker=speaker_id,
                        speed=speed,
                        format=resolved_format,
                        sample_rate=24000,
                        emotion=emotion,
                        context_texts=context_texts,
                    )

                if blocking:
                    await play_tts_stream()
                else:
                    await play_tts_stream()
            else:
                async def play_tts_audio():
                    play_fn = (
                        open_xiaoai_server.tts_play
                        if blocking
                        else open_xiaoai_server.tts_play_background
                    )
                    await play_fn(
                        text,
                        api_key=api_key,
                        resource_id=tts.resource_id,
                        speaker=speaker_id,
                        speed=speed,
                        format=resolved_format,
                        sample_rate=24000,
                        emotion=emotion,
                        context_texts=context_texts,
                    )
                    logger.debug("[APIServer] Finished playing TTS audio")

                if blocking:
                    try:
                        await play_tts_audio()
                    except Exception as e:
                        return web.json_response(
                            {"success": False, "error": f"TTS playback failed: {str(e)}"},
                            status=500
                        )
                else:
                    await play_tts_audio()

            if blocking:
                return web.json_response({
                    "success": True,
                    "message": f"TTS played: {text[:50]}..." if len(text) > 50 else f"TTS played: {text}",
                    "speaker_id": speaker_id,
                })

            return web.json_response(
                {
                    "success": True,
                    "message": "TTS request accepted for background playback",
                    "speaker_id": speaker_id,
                    "accepted": True,
                    "blocking": False,
                },
                status=202,
            )

        except json.JSONDecodeError:
            return web.json_response(
                {"success": False, "error": "Invalid JSON"},
                status=400
            )
        except Exception as e:
            logger.error(
                f"[APIServer] Doubao TTS failed: "
                f"speaker={speaker_id}, resource_id={resource_id_for_log}, "
                f"format={resolved_format}, blocking={blocking}, stream={use_stream}, "
                f"error={type(e).__name__}: {e}"
            )
            return web.json_response(
                {"success": False, "error": str(e)},
                status=500
            )

    async def handle_tts_voices(self, request: web.Request) -> web.Response:
        """
        GET /api/tts/doubao_voices
        Get available TTS voices for Doubao

        Query params:
            - version: "1.0", "2.0", or "all" (optional, default shows all)
        """
        try:
            tts_config = self.config.get_app_config("tts.doubao", {})
            resource_id = tts_config.get("resource_id", "")

            # Get version from query param or auto-detect from resource_id
            version = request.query.get("version", "all")

            if version == "2.0":
                voices = DoubaoTTS.VOICES_2_0
            elif version == "1.0":
                voices = DoubaoTTS.VOICES_1_0
            else:
                voices = DoubaoTTS.list_voices()
                # Add version info for all voices
                return web.json_response({
                    "success": True,
                    "data": {
                        "provider": "doubao",
                        "resource_id": resource_id,
                        "versions": {
                            "1.0": {
                                "count": len(DoubaoTTS.VOICES_1_0),
                                "description": "豆包语音合成模型1.0",
                                "voices": DoubaoTTS.VOICES_1_0
                            },
                            "2.0": {
                                "count": len(DoubaoTTS.VOICES_2_0),
                                "description": "豆包语音合成模型2.0 - 支持情感变化、指令遵循、ASMR",
                                "voices": DoubaoTTS.VOICES_2_0
                            }
                        },
                        "total_voices": len(voices)
                    }
                })

            return web.json_response({
                "success": True,
                "data": {
                    "provider": "doubao",
                    "version": version,
                    "resource_id": resource_id,
                    "voices": voices,
                    "count": len(voices)
                }
            })
        except Exception as e:
            logger.error(f"[APIServer] Error getting voices: {e}")
            return web.json_response(
                {"success": False, "error": str(e)},
                status=500
            )
