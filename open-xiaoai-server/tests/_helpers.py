"""Shared lightweight test helpers for open-xiaoai-server unit tests."""

from contextlib import asynccontextmanager, contextmanager
import os
from pathlib import Path
import sys
import tempfile
import types

from aiohttp import web

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# On macOS dev hosts where the Linux PyO3 `open_xiaoai_server` wheel isn't built,
# install a minimal import shim so pure-Python gateway tests (AEC, FloorController,
# SmartTurn, TTS Bidi, APIServer, ExternalHubClient, CalDAV) remain 100% runnable locally.
try:
    import open_xiaoai_server  # type: ignore[import-not-found]  # noqa: F401
except ModuleNotFoundError:
    _stub = types.ModuleType("open_xiaoai_server")
    _stub.PcmStreamPlayer = None
    _stub.begin_playback_session = lambda: 1
    _stub.stop_tts_playback = lambda _tok=None: None
    _stub.stop_playing = lambda: None
    _stub.start_recording = lambda: None
    _stub.stop_recording = lambda: None
    sys.modules["open_xiaoai_server"] = _stub


@contextmanager
def patched_env(**overrides):
    """Temporarily set/unset environment variables (None removes the key)."""
    saved = {k: os.environ.get(k) for k in overrides}
    try:
        for k, v in overrides.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@asynccontextmanager
async def mock_http_server(routes: list[tuple[str, str, object]]):
    """Start an ephemeral localhost aiohttp server and yield its base URL."""
    app = web.Application()
    for method, path, handler in routes:
        app.router.add_route(method, path, handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        await runner.cleanup()


@asynccontextmanager
async def isolated_ocg_env(routes: list[tuple[str, str, object]], **env_overrides):
    """Run an ephemeral mock OCG/HA server with isolated temp MEMORY_DIR & clean OCGClient."""
    from core.services.llm.memory import reset_memory_store
    from core.services.llm.ocg import OCGClient

    with tempfile.TemporaryDirectory() as tmp:
        async with mock_http_server(routes) as base_url:
            env = {
                "OCG_BASE_URL": f"{base_url}/ocg/v1",
                "OCG_API_KEY": "sk-test",
                "MEMORY_DIR": tmp,
                "MEMORY_ENABLED": "0",
                "OCG_TOOLS_ENABLED": "0",
                "OCG_STREAM_ENABLED": "0",
                "OCG_DISABLE_THINKING": "0",
            }
            env.update(env_overrides)
            with patched_env(**env):
                reset_memory_store()
                OCGClient.reset_session()
                try:
                    yield base_url, tmp
                finally:
                    reset_memory_store()
                    OCGClient.reset_session()
                    await OCGClient.close()
