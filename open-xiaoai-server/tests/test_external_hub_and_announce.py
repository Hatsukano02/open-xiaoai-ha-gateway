"""Regression tests for ExternalHubClient, Bearer auth, and /api/announce arbitration."""

from __future__ import annotations

from datetime import datetime
import json
import os
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from aiohttp.test_utils import AioHTTPTestCase

from core.services.api_server import APIServer, is_in_quiet_hours
from core.services.external_hub import ExternalHubClient


class TestQuietHoursAndAuth(unittest.TestCase):
    def test_quiet_hours_cross_midnight(self):
        with patch.dict(os.environ, {"ANNOUNCE_QUIET_START": "23:30", "ANNOUNCE_QUIET_END": "07:30"}):
            self.assertTrue(is_in_quiet_hours(datetime(2026, 12, 19, 23, 45)))
            self.assertTrue(is_in_quiet_hours(datetime(2026, 12, 20, 2, 10)))
            self.assertFalse(is_in_quiet_hours(datetime(2026, 12, 20, 8, 0)))
            self.assertFalse(is_in_quiet_hours(datetime(2026, 12, 19, 16, 30)))


class TestAPIServerAuthAndAnnounce(AioHTTPTestCase):
    async def get_application(self):
        self._env_patch = patch.dict(
            os.environ,
            {
                "VOICE_IPC_TOKEN": "test-secret-token",
                "ANNOUNCE_QUIET_START": "23:30",
                "ANNOUNCE_QUIET_END": "07:30",
            },
        )
        self._env_patch.start()
        self.server = APIServer(host="127.0.0.1", port=0)
        return self.server.app

    async def tearDownAsync(self):
        self._env_patch.stop()
        await super().tearDownAsync()

    async def test_health_open_and_announce_requires_bearer(self):
        resp_h = await self.client.get("/api/health")
        self.assertEqual(resp_h.status, 200)

        resp_noauth = await self.client.post("/api/announce", json={"text": "hello"})
        self.assertEqual(resp_noauth.status, 401)

        with patch("core.services.api_server.is_in_quiet_hours", return_value=True):
            resp_quiet = await self.client.post(
                "/api/announce",
                json={"text": "深夜提醒", "priority": "normal", "job_id": "job-1"},
                headers={"Authorization": "Bearer test-secret-token"},
            )
            self.assertEqual(resp_quiet.status, 202)
            body = await resp_quiet.json()
            self.assertTrue(body["queued"])
            self.assertEqual(body["deferred_reason"], "quiet_hours")

            resp_q = await self.client.get(
                "/api/announce/queue",
                headers={"Authorization": "Bearer test-secret-token"},
            )
            qbody = await resp_q.json()
            self.assertEqual(len(qbody["queue"]), 1)
            self.assertEqual(qbody["queue"][0]["job_id"], "job-1")


class TestExternalHubClient(unittest.IsolatedAsyncioTestCase):
    async def test_chat_stream_parses_ndjson_events(self):
        ndjson_lines = [
            json.dumps({"type": "filler", "tools": ["calendar_control"]}).encode() + b"\n",
            json.dumps({"type": "clause", "text": "明天下午两点半有日程。"}).encode() + b"\n",
            json.dumps({"type": "done", "reply": "明天下午两点半有日程。", "continue_conversation": False, "track": "cloud_magpie"}).encode() + b"\n",
        ]

        class _FakeContent:
            def __aiter__(self):
                self._it = iter(ndjson_lines)
                return self

            async def __anext__(self):
                try:
                    return next(self._it)
                except StopIteration:
                    raise StopAsyncIteration

        fake_resp = MagicMock()
        fake_resp.status = 200
        fake_resp.content = _FakeContent()

        class _Ctx:
            async def __aenter__(self):
                return fake_resp

            async def __aexit__(self, *args):
                return False

        fake_session = MagicMock()
        fake_session.post = MagicMock(return_value=_Ctx())

        fillers, clauses = [], []
        with patch.dict(os.environ, {"HUB_BASE_URL": "http://127.0.0.1:9100", "HUB_API_TOKEN": "tok"}), \
             patch.object(ExternalHubClient, "_get_session", new=AsyncMock(return_value=fake_session)):
            reply = await ExternalHubClient.chat_stream(
                "明天有什么日程",
                session_key="default",
                on_tool_start=lambda t: fillers.append(t),
                on_sentence=lambda c: clauses.append(c),
            )
        self.assertEqual(reply, "明天下午两点半有日程。")
        self.assertEqual(fillers, [["calendar_control"]])
        self.assertEqual(clauses, ["明天下午两点半有日程。"])
        self.assertTrue(ExternalHubClient.last_should_end)
        self.assertEqual(ExternalHubClient.last_track, "cloud_magpie")


if __name__ == "__main__":
    unittest.main()
