import tempfile
import unittest
from pathlib import Path

import tests._helpers  # noqa: F401 - ensures project root on sys.path

from core.services.llm.calendar import (
    CalDAVAccount,
    CalendarManager,
    _matches_calendar_query,
)


_SAMPLE_WECOM_ICS = """BEGIN:VCALENDAR
VERSION:2.0
PRODID:-//Tencent Inc.//QQMail//CalDAV v1.0//EN
BEGIN:VTIMEZONE
TZID:TZ08
BEGIN:STANDARD
DTSTART:19700101T000000
TZOFFSETFROM:+0800
TZOFFSETTO:+0800
END:STANDARD
END:VTIMEZONE
BEGIN:VEVENT
UID:wecom-weekly-001
DTSTART;TZID=TZ08:20261203T170000
DTEND;TZID=TZ08:20261203T180000
RRULE:FREQ=WEEKLY;COUNT=5
SUMMARY:产品委员会 - 需求评审
LOCATION:Click the link to join the meeting: https://work.weixin.qq.com/webapp/tm/abc\\n会议室：四栋406
END:VEVENT
END:VCALENDAR
"""


class FakeCalendarManager(CalendarManager):
    """In-memory mock of _dav_request for deterministic CalDAV CRUD & readonly tests."""

    def __init__(self, accounts, cache_db_path):
        super().__init__(accounts, cache_db_path, sync_ttl_seconds=60.0)
        self.calls: list[tuple[str, str, str | None]] = []
        self.remote_ics: dict[str, str] = {}

    async def _dav_request(
        self,
        session,
        account,
        method,
        url,
        *,
        depth=None,
        body=None,
        content_type="application/xml; charset=utf-8",
        extra_headers=None,
        timeout_s=20.0,
    ):
        self.calls.append((method, url, depth))
        if method == "PUT":
            self.remote_ics[url] = body if isinstance(body, str) else body.decode("utf-8")
            return 201, url, "", {"ETag": '"etag-put-1"'}
        if method == "DELETE":
            self.remote_ics.pop(url, None)
            return 204, url, "", {}
        return 404, url, "", {}


class TestCalendarCalDAV(unittest.IsolatedAsyncioTestCase):
    def _make_mgr(self) -> tuple[FakeCalendarManager, tempfile.TemporaryDirectory]:
        tmp = tempfile.TemporaryDirectory()
        db = Path(tmp.name) / "calendar_cache.db"
        accounts = [
            CalDAVAccount(
                account_id="icloud",
                label="iCloud",
                url="https://caldav.icloud.com",
                username="user@example.com",
                password="app-password",
                readonly=False,
                default_calendar="个人",
            ),
            CalDAVAccount(
                account_id="wecom",
                label="企微",
                url="https://caldav.wecom.work/calendar/",
                username="staff@company.example",
                password="wecom-password",
                readonly=True,
                include_calendars={"我的日历"},
            ),
        ]
        mgr = FakeCalendarManager(accounts, db)
        # Seed discovered calendars + cached WeCom recurring event directly into SQLite
        with mgr._connect() as conn:
            conn.execute(
                "INSERT INTO calendars VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    "https://p99-caldav.icloud.com/123/calendars/personal/",
                    "icloud",
                    "iCloud",
                    "个人",
                    0,
                    "ctag-ic-1",
                    9999999999.0,
                ),
            )
            conn.execute(
                "INSERT INTO calendars VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    "https://caldav.wecom.work/calendar/1001/",
                    "wecom",
                    "企微",
                    "我的日历",
                    1,
                    "ctag-wc-1",
                    9999999999.0,
                ),
            )
            conn.execute(
                "INSERT INTO events_raw VALUES (?, ?, ?, ?)",
                (
                    "https://caldav.wecom.work/calendar/1001/",
                    "/calendar/1001/wecom-weekly-001.ics",
                    '"etag-1"',
                    _SAMPLE_WECOM_ICS,
                ),
            )
        mgr._discovery_ts = {"icloud": 9999999999.0, "wecom": 9999999999.0}
        return mgr, tmp

    async def test_wecom_rrule_expansion_and_location_cleanup(self):
        mgr, tmp = self._make_mgr()
        try:
            res = await mgr.list_events(
                None, start_date="2026-12-17", end_date="2026-12-17"
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["count"], 1)
            ev = res["events"][0]
            self.assertEqual(ev["summary"], "产品委员会 - 需求评审")
            self.assertEqual(ev["start"], "2026-12-17 17:00")
            self.assertEqual(ev["end"], "2026-12-17 18:00")
            self.assertFalse(ev["writable"])
            self.assertEqual(ev["location"], "会议室：四栋406")
        finally:
            tmp.cleanup()

    async def test_wecom_strict_readonly_refuses_create_update_delete(self):
        mgr, tmp = self._make_mgr()
        try:
            c_res = await mgr.create_event(
                None,
                summary="测试写入企微",
                start_time="2026-12-15 10:00",
                calendar_name="企微",
            )
            self.assertFalse(c_res["ok"])
            self.assertIn("只读", c_res["error"])

            u_res = await mgr.update_event(
                None,
                uid="wecom-weekly-001",
                new_summary="擅自改名",
            )
            self.assertFalse(u_res["ok"])
            self.assertIn("只读", u_res["error"])

            d_res = await mgr.delete_event(None, uid="wecom-weekly-001")
            self.assertFalse(d_res["ok"])
            self.assertIn("只读", d_res["error"])
            # Ensure zero PUT/DELETE network calls were ever attempted!
            self.assertEqual(mgr.calls, [])
        finally:
            tmp.cleanup()

    async def test_icloud_full_crud_lifecycle(self):
        mgr, tmp = self._make_mgr()
        try:
            # 1. Create defaults to iCloud 个人
            c_res = await mgr.create_event(
                None,
                summary="给鹿王泡水",
                start_time="2026-12-15 20:00",
                end_time="2026-12-15 20:30",
                location="阳台",
            )
            self.assertTrue(c_res["ok"])
            self.assertEqual(c_res["calendar"], "iCloud·个人")
            uid = c_res["uid"]

            # 2. Immediately visible via list_events (local cache updated)
            l_res = await mgr.list_events(
                None, start_date="2026-12-15", end_date="2026-12-15"
            )
            self.assertEqual(l_res["count"], 1)
            self.assertEqual(l_res["events"][0]["summary"], "给鹿王泡水")
            self.assertTrue(l_res["events"][0]["writable"])

            # 3. Update title & time
            u_res = await mgr.update_event(
                None,
                uid=uid,
                new_summary="给鹿王泡水加肥",
                new_start="2026-12-15 21:00",
            )
            self.assertTrue(u_res["ok"])
            l2 = await mgr.list_events(
                None, start_date="2026-12-15", end_date="2026-12-15"
            )
            self.assertEqual(l2["events"][0]["summary"], "给鹿王泡水加肥")
            self.assertEqual(l2["events"][0]["start"], "2026-12-15 21:00")
            self.assertEqual(l2["events"][0]["end"], "2026-12-15 21:30")

            # 4. Delete
            d_res = await mgr.delete_event(None, uid=uid)
            self.assertTrue(d_res["ok"])
            l3 = await mgr.list_events(
                None, start_date="2026-12-15", end_date="2026-12-15"
            )
            self.assertEqual(l3["count"], 0)
        finally:
            tmp.cleanup()

    def test_calendar_relaxed_synonym_matching(self):
        self.assertFalse(_matches_calendar_query("鹿王 泡水·花1", "鹿王浇水", relaxed=False))
        self.assertTrue(_matches_calendar_query("鹿王 泡水·花1", "鹿王浇水", relaxed=True))
        self.assertTrue(_matches_calendar_query("鹿王 泡水·花1", "鹿王 浇水", relaxed=True))
        self.assertTrue(_matches_calendar_query("鹿王 泡水·花1", "浇水", relaxed=True))
        self.assertTrue(_matches_calendar_query("龟背竹 花1", "龟背竹施肥", relaxed=True))
        self.assertFalse(_matches_calendar_query("专病周会", "鹿王浇水", relaxed=True))


if __name__ == "__main__":
    unittest.main()
