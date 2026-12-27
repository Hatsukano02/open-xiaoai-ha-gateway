"""Cross-platform async multi-CalDAV calendar client with local SQLite ctag/etag cache.

Designed for low-latency voice assistants on LAN/Docker (Mac & Linux N100/Pi5):
- Standard RFC 4791 CalDAV discovery (``current-user-principal`` -> ``calendar-home-set`` -> calendars)
  handling host redirects (required by Apple iCloud ``pXX-caldav.icloud.com``) and
  non-standard servers like WeCom (``QQMail CalDAV v1.0``, which rejects ``calendar-query``
  and requires ``Depth: 0`` for ``calendar-multiget``).
- Local SQLite incremental cache (``calendar_cache.db``): checks ``getctag`` (~150ms) and
  only downloads new/modified ``.ics`` items via concurrent ``calendar-multiget`` batches.
  Warm queries expand recurrences locally in <10ms.
- Strict code-enforced per-account ``readonly`` guard: WeCom defaults to ``readonly=True``
  so voice commands can query company meetings but can NEVER create/modify/delete them;
  Apple iCloud supports full CRUD (create/update/delete) defaulting to ``个人``.
"""

from __future__ import annotations

import asyncio
import os
import re
import sqlite3
import time
import urllib.parse
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date, datetime, time as dt_time, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import aiohttp
import icalendar
import recurring_ical_events

from core.utils.logger import logger

_TZ_NAME = os.getenv("TZ", "Asia/Shanghai") or "Asia/Shanghai"
try:
    _LOCAL_TZ = ZoneInfo(_TZ_NAME)
except Exception:
    _LOCAL_TZ = ZoneInfo("Asia/Shanghai")

_NS = {
    "D": "DAV:",
    "C": "urn:ietf:params:xml:ns:caldav",
    "CS": "http://calendarserver.org/ns/",
}

_PROPFIND_PRINCIPAL = """<?xml version="1.0" encoding="utf-8"?>
<D:propfind xmlns:D="DAV:">
  <D:prop><D:current-user-principal/></D:prop>
</D:propfind>"""

_PROPFIND_HOME_SET = """<?xml version="1.0" encoding="utf-8"?>
<D:propfind xmlns:D="DAV:" xmlns:C="urn:ietf:params:xml:ns:caldav">
  <D:prop><C:calendar-home-set/></D:prop>
</D:propfind>"""

_PROPFIND_CALENDARS = """<?xml version="1.0" encoding="utf-8"?>
<D:propfind xmlns:D="DAV:" xmlns:C="urn:ietf:params:xml:ns:caldav" xmlns:CS="http://calendarserver.org/ns/">
  <D:prop>
    <D:displayname/>
    <D:resourcetype/>
    <CS:getctag/>
    <C:supported-calendar-component-set/>
  </D:prop>
</D:propfind>"""

_PROPFIND_CTAG = """<?xml version="1.0" encoding="utf-8"?>
<D:propfind xmlns:D="DAV:" xmlns:CS="http://calendarserver.org/ns/">
  <D:prop><CS:getctag/></D:prop>
</D:propfind>"""

_PROPFIND_ETAGS = """<?xml version="1.0" encoding="utf-8"?>
<D:propfind xmlns:D="DAV:">
  <D:prop><D:getetag/></D:prop>
</D:propfind>"""

_URL_RE = re.compile(r"https?://\S+")


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _csv_set(raw: str) -> set[str]:
    return {x.strip().lower() for x in (raw or "").split(",") if x.strip()}


def _clean_location(raw: str) -> str:
    """Trim noisy meeting invite URLs while preserving room names."""
    text = (raw or "").strip()
    if not text:
        return ""
    lines = []
    for line in text.replace("\\n", "\n").splitlines():
        s = line.strip()
        if not s:
            continue
        if "点击链接入会" in s or "Click the link to join" in s:
            continue
        s = _URL_RE.sub("", s).strip(" ：:")
        if s:
            lines.append(s)
    joined = " / ".join(lines)
    return joined[:100]


def _parse_dt_input(value: str, *, end_of_day: bool = False) -> tuple[datetime, bool]:
    """Parse flexible date/datetime strings into Asia/Shanghai aware datetime.

    Returns ``(dt, is_date_only)``.
    """
    s = (value or "").strip()
    if not s:
        raise ValueError("日期时间不能为空")

    now = datetime.now(_LOCAL_TZ)
    lower = s.lower()
    if lower in ("today", "今天"):
        d = now.date()
        t = dt_time(23, 59, 59) if end_of_day else dt_time(0, 0, 0)
        return datetime.combine(d, t, tzinfo=_LOCAL_TZ), True
    if lower in ("tomorrow", "明天"):
        d = now.date() + timedelta(days=1)
        t = dt_time(23, 59, 59) if end_of_day else dt_time(0, 0, 0)
        return datetime.combine(d, t, tzinfo=_LOCAL_TZ), True
    if lower in ("day_after_tomorrow", "后天"):
        d = now.date() + timedelta(days=2)
        t = dt_time(23, 59, 59) if end_of_day else dt_time(0, 0, 0)
        return datetime.combine(d, t, tzinfo=_LOCAL_TZ), True
    if lower in ("yesterday", "昨天"):
        d = now.date() - timedelta(days=1)
        t = dt_time(23, 59, 59) if end_of_day else dt_time(0, 0, 0)
        return datetime.combine(d, t, tzinfo=_LOCAL_TZ), True

    # Date-only: YYYY-MM-DD
    if re.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}", s):
        y, m, d = (int(p) for p in s.split("-"))
        t = dt_time(23, 59, 59) if end_of_day else dt_time(0, 0, 0)
        return datetime(y, m, d, t.hour, t.minute, t.second, tzinfo=_LOCAL_TZ), True

    # ISO datetime (with space or T, optional seconds, optional timezone)
    norm = s.replace(" ", "T")
    if norm.endswith("Z"):
        norm = norm[:-1] + "+00:00"
    dt = datetime.fromisoformat(norm)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_LOCAL_TZ)
    else:
        dt = dt.astimezone(_LOCAL_TZ)
    return dt, False


def _to_local_dt(raw: Any) -> tuple[datetime, bool]:
    """Convert an icalendar dtstart/dtend value into aware local datetime + all_day flag."""
    if isinstance(raw, datetime):
        if raw.tzinfo is None:
            return raw.replace(tzinfo=_LOCAL_TZ), False
        return raw.astimezone(_LOCAL_TZ), False
    if isinstance(raw, date):
        return datetime(raw.year, raw.month, raw.day, 0, 0, 0, tzinfo=_LOCAL_TZ), True
    raise ValueError(f"Unsupported date value: {raw!r}")


def _xml_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


@dataclass
class CalDAVAccount:
    account_id: str  # "icloud" | "wecom"
    label: str  # "iCloud" | "企微"
    url: str
    username: str
    password: str
    readonly: bool = True
    default_calendar: str = ""
    include_calendars: set[str] | None = None
    exclude_calendars: set[str] | None = None

    def auth(self) -> aiohttp.BasicAuth:
        return aiohttp.BasicAuth(self.username, self.password)


@dataclass
class CalendarInfo:
    account_id: str
    account_label: str
    cal_url: str
    display_name: str
    readonly: bool
    ctag: str = ""
    last_sync_ts: float = 0.0


_CALENDAR_SYNONYM_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"浇水", "泡水", "补水", "淋水"}),
    frozenset({"施肥", "花1", "花2", "海藻", "花肥"}),
)


def _split_calendar_query_groups(query_l: str) -> list[tuple[str, ...]]:
    """Split a calendar query into token groups with domain synonym expansion."""
    raw_parts = [p for p in re.split(r"[\s,，、·/|]+", query_l) if p]
    tokens: list[str] = []
    for part in raw_parts:
        # Handle glued CJK phrases like "鹿王浇水" -> ["鹿王", "浇水"]
        matched_syn = ""
        for grp in _CALENDAR_SYNONYM_GROUPS:
            for term in grp:
                if len(part) > len(term) and part.endswith(term):
                    matched_syn = term
                    break
            if matched_syn:
                break
        if matched_syn:
            prefix = part[: -len(matched_syn)].strip()
            if prefix:
                tokens.append(prefix)
            tokens.append(matched_syn)
        else:
            tokens.append(part)

    groups: list[tuple[str, ...]] = []
    for tok in tokens:
        expanded: tuple[str, ...] = (tok,)
        for grp in _CALENDAR_SYNONYM_GROUPS:
            if tok in grp:
                expanded = tuple(sorted(grp))
                break
        groups.append(expanded)
    return groups


def _matches_calendar_query(haystack_l: str, query_l: str, *, relaxed: bool = False) -> bool:
    if not query_l:
        return True
    if query_l in haystack_l:
        return True
    if not relaxed:
        return False
    groups = _split_calendar_query_groups(query_l)
    if not groups:
        return True
    return all(any(term in haystack_l for term in grp) for grp in groups)


class CalendarManager:
    """Multi-account async CalDAV manager backed by SQLite incremental cache."""

    def __init__(
        self,
        accounts: list[CalDAVAccount],
        cache_db_path: str | Path,
        *,
        sync_ttl_seconds: float = 60.0,
        discovery_ttl_seconds: float = 1800.0,
    ) -> None:
        self.accounts: dict[str, CalDAVAccount] = {a.account_id: a for a in accounts}
        self.cache_db_path = Path(cache_db_path)
        self.cache_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.sync_ttl_seconds = sync_ttl_seconds
        self.discovery_ttl_seconds = discovery_ttl_seconds
        self._discovery_ts: dict[str, float] = {}
        self._sync_lock = asyncio.Lock()
        self._bg_tasks: set[asyncio.Task] = set()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.cache_db_path), timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS calendars (
                    cal_url TEXT PRIMARY KEY,
                    account_id TEXT NOT NULL,
                    account_label TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    readonly INTEGER NOT NULL,
                    ctag TEXT NOT NULL DEFAULT '',
                    last_sync_ts REAL NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS events_raw (
                    cal_url TEXT NOT NULL,
                    href TEXT NOT NULL,
                    etag TEXT NOT NULL DEFAULT '',
                    ics_text TEXT NOT NULL,
                    PRIMARY KEY (cal_url, href)
                );
                CREATE INDEX IF NOT EXISTS idx_events_cal ON events_raw(cal_url);
                """
            )

    @property
    def configured(self) -> bool:
        return bool(self.accounts)

    def _calendar_allowed(self, account: CalDAVAccount, display_name: str) -> bool:
        norm = display_name.strip().lower()
        if account.include_calendars:
            return any(
                inc == norm or inc in norm for inc in account.include_calendars
            )
        if account.exclude_calendars:
            if any(exc == norm or exc in norm for exc in account.exclude_calendars):
                return False
        return True

    async def _dav_request(
        self,
        session: aiohttp.ClientSession,
        account: CalDAVAccount,
        method: str,
        url: str,
        *,
        depth: str | None = None,
        body: str | bytes | None = None,
        content_type: str = "application/xml; charset=utf-8",
        extra_headers: dict[str, str] | None = None,
        timeout_s: float = 20.0,
    ) -> tuple[int, str, str, dict[str, str]]:
        headers: dict[str, str] = {"User-Agent": "ha-xiaoai-lab/1.0"}
        if depth is not None:
            headers["Depth"] = depth
        if body is not None:
            headers["Content-Type"] = content_type
        if extra_headers:
            headers.update(extra_headers)
        timeout = aiohttp.ClientTimeout(total=timeout_s)
        async with session.request(
            method,
            url,
            auth=account.auth(),
            headers=headers,
            data=body.encode("utf-8") if isinstance(body, str) else body,
            allow_redirects=True,
            timeout=timeout,
        ) as resp:
            text = await resp.text(errors="replace")
            return resp.status, str(resp.url), text, dict(resp.headers)

    async def discover_account(
        self,
        session: aiohttp.ClientSession,
        account: CalDAVAccount,
        *,
        force: bool = False,
    ) -> list[CalendarInfo]:
        now = time.time()
        if not force and (now - self._discovery_ts.get(account.account_id, 0.0)) < self.discovery_ttl_seconds:
            cached = self._load_calendars(account.account_id)
            if cached:
                return cached

        # Step 1: Resolve current-user-principal (following redirects such as iCloud pXX host)
        status, final_url, text, _ = await self._dav_request(
            session, account, "PROPFIND", account.url, depth="0", body=_PROPFIND_PRINCIPAL
        )
        if status not in (200, 207):
            # Fallback to /.well-known/caldav if root returned 403/404
            well_known = urllib.parse.urljoin(account.url.rstrip("/") + "/", "/.well-known/caldav")
            status, final_url, text, _ = await self._dav_request(
                session, account, "PROPFIND", well_known, depth="0", body=_PROPFIND_PRINCIPAL
            )
            if status not in (200, 207):
                raise RuntimeError(f"{account.label} CalDAV 发现失败 (HTTP {status})")

        root = ET.fromstring(text)
        principal_href = root.findtext(".//D:current-user-principal/D:href", default="", namespaces=_NS).strip()
        principal_url = urllib.parse.urljoin(final_url, principal_href) if principal_href else final_url

        # Step 2: Resolve calendar-home-set
        status, p_final, p_text, _ = await self._dav_request(
            session, account, "PROPFIND", principal_url, depth="0", body=_PROPFIND_HOME_SET
        )
        if status not in (200, 207):
            raise RuntimeError(f"{account.label} calendar-home-set 查询失败 (HTTP {status})")
        proot = ET.fromstring(p_text)
        home_href = proot.findtext(".//C:calendar-home-set/D:href", default="", namespaces=_NS).strip()
        candidate_home_urls: list[str] = []
        if home_href:
            candidate_home_urls.append(urllib.parse.urljoin(p_final, home_href))
        if final_url not in candidate_home_urls:
            candidate_home_urls.append(final_url)
        if p_final not in candidate_home_urls:
            candidate_home_urls.append(p_final)

        # Step 3: List calendars under home-set (try fallback base URL when server omits home-set)
        h_final = ""
        h_text = ""
        for home_url in candidate_home_urls:
            status, h_final, h_text, _ = await self._dav_request(
                session, account, "PROPFIND", home_url, depth="1", body=_PROPFIND_CALENDARS
            )
            if status in (200, 207) and "calendar" in h_text.lower():
                try:
                    probe_root = ET.fromstring(h_text)
                    has_cal = any(
                        (rt := resp.find(".//D:resourcetype", _NS)) is not None
                        and rt.find("C:calendar", _NS) is not None
                        for resp in probe_root.findall("D:response", _NS)
                    )
                    if has_cal:
                        break
                except Exception:
                    pass
        else:
            if status not in (200, 207):
                raise RuntimeError(f"{account.label} 日历列表获取失败 (HTTP {status})")

        hroot = ET.fromstring(h_text)
        discovered: list[CalendarInfo] = []
        existing = {c.cal_url: c for c in self._load_calendars(account.account_id)}
        for resp in hroot.findall("D:response", _NS):
            href = (resp.findtext("D:href", default="", namespaces=_NS) or "").strip()
            if not href:
                continue
            rt = resp.find(".//D:resourcetype", _NS)
            if rt is None or rt.find("C:calendar", _NS) is None:
                continue
            # Skip VTODO-only collections (e.g., Apple Reminders / WeCom Tasks)
            comp_set = resp.find(".//C:supported-calendar-component-set", _NS)
            if comp_set is not None:
                comps = {
                    (c.attrib.get("name") or "").upper()
                    for c in comp_set.findall("C:comp", _NS)
                }
                if comps and "VEVENT" not in comps:
                    continue
            display_name = (resp.findtext(".//D:displayname", default="", namespaces=_NS) or "").strip()
            if not display_name:
                display_name = href.rstrip("/").rsplit("/", 1)[-1]
            if not self._calendar_allowed(account, display_name):
                continue
            cal_url = urllib.parse.urljoin(h_final, href)
            if not cal_url.endswith("/"):
                cal_url += "/"
            prev = existing.get(cal_url)
            discovered.append(
                CalendarInfo(
                    account_id=account.account_id,
                    account_label=account.label,
                    cal_url=cal_url,
                    display_name=display_name,
                    readonly=account.readonly,
                    ctag=prev.ctag if prev else "",
                    last_sync_ts=prev.last_sync_ts if prev else 0.0,
                )
            )

        with self._connect() as conn:
            active_urls = [c.cal_url for c in discovered]
            for c in discovered:
                conn.execute(
                    """
                    INSERT INTO calendars (cal_url, account_id, account_label, display_name, readonly, ctag, last_sync_ts)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(cal_url) DO UPDATE SET
                        display_name=excluded.display_name,
                        readonly=excluded.readonly,
                        account_label=excluded.account_label
                    """,
                    (
                        c.cal_url,
                        c.account_id,
                        c.account_label,
                        c.display_name,
                        1 if c.readonly else 0,
                        c.ctag,
                        c.last_sync_ts,
                    ),
                )
            if active_urls:
                placeholders = ",".join("?" for _ in active_urls)
                conn.execute(
                    f"DELETE FROM calendars WHERE account_id = ? AND cal_url NOT IN ({placeholders})",
                    [account.account_id, *active_urls],
                )
        self._discovery_ts[account.account_id] = now
        logger.info(
            f"[Calendar] Discovered {len(discovered)} calendars for {account.label}: "
            + ", ".join(c.display_name for c in discovered)
        )
        return discovered

    def _load_calendars(self, account_id: str | None = None) -> list[CalendarInfo]:
        with self._connect() as conn:
            if account_id:
                rows = conn.execute(
                    "SELECT account_id, account_label, cal_url, display_name, readonly, ctag, last_sync_ts "
                    "FROM calendars WHERE account_id = ? ORDER BY display_name",
                    (account_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT account_id, account_label, cal_url, display_name, readonly, ctag, last_sync_ts "
                    "FROM calendars ORDER BY account_id, display_name"
                ).fetchall()
        return [
            CalendarInfo(
                account_id=r[0],
                account_label=r[1],
                cal_url=r[2],
                display_name=r[3],
                readonly=bool(r[4]),
                ctag=r[5] or "",
                last_sync_ts=float(r[6] or 0.0),
            )
            for r in rows
        ]

    async def _fetch_multiget_batch(
        self,
        session: aiohttp.ClientSession,
        account: CalDAVAccount,
        cal_url: str,
        hrefs: list[str],
    ) -> dict[str, tuple[str, str]]:
        """Fetch raw ICS texts for a batch of hrefs via calendar-multiget (Depth 0 -> 1 -> GET)."""
        hrefs_xml = "".join(f"<D:href>{_xml_escape(h)}</D:href>" for h in hrefs)
        body = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<C:calendar-multiget xmlns:D="DAV:" xmlns:C="urn:ietf:params:xml:ns:caldav">'
            "<D:prop><D:getetag/><C:calendar-data/></D:prop>"
            f"{hrefs_xml}"
            "</C:calendar-multiget>"
        )
        for depth in ("0", "1"):
            status, _, text, _ = await self._dav_request(
                session, account, "REPORT", cal_url, depth=depth, body=body, timeout_s=25.0
            )
            if status == 207 and "BEGIN:VCALENDAR" in text:
                out: dict[str, tuple[str, str]] = {}
                root = ET.fromstring(text)
                for resp in root.findall("D:response", _NS):
                    h = (resp.findtext("D:href", default="", namespaces=_NS) or "").strip()
                    etag = (resp.findtext(".//D:getetag", default="", namespaces=_NS) or "").strip()
                    cd = resp.findtext(".//C:calendar-data", default="", namespaces=_NS) or ""
                    if h and "BEGIN:VCALENDAR" in cd:
                        out[h] = (etag, cd)
                if out:
                    return out

        # Fallback: direct concurrent GET
        async def _get_one(h: str) -> tuple[str, str, str]:
            full = urllib.parse.urljoin(cal_url, h)
            st, _, txt, hdrs = await self._dav_request(session, account, "GET", full, timeout_s=15.0)
            if st == 200 and "BEGIN:VCALENDAR" in txt:
                return h, hdrs.get("ETag", ""), txt
            return h, "", ""

        results = await asyncio.gather(*(_get_one(h) for h in hrefs), return_exceptions=True)
        out = {}
        for item in results:
            if isinstance(item, tuple) and item[2]:
                out[item[0]] = (item[1], item[2])
        return out

    async def sync_calendar(
        self,
        session: aiohttp.ClientSession,
        cal: CalendarInfo,
        *,
        force: bool = False,
    ) -> int:
        """Incrementally sync one calendar into SQLite using getctag + etag diff."""
        account = self.accounts.get(cal.account_id)
        if not account:
            return 0
        now = time.time()
        if not force and cal.last_sync_ts and (now - cal.last_sync_ts) < self.sync_ttl_seconds:
            return 0

        # Fast path: check ctag
        remote_ctag = ""
        try:
            st, _, txt, _ = await self._dav_request(
                session, account, "PROPFIND", cal.cal_url, depth="0", body=_PROPFIND_CTAG, timeout_s=10.0
            )
            if st in (200, 207):
                croot = ET.fromstring(txt)
                remote_ctag = (croot.findtext(".//CS:getctag", default="", namespaces=_NS) or "").strip()
        except Exception as exc:
            logger.debug(f"[Calendar] ctag check failed for {cal.display_name}: {exc}")

        if not force and remote_ctag and remote_ctag == cal.ctag and cal.last_sync_ts > 0:
            with self._connect() as conn:
                conn.execute(
                    "UPDATE calendars SET last_sync_ts = ? WHERE cal_url = ?",
                    (now, cal.cal_url),
                )
            return 0

        # List remote hrefs & etags
        st, _, txt, _ = await self._dav_request(
            session, account, "PROPFIND", cal.cal_url, depth="1", body=_PROPFIND_ETAGS, timeout_s=20.0
        )
        if st not in (200, 207):
            logger.warning(f"[Calendar] PROPFIND etags failed for {cal.display_name}: HTTP {st}")
            return 0

        root = ET.fromstring(txt)
        remote_etags: dict[str, str] = {}
        for resp in root.findall("D:response", _NS):
            href = (resp.findtext("D:href", default="", namespaces=_NS) or "").strip()
            if not href or href.rstrip("/") == urllib.parse.urlparse(cal.cal_url).path.rstrip("/"):
                continue
            if not href.lower().endswith(".ics"):
                # Some servers omit .ics suffix; still accept if getetag is present
                etag_val = (resp.findtext(".//D:getetag", default="", namespaces=_NS) or "").strip()
                if not etag_val:
                    continue
            etag = (resp.findtext(".//D:getetag", default="", namespaces=_NS) or "").strip()
            remote_etags[href] = etag

        with self._connect() as conn:
            local_rows = conn.execute(
                "SELECT href, etag FROM events_raw WHERE cal_url = ?", (cal.cal_url,)
            ).fetchall()
        local_etags = {r[0]: r[1] for r in local_rows}

        removed = [h for h in local_etags if h not in remote_etags]
        to_fetch = [
            h for h, et in remote_etags.items() if h not in local_etags or (et and local_etags[h] != et)
        ]

        fetched: dict[str, tuple[str, str]] = {}
        if to_fetch:
            batch_size = 50
            batches = [to_fetch[i : i + batch_size] for i in range(0, len(to_fetch), batch_size)]
            sem = asyncio.Semaphore(4)

            async def _run_batch(b: list[str]) -> dict[str, tuple[str, str]]:
                async with sem:
                    return await self._fetch_multiget_batch(session, account, cal.cal_url, b)

            batch_results = await asyncio.gather(*(_run_batch(b) for b in batches), return_exceptions=True)
            for res in batch_results:
                if isinstance(res, dict):
                    fetched.update(res)

        with self._connect() as conn:
            if removed:
                conn.executemany(
                    "DELETE FROM events_raw WHERE cal_url = ? AND href = ?",
                    [(cal.cal_url, h) for h in removed],
                )
            if fetched:
                conn.executemany(
                    """
                    INSERT INTO events_raw (cal_url, href, etag, ics_text)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(cal_url, href) DO UPDATE SET
                        etag=excluded.etag,
                        ics_text=excluded.ics_text
                    """,
                    [
                        (cal.cal_url, h, et or remote_etags.get(h, ""), ics)
                        for h, (et, ics) in fetched.items()
                    ],
                )
            conn.execute(
                "UPDATE calendars SET ctag = ?, last_sync_ts = ? WHERE cal_url = ?",
                (remote_ctag, now, cal.cal_url),
            )
        if fetched or removed:
            logger.info(
                f"[Calendar] Synced {cal.account_label}·{cal.display_name}: "
                f"+{len(fetched)} updated, -{len(removed)} deleted (total={len(remote_etags)})"
            )
        return len(fetched)

    async def sync_all(
        self, session: aiohttp.ClientSession, *, force: bool = False
    ) -> list[CalendarInfo]:
        if not self.accounts:
            return []
        async with self._sync_lock:
            disc_tasks = [
                self.discover_account(session, acc, force=force)
                for acc in self.accounts.values()
            ]
            disc_results = await asyncio.gather(*disc_tasks, return_exceptions=True)
            all_cals: list[CalendarInfo] = []
            for acc, res in zip(self.accounts.values(), disc_results):
                if isinstance(res, Exception):
                    logger.warning(f"[Calendar] Discover failed for {acc.label}: {res}")
                    all_cals.extend(self._load_calendars(acc.account_id))
                else:
                    all_cals.extend(res)
            await asyncio.gather(
                *(self.sync_calendar(session, c, force=force) for c in all_cals),
                return_exceptions=True,
            )
            return self._load_calendars()

    async def list_calendars(self, session: aiohttp.ClientSession) -> dict[str, Any]:
        if not self.configured:
            return {"ok": False, "error": "尚未配置任何 CalDAV 日历账户"}
        cals = await self.sync_all(session, force=False)
        return {
            "ok": True,
            "calendars": [
                {
                    "account": c.account_label,
                    "name": c.display_name,
                    "writable": not c.readonly,
                }
                for c in cals
            ],
        }

    def _expand_cached_events(
        self,
        start_dt: datetime,
        end_dt: datetime,
        *,
        calendar_filter: str = "",
        query: str = "",
        relaxed: bool = False,
    ) -> list[dict[str, Any]]:
        cals = self._load_calendars()
        cal_filter_l = (calendar_filter or "").strip().lower()
        query_l = (query or "").strip().lower()
        selected_cals = [
            c
            for c in cals
            if not cal_filter_l
            or cal_filter_l in c.display_name.lower()
            or cal_filter_l in c.account_label.lower()
            or cal_filter_l in c.account_id.lower()
        ]
        if not selected_cals:
            return []

        results: list[dict[str, Any]] = []
        with self._connect() as conn:
            for c in selected_cals:
                rows = conn.execute(
                    "SELECT href, ics_text FROM events_raw WHERE cal_url = ?",
                    (c.cal_url,),
                ).fetchall()
                for href, ics_text in rows:
                    try:
                        ical = icalendar.Calendar.from_ical(ics_text)
                        occurrences = recurring_ical_events.of(ical).between(start_dt, end_dt)
                    except Exception:
                        continue
                    for comp in occurrences:
                        summary = str(comp.get("summary") or "").strip()
                        if not summary:
                            continue
                        loc = _clean_location(str(comp.get("location") or ""))
                        desc = str(comp.get("description") or "").strip()
                        if query_l:
                            haystack_l = f"{summary}\n{loc}\n{desc}".lower()
                            if not _matches_calendar_query(
                                haystack_l, query_l, relaxed=relaxed
                            ):
                                continue
                        dtstart_prop = comp.get("dtstart")
                        if not dtstart_prop:
                            continue
                        s_dt, all_day = _to_local_dt(dtstart_prop.dt)
                        dtend_prop = comp.get("dtend")
                        if dtend_prop:
                            e_dt, _ = _to_local_dt(dtend_prop.dt)
                        else:
                            e_dt = s_dt + (timedelta(days=1) if all_day else timedelta(hours=1))
                        uid = str(comp.get("uid") or "").strip()
                        item: dict[str, Any] = {
                            "uid": uid,
                            "summary": summary,
                            "start": s_dt.strftime("%Y-%m-%d") if all_day else s_dt.strftime("%Y-%m-%d %H:%M"),
                            "end": (e_dt - timedelta(days=1)).strftime("%Y-%m-%d")
                            if all_day and e_dt > s_dt
                            else (e_dt.strftime("%Y-%m-%d") if all_day else e_dt.strftime("%Y-%m-%d %H:%M")),
                            "all_day": all_day,
                            "calendar": f"{c.account_label}·{c.display_name}",
                            "writable": not c.readonly,
                            "_sort": s_dt.isoformat(),
                            "_cal_url": c.cal_url,
                            "_href": href,
                            "_account_id": c.account_id,
                        }
                        if loc:
                            item["location"] = loc
                        results.append(item)

        results.sort(key=lambda x: (x["_sort"], x["summary"]))
        return results

    async def list_events(
        self,
        session: aiohttp.ClientSession,
        start_date: str = "",
        end_date: str = "",
        *,
        calendar_name: str = "",
        query: str = "",
        force_sync: bool = False,
    ) -> dict[str, Any]:
        if not self.configured:
            return {"ok": False, "error": "尚未配置日历账户"}
        t0 = time.perf_counter()
        cached_cals = self._load_calendars()
        if force_sync or not cached_cals:
            await self.sync_all(session, force=force_sync)
        else:
            # Stale-While-Revalidate: serve immediately from SQLite (<15ms)
            # and refresh stale calendars in the background so voice turns never stall 2-3s.
            now_ts = time.time()
            is_stale = any(
                (now_ts - c.last_sync_ts) >= self.sync_ttl_seconds for c in cached_cals
            )
            if is_stale and session is not None and not self._sync_lock.locked():
                async def _bg_refresh() -> None:
                    try:
                        async with aiohttp.ClientSession() as bg_sess:
                            await self.sync_all(bg_sess, force=False)
                    except Exception as exc:
                        logger.debug(f"[Calendar] Background SWR refresh error: {exc}")

                bg_t = asyncio.create_task(_bg_refresh())
                self._bg_tasks.add(bg_t)
                bg_t.add_done_callback(self._bg_tasks.discard)
        now = datetime.now(_LOCAL_TZ)
        raw_start = (start_date or "").strip()
        raw_end = (end_date or "").strip()
        query_clean = (query or "").strip()
        try:
            if query_clean and not raw_start and not raw_end:
                # Keyword search without explicit dates: search ±90 days automatically
                start_dt = datetime.combine(now.date() - timedelta(days=90), dt_time(0, 0, 0), tzinfo=_LOCAL_TZ)
                end_dt = datetime.combine(now.date() + timedelta(days=90), dt_time(23, 59, 59), tzinfo=_LOCAL_TZ)
            else:
                start_dt, _ = _parse_dt_input(raw_start or "today", end_of_day=False)
                if raw_end:
                    end_dt, _ = _parse_dt_input(raw_end, end_of_day=True)
                elif query_clean:
                    end_dt = datetime.combine(now.date() + timedelta(days=90), dt_time(23, 59, 59), tzinfo=_LOCAL_TZ)
                else:
                    end_dt = datetime.combine(start_dt.date(), dt_time(23, 59, 59), tzinfo=_LOCAL_TZ)
        except Exception as exc:
            return {"ok": False, "error": f"日期格式无法解析：{exc}"}

        raw_events = await asyncio.to_thread(
            self._expand_cached_events,
            start_dt,
            end_dt,
            calendar_filter=calendar_name,
            query=query_clean,
            relaxed=False,
        )
        # Smart fallback 1: retry with token-split & domain synonym relaxation
        # (e.g., "鹿王浇水" or "浇水" matches "鹿王 泡水·花1") within the same range.
        if query_clean and not raw_events:
            raw_events = await asyncio.to_thread(
                self._expand_cached_events,
                start_dt,
                end_dt,
                calendar_filter=calendar_name,
                query=query_clean,
                relaxed=True,
            )
        # Smart fallback 2: if keyword search in a future-only or narrow window found 0 results,
        # automatically widen to ±90 days so "when did I last water plants?" always succeeds.
        if query_clean and not raw_events and start_dt.date() >= now.date():
            wider_start = datetime.combine(now.date() - timedelta(days=90), dt_time(0, 0, 0), tzinfo=_LOCAL_TZ)
            wider_end = max(end_dt, datetime.combine(now.date() + timedelta(days=90), dt_time(23, 59, 59), tzinfo=_LOCAL_TZ))
            raw_events = await asyncio.to_thread(
                self._expand_cached_events,
                wider_start,
                wider_end,
                calendar_filter=calendar_name,
                query=query_clean,
                relaxed=False,
            )
            if not raw_events:
                raw_events = await asyncio.to_thread(
                    self._expand_cached_events,
                    wider_start,
                    wider_end,
                    calendar_filter=calendar_name,
                    query=query_clean,
                    relaxed=True,
                )
            if raw_events:
                start_dt, end_dt = wider_start, wider_end
        # When a historical search returns >40 events, keep the 40 most recent ones
        # so latest records (e.g. last week's watering) are never truncated by older months.
        if len(raw_events) > 40 and start_dt.date() < now.date():
            sliced_events = raw_events[-40:]
        else:
            sliced_events = raw_events[:40]
        clean_events = [
            {k: v for k, v in ev.items() if not k.startswith("_")}
            for ev in sliced_events
        ]
        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            f"[Calendar] list_events({start_dt.strftime('%Y-%m-%d')}..{end_dt.strftime('%Y-%m-%d')}) "
            f"-> {len(clean_events)} events in {elapsed_ms:.0f}ms"
        )
        return {
            "ok": True,
            "range": f"{start_dt.strftime('%Y-%m-%d %H:%M')} ~ {end_dt.strftime('%Y-%m-%d %H:%M')}",
            "count": len(clean_events),
            "events": clean_events,
        }

    def _resolve_writable_calendar(
        self, cals: list[CalendarInfo], requested_name: str = ""
    ) -> tuple[CalendarInfo | None, str]:
        req = (requested_name or "").strip().lower()
        if req:
            # Explicitly check if user asked for a read-only calendar
            for c in cals:
                if c.readonly and (
                    req == c.display_name.lower()
                    or req in c.display_name.lower()
                    or req in c.account_label.lower()
                    or req in c.account_id.lower()
                ):
                    return None, f"「{c.account_label}·{c.display_name}」为只读权限，禁止新增/修改/删除日程。"
            for c in cals:
                if not c.readonly and (
                    req == c.display_name.lower() or req in c.display_name.lower()
                ):
                    return c, ""

        writable = [c for c in cals if not c.readonly]
        if not writable:
            return None, "当前没有配置可写日历账户（企微日历为只读，请先配置 iCloud CalDAV）。"

        # Prefer account's default_calendar (e.g. "个人")
        for c in writable:
            acc = self.accounts.get(c.account_id)
            pref = (acc.default_calendar if acc else "").strip().lower()
            if pref and (c.display_name.lower() == pref or pref in c.display_name.lower()):
                return c, ""
        return writable[0], ""

    def _build_vevent_ics(
        self,
        *,
        uid: str,
        summary: str,
        start_dt: datetime,
        end_dt: datetime,
        all_day: bool,
        location: str = "",
        description: str = "",
    ) -> str:
        cal = icalendar.Calendar()
        cal.add("prodid", "-//ha-xiaoai-lab//CalDAV Client//ZH")
        cal.add("version", "2.0")
        ev = icalendar.Event()
        ev.add("uid", uid)
        now_utc = datetime.now(timezone.utc)
        ev.add("dtstamp", now_utc)
        ev.add("created", now_utc)
        ev.add("last-modified", now_utc)
        ev.add("summary", summary)
        if all_day:
            ev.add("dtstart", start_dt.date())
            end_d = end_dt.date()
            if end_d <= start_dt.date():
                end_d = start_dt.date() + timedelta(days=1)
            ev.add("dtend", end_d)
        else:
            ev.add("dtstart", start_dt.astimezone(timezone.utc))
            ev.add("dtend", end_dt.astimezone(timezone.utc))
        if location:
            ev.add("location", location)
        if description:
            ev.add("description", description)
        cal.add_component(ev)
        return cal.to_ical().decode("utf-8")

    async def create_event(
        self,
        session: aiohttp.ClientSession,
        *,
        summary: str,
        start_time: str,
        end_time: str = "",
        all_day: bool = False,
        calendar_name: str = "",
        location: str = "",
        description: str = "",
    ) -> dict[str, Any]:
        summary = (summary or "").strip()
        if not summary:
            return {"ok": False, "error": "缺少日程标题 summary"}
        cals = await self.sync_all(session, force=False)
        target, err = self._resolve_writable_calendar(cals, calendar_name)
        if target is None:
            return {"ok": False, "error": err}
        account = self.accounts[target.account_id]
        if account.readonly:
            return {"ok": False, "error": f"{account.label} 为只读账户，禁止写入"}

        try:
            start_dt, start_is_date = _parse_dt_input(start_time, end_of_day=False)
            is_all_day = bool(all_day or (start_is_date and not end_time))
            if end_time:
                end_dt, _ = _parse_dt_input(end_time, end_of_day=is_all_day)
            else:
                end_dt = start_dt + (timedelta(days=1) if is_all_day else timedelta(hours=1))
            if end_dt <= start_dt:
                end_dt = start_dt + (timedelta(days=1) if is_all_day else timedelta(hours=1))
        except Exception as exc:
            return {"ok": False, "error": f"时间格式错误：{exc}"}

        uid = f"xiaoai-{uuid.uuid4().hex}"
        ics_text = self._build_vevent_ics(
            uid=uid,
            summary=summary,
            start_dt=start_dt,
            end_dt=end_dt,
            all_day=is_all_day,
            location=(location or "").strip(),
            description=(description or "").strip(),
        )
        put_url = urllib.parse.urljoin(target.cal_url, f"{uid}.ics")
        status, _, resp_text, hdrs = await self._dav_request(
            session,
            account,
            "PUT",
            put_url,
            body=ics_text,
            content_type="text/calendar; charset=utf-8",
            extra_headers={"If-None-Match": "*"},
            timeout_s=15.0,
        )
        if status not in (200, 201, 204):
            return {"ok": False, "error": f"写入 {target.display_name} 失败 (HTTP {status}): {resp_text[:160]}"}

        href_path = urllib.parse.urlparse(put_url).path
        etag = hdrs.get("ETag", "")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO events_raw (cal_url, href, etag, ics_text)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(cal_url, href) DO UPDATE SET etag=excluded.etag, ics_text=excluded.ics_text
                """,
                (target.cal_url, href_path, etag, ics_text),
            )
            conn.execute("UPDATE calendars SET ctag = '' WHERE cal_url = ?", (target.cal_url,))

        logger.info(f"[Calendar] Created event {summary!r} in {target.account_label}·{target.display_name}")
        return {
            "ok": True,
            "uid": uid,
            "summary": summary,
            "calendar": f"{target.account_label}·{target.display_name}",
            "start": start_dt.strftime("%Y-%m-%d") if is_all_day else start_dt.strftime("%Y-%m-%d %H:%M"),
            "end": end_dt.strftime("%Y-%m-%d") if is_all_day else end_dt.strftime("%Y-%m-%d %H:%M"),
        }

    def _find_event_rows(
        self,
        *,
        uid: str = "",
        query: str = "",
        date_str: str = "",
    ) -> list[dict[str, Any]]:
        """Locate cached event records by UID or by date/title query."""
        uid = (uid or "").strip()
        if uid:
            cals = {c.cal_url: c for c in self._load_calendars()}
            matches: list[dict[str, Any]] = []
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT cal_url, href, etag, ics_text FROM events_raw WHERE ics_text LIKE ?",
                    (f"%{uid}%",),
                ).fetchall()
            for cal_url, href, etag, ics_text in rows:
                try:
                    ical = icalendar.Calendar.from_ical(ics_text)
                    for comp in ical.walk("VEVENT"):
                        if str(comp.get("uid") or "").strip() == uid:
                            cal = cals.get(cal_url)
                            if cal:
                                matches.append(
                                    {
                                        "uid": uid,
                                        "summary": str(comp.get("summary") or ""),
                                        "cal": cal,
                                        "href": href,
                                        "etag": etag,
                                        "ics_text": ics_text,
                                    }
                                )
                            break
                except Exception:
                    continue
            return matches

        # Fallback: search by date window + summary keyword
        if date_str:
            s_dt, _ = _parse_dt_input(date_str, end_of_day=False)
            e_dt = datetime.combine(s_dt.date(), dt_time(23, 59, 59), tzinfo=_LOCAL_TZ)
        else:
            now = datetime.now(_LOCAL_TZ)
            s_dt = datetime.combine(now.date() - timedelta(days=1), dt_time(0, 0), tzinfo=_LOCAL_TZ)
            e_dt = datetime.combine(now.date() + timedelta(days=60), dt_time(23, 59, 59), tzinfo=_LOCAL_TZ)

        expanded = self._expand_cached_events(s_dt, e_dt, query=query)
        seen: set[tuple[str, str]] = set()
        cals = {c.cal_url: c for c in self._load_calendars()}
        matches = []
        with self._connect() as conn:
            for ev in expanded:
                key = (ev["_cal_url"], ev["_href"])
                if key in seen:
                    continue
                seen.add(key)
                row = conn.execute(
                    "SELECT etag, ics_text FROM events_raw WHERE cal_url = ? AND href = ?",
                    key,
                ).fetchone()
                cal = cals.get(ev["_cal_url"])
                if row and cal:
                    matches.append(
                        {
                            "uid": ev["uid"],
                            "summary": ev["summary"],
                            "start": ev["start"],
                            "cal": cal,
                            "href": ev["_href"],
                            "etag": row[0],
                            "ics_text": row[1],
                        }
                    )
        return matches

    async def update_event(
        self,
        session: aiohttp.ClientSession,
        *,
        uid: str = "",
        query: str = "",
        date_str: str = "",
        new_summary: str = "",
        new_start: str = "",
        new_end: str = "",
        new_location: str = "",
        new_description: str = "",
    ) -> dict[str, Any]:
        if not uid and not query:
            return {"ok": False, "error": "修改日程需要提供 uid 或原日程关键词 query"}
        await self.sync_all(session, force=False)
        matches = await asyncio.to_thread(self._find_event_rows, uid=uid, query=query, date_str=date_str)
        if not matches:
            return {"ok": False, "error": "未找到匹配的日程"}
        if len(matches) > 1 and not uid:
            return {
                "ok": False,
                "error": "匹配到多条日程，请指定 uid 或更精确的日期/标题",
                "candidates": [
                    {
                        "uid": m["uid"],
                        "summary": m["summary"],
                        "start": m.get("start", ""),
                        "calendar": f"{m['cal'].account_label}·{m['cal'].display_name}",
                        "writable": not m["cal"].readonly,
                    }
                    for m in matches[:6]
                ],
            }

        target = matches[0]
        cal: CalendarInfo = target["cal"]
        account = self.accounts.get(cal.account_id)
        if cal.readonly or not account or account.readonly:
            return {
                "ok": False,
                "error": f"日程「{target['summary']}」属于只读的 {cal.account_label} 日历，禁止修改。",
            }

        ical = icalendar.Calendar.from_ical(target["ics_text"])
        vevent = next((c for c in ical.walk("VEVENT")), None)
        if vevent is None:
            return {"ok": False, "error": "原日程 ICS 数据不含 VEVENT"}

        if new_summary:
            vevent["SUMMARY"] = icalendar.vText(new_summary.strip())
        if new_start:
            s_dt, is_date = _parse_dt_input(new_start, end_of_day=False)
            # Preserve duration if new_end omitted
            old_dur = timedelta(hours=1)
            if vevent.get("dtstart") and vevent.get("dtend"):
                try:
                    old_s, _ = _to_local_dt(vevent.get("dtstart").dt)
                    old_e, _ = _to_local_dt(vevent.get("dtend").dt)
                    if old_e > old_s:
                        old_dur = old_e - old_s
                except Exception:
                    pass
            vevent.pop("DTSTART", None)
            vevent.add("dtstart", s_dt.date() if is_date else s_dt.astimezone(timezone.utc))
            if not new_end:
                vevent.pop("DTEND", None)
                e_dt = s_dt + old_dur
                vevent.add("dtend", e_dt.date() if is_date else e_dt.astimezone(timezone.utc))
        if new_end:
            e_dt, is_date = _parse_dt_input(new_end, end_of_day=False)
            vevent.pop("DTEND", None)
            vevent.add("dtend", e_dt.date() if is_date else e_dt.astimezone(timezone.utc))
        if new_location:
            vevent["LOCATION"] = icalendar.vText(new_location.strip())
        if new_description:
            vevent["DESCRIPTION"] = icalendar.vText(new_description.strip())

        vevent["LAST-MODIFIED"] = icalendar.vDatetime(datetime.now(timezone.utc))
        try:
            seq = int(vevent.get("sequence") or 0) + 1
            vevent["SEQUENCE"] = seq
        except Exception:
            pass

        new_ics = ical.to_ical().decode("utf-8")
        put_url = urllib.parse.urljoin(cal.cal_url, target["href"])
        status, _, resp_text, hdrs = await self._dav_request(
            session,
            account,
            "PUT",
            put_url,
            body=new_ics,
            content_type="text/calendar; charset=utf-8",
            timeout_s=15.0,
        )
        if status not in (200, 201, 204):
            return {"ok": False, "error": f"更新日程失败 (HTTP {status}): {resp_text[:160]}"}

        with self._connect() as conn:
            conn.execute(
                "UPDATE events_raw SET etag = ?, ics_text = ? WHERE cal_url = ? AND href = ?",
                (hdrs.get("ETag", ""), new_ics, cal.cal_url, target["href"]),
            )
            conn.execute("UPDATE calendars SET ctag = '' WHERE cal_url = ?", (cal.cal_url,))

        logger.info(f"[Calendar] Updated event {target['uid']} in {cal.account_label}·{cal.display_name}")
        return {
            "ok": True,
            "uid": target["uid"],
            "summary": str(vevent.get("summary") or ""),
            "calendar": f"{cal.account_label}·{cal.display_name}",
        }

    async def delete_event(
        self,
        session: aiohttp.ClientSession,
        *,
        uid: str = "",
        query: str = "",
        date_str: str = "",
    ) -> dict[str, Any]:
        if not uid and not query:
            return {"ok": False, "error": "删除日程需要提供 uid 或关键词 query"}
        await self.sync_all(session, force=False)
        matches = await asyncio.to_thread(self._find_event_rows, uid=uid, query=query, date_str=date_str)
        if not matches:
            return {"ok": False, "error": "未找到匹配的日程"}
        if len(matches) > 1 and not uid:
            return {
                "ok": False,
                "error": "匹配到多条日程，请指定 uid 或更精确的日期/标题以免误删",
                "candidates": [
                    {
                        "uid": m["uid"],
                        "summary": m["summary"],
                        "start": m.get("start", ""),
                        "calendar": f"{m['cal'].account_label}·{m['cal'].display_name}",
                        "writable": not m["cal"].readonly,
                    }
                    for m in matches[:6]
                ],
            }

        target = matches[0]
        cal: CalendarInfo = target["cal"]
        account = self.accounts.get(cal.account_id)
        if cal.readonly or not account or account.readonly:
            return {
                "ok": False,
                "error": f"日程「{target['summary']}」属于只读的 {cal.account_label} 日历，禁止删除。",
            }

        del_url = urllib.parse.urljoin(cal.cal_url, target["href"])
        status, _, resp_text, _ = await self._dav_request(
            session, account, "DELETE", del_url, timeout_s=15.0
        )
        if status not in (200, 204, 404):
            return {"ok": False, "error": f"删除日程失败 (HTTP {status}): {resp_text[:160]}"}

        with self._connect() as conn:
            conn.execute(
                "DELETE FROM events_raw WHERE cal_url = ? AND href = ?",
                (cal.cal_url, target["href"]),
            )
            conn.execute("UPDATE calendars SET ctag = '' WHERE cal_url = ?", (cal.cal_url,))

        logger.info(f"[Calendar] Deleted event {target['summary']!r} from {cal.account_label}·{cal.display_name}")
        return {
            "ok": True,
            "deleted_uid": target["uid"],
            "deleted_summary": target["summary"],
            "calendar": f"{cal.account_label}·{cal.display_name}",
        }


_DEFAULT_MANAGER: CalendarManager | None = None


def build_accounts_from_env() -> list[CalDAVAccount]:
    accounts: list[CalDAVAccount] = []
    # 1. Apple iCloud (read/write by default)
    ic_user = os.getenv("CALDAV_ICLOUD_USERNAME", "").strip()
    ic_pass = os.getenv("CALDAV_ICLOUD_PASSWORD", "").strip()
    if ic_user and ic_pass and not ic_pass.startswith("replace-with"):
        accounts.append(
            CalDAVAccount(
                account_id="icloud",
                label="iCloud",
                url=os.getenv("CALDAV_ICLOUD_URL", "https://caldav.icloud.com").strip()
                or "https://caldav.icloud.com",
                username=ic_user,
                password=ic_pass,
                readonly=_env_bool("CALDAV_ICLOUD_READONLY", False),
                default_calendar=os.getenv("CALDAV_ICLOUD_DEFAULT_CALENDAR", "个人").strip() or "个人",
                include_calendars=_csv_set(os.getenv("CALDAV_ICLOUD_INCLUDE_CALENDARS", "")) or None,
                exclude_calendars=_csv_set(os.getenv("CALDAV_ICLOUD_EXCLUDE_CALENDARS", "")) or None,
            )
        )

    # 2. WeCom (strictly read-only by default!)
    wc_user = os.getenv("CALDAV_WECOM_USERNAME", "").strip()
    wc_pass = os.getenv("CALDAV_WECOM_PASSWORD", "").strip()
    if wc_user and wc_pass and not wc_pass.startswith("replace-with"):
        accounts.append(
            CalDAVAccount(
                account_id="wecom",
                label="企微",
                url=os.getenv("CALDAV_WECOM_URL", "https://caldav.wecom.work/calendar/").strip()
                or "https://caldav.wecom.work/calendar/",
                username=wc_user,
                password=wc_pass,
                readonly=_env_bool("CALDAV_WECOM_READONLY", True),
                include_calendars=_csv_set(os.getenv("CALDAV_WECOM_INCLUDE_CALENDARS", "")) or None,
                exclude_calendars=_csv_set(
                    os.getenv("CALDAV_WECOM_EXCLUDE_CALENDARS", "任务,公共节日")
                )
                or None,
            )
        )
    return accounts


def get_calendar_manager() -> CalendarManager:
    global _DEFAULT_MANAGER
    if _DEFAULT_MANAGER is None:
        mem_dir = Path(os.getenv("MEMORY_DIR", "/app/open-xiaoai-server/memory"))
        cache_path = Path(
            os.getenv("CALDAV_CACHE_DB", str(mem_dir / "calendar_cache.db"))
        )
        ttl = float(os.getenv("CALDAV_SYNC_TTL_SECONDS", "60") or 60)
        _DEFAULT_MANAGER = CalendarManager(
            build_accounts_from_env(), cache_path, sync_ttl_seconds=ttl
        )
    return _DEFAULT_MANAGER


def reset_calendar_manager() -> None:
    global _DEFAULT_MANAGER
    _DEFAULT_MANAGER = None
