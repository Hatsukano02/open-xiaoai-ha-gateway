"""Hermes-style ultra-fast local-first memory persistence (Markdown + SQLite FTS5).

Design principles:
1. Layer 1 — Curated Hot Memory (``memory.md``, hard char cap default 1800):
   - Human-readable, auditable Markdown bullets with dates.
   - Loaded as a frozen snapshot once at session start so LLM Prompt Cache stays
     100% warm across turns (0 ms per-turn latency overhead).
   - Mid-session edits write straight to disk without mutating the active frozen
     snapshot; overflows fail explicitly rather than silently dropping facts.
2. Layer 2 — Full Transcript Index (``state.db``, SQLite WAL + FTS5 BM25):
   - Persists every conversation turn locally with a CJK bigram + ASCII shadow
     index so 2-char Chinese words ("键盘", "出差") and English terms match in
     < 5 ms with zero embedding RAM overhead.
3. Layer 3 — Async Post-Session Distillation:
   - Runs in background after conversation exit (0 ms user-facing latency) to
     extract only genuinely durable personal facts/preferences/plans into
     ``memory.md``.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import sqlite3
import threading
import uuid
from typing import Any

try:
    from zoneinfo import ZoneInfo
except Exception:
    ZoneInfo = None

from core.utils.logger import logger

DEFAULT_MEMORY_DIR = "./memory"
DEFAULT_MAX_HOT_CHARS = 1800

_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_ASCII_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")
_BULLET_PREFIX_RE = re.compile(r"^\s*[-*•]\s*")


def _now_local() -> datetime:
    tz_name = os.environ.get("TZ", "Asia/Shanghai").strip() or "Asia/Shanghai"
    try:
        tz = ZoneInfo(tz_name) if ZoneInfo is not None else timezone(timedelta(hours=8))
    except Exception:
        tz = timezone(timedelta(hours=8))
    return datetime.now(tz)


def tokenize_for_fts(text: str) -> str:
    """Create a space-separated CJK bigram/unigram + ASCII token string for FTS5."""
    if not text:
        return ""
    tokens: list[str] = []
    for run in _CJK_RUN_RE.findall(text):
        # Overlapping bigrams give high precision for 2+ char Chinese terms;
        # unigrams guarantee single-char fallback.
        if len(run) == 1:
            tokens.append(run)
        else:
            for i in range(len(run) - 1):
                tokens.append(run[i : i + 2])
            for ch in run:
                tokens.append(ch)
    for word in _ASCII_WORD_RE.findall(text.lower()):
        tokens.append(word)
    return " ".join(tokens)


def build_fts_query(query: str) -> str:
    """Build a safe SQLite FTS5 MATCH expression from a natural Chinese/English query."""
    if not query:
        return ""
    terms: list[str] = []
    seen: set[str] = set()
    for run in _CJK_RUN_RE.findall(query):
        if len(run) == 1:
            if run not in seen:
                seen.add(run)
                terms.append(f'"{run}"')
        else:
            for i in range(len(run) - 1):
                bg = run[i : i + 2]
                if bg not in seen:
                    seen.add(bg)
                    terms.append(f'"{bg}"')
    for word in _ASCII_WORD_RE.findall(query.lower()):
        if word not in seen:
            seen.add(word)
            terms.append(f'"{word}"')
    if not terms:
        return ""
    # OR across bigrams/words lets BM25 naturally rank entries matching the most bigrams highest.
    return " OR ".join(terms[:16])


class LocalMemoryStore:
    """Thread-safe Hermes-style local memory store (memory.md + SQLite FTS5)."""

    def __init__(
        self,
        memory_dir: str | Path | None = None,
        max_hot_chars: int | None = None,
    ) -> None:
        raw_dir = (
            str(memory_dir)
            if memory_dir is not None
            else os.environ.get("MEMORY_DIR", DEFAULT_MEMORY_DIR).strip()
            or DEFAULT_MEMORY_DIR
        )
        self.dir = Path(raw_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.md_path = self.dir / "memory.md"
        self.idioculture_path = self.dir / "idioculture.md"
        self.open_loops_path = self.dir / "open_loops.json"
        self.db_path = self.dir / "state.db"
        self.max_idioculture_chars = 600
        self._daily_obs_shown: set[tuple[str, str]] = set()
        if max_hot_chars is not None:
            self.max_hot_chars = max(400, int(max_hot_chars))
        else:
            try:
                self.max_hot_chars = max(
                    400,
                    int(os.environ.get("MEMORY_MAX_CHARS", str(DEFAULT_MAX_HOT_CHARS))),
                )
            except (TypeError, ValueError):
                self.max_hot_chars = DEFAULT_MAX_HOT_CHARS

        self._lock = threading.RLock()
        self._init_files()

    def _init_files(self) -> None:
        with self._lock:
            if not self.md_path.exists():
                self.md_path.write_text(
                    "# 长期记忆（自动维护，也可随时手动编辑）\n",
                    encoding="utf-8",
                )
            if not self.idioculture_path.exists():
                self.idioculture_path.write_text(
                    "# 相处默契与共同梗（自动维护，也可随时手动编辑）\n",
                    encoding="utf-8",
                )
            if not self.open_loops_path.exists():
                self.open_loops_path.write_text("[]\n", encoding="utf-8")
            conn = self._connect()
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS turns (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id TEXT NOT NULL,
                        ts TEXT NOT NULL,
                        user_text TEXT NOT NULL,
                        assistant_text TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5(
                        turn_id UNINDEXED,
                        search_text,
                        tokenize='unicode61'
                    )
                    """
                )
                conn.commit()
            finally:
                conn.close()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=5.0)

    # ---- Layer 1: Bounded Hot Memory (memory.md) ----

    def read_hot_memory(self) -> str:
        """Read current curated memory bullets (stripped of comment-only header)."""
        with self._lock:
            if not self.md_path.exists():
                return ""
            lines = [
                line.rstrip()
                for line in self.md_path.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            ]
            return "\n".join(lines).strip()

    def _read_bullets(self) -> list[str]:
        if not self.md_path.exists():
            return []
        bullets: list[str] = []
        for line in self.md_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            bullets.append(stripped)
        return bullets

    def _write_bullets(self, bullets: list[str]) -> None:
        header = "# 长期记忆（自动维护，也可随时手动编辑）\n"
        body = ("\n".join(bullets) + "\n") if bullets else ""
        tmp = self.md_path.with_suffix(".md.tmp")
        tmp.write_text(header + body, encoding="utf-8")
        os.replace(tmp, self.md_path)

    def add_fact(self, fact: str) -> dict[str, Any]:
        """Append a concise durable fact to memory.md with dedupe and hard char cap."""
        clean = _BULLET_PREFIX_RE.sub("", (fact or "").strip()).replace("\n", " ").strip()
        if not clean:
            return {"ok": False, "error": "记忆内容为空"}
        date_prefix = _now_local().strftime("%Y-%m-%d")
        entry = (
            f"- {clean}"
            if clean.startswith("[20")
            else f"- [{date_prefix}] {clean}"
        )

        with self._lock:
            bullets = self._read_bullets()
            # Deduplicate exact or near-identical fact text (ignoring date tag)
            norm_new = re.sub(r"^-\s*(\[\d{4}-\d{2}-\d{2}\]\s*)?", "", entry).strip()
            for existing in bullets:
                norm_old = re.sub(r"^-\s*(\[\d{4}-\d{2}-\d{2}\]\s*)?", "", existing).strip()
                if norm_new == norm_old or (len(norm_new) >= 6 and norm_new in norm_old):
                    return {"ok": True, "status": "already_exists", "entry": existing}

            candidate = bullets + [entry]
            total_chars = sum(len(b) + 1 for b in candidate)
            if total_chars > self.max_hot_chars:
                return {
                    "ok": False,
                    "error": (
                        f"记忆容量已接近上限 ({total_chars}/{self.max_hot_chars} 字符)，"
                        "请先用 replace 或 remove 精简/替换一条过时记忆再写入。"
                    ),
                }
            self._write_bullets(candidate)
            logger.info(f"[Memory] Added hot fact ({total_chars}/{self.max_hot_chars} chars): {entry[:80]}")
            return {"ok": True, "status": "added", "entry": entry, "chars": total_chars}

    def replace_fact(self, old_text: str, new_fact: str) -> dict[str, Any]:
        """Replace an existing bullet matching old_text with updated fact."""
        needle = (old_text or "").strip()
        clean = _BULLET_PREFIX_RE.sub("", (new_fact or "").strip()).replace("\n", " ").strip()
        if not needle or not clean:
            return {"ok": False, "error": "replace 需要 old_text 与 content"}
        date_prefix = _now_local().strftime("%Y-%m-%d")
        entry = clean if clean.startswith("- ") else f"- [{date_prefix}] {clean}"

        with self._lock:
            bullets = self._read_bullets()
            matches = [i for i, b in enumerate(bullets) if needle in b]
            if not matches:
                return {"ok": False, "error": f"未找到包含「{needle}」的记忆条目"}
            idx = matches[0]
            updated = list(bullets)
            updated[idx] = entry
            total_chars = sum(len(b) + 1 for b in updated)
            if total_chars > self.max_hot_chars:
                return {
                    "ok": False,
                    "error": f"替换后超出上限 ({total_chars}/{self.max_hot_chars} 字符)",
                }
            self._write_bullets(updated)
            logger.info(f"[Memory] Replaced hot fact #{idx}: {entry[:80]}")
            return {"ok": True, "status": "replaced", "entry": entry}

    def remove_fact(self, old_text: str) -> dict[str, Any]:
        """Remove the first bullet matching old_text."""
        needle = (old_text or "").strip()
        if not needle:
            return {"ok": False, "error": "remove 需要 old_text"}
        with self._lock:
            bullets = self._read_bullets()
            kept = [b for b in bullets if needle not in b]
            removed_count = len(bullets) - len(kept)
            if removed_count == 0:
                return {"ok": False, "error": f"未找到包含「{needle}」的记忆条目"}
            self._write_bullets(kept)
            logger.info(f"[Memory] Removed {removed_count} hot fact(s) matching {needle!r}")
            return {"ok": True, "status": "removed", "removed": removed_count}

    # ---- Layer 2 (Alma): Zeigarnik Open Loops (open_loops.json) ----

    def _load_open_loops_unlocked(self) -> list[dict[str, Any]]:
        if not self.open_loops_path.exists():
            return []
        try:
            raw = json.loads(self.open_loops_path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, list) else []
        except Exception:
            return []

    def _save_open_loops_unlocked(self, loops: list[dict[str, Any]]) -> None:
        tmp = self.open_loops_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(loops, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, self.open_loops_path)

    def add_open_loop(
        self,
        topic: str,
        detail: str,
        *,
        window_days: int = 7,
        window_start: str | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Register a time-bounded Zeigarnik open loop (e.g. parcel arriving by Wed)."""
        clean_topic = (topic or "").strip()[:40]
        clean_detail = (detail or "").strip().replace("\n", " ")[:120]
        if not clean_topic or not clean_detail:
            return {"ok": False, "error": "open_loop topic/detail 为空"}
        ref = now if now is not None else _now_local()
        start_s = (window_start or "").strip() or ref.strftime("%Y-%m-%d")
        try:
            start_dt = datetime.strptime(start_s, "%Y-%m-%d")
        except ValueError:
            start_dt = ref.replace(tzinfo=None)
            start_s = start_dt.strftime("%Y-%m-%d")
        days = max(1, min(30, int(window_days or 7)))
        end_s = (start_dt + timedelta(days=days)).strftime("%Y-%m-%d")

        with self._lock:
            loops = self._load_open_loops_unlocked()
            for item in loops:
                if item.get("status") == "open" and (
                    clean_topic in str(item.get("topic", ""))
                    or str(item.get("topic", "")) in clean_topic
                ):
                    item["detail"] = clean_detail
                    item["window_end"] = max(str(item.get("window_end", end_s)), end_s)
                    self._save_open_loops_unlocked(loops)
                    return {"ok": True, "status": "updated", "entry": item}

            entry = {
                "id": uuid.uuid4().hex[:10],
                "topic": clean_topic,
                "detail": clean_detail,
                "window_start": start_s,
                "window_end": end_s,
                "status": "open",
                "created_at": ref.strftime("%Y-%m-%d"),
            }
            loops.append(entry)
            # Keep bounded list (latest 24 loops)
            if len(loops) > 24:
                loops = loops[-24:]
            self._save_open_loops_unlocked(loops)
            logger.info(f"[Memory] Added open loop: {clean_topic} ({start_s}..{end_s})")
            return {"ok": True, "status": "added", "entry": entry}

    def resolve_open_loop(self, keyword: str) -> dict[str, Any]:
        """Mark matching open loop(s) as resolved."""
        needle = (keyword or "").strip()
        if not needle:
            return {"ok": False, "error": "keyword 为空"}
        with self._lock:
            loops = self._load_open_loops_unlocked()
            changed = 0
            for item in loops:
                if item.get("status") in ("open", "mentioned") and (
                    needle in str(item.get("topic", ""))
                    or needle in str(item.get("detail", ""))
                ):
                    item["status"] = "resolved"
                    changed += 1
            if changed:
                self._save_open_loops_unlocked(loops)
            return {"ok": changed > 0, "resolved": changed}

    def get_active_open_loops(
        self, *, today: str | None = None, limit: int = 3
    ) -> list[dict[str, Any]]:
        """Return currently active open loops within [window_start, window_end]; auto-archive expired."""
        today_s = (today or "").strip() or _now_local().strftime("%Y-%m-%d")
        with self._lock:
            loops = self._load_open_loops_unlocked()
            dirty = False
            active: list[dict[str, Any]] = []
            for item in loops:
                if item.get("status") != "open":
                    continue
                end_s = str(item.get("window_end") or "")
                start_s = str(item.get("window_start") or "")
                if end_s and today_s > end_s:
                    item["status"] = "expired"
                    dirty = True
                    continue
                if start_s and today_s < start_s:
                    continue
                active.append(dict(item))
            if dirty:
                self._save_open_loops_unlocked(loops)
            return active[-limit:]

    def mark_loops_mentioned_in_reply(self, reply_text: str) -> int:
        """Auto-transition an open loop to 'mentioned' once assistant naturally brings it up."""
        text = (reply_text or "").strip()
        if not text:
            return 0
        with self._lock:
            loops = self._load_open_loops_unlocked()
            changed = 0
            for item in loops:
                if item.get("status") != "open":
                    continue
                topic = str(item.get("topic") or "").strip()
                if len(topic) >= 2 and topic in text:
                    item["status"] = "mentioned"
                    changed += 1
            if changed:
                self._save_open_loops_unlocked(loops)
            return changed

    # ---- Layer 3 (Alma): Idioculture & Interaction Strategy (idioculture.md) ----

    def read_idioculture(self) -> str:
        with self._lock:
            if not self.idioculture_path.exists():
                return ""
            lines = [
                line.rstrip()
                for line in self.idioculture_path.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            ]
            return "\n".join(lines).strip()

    def add_idioculture(self, note: str) -> dict[str, Any]:
        """Persist a short shared inside joke, nickname, or interaction preference."""
        clean = _BULLET_PREFIX_RE.sub("", (note or "").strip()).replace("\n", " ").strip()
        if not clean:
            return {"ok": False, "error": "内容为空"}
        entry = f"- {clean[:100]}"
        with self._lock:
            existing = [
                line.strip()
                for line in self.idioculture_path.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            ] if self.idioculture_path.exists() else []
            for old in existing:
                if clean == _BULLET_PREFIX_RE.sub("", old).strip() or (
                    len(clean) >= 6 and clean in old
                ):
                    return {"ok": True, "status": "already_exists", "entry": old}
            candidate = existing + [entry]
            # Auto-trim oldest entries if exceeding bounded cap
            while len(candidate) > 1 and sum(len(b) + 1 for b in candidate) > self.max_idioculture_chars:
                candidate.pop(0)
            header = "# 相处默契与共同梗（自动维护，也可随时手动编辑）\n"
            tmp = self.idioculture_path.with_suffix(".md.tmp")
            tmp.write_text(header + "\n".join(candidate) + "\n", encoding="utf-8")
            os.replace(tmp, self.idioculture_path)
            logger.info(f"[Memory] Added idioculture note: {entry}")
            return {"ok": True, "status": "added", "entry": entry}

    # ---- Layer 4 (Anthropology): Pull-Triggered Shared Third Object Observations ----

    def get_ambient_observations(
        self,
        atmosphere: dict[str, Any] | None = None,
        *,
        today: str | None = None,
        consume: bool = True,
    ) -> list[str]:
        """Compute 0-1 gentle, pull-triggered living-space/plant observations (never unprompted push)."""
        today_s = (today or "").strip() or _now_local().strftime("%Y-%m-%d")
        obs: list[str] = []
        atmo = atmosphere or {}
        hum = atmo.get("humidity_pct")
        if isinstance(hum, (int, float)) and hum >= 80.0:
            key = (today_s, "high_humidity")
            if key not in self._daily_obs_shown:
                obs.append(f"客厅此刻湿度偏高（{hum:.0f}%，广州天气偏潮，绿植盆土干得慢）")
                if consume:
                    self._daily_obs_shown.add(key)

        # Check local calendar_cache.db for plants not watered in >= 14 days
        cal_db = self.dir / "calendar_cache.db"
        if not obs and cal_db.is_file():
            try:
                hot_text = self.read_hot_memory()
                active_loops = self.get_active_open_loops(today=today_s, limit=10)
                hold_text = hot_text + "\n" + "\n".join(
                    f"{x.get('topic', '')} {x.get('detail', '')}" for x in active_loops
                )
                conn = sqlite3.connect(str(cal_db), timeout=2.0)
                try:
                    rows = conn.execute(
                        "SELECT raw_ics FROM events WHERE raw_ics LIKE '%浇水%' LIMIT 200"
                    ).fetchall()
                finally:
                    conn.close()
                latest_by_plant: dict[str, str] = {}
                for (raw_ics,) in rows:
                    m_sum = re.search(r"SUMMARY[^:]*:([^\r\n]+)", str(raw_ics))
                    m_dt = re.search(r"DTSTART[^:]*:(\d{8})", str(raw_ics))
                    if not m_sum or not m_dt:
                        continue
                    summary = m_sum.group(1).strip()
                    plant = summary.split()[0].split("浇水")[0].strip()
                    if not plant or len(plant) > 12:
                        continue
                    dt_s = f"{m_dt.group(1)[:4]}-{m_dt.group(1)[4:6]}-{m_dt.group(1)[6:8]}"
                    if dt_s <= today_s and dt_s > latest_by_plant.get(plant, ""):
                        latest_by_plant[plant] = dt_s

                today_dt = datetime.strptime(today_s, "%Y-%m-%d")
                for plant, last_s in sorted(latest_by_plant.items(), key=lambda kv: kv[1]):
                    # Respect explicit "暂不浇水 / 换盆" notes or open loops for this plant!
                    if plant in hold_text and ("暂不浇水" in hold_text or "换盆" in hold_text):
                        continue
                    days_ago = (today_dt - datetime.strptime(last_s, "%Y-%m-%d")).days
                    if 14 <= days_ago <= 45:
                        key = (today_s, f"plant:{plant}")
                        if key not in self._daily_obs_shown:
                            obs.append(f"家里那盆{plant}距离上次浇水已经过去 {days_ago} 天了")
                            if consume:
                                self._daily_obs_shown.add(key)
                            break
            except Exception as exc:
                logger.debug(f"[Memory] Ambient plant observation skipped: {exc}")

        return obs[:1]

    def build_background_notes(
        self, atmosphere: dict[str, Any] | None = None
    ) -> str:
        """Assemble bounded Alma four-layer snapshot for frozen session system prompt."""
        sections: list[str] = []
        hot = self.read_hot_memory()
        if hot:
            sections.append(hot)
        idio = self.read_idioculture()
        if idio:
            sections.append("【相处默契与共同梗】\n" + idio)
        loops = self.get_active_open_loops(limit=3)
        if loops:
            loop_lines = "\n".join(
                f"- {it['topic']}：{it['detail']}（时间窗 {it['window_start']}~{it['window_end']}，仅在聊天自然相关时顺口带一句，切勿生硬播报）"
                for it in loops
            )
            sections.append("【心里顺手惦记的小事】\n" + loop_lines)
        obs = self.get_ambient_observations(atmosphere, consume=True)
        if obs:
            sections.append(
                "【当下生活微观察（仅在话题自然顺路时随口提，不强行插播）】\n"
                + "\n".join(f"- {o}" for o in obs)
            )
        return "\n\n".join(sections).strip()

    # ---- Layer 2: Full Transcript Log + SQLite FTS5 (< 5ms) ----

    def log_turn(
        self,
        session_id: str,
        user_text: str,
        assistant_text: str,
        ts: str | None = None,
    ) -> None:
        """Persist one completed dialogue turn into SQLite + FTS5 shadow index."""
        u = (user_text or "").strip()
        a = (assistant_text or "").strip()
        if not u or not a:
            return
        stamp = (ts or "").strip() or _now_local().strftime("%Y-%m-%d %H:%M")
        indexed = tokenize_for_fts(f"{u} {a}")
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    "INSERT INTO turns (session_id, ts, user_text, assistant_text) VALUES (?, ?, ?, ?)",
                    (session_id or "default", stamp, u, a),
                )
                turn_id = cur.lastrowid
                conn.execute(
                    "INSERT INTO turns_fts (turn_id, search_text) VALUES (?, ?)",
                    (turn_id, indexed),
                )
                conn.commit()
            finally:
                conn.close()

    def get_recent_turns(
        self,
        within_minutes: int = 15,
        limit: int = 4,
        now: datetime | None = None,
    ) -> list[dict[str, str]]:
        """Return recent dialogue turns within `within_minutes` in chronological order."""
        if within_minutes <= 0 or limit <= 0:
            return []
        ref_now = now if now is not None else _now_local()
        cutoff = (ref_now - timedelta(minutes=int(within_minutes))).strftime("%Y-%m-%d %H:%M")
        lim = max(1, min(20, int(limit)))
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT ts, user_text, assistant_text
                    FROM turns
                    WHERE ts >= ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (cutoff, lim),
                ).fetchall()
            finally:
                conn.close()
        rows.reverse()
        return [
            {"ts": str(ts), "user": str(u), "assistant": str(a)}
            for ts, u, a in rows
        ]

    def search_history(self, query: str, limit: int = 5) -> list[dict[str, str]]:
        """Search past conversation transcripts via SQLite FTS5 BM25 (< 5 ms)."""
        fts_q = build_fts_query(query)
        if not fts_q:
            return []
        limit = max(1, min(10, int(limit)))
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT t.ts, t.user_text, t.assistant_text
                    FROM turns_fts f
                    JOIN turns t ON t.id = f.turn_id
                    WHERE turns_fts MATCH ?
                    ORDER BY bm25(turns_fts), t.id DESC
                    LIMIT ?
                    """,
                    (fts_q, limit),
                ).fetchall()
            finally:
                conn.close()
        return [
            {"ts": str(ts), "user": str(u), "assistant": str(a)}
            for ts, u, a in rows
        ]

    def recall(self, query: str, limit: int = 5) -> dict[str, Any]:
        """Combined recall across curated hot memory + SQLite FTS5 history."""
        q = (query or "").strip()
        if not q:
            return {"ok": False, "error": "查询关键词为空"}
        hot_hits = []
        q_tokens = [t.strip('"') for t in build_fts_query(q).split(" OR ") if t.strip('"')]
        for bullet in self._read_bullets():
            if q in bullet or any(tok in bullet for tok in q_tokens):
                hot_hits.append(bullet)
        history_hits = self.search_history(q, limit=limit)
        return {
            "ok": True,
            "hot_memory": hot_hits[:5],
            "past_conversations": history_hits,
        }


_STORE: LocalMemoryStore | None = None
_STORE_LOCK = threading.Lock()


def get_memory_store() -> LocalMemoryStore:
    """Return process-wide singleton LocalMemoryStore (re-created if MEMORY_DIR changes)."""
    global _STORE
    target_dir = Path(
        os.environ.get("MEMORY_DIR", DEFAULT_MEMORY_DIR).strip() or DEFAULT_MEMORY_DIR
    )
    with _STORE_LOCK:
        if _STORE is None or _STORE.dir != target_dir:
            _STORE = LocalMemoryStore(memory_dir=target_dir)
        return _STORE


def reset_memory_store() -> None:
    """Reset cached singleton (for tests)."""
    global _STORE
    with _STORE_LOCK:
        _STORE = None
