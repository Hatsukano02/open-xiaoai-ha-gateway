"""Lightweight real-time tools (weather & web search) for OCGClient.

Zero API keys required and no extra pip dependencies (uses aiohttp + stdlib XML/JSON):
- ``get_weather``: Open-Meteo live weather & 3-day forecast (with instant local presets
  for Guangzhou Tianhe / Bio-Island plus Open-Meteo geocoding for any city).
- ``web_search``: Exa MCP live web search (~0.9s) with Bing CN RSS XML fallback.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from typing import Any

import aiohttp

from core.utils.logger import logger

_WMO_ZH: dict[int, str] = {
    0: "晴",
    1: "大部晴朗",
    2: "多云",
    3: "阴",
    45: "有雾",
    48: "冻雾",
    51: "毛毛雨",
    53: "小毛毛雨",
    55: "浓毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    80: "小阵雨",
    81: "阵雨",
    82: "强阵雨",
    95: "雷阵雨",
    96: "雷阵雨伴小冰雹",
    99: "强雷阵雨伴冰雹",
}

_PRESET_COORDS: list[tuple[tuple[str, ...], str, float, float]] = [
    (("生物岛", "官洲"), "广州国际生物岛", 23.066, 113.368),
    (("天河", "车陂"), "广州天河", 23.124, 113.361),
    (("广州",), "广州", 23.129, 113.264),
    (("深圳",), "深圳", 22.543, 114.058),
    (("北京",), "北京", 39.904, 116.407),
    (("上海",), "上海", 31.230, 121.474),
    (("杭州",), "杭州", 30.274, 120.155),
    (("香港",), "香港", 22.319, 114.169),
]

LIVE_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询指定城市或区域的实时天气、体感温度、湿度和未来3天预报（降雨概率、最高最低温）。查广州家里或上班地天气时请传“广州天河”或“广州生物岛”。",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "城市或区名，例如 广州天河、广州生物岛、北京",
                    }
                },
                "required": ["location"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "联网搜索最新信息、新闻、价格、地铁班次、门店、百科事实或任何不确定/有时效性的问题。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "简洁明确的中文或英文搜索关键词",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "speaker_control",
            "description": "直接控制当前音箱硬件的音量（调大、调小、设到指定百分比0-100）、静音、暂停或继续播放。当用户说声音太小、太大、听不清、提高音量、调到某百分比、静音或停一下时，必须调用此工具实际执行。",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "volume_up",
                            "volume_down",
                            "volume_set",
                            "mute",
                            "pause",
                            "resume",
                        ],
                        "description": "音箱控制动作",
                    },
                    "value": {
                        "type": "integer",
                        "description": "可选数值：volume_set 时为目标音量 0-100；volume_up/down 时为步进（默认 15）",
                    },
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "home_control",
            "description": "通过本地 Home Assistant 查询家里各房间（客厅/卧室）的真实设备与温湿度、精准控制单个或多个设备，或在用户在米家 App 新增/删除/改名设备后重新同步米家设备列表。当 <home_devices> 已有目标 entity_id 时直接调 call_service；同时控制多盏灯或多项设备时务必在同一轮并发发出全部 call_service 调用，并可把简短自然的口头答应直接写在当轮正文中同步执行。",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["get_states", "call_service", "command", "sync_devices"],
                        "description": "get_states=查全屋设备及温湿度（带客厅/卧室房间标签）；call_service=精准控制单个或多个实体；command=发中文指令给 HA 本地意图；sync_devices=从米家云增量同步最新设备列表（用户增删改米家设备或灯组后使用）",
                    },
                    "command": {
                        "type": "string",
                        "description": "action=command 时的中文指令，如：打开卧室灯组",
                    },
                    "domain": {
                        "type": "string",
                        "description": "action=call_service 时的域，如 light、switch、climate",
                    },
                    "service": {
                        "type": "string",
                        "description": "action=call_service 时的服务，如 turn_on、turn_off、set_temperature、set_hvac_mode",
                    },
                    "entity_id": {
                        "type": "string",
                        "description": "单个目标实体 ID（来自 get_states）",
                    },
                    "entity_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "批量控制多个同域实体时的实体 ID 列表（如一次关闭客厅全部 3 个补光灯/植物灯开关）",
                    },
                    "service_data": {
                        "type": "object",
                        "description": "可选附加参数，如 {\"temperature\": 26, \"hvac_mode\": \"cool\"}",
                    },
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recall_memory",
            "description": "检索本地历史对话记录与长期记忆（毫秒级 SQLite FTS5 检索）。仅当用户提起过去聊过的事、旧习惯、之前提到的人/物/地点或需要回忆历史细节时调用；平时日常闲聊无需调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "简洁核心的中文或英文回忆关键词，如 键盘、出差、感冒、猫",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "返回条数上限（默认 5）",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calendar_control",
            "description": "查询与管理个人日历日程（覆盖企业微信工作会议 + Apple iCloud「个人」「工作」「大麦」「携程」等全部日历，自动同步到 Mac 与 iPhone）。注意：1) 查「上次/之前/最近做过什么」（如绿植浇水、泡水、某次活动）时，优先传 start_date 为30天前、end_date 为今天且不传或用最宽泛的 query（避免漏掉「泡水」等不同措辞），或直接只传 query 不传 start_date（会自动搜前后 90 天并保留最新 40 条）；2) 企业微信日历严格只读；3) Apple iCloud 日历支持新增、修改、删除，默认写入「个人」日历。",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "list_events",
                            "list_calendars",
                            "create_event",
                            "update_event",
                            "delete_event",
                        ],
                        "description": "list_events=查询指定日期范围的日程；list_calendars=查看已接入日历列表；create_event=在 iCloud 新增日程；update_event=修改 iCloud 已有日程；delete_event=删除 iCloud 已有日程",
                    },
                    "start_date": {
                        "type": "string",
                        "description": "list_events 开始日期，如 today、tomorrow、2026-12-01；按 query 查历史或过去记录时请留空（自动搜前后90天）或传过去日期",
                    },
                    "end_date": {
                        "type": "string",
                        "description": "list_events 结束日期（可选，默认与 start_date 同一天），如 2026-12-20",
                    },
                    "calendar_name": {
                        "type": "string",
                        "description": "可选日历名过滤或写入目标，如 个人、工作、大麦、企微（create_event 默认写 个人）",
                    },
                    "query": {
                        "type": "string",
                        "description": "按关键词搜索日程（list_events 过滤，或 update_event / delete_event 定位目标日程）",
                    },
                    "uid": {
                        "type": "string",
                        "description": "精确日程 UID（来自 list_events 返回值，update_event / delete_event 优先传入）",
                    },
                    "date": {
                        "type": "string",
                        "description": "update_event / delete_event 辅助定位原日程日期，如 2026-12-15",
                    },
                    "summary": {
                        "type": "string",
                        "description": "create_event 的日程标题，或 update_event 的新标题",
                    },
                    "start_time": {
                        "type": "string",
                        "description": "create_event 开始时间或 update_event 新开始时间，格式 YYYY-MM-DD HH:MM（全天日程可传 YYYY-MM-DD）",
                    },
                    "end_time": {
                        "type": "string",
                        "description": "可选结束时间 YYYY-MM-DD HH:MM（create_event 不传默认 1 小时）",
                    },
                    "all_day": {
                        "type": "boolean",
                        "description": "是否全天日程（create_event 可选）",
                    },
                    "location": {
                        "type": "string",
                        "description": "可选地点",
                    },
                    "description": {
                        "type": "string",
                        "description": "可选备注",
                    },
                },
                "required": ["action"],
            },
        },
    },
]


def _wmo_to_zh(code: Any) -> str:
    try:
        return _WMO_ZH.get(int(code), f"天气码{code}")
    except (TypeError, ValueError):
        return "未知"


def _match_preset_coords(location: str) -> tuple[str, float, float] | None:
    loc = (location or "").strip()
    if not loc:
        return ("广州天河", 23.124, 113.361)
    for keywords, label, lat, lon in _PRESET_COORDS:
        if any(kw in loc for kw in keywords):
            return (label, lat, lon)
    return None


async def _geocode_city(
    session: aiohttp.ClientSession, location: str
) -> tuple[str, float, float] | None:
    preset = _match_preset_coords(location)
    if preset is not None:
        return preset
    url = (
        "https://geocoding-api.open-meteo.com/v1/search?"
        + urllib.parse.urlencode({"name": location, "count": 1, "language": "zh"})
    )
    timeout = aiohttp.ClientTimeout(total=5)
    async with session.get(url, timeout=timeout) as resp:
        if resp.status != 200:
            return None
        data = await resp.json()
    results = data.get("results") or []
    if not results:
        return None
    top = results[0]
    name = top.get("name") or location
    return (str(name), float(top["latitude"]), float(top["longitude"]))


async def fetch_weather(session: aiohttp.ClientSession, location: str = "广州天河") -> str:
    """Query Open-Meteo live weather & 3-day forecast as compact JSON string."""
    started = time.monotonic()
    try:
        resolved = await _geocode_city(session, location)
        if resolved is None:
            return json.dumps({"error": f"未找到地点：{location}"}, ensure_ascii=False)
        label, lat, lon = resolved
        params = urllib.parse.urlencode(
            {
                "latitude": f"{lat:.4f}",
                "longitude": f"{lon:.4f}",
                "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "timezone": "Asia/Shanghai",
                "forecast_days": 3,
            }
        )
        url = f"https://api.open-meteo.com/v1/forecast?{params}"
        timeout = aiohttp.ClientTimeout(total=6)
        async with session.get(url, timeout=timeout) as resp:
            if resp.status != 200:
                return json.dumps(
                    {"error": f"天气接口返回 HTTP {resp.status}"}, ensure_ascii=False
                )
            data = await resp.json()
        cur = data.get("current") or {}
        daily = data.get("daily") or {}
        dates = daily.get("time") or []
        maxs = daily.get("temperature_2m_max") or []
        mins = daily.get("temperature_2m_min") or []
        rains = daily.get("precipitation_probability_max") or []
        codes = daily.get("weather_code") or []
        forecast = []
        for i in range(min(3, len(dates))):
            forecast.append(
                {
                    "date": dates[i],
                    "weather": _wmo_to_zh(codes[i] if i < len(codes) else None),
                    "min_c": mins[i] if i < len(mins) else None,
                    "max_c": maxs[i] if i < len(maxs) else None,
                    "rain_prob_pct": rains[i] if i < len(rains) else None,
                }
            )
        result = {
            "location": label,
            "current": {
                "weather": _wmo_to_zh(cur.get("weather_code")),
                "temp_c": cur.get("temperature_2m"),
                "feels_like_c": cur.get("apparent_temperature"),
                "humidity_pct": cur.get("relative_humidity_2m"),
                "wind_kmh": cur.get("wind_speed_10m"),
            },
            "forecast": forecast,
        }
        elapsed_ms = int((time.monotonic() - started) * 1000)
        logger.info(f"[Tools] get_weather({label}) ok in {elapsed_ms}ms")
        return json.dumps(result, ensure_ascii=False)
    except Exception as exc:
        logger.warning(f"[Tools] get_weather failed: {type(exc).__name__}: {exc}")
        return json.dumps({"error": f"天气查询失败：{exc}"}, ensure_ascii=False)


def _parse_exa_sse_text(raw: str) -> str:
    """Extract clean text content from Exa MCP SSE or JSON response."""
    chunks: list[str] = []
    for line in raw.splitlines():
        line = line.strip()
        if line.startswith("data:"):
            line = line[5:].strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        content = (obj.get("result") or {}).get("content") or []
        for item in content:
            if isinstance(item, dict) and item.get("text"):
                chunks.append(str(item["text"]))
    return "\n".join(chunks).strip()


async def _search_exa_mcp(
    session: aiohttp.ClientSession, query: str, num_results: int = 3
) -> str | None:
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "web_search_exa",
            "arguments": {"query": query, "numResults": num_results},
        },
    }
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    timeout = aiohttp.ClientTimeout(total=6)
    async with session.post(
        "https://mcp.exa.ai/mcp", json=payload, headers=headers, timeout=timeout
    ) as resp:
        if resp.status != 200:
            return None
        raw = await resp.text()
    text = _parse_exa_sse_text(raw)
    if not text:
        return None
    # Keep concise highlights for fast follow-up LLM turn
    compact = re.sub(r"\n{3,}", "\n\n", text)
    return compact[:1400]


async def _search_bing_rss(
    session: aiohttp.ClientSession, query: str, num_results: int = 4
) -> str | None:
    url = "https://cn.bing.com/search?" + urllib.parse.urlencode(
        {"q": query, "format": "rss"}
    )
    headers = {"User-Agent": "Mozilla/5.0"}
    timeout = aiohttp.ClientTimeout(total=6)
    async with session.get(url, headers=headers, timeout=timeout) as resp:
        if resp.status != 200:
            return None
        raw = await resp.text()
    root = ET.fromstring(raw)
    items = []
    for item in root.findall(".//item")[:num_results]:
        title = (item.findtext("title") or "").strip()
        desc = (item.findtext("description") or "").strip()
        if title or desc:
            items.append(f"- {title}: {desc}")
    return "\n".join(items)[:1400] if items else None


async def fetch_web_search(session: aiohttp.ClientSession, query: str) -> str:
    """Run live web search (Exa MCP primary, Bing CN RSS fallback)."""
    q = (query or "").strip()
    if not q:
        return json.dumps({"error": "搜索关键词为空"}, ensure_ascii=False)
    started = time.monotonic()
    for provider, fn in (("exa", _search_exa_mcp), ("bing_rss", _search_bing_rss)):
        try:
            res = await fn(session, q)
            if res:
                elapsed_ms = int((time.monotonic() - started) * 1000)
                logger.info(
                    f"[Tools] web_search({q[:30]}) via {provider} ok in {elapsed_ms}ms ({len(res)} chars)"
                )
                return res
        except Exception as exc:
            logger.debug(f"[Tools] {provider} search failed: {type(exc).__name__}: {exc}")
    return json.dumps({"error": "联网搜索暂时不可用，请稍后再试"}, ensure_ascii=False)


async def _run_speaker_control(args: dict[str, Any]) -> str:
    from core.ref import get_speaker

    speaker = get_speaker()
    if not speaker:
        return json.dumps({"ok": False, "error": "音箱未连接"}, ensure_ascii=False)
    action = str(args.get("action") or "").strip().lower()
    raw_val = args.get("value")
    try:
        val = int(raw_val) if raw_val is not None else None
    except (TypeError, ValueError):
        val = None

    try:
        if action == "volume_up":
            delta = max(5, min(30, val if val is not None else 15))
            await speaker.adjust_volume(delta)
            logger.info(f"[Tools] speaker_control(volume_up, +{delta})")
            return json.dumps({"ok": True, "action": "volume_up", "delta": delta}, ensure_ascii=False)
        if action == "volume_down":
            delta = max(5, min(30, abs(val) if val is not None else 15))
            await speaker.adjust_volume(-delta)
            logger.info(f"[Tools] speaker_control(volume_down, -{delta})")
            return json.dumps({"ok": True, "action": "volume_down", "delta": -delta}, ensure_ascii=False)
        if action == "volume_set":
            target = max(0, min(100, val if val is not None else 60))
            await speaker.set_volume(target)
            logger.info(f"[Tools] speaker_control(volume_set, {target})")
            return json.dumps({"ok": True, "action": "volume_set", "volume": target}, ensure_ascii=False)
        if action == "mute":
            await speaker.set_volume(0)
            return json.dumps({"ok": True, "action": "mute"}, ensure_ascii=False)
        if action == "pause":
            await speaker.stop_device_audio()
            return json.dumps({"ok": True, "action": "pause"}, ensure_ascii=False)
        if action == "resume":
            await speaker.set_playing(True)
            return json.dumps({"ok": True, "action": "resume"}, ensure_ascii=False)
        return json.dumps({"ok": False, "error": f"不支持的音箱动作：{action}"}, ensure_ascii=False)
    except Exception as exc:
        logger.warning(f"[Tools] speaker_control failed: {exc}")
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)


_HA_DIR_CACHE: dict[str, Any] = {
    "text": "",
    "kelvin_bounds": {},
    "atmosphere": {},
    "ts": 0.0,
}


def _compute_room_atmosphere(
    parsed: list[tuple[str, str, str, str, str, str, str, str, str, str, str]],
) -> dict[str, Any]:
    """Build a compact anthropological room-atmosphere snapshot from HA entities."""
    from datetime import datetime, timedelta, timezone
    import os

    try:
        from zoneinfo import ZoneInfo

        tz_name = os.environ.get("TZ", "Asia/Shanghai").strip() or "Asia/Shanghai"
        now = datetime.now(ZoneInfo(tz_name))
    except Exception:
        now = datetime.now(timezone(timedelta(hours=8)))

    bedroom_on: list[str] = []
    bedroom_total = 0
    living_on: list[str] = []
    living_total = 0
    temp_c: float | None = None
    humidity_pct: float | None = None

    for area, name, eid, state, dc, unit, *_rest in parsed:
        st = state.lower()
        if eid.startswith("light."):
            if "卧室" in area:
                bedroom_total += 1
                if st == "on":
                    bedroom_on.append(name)
            elif "客厅" in area:
                living_total += 1
                if st == "on":
                    living_on.append(name)
        elif eid.startswith("sensor."):
            try:
                val = float(state)
            except (TypeError, ValueError):
                continue
            if dc == "temperature" and temp_c is None:
                temp_c = val
            elif dc == "humidity" and humidity_pct is None:
                humidity_pct = val

    hour = now.hour
    is_late_night = hour >= 23 or hour < 6
    is_quiet_night = (hour < 6 and len(bedroom_on) == 0) or (
        hour >= 23 and bedroom_total > 0 and len(bedroom_on) == 0
    )

    parts: list[str] = []
    if is_quiet_night:
        parts.append("深夜入睡静音期（卧室灯已全关）")
    elif is_late_night:
        parts.append(f"深夜时段（卧室亮着：{'、'.join(bedroom_on) or '无'}）")
    elif 6 <= hour < 11:
        parts.append("早晨时段")
    elif 11 <= hour < 14:
        parts.append("午间时段")
    elif 14 <= hour < 18:
        parts.append("下午时段")
    else:
        parts.append("傍晚居家时段")

    if living_total > 0:
        if living_on:
            parts.append(f"客厅亮着 {len(living_on)} 盏灯")
        else:
            parts.append("客厅灯全关")

    if temp_c is not None and humidity_pct is not None:
        hum_note = "（广州偏潮湿）" if humidity_pct >= 80.0 else ""
        parts.append(f"室内 {temp_c:.1f}°C / 湿度 {humidity_pct:.0f}%{hum_note}")
    elif temp_c is not None:
        parts.append(f"室内 {temp_c:.1f}°C")

    return {
        "hour": hour,
        "is_late_night": is_late_night,
        "is_quiet_night": is_quiet_night,
        "bedroom_lights_on": len(bedroom_on),
        "living_lights_on": len(living_on),
        "temp_c": temp_c,
        "humidity_pct": humidity_pct,
        "summary": "，".join(parts),
    }


async def _fetch_clean_ha_entities(
    session: aiohttp.ClientSession,
) -> tuple[list[str], list[str], dict[str, tuple[int, int]]]:
    """Fetch clean area-labeled HA devices (full state lines + compact static directory + kelvin bounds)."""
    from core.ha import HAManager

    headers = {
        "Authorization": f"Bearer {HAManager._token}",
        "Content-Type": "application/json",
    }
    tpl = (
        "{% for s in states if s.domain in ['light','switch','climate','fan','cover','sensor'] %}"
        "{{ area_name(s.entity_id) or '其他' }}||{{ s.name }}||{{ s.entity_id }}||{{ s.state }}"
        "||{{ s.attributes.get('device_class','') }}||{{ s.attributes.get('unit_of_measurement','') }}"
        "||{{ s.attributes.get('temperature','') }}"
        "||{{ s.attributes.get('min_color_temp_kelvin','') }}"
        "||{{ s.attributes.get('max_color_temp_kelvin','') }}"
        "||{{ s.attributes.get('min_temp','') }}"
        "||{{ s.attributes.get('max_temp','') }}\n"
        "{% endfor %}"
    )
    timeout = aiohttp.ClientTimeout(total=5)
    async with session.post(
        f"{HAManager._base_url}/api/template",
        json={"template": tpl},
        headers=headers,
        timeout=timeout,
    ) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HA HTTP {resp.status}")
        raw_lines = (await resp.text()).splitlines()

    noisy_eids = (
        "indicator_light",
        "physical_controls_locked",
        "flex_switch",
        "power_on_state",
        "turn_on_state",
        "custom_sleep_aid",
        "custom_weak_up",
        "sleep_mode",
        "no_disturb",
        "_oh2p_mute",
        "delay_on",
        "delay_off",
        "_mode_p_",
        "_status_p_",
        "_period_p_",
    )
    parsed: list[tuple[str, str, str, str, str, str, str, str, str, str, str]] = []
    light_prefixes: set[str] = set()
    for line in raw_lines:
        parts = line.split("||")
        if len(parts) < 11:
            continue
        row = tuple(p.strip() for p in parts[:11])
        area, name, eid, state, dc, unit, set_temp, min_k, max_k, min_t, max_t = row
        if not eid or " * " in name or any(nf in eid for nf in noisy_eids):
            continue
        if eid.startswith("sensor."):
            if dc not in ("temperature", "humidity") or "开关次数" in name:
                continue
        if eid.startswith("light."):
            base_name = name.split()[0] if name else ""
            if base_name:
                light_prefixes.add(base_name)
        parsed.append(row)

    state_lines: list[str] = []
    dir_lines: list[str] = []
    kelvin_bounds: dict[str, tuple[int, int]] = {}
    for area, name, eid, state, dc, unit, set_temp, min_k, max_k, min_t, max_t in parsed:
        # Skip hidden underlying smart-plug switch if wrapped as a light.* entity
        if eid.startswith("switch.") and eid.endswith("_on_p_2_1"):
            base_name = name.split()[0] if name else ""
            if base_name in light_prefixes:
                continue
        cap_parts: list[str] = []
        if eid.startswith("light.") and min_k.isdigit() and max_k.isdigit():
            kelvin_bounds[eid] = (int(min_k), int(max_k))
            cap_parts.append(f"色温{min_k}-{max_k}K")
        if eid.startswith("climate.") and min_t and max_t:
            cap_parts.append(f"温度{min_t}-{max_t}°C")
        cap_str = f" [{'/'.join(cap_parts)}]" if cap_parts else ""
        extra = f" (设定{set_temp}°C)" if eid.startswith("climate.") and set_temp else ""
        state_lines.append(f"[{area}] {name} ({eid}){cap_str}: {state}{unit}{extra}")
        if not eid.startswith("sensor."):
            dir_lines.append(f"[{area}] {name}: {eid}{cap_str}")
        if len(state_lines) >= 35:
            break

    _HA_DIR_CACHE["text"] = "\n".join(dir_lines)
    _HA_DIR_CACHE["kelvin_bounds"] = kelvin_bounds
    _HA_DIR_CACHE["atmosphere"] = _compute_room_atmosphere(parsed)
    _HA_DIR_CACHE["ts"] = time.monotonic()
    return state_lines, dir_lines, kelvin_bounds


async def get_cached_home_directory(
    session: aiohttp.ClientSession, *, ttl_seconds: float = 300.0
) -> str:
    """Return cached compact HA controllable-device directory (0ms when warm)."""
    from core.ha import HAManager

    if not HAManager._has_real_ha_token():
        return ""
    now = time.monotonic()
    if _HA_DIR_CACHE["text"] and (now - _HA_DIR_CACHE["ts"]) < ttl_seconds:
        return str(_HA_DIR_CACHE["text"])
    try:
        _, _, _ = await _fetch_clean_ha_entities(session)
        return str(_HA_DIR_CACHE["text"])
    except Exception as exc:
        logger.debug(f"[Tools] Failed to refresh HA home directory: {exc}")
        return str(_HA_DIR_CACHE["text"])


async def get_room_atmosphere(
    session: aiohttp.ClientSession, *, ttl_seconds: float = 45.0
) -> dict[str, Any]:
    """Return cached room atmosphere snapshot (lights + indoor temp/humidity + quiet-night flag)."""
    from core.ha import HAManager

    if not HAManager._has_real_ha_token():
        return {}
    now = time.monotonic()
    if _HA_DIR_CACHE.get("atmosphere") and (now - _HA_DIR_CACHE["ts"]) < ttl_seconds:
        return dict(_HA_DIR_CACHE["atmosphere"])
    try:
        await _fetch_clean_ha_entities(session)
        return dict(_HA_DIR_CACHE.get("atmosphere") or {})
    except Exception as exc:
        logger.debug(f"[Tools] Failed to refresh room atmosphere: {exc}")
        return dict(_HA_DIR_CACHE.get("atmosphere") or {})


def get_cached_room_atmosphere_sync() -> dict[str, Any]:
    """Zero-latency non-blocking read of the most recent room atmosphere snapshot."""
    return dict(_HA_DIR_CACHE.get("atmosphere") or {})


async def _run_home_control(session: aiohttp.ClientSession, args: dict[str, Any]) -> str:
    from core.ha import HAManager

    if not HAManager._has_real_ha_token():
        return json.dumps(
            {"ok": False, "error": "Home Assistant 尚未配置 HA_TOKEN，暂时无法控制或查看家电"},
            ensure_ascii=False,
        )
    action = str(args.get("action") or "get_states").strip().lower()
    headers = {
        "Authorization": f"Bearer {HAManager._token}",
        "Content-Type": "application/json",
    }
    if action == "get_states":
        try:
            summary, _, _ = await _fetch_clean_ha_entities(session)
            logger.info(f"[Tools] home_control(get_states) -> {len(summary)} clean entities")
            return json.dumps({"ok": True, "devices": summary}, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)

    if action == "sync_devices":
        try:
            timeout = aiohttp.ClientTimeout(total=15)
            async with session.get(
                f"{HAManager._base_url}/api/config/config_entries/entry",
                headers=headers,
                timeout=timeout,
            ) as resp:
                if resp.status != 200:
                    return json.dumps({"ok": False, "error": f"HA HTTP {resp.status}"}, ensure_ascii=False)
                entries = [e for e in await resp.json() if e.get("domain") == "xiaomi_home"]
            if not entries:
                return json.dumps({"ok": False, "error": "HA 中未找到已配置的 Xiaomi Home 集成"}, ensure_ascii=False)

            entry_id = entries[0]["entry_id"]
            async with session.post(
                f"{HAManager._base_url}/api/config/config_entries/options/flow",
                json={"handler": entry_id},
                headers=headers,
                timeout=timeout,
            ) as resp:
                cur = await resp.json()
            fid = cur.get("flow_id")
            if not fid:
                return json.dumps({"ok": False, "error": "无法启动 Xiaomi Home 同步流程"}, ensure_ascii=False)

            async with session.post(
                f"{HAManager._base_url}/api/config/config_entries/options/flow/{fid}",
                json={"update_devices": True},
                headers=headers,
                timeout=timeout,
            ) as resp:
                cur = await resp.json()

            for _ in range(5):
                if cur.get("type") == "create_entry":
                    break
                sid = cur.get("step_id")
                schema = cur.get("data_schema") or []
                if sid == "homes_select":
                    payload = {}
                    for field in schema:
                        fname = field.get("name")
                        if not fname:
                            continue
                        if "default" in field:
                            payload[fname] = field["default"]
                        elif fname == "devices_filter":
                            payload[fname] = False
                        elif fname == "area_name_rule":
                            payload[fname] = "room"
                    async with session.post(
                        f"{HAManager._base_url}/api/config/config_entries/options/flow/{fid}",
                        json=payload,
                        headers=headers,
                        timeout=timeout,
                    ) as resp:
                        cur = await resp.json()
                elif sid == "config_confirm":
                    async with session.post(
                        f"{HAManager._base_url}/api/config/config_entries/options/flow/{fid}",
                        json={"confirm": True},
                        headers=headers,
                        timeout=timeout,
                    ) as resp:
                        cur = await resp.json()
                else:
                    return json.dumps(
                        {"ok": False, "error": f"同步流程停留在未预期步骤：{sid}"},
                        ensure_ascii=False,
                    )

            await asyncio.sleep(2.5)
            logger.info("[Tools] home_control(sync_devices) completed")
            # Return fresh clean device list right away
            fresh = await _run_home_control(session, {"action": "get_states"})
            return fresh
        except Exception as exc:
            logger.warning(f"[Tools] sync_devices failed: {exc}")
            return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)

    if action == "call_service":
        domain = str(args.get("domain") or "").strip()
        service = str(args.get("service") or "").strip()
        raw_ids = args.get("entity_ids")
        single_id = str(args.get("entity_id") or "").strip()
        target_ids: list[str] = []
        if isinstance(raw_ids, list):
            target_ids = [str(x).strip() for x in raw_ids if str(x).strip()]
        if single_id and single_id not in target_ids:
            target_ids.append(single_id)
        if not domain or not service or not target_ids:
            return json.dumps({"ok": False, "error": "call_service 缺少 domain/service/entity_id"}, ensure_ascii=False)
        payload = dict(args.get("service_data") or {})
        if domain == "light" and service == "turn_on":
            # Normalize deprecated kelvin/mireds and clamp color_temp_kelvin into device bounds
            if "kelvin" in payload and "color_temp_kelvin" not in payload:
                payload["color_temp_kelvin"] = payload.pop("kelvin")
            if "color_temp" in payload and "color_temp_kelvin" not in payload:
                try:
                    mired = float(payload.pop("color_temp"))
                    if mired > 0:
                        payload["color_temp_kelvin"] = int(round(1_000_000.0 / mired))
                except (TypeError, ValueError):
                    pass
            if "color_temp_kelvin" in payload:
                try:
                    req_k = int(round(float(payload["color_temp_kelvin"])))
                    bounds = (_HA_DIR_CACHE.get("kelvin_bounds") or {}).get(
                        target_ids[0], (2700, 6500)
                    )
                    payload["color_temp_kelvin"] = max(bounds[0], min(bounds[1], req_k))
                except (TypeError, ValueError):
                    pass
            if "brightness_pct" in payload:
                try:
                    payload["brightness_pct"] = max(1, min(100, int(round(float(payload["brightness_pct"])))))
                except (TypeError, ValueError):
                    pass
        payload["entity_id"] = target_ids if len(target_ids) > 1 else target_ids[0]
        url = f"{HAManager._base_url}/api/services/{domain}/{service}"
        try:
            timeout = aiohttp.ClientTimeout(total=8)
            async with session.post(url, json=payload, headers=headers, timeout=timeout) as resp:
                ok = 200 <= resp.status < 300
                err_body = "" if ok else (await resp.text())[:200]
                logger.info(f"[Tools] home_control(call_service {domain}.{service} {target_ids}) -> HTTP {resp.status}")
                res_obj: dict[str, Any] = {"ok": ok, "status": resp.status, "entity_ids": target_ids}
                if err_body:
                    res_obj["error"] = err_body
                return json.dumps(res_obj, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)

    command = str(args.get("command") or "").strip()
    if not command:
        return json.dumps({"ok": False, "error": "缺少家电控制指令"}, ensure_ascii=False)
    status, body = await HAManager._request_conversation(
        command, HAManager._local_agent_id, ""
    )
    if status == 200 and isinstance(body, dict):
        speech, resp_obj = HAManager._extract_speech(body)
        resp_type = resp_obj.get("response_type") if isinstance(resp_obj, dict) else ""
        return json.dumps(
            {"ok": resp_type != "error", "response_type": resp_type, "speech": speech},
            ensure_ascii=False,
        )
    return json.dumps({"ok": False, "error": f"HA 返回 HTTP {status}"}, ensure_ascii=False)


async def execute_tool_call(
    session: aiohttp.ClientSession, name: str, raw_arguments: str
) -> str:
    """Dispatch a model tool call safely."""
    try:
        args = json.loads(raw_arguments) if raw_arguments else {}
    except Exception:
        args = {}
    if not isinstance(args, dict):
        args = {}
    if name == "get_weather":
        return await fetch_weather(session, str(args.get("location") or "广州天河"))
    if name == "web_search":
        return await fetch_web_search(session, str(args.get("query") or ""))
    if name == "speaker_control":
        return await _run_speaker_control(args)
    if name == "home_control":
        return await _run_home_control(session, args)
    if name == "recall_memory":
        from core.services.llm.memory import get_memory_store

        q = str(args.get("query") or "").strip()
        try:
            lim = int(args.get("limit") or 5)
        except (TypeError, ValueError):
            lim = 5
        res = await asyncio.to_thread(get_memory_store().recall, q, lim)
        logger.info(
            f"[Tools] recall_memory({q[:24]}) -> hot={len(res.get('hot_memory', []))}, "
            f"history={len(res.get('past_conversations', []))}"
        )
        return json.dumps(res, ensure_ascii=False)
    if name == "manage_memory":
        from core.services.llm.memory import get_memory_store

        store = get_memory_store()
        act = str(args.get("action") or "").strip().lower()
        content = str(args.get("content") or "").strip()
        old_text = str(args.get("old_text") or "").strip()
        if act == "add":
            res = await asyncio.to_thread(store.add_fact, content)
        elif act == "replace":
            res = await asyncio.to_thread(store.replace_fact, old_text, content)
        elif act == "remove":
            res = await asyncio.to_thread(store.remove_fact, old_text)
        else:
            res = {"ok": False, "error": f"不支持的记忆动作：{act}"}
        return json.dumps(res, ensure_ascii=False)
    if name == "calendar_control":
        from core.services.llm.calendar import get_calendar_manager

        mgr = get_calendar_manager()
        act = str(args.get("action") or "").strip().lower()
        if act == "list_calendars":
            res = await mgr.list_calendars(session)
        elif act == "list_events":
            res = await mgr.list_events(
                session,
                start_date=str(args.get("start_date") or ""),
                end_date=str(args.get("end_date") or ""),
                calendar_name=str(args.get("calendar_name") or ""),
                query=str(args.get("query") or ""),
            )
        elif act == "create_event":
            res = await mgr.create_event(
                session,
                summary=str(args.get("summary") or ""),
                start_time=str(args.get("start_time") or ""),
                end_time=str(args.get("end_time") or ""),
                all_day=bool(args.get("all_day") or False),
                calendar_name=str(args.get("calendar_name") or ""),
                location=str(args.get("location") or ""),
                description=str(args.get("description") or ""),
            )
        elif act == "update_event":
            res = await mgr.update_event(
                session,
                uid=str(args.get("uid") or ""),
                query=str(args.get("query") or ""),
                date_str=str(args.get("date") or ""),
                new_summary=str(args.get("summary") or ""),
                new_start=str(args.get("start_time") or ""),
                new_end=str(args.get("end_time") or ""),
                new_location=str(args.get("location") or ""),
                new_description=str(args.get("description") or ""),
            )
        elif act == "delete_event":
            res = await mgr.delete_event(
                session,
                uid=str(args.get("uid") or ""),
                query=str(args.get("query") or ""),
                date_str=str(args.get("date") or ""),
            )
        else:
            res = {"ok": False, "error": f"不支持的日历动作：{act}"}
        return json.dumps(res, ensure_ascii=False)
    return json.dumps({"error": f"未知工具：{name}"}, ensure_ascii=False)
