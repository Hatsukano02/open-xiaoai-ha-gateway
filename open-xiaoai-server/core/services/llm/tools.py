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
            "description": "通过本地 Home Assistant 查询家里各房间（客厅/卧室）的真实设备与温湿度、精准控制单个或多个设备，或在用户在米家 App 新增/删除/改名设备后重新同步米家设备列表。控制前如不确定 entity_id，先调 get_states 查看，再用 call_service 传入 entity_id 或 entity_ids 批量执行。",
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
        # Use HA template API so every entity includes its Area (客厅 / 卧室)
        # and filter out internal Xiaomi plug/light sub-setting switches.
        tpl = (
            "{% for s in states if s.domain in ['light','switch','climate','fan','cover','sensor'] %}"
            "{{ area_name(s.entity_id) or '其他' }}||{{ s.name }}||{{ s.entity_id }}||{{ s.state }}"
            "||{{ s.attributes.get('device_class','') }}||{{ s.attributes.get('unit_of_measurement','') }}"
            "||{{ s.attributes.get('temperature','') }}\n"
            "{% endfor %}"
        )
        try:
            timeout = aiohttp.ClientTimeout(total=5)
            async with session.post(
                f"{HAManager._base_url}/api/template",
                json={"template": tpl},
                headers=headers,
                timeout=timeout,
            ) as resp:
                if resp.status != 200:
                    return json.dumps({"ok": False, "error": f"HA HTTP {resp.status}"}, ensure_ascii=False)
                raw_lines = (await resp.text()).splitlines()
            summary = []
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
            for line in raw_lines:
                parts = line.split("||")
                if len(parts) < 7:
                    continue
                area, name, eid, state, dc, unit, set_temp = [p.strip() for p in parts[:7]]
                if not eid:
                    continue
                # Skip Xiaomi advanced sub-settings marked with '*' or noisy suffix
                if " * " in name or any(nf in eid for nf in noisy_eids):
                    continue
                if eid.startswith("sensor."):
                    if dc not in ("temperature", "humidity") or "开关次数" in name:
                        continue
                extra = f" (设定{set_temp}°C)" if eid.startswith("climate.") and set_temp else ""
                summary.append(f"[{area}] {name} ({eid}): {state}{unit}{extra}")
                if len(summary) >= 35:
                    break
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
        payload["entity_id"] = target_ids if len(target_ids) > 1 else target_ids[0]
        url = f"{HAManager._base_url}/api/services/{domain}/{service}"
        try:
            timeout = aiohttp.ClientTimeout(total=8)
            async with session.post(url, json=payload, headers=headers, timeout=timeout) as resp:
                ok = 200 <= resp.status < 300
                logger.info(f"[Tools] home_control(call_service {domain}.{service} {target_ids}) -> HTTP {resp.status}")
                return json.dumps({"ok": ok, "status": resp.status, "entity_ids": target_ids}, ensure_ascii=False)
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
    return json.dumps({"error": f"未知工具：{name}"}, ensure_ascii=False)
