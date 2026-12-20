"""L0 deterministic local speaker/media router (< 10ms, zero HA/LLM round-trip).

Intercepts direct speaker-body commands (pause/stop/resume/volume/mute) right
after local ASR so they respond instantaneously and stay 100% functional offline.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from core.utils.logger import logger


@dataclass(frozen=True)
class L0Action:
    kind: str  # "pause" | "resume" | "volume_up" | "volume_down" | "volume_set" | "mute"
    reply: Optional[str] = None
    value: Optional[int] = None


_PAUSE_KEYWORDS = (
    "停一下",
    "先停",
    "停吧",
    "暂停播放",
    "暂停音乐",
    "暂停",
    "别播了",
    "别说了",
    "闭嘴",
    "安静",
    "停止播放",
)

_EXACT_PAUSE_WORDS = frozenset({"停", "好了", "打住", "算了"})

_RESUME_KEYWORDS = (
    "继续播放",
    "恢复播放",
    "接着播",
    "继续放歌",
)

_VOLUME_UP_KEYWORDS = (
    "声音大一点",
    "声音大点",
    "大点声",
    "大声一点",
    "调大音量",
    "音量调大",
    "音量加",
    "加大音量",
    "提高音量",
    "声音提高",
    "提高一点音量",
    "声音太小",
)

_VOLUME_DOWN_KEYWORDS = (
    "声音小一点",
    "声音小点",
    "小点声",
    "小声一点",
    "调小音量",
    "音量调小",
    "音量减",
    "减小音量",
    "降低音量",
    "声音降低",
    "声音太大",
)

_VOLUME_SET_RE = re.compile(
    r"(?:音量|声音)(?:调到|设为|调成|设置成|调至)?(?:百分之)?(\d{1,3}|[零〇一二两三四五六七八九十百]{1,4})"
)

_CN_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}


def _parse_volume_number(raw: str) -> Optional[int]:
    if raw.isdigit():
        return int(raw)
    if raw in ("一百", "百"):
        return 100
    if raw == "十":
        return 10
    if "十" in raw:
        parts = raw.split("十", 1)
        tens = 1 if parts[0] == "" else _CN_DIGITS.get(parts[0])
        ones = 0 if parts[1] == "" else _CN_DIGITS.get(parts[1])
        if tens is None or ones is None:
            return None
        return tens * 10 + ones
    if len(raw) == 1 and raw in _CN_DIGITS:
        return _CN_DIGITS[raw]
    return None

_MUTE_KEYWORDS = (
    "静音",
    "开启静音",
)


def _normalize(text: str) -> str:
    cleaned = (text or "").strip().lower()
    return re.sub(r"[\s，。！？、,.!?]+", "", cleaned)


def match_l0_command(text: str, *, include_volume: bool = True) -> Optional[L0Action]:
    """Match a short deterministic audio-floor command.

    When Hub's unified ControlPlane is active (`include_volume=False`), volume commands
    flow through Hub so WorldState, conversation context, and closed-loop receipts stay
    100% consistent across Track 0/1/2. Only hard real-time floor interrupts (pause/stop/
    resume/mute) stay on the Gateway audio floor.
    """
    norm = _normalize(text)
    if not norm or len(norm) > 16:
        return None

    # Do not hijack smart-home commands mentioning rooms/appliances
    if any(
        token in norm
        for token in ("空调", "灯", "插座", "电视", "窗帘", "温度", "湿度", "风扇")
    ):
        return None

    if include_volume:
        m = _VOLUME_SET_RE.search(norm)
        if m:
            parsed = _parse_volume_number(m.group(1))
            if parsed is not None:
                vol = max(0, min(100, parsed))
                return L0Action(kind="volume_set", value=vol, reply=f"音量已调到{vol}")

        if any(kw in norm for kw in _VOLUME_UP_KEYWORDS):
            return L0Action(kind="volume_up", value=10, reply="音量已调大")

        if any(kw in norm for kw in _VOLUME_DOWN_KEYWORDS):
            return L0Action(kind="volume_down", value=-10, reply="音量已调小")

    if any(kw == norm or norm.endswith(kw) for kw in _MUTE_KEYWORDS):
        return L0Action(kind="mute", value=0, reply=None)

    if any(kw in norm for kw in _RESUME_KEYWORDS):
        return L0Action(kind="resume", reply=None)

    if norm in _EXACT_PAUSE_WORDS or any(kw == norm or kw in norm for kw in _PAUSE_KEYWORDS):
        return L0Action(kind="pause", reply=None)

    return None


async def execute_l0_action(action: L0Action, speaker) -> Optional[str]:
    """Execute a matched L0 action through SpeakerManager's single unified hardware driver."""
    if not speaker:
        return None

    logger.info(f"[L0] Executing local speaker command: {action}")
    try:
        if hasattr(speaker, "execute_control"):
            res = await speaker.execute_control(action.kind, action.value)
            if not res.get("ok"):
                logger.warning(f"[L0] Action {action.kind} failed: {res.get('error')}")
                return None
            return action.reply
        if action.kind == "pause":
            await speaker.stop_device_audio()
        elif action.kind == "resume":
            await speaker.set_playing(True)
        elif action.kind == "mute":
            await speaker.set_volume(0)
        elif action.kind == "volume_set" and action.value is not None:
            await speaker.set_volume(action.value)
        elif action.kind == "volume_up":
            await speaker.adjust_volume(action.value or 10)
        elif action.kind == "volume_down":
            await speaker.adjust_volume(action.value or -10)
    except Exception as exc:
        logger.warning(f"[L0] Action {action.kind} failed: {type(exc).__name__}: {exc}")
        return None

    return action.reply
