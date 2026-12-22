import os
import random


def _parse_wakeup_keywords() -> list[str]:
    raw = os.environ.get("WAKEUP_KEYWORDS", "").strip()
    if not raw:
        return ["海绵宝宝", "你好小薇"]
    items = [item.strip() for item in raw.replace("，", ",").split(",") if item.strip()]
    return items or ["海绵宝宝", "你好小薇"]


def _parse_reply_pool(raw: str, default: list[str]) -> list[str]:
    text = (raw or "").strip()
    if not text:
        return list(default)
    if text.lower() in ("off", "none"):
        return []
    # Prefer '|' separator so phrases may freely contain Chinese commas (e.g. "哎，我在呢|怎么了？")
    sep = "|" if "|" in text else ","
    items = [item.strip() for item in text.split(sep) if item.strip()]
    return items or list(default)


_LAST_PICKED: dict[str, str] = {}


def _pick_reply(key: str, pool: list[str]) -> str:
    if not pool:
        return ""
    if len(pool) == 1:
        return pool[0]
    last = _LAST_PICKED.get(key)
    candidates = [p for p in pool if p != last] or pool
    choice = random.choice(candidates)
    _LAST_PICKED[key] = choice
    return choice


WAKEUP_KEYWORDS = _parse_wakeup_keywords()
WAKEUP_REPLY = os.environ.get("WAKEUP_REPLY", "").strip()
WAKEUP_REPLY_ENABLED = WAKEUP_REPLY.lower() not in ("off", "none")
WAKEUP_CUSTOM_CALL_POOL = (
    _parse_reply_pool(WAKEUP_REPLY, [])
    if (WAKEUP_REPLY and WAKEUP_REPLY_ENABLED)
    else []
)
WAKEUP_REPLY_POOL = (
    WAKEUP_CUSTOM_CALL_POOL
    if WAKEUP_CUSTOM_CALL_POOL
    else (["哎，怎么啦？", "嗯，你说", "在呢，怎么啦？", "哎，在呢", "怎么啦？"] if WAKEUP_REPLY_ENABLED else [])
)
WAKEUP_EXIT_REPLY = os.environ.get("WAKEUP_EXIT_REPLY", "好哦，拜拜").strip()
WAKEUP_EXIT_REPLY_POOL = _parse_reply_pool(
    WAKEUP_EXIT_REPLY, ["好哦，拜拜", "行，有事再叫我", "拜拜啦", "好嘞，先忙吧", "嗯，有事喊我"]
)

# 单角色默认留空（如需多唤醒词分流不同 HA Agent，可按需填入）
AGENT_ROUTES = {}


async def before_wakeup(speaker, text, source, app):
    """处理收到的唤醒事件，并决定是否进入连续对话流程。"""
    if source == "kws":
        from core.ha import HAManager

        for keyword, agent_id in AGENT_ROUTES.items():
            if keyword in text:
                app.set_ha_agent_id(agent_id)
                if WAKEUP_REPLY_ENABLED:
                    reply = (
                        HAManager.pick_wakeup_reply(
                            text, custom_call_pool=WAKEUP_CUSTOM_CALL_POOL
                        )
                        or f"{keyword}来了"
                    )
                    await HAManager.play_response_with_tts(reply)
                return "ha"

        if WAKEUP_REPLY_ENABLED:
            reply = HAManager.pick_wakeup_reply(
                text, custom_call_pool=WAKEUP_CUSTOM_CALL_POOL
            )
            if reply:
                await HAManager.play_response_with_tts(reply)
        return "ha"

    if source == "xiaoai":
        if text == "召唤小爱":
            await speaker.abort_xiaoai()
            return "ha"

        if "让小爱" in text:
            await speaker.abort_xiaoai()
            await app.send_to_ha_and_play_reply(text.replace("让小爱", ""))
            return None

    return None


async def after_wakeup(speaker, source=None, session_key=None, reason="timeout"):
    """退出唤醒状态时的提示语：超时静默结束，仅主动道别时回应。"""
    if source == "ha" and reason == "exit":
        reply = _pick_reply("exit", WAKEUP_EXIT_REPLY_POOL)
        if reply:
            from core.ha import HAManager

            await HAManager.play_response_with_tts(reply)


APP_CONFIG = {
    "wakeup": {
        "keywords": WAKEUP_KEYWORDS,
        "timeout": 12,
        "before_wakeup": before_wakeup,
        "after_wakeup": after_wakeup,
        "extra_stop_command": "",
    },
    # AirPlay 2 唤醒自动闪避（通过 Fork #1 结构化 RPC 控制 airplay_vol）
    "airplay": {
        "duck_enabled": True,
        "duck_percent": 20,
        "restore_percent": 100,
    },
    # L0 本地极速本体控制（闭嘴/暂停/调音量，不进 HA/LLM）
    "l0": {
        "enabled": True,
    },
    # 硬件 AEC 实时打断：
    #   - mode="kws"（推荐默认）：播报期间仅监听唤醒词（如「你好辰辰」），零自打断且随时可打断
    #   - mode="vad"：播报期间任意持续人声即可打断（要求高声学隔离）
    "barge_in": {
        "enabled": os.environ.get("BARGE_IN_ENABLED", "1").strip().lower()
        in ("1", "true", "yes", "on"),
        "mode": os.environ.get("BARGE_IN_MODE", "kws").strip().lower() or "kws",
        "vad_threshold": float(os.environ.get("BARGE_IN_THRESHOLD", "0.55") or "0.55"),
        "min_rms": float(os.environ.get("BARGE_IN_MIN_RMS", "650") or "650"),
        "min_speech_ms": int(os.environ.get("BARGE_IN_MIN_MS", "320") or "320"),
        "grace_ms": int(os.environ.get("BARGE_IN_GRACE_MS", "300") or "300"),
    },
    # 一句话直达（唤醒词后紧跟提问时不播应答语、直接捕获回答）
    "oneshot": {
        "enabled": os.environ.get("ONESHOT_ENABLED", "1").strip().lower()
        in ("1", "true", "yes", "on"),
        "probe_ms": int(os.environ.get("ONESHOT_PROBE_MS", "220") or "220"),
        "min_speech_ms": 140,
        "vad_threshold": 0.25,
    },
    "kws": {
        "keywords_score": float(os.environ.get("KWS_KEYWORDS_SCORE", "1.0") or "1.0"),
        "keywords_threshold": float(os.environ.get("KWS_KEYWORDS_THRESHOLD", "0.08") or "0.08"),
        "vad_threshold": float(os.environ.get("KWS_VAD_THRESHOLD", "0.03") or "0.03"),
        "min_silence_duration": 480,
        "preroll_ms": int(os.environ.get("KWS_PREROLL_MS", "320") or "320"),
        "asr_verify_enabled": os.environ.get("KWS_ASR_VERIFY_ENABLED", "1").strip().lower() in ("1", "true", "yes", "on"),
    },
    "vad": {
        "threshold": 0.15,
        "min_speech_duration": 220,
        # With SmartTurn v3.2 checking at 320ms (~350ms ready):
        # - Completed utterances end at ~350ms via SmartTurn
        # - Borderline utterances prefill at ~350ms and finalize at 520ms
        # - Mid-thought pauses reset silence_count before 520ms (160ms+ safety margin)
        "min_silence_duration": 520,
    },
    "audio_input": {
        # 单一 AGC 原则：上游 aec.py 已将音频归一化至 target_peak=18000 (16x max)，KWS 默认 1.0 透传防二次削波
        "gain": float(os.environ.get("KWS_INPUT_GAIN", "1.0") or "1.0"),
        # 对话 VAD/ASR 专用远场微增益（适配卧室轻声说话，AEC3 残余本底极低）
        "conversation_gain": float(os.environ.get("CONVERSATION_INPUT_GAIN", "1.5") or "1.5"),
        # OH2P 硬件参考音 SpeexDSP AEC 配置（也可由环境变量 AUDIO_INPUT_AEC_MODE 覆盖）
        "aec": {
            "enabled": os.environ.get("AUDIO_INPUT_AEC_MODE", "mono").strip().lower()
            in ("oh2p_2ch", "2ch", "aec_2ch", "oh2p_raw_4ch", "raw_4ch", "4ch"),
            "mode": os.environ.get("AUDIO_INPUT_AEC_MODE", "mono"),
            "filter_length": 640,
            "max_gain": 16.0,
        },
    },
    "asr": {
        "model": "paraformer",
        "int8": True,
        "num_threads": 4,
        "replacements": {
            "次我": "次卧",
            "主我": "主卧",
            "课厅": "客厅",
            "出房": "厨房",
            "卫间": "卫生间",
            "空条": "空调",
            "点视": "电视",
            "冰乡": "冰箱",
            "热湿器": "热水器",
        },
    },
    "xiaoai": {
        "continuous_conversation_mode": True,
        "exit_command_keywords": ["停止", "退下", "退出", "下去吧", "没叫你"],
        "max_listening_retries": 2,
        "exit_prompt": "再见，主人",
        "continuous_conversation_keywords": ["开启连续对话", "启动连续对话", "我想跟你聊天"],
    },
    # L2 路由策略：
    #   - "ocg_direct"：直接经 DMIT VPS 转发（或直连）调用 OpenCode Go LLM API
    #   - "ha_agent"：交给 HA conversation agent（如 extended_openai_conversation）
    "l2": {
        "mode": os.environ.get("L2_MODE", "ocg_direct"),
        "fallback_to_ocg": True,
    },
    # OpenCode Go (OCG) 订阅 LLM 配置（所有敏感项均支持环境变量覆盖）
    "ocg": {
        # 推荐经 DMIT VPS 低延迟转发：https://ocg-relay.example.com/ocg/v1
        # 直连测试：https://opencode.ai/zen/go/v1
        "base_url": os.environ.get("OCG_BASE_URL", "https://opencode.ai/zen/go/v1"),
        "api_key": os.environ.get("OCG_API_KEY", ""),
        "model": os.environ.get("OCG_MODEL", "deepseek-v4.1-flash"),
        "relay_token": os.environ.get("OCG_RELAY_TOKEN", ""),
        "user_agent": os.environ.get("OCG_USER_AGENT", "ha-xiaoai-gateway/1.0"),
        "timeout": 30,
        "conversation_idle_seconds": 600,
        "max_history_turns": 6,
        "max_reply_chars": 300,
    },
    # Home Assistant Assist 配置（L1 本地意图 + 可选 L2 HA Agent）
    "ha": {
        "base_url": os.environ.get("HA_BASE_URL", "http://homeassistant.local:8123"),
        "token": os.environ.get("HA_TOKEN", "YOUR_LONG_LIVED_ACCESS_TOKEN"),
        "agent_id": os.environ.get(
            "HA_AGENT_ID",
            "voice_main"
            if os.environ.get("L2_MODE", "").strip().lower() == "external_hub"
            else "conversation.home_assistant",
        ),
        "prefer_local_intents": os.environ.get("HA_PREFER_LOCAL_INTENTS", "1").strip().lower()
        in ("1", "true", "yes", "on"),
        "local_agent_id": "conversation.home_assistant",
        "conversation_id": "",
        "language": "zh-CN",
        "input_mode": "local_asr",
        # 仅保留硬紧急中止词；自然道别（晚安/再见/你先去吧/没事了等）交由 LLM end_conversation 裁决
        "exit_keywords": ["退出", "停止", "退下吧", "没叫你"],
        "response_timeout": 60,
        "listen_settle_seconds": 0.2,
        "tts_speaker": os.environ.get("DOUBAO_TTS_VOICE", "multi_female_tuanzi_v3_uranus_bigtts"),
        "session_tts_speakers": {},
        "conversation_idle_seconds": 600,
        "rule_prompt": "注意：将结果处理成纯文字版，不要返回任何 markdown 格式，也不要包含任何代码块，并将字数控制在100字以内",
    },
    # TTS（豆包主力国内直连 + 高频短句本地 PCM LRU 缓存，默认豆包 TTS 3.0 团子）
    "tts": {
        "doubao": {
            "api_key": os.environ.get("DOUBAO_TTS_API_KEY", "YOUR_DOUBAO_API_KEY"),
            "default_speaker": os.environ.get("DOUBAO_TTS_VOICE", "multi_female_tuanzi_v3_uranus_bigtts"),
            "speed": float(os.environ.get("DOUBAO_TTS_SPEED", "1.0") or "1.0"),
            "instructions": os.environ.get("DOUBAO_TTS_INSTRUCTIONS", ""),
            "audio_format": "pcm",
            "stream": True,
        },
        "cache": {
            "enabled": True,
            "dir": os.environ.get("TTS_CACHE_DIR", "./tts_cache"),
            "max_chars": 48,
            "max_bytes": 64 * 1024 * 1024,
        },
    },
}
