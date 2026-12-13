import os

# 唤醒词 -> HA conversation agent / 会话键的路由表。
# 留空时默认走 L0 -> L1 (HA 本地意图) -> L2 (OpenCode Go / HA Agent)。
AGENT_ROUTES = {
    "海绵宝宝": "conversation.hai_mian_bao_bao",
    "你好小薇": "conversation.ni_hao_xiao_wei",
}


async def before_wakeup(speaker, text, source, app):
    """处理收到的唤醒事件，并决定是否进入连续对话流程。"""
    if source == "kws":
        from core.ha import HAManager

        for keyword, agent_id in AGENT_ROUTES.items():
            if keyword in text:
                app.set_ha_agent_id(agent_id)
                await HAManager.play_response_with_tts(f"{keyword}来了")
                return "ha"

        await HAManager.play_response_with_tts("来了")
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


async def after_wakeup(speaker, source=None, session_key=None):
    """退出唤醒状态时的提示语。"""
    if source == "ha":
        from core.ha import HAManager

        await HAManager.play_response_with_tts("再见")


APP_CONFIG = {
    "wakeup": {
        "keywords": [
            "海绵宝宝",
            "你好小薇",
        ],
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
    "kws": {
        "keywords_score": 0.8,
        "keywords_threshold": 0.08,
        "vad_threshold": 0.02,
        "min_silence_duration": 480,
    },
    "vad": {
        "threshold": 0.20,
        "min_speech_duration": 250,
        "min_silence_duration": 500,
    },
    "audio_input": {
        # OH2P 硬件参考音 SpeexDSP AEC 配置（也可由环境变量 AUDIO_INPUT_AEC_MODE 覆盖）
        "aec": {
            "enabled": os.environ.get("AUDIO_INPUT_AEC_MODE", "mono").strip().lower()
            in ("oh2p_2ch", "2ch", "aec_2ch", "oh2p_raw_4ch", "raw_4ch", "4ch"),
            "mode": os.environ.get("AUDIO_INPUT_AEC_MODE", "mono"),
            "filter_length": 3200,
            "max_gain": 16.0,
        },
        "gain": 5.0,
        "conversation_gain": 1.5,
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
        "agent_id": os.environ.get("HA_AGENT_ID", "conversation.extended_openai_conversation"),
        "prefer_local_intents": os.environ.get("HA_PREFER_LOCAL_INTENTS", "1").strip().lower()
        in ("1", "true", "yes", "on"),
        "local_agent_id": "conversation.home_assistant",
        "conversation_id": "",
        "language": "zh-CN",
        "input_mode": "local_asr",
        "exit_keywords": ["退出", "停止", "再见", "没事了", "不打扰了", "退下吧", "先这样吧", "拜拜", "没叫你"],
        "response_timeout": 60,
        "listen_settle_seconds": 0.3,
        "tts_speaker": os.environ.get("DOUBAO_TTS_VOICE", "zh_female_shuangkuaisisi_moon_bigtts"),
        "session_tts_speakers": {
            "conversation.hai_mian_bao_bao": "zh_male_liangsangmengzai_uranus_bigtts",
            "conversation.ni_hao_xiao_wei": "zh_female_vv_uranus_bigtts",
        },
        "conversation_idle_seconds": 600,
        "rule_prompt": "注意：将结果处理成纯文字版，不要返回任何 markdown 格式，也不要包含任何代码块，并将字数控制在100字以内",
    },
    # TTS（豆包主力国内直连 + 高频短句本地 PCM LRU 缓存）
    "tts": {
        "doubao": {
            "api_key": os.environ.get("DOUBAO_TTS_API_KEY", "YOUR_DOUBAO_API_KEY"),
            "default_speaker": os.environ.get("DOUBAO_TTS_VOICE", "zh_female_shuangkuaisisi_moon_bigtts"),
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
