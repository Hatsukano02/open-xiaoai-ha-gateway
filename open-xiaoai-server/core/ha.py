"""Home Assistant Assist client.

Receives recognized text from the XiaoAI speaker and sends it to a Home
Assistant conversation agent (e.g. the extended OpenAI Conversation
integration) through the ``conversation/process`` REST API.

The spoken reply is extracted from the response and returned for TTS
playback. Multi-turn context is kept per agent through the HA
``conversation_id``.

Configuration (``config.py``):

    "ha": {
        "base_url": "http://homeassistant.local:8123",
        "token": "your long-lived access token",
        "agent_id": "",                 # optional, empty => HA default agent
        "conversation_id": "",          # optional default conversation id
        "input_mode": "local_asr",      # "local_asr" | "xiaoai_asr"
        "exit_keywords": ["退出", "停止", "再见"],
        "response_timeout": 60,         # seconds
        "language": "zh-CN",            # optional
        "tts_speaker": "xiaoai",        # "xiaoai" or a Doubao voice id
        "session_tts_speakers": {},     # agent_id -> voice id
        "conversation_idle_seconds": 600,  # 多轮上下文保留多久（<=0 表示不过期）
        "rule_prompt": "",              # appended to every message
    }
"""

import asyncio
import json
import os
import re
import time
from typing import Any, Optional

import aiohttp

from core.utils.config import ConfigManager
from core.utils.logger import logger

# Fast <0.1ms pre-filter so pure conversational turns skip the 50-80ms L1 HA
# local-intent HTTP round-trip while all smart-home utterances still hit L1.
_HOME_INTENT_RE = re.compile(
    r"(?:灯|开关|空调|温度|湿度|窗帘|风扇|插座|净化器|加湿器|客厅|卧室|书房|厨房|卫生间|"
    r"全开|全关|调亮|调暗|亮度|色温|制冷|制热|几度|开着|关着|打开|关闭|调到|植物灯|床头灯|工作灯|"
    r"turn\s+on|turn\s+off|light|lamp|ac\b|climate)",
    re.IGNORECASE,
)


def looks_like_home_intent(text: str) -> bool:
    """Return True if utterance plausibly targets a Home Assistant local intent."""
    return bool(_HOME_INTENT_RE.search((text or "").strip()))


def _is_invalid_agent_error(status: int, body: object) -> bool:
    """HA 对不存在的 agent_id 返回 400 + ``invalid agent ID``。"""
    return int(status) == 400 and "agent" in str(body).lower()


class HAManager:
    """Manager for Home Assistant conversation/process calls."""

    _instance = None
    _initialized = False
    _reload_listener_registered = False

    # Feature flag
    _enabled = False

    # Connection
    _base_url = "http://homeassistant.local:8123"
    _token = ""
    _agent_id = ""  # 本次会话实际使用的 agent（可能被唤醒词路由覆盖）
    _default_agent_id = ""  # config 里的默认 agent，每次唤醒的兜底目标
    _conversation_id = ""
    _language = ""
    _response_timeout = 60  # seconds

    # Routing / conversation state
    _session_key = ""  # 当前会话的 agent id（= _agent_id）
    # L1 本地意图优先（先尝试 HA 内置 conversation.home_assistant，未命中再走 L2）
    _prefer_local_intents = False
    _local_agent_id = "conversation.home_assistant"
    # L2 路由模式："ha_agent"（走 HA conversation agent）| "ocg_direct"（直连 OCG / DMIT VPS 转发）
    _l2_mode = "ha_agent"
    _fallback_to_ocg = False
    # agent_id -> (HA conversation_id, 最近一次使用时间)
    #
    # 多轮上下文按 agent 跨唤醒保留：以前每次唤醒都会清空，导致用户重新唤醒
    # 后大模型就"失忆"了（上一轮说的话全丢）。超过
    # ha.conversation_idle_seconds 未使用的会话才会被丢弃，避免上下文无限增长。
    _conversation_ids: dict[str, tuple[str, float]] = {}
    _conversation_idle_seconds = 600.0
    # 被 HA 明确拒绝过的 agent_id（实体改名/删除），避免每轮都白跑一次
    _invalid_agent_ids: set[str] = set()
    # HA 中可用的 conversation 实体（启动校验 / 报错提示用）
    _conversation_agents: Optional[list[str]] = None
    # 最近一次 process() 的结果类别（None / "no_speech" / "request_failed"），
    # 供连续对话控制器区分"没听清"和"请求根本没送达"
    last_error_kind: Optional[str] = None

    # Input / exit behavior
    _input_mode = "local_asr"  # "local_asr" | "xiaoai_asr"
    _exit_keywords: list[str] = ["退出", "停止", "再见"]

    # Prompt appended to every message sent to HA
    _rule_prompt = ""

    # TTS & LRU disk cache
    XIAOAI_TTS_SPEAKER = "xiaoai"
    _tts_speaker: Optional[str] = None
    _session_tts_speakers: dict[str, str] = {}
    _tts_cache = None

    # aiohttp session (created lazily on the app event loop)
    _session: Optional[aiohttp.ClientSession] = None
    _bg_tasks: set[asyncio.Task] = set()

    @classmethod
    def _spawn_bg(cls, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        cls._bg_tasks.add(task)

        def _done(t: asyncio.Task) -> None:
            cls._bg_tasks.discard(t)
            if not t.cancelled():
                try:
                    t.exception()
                except Exception:
                    pass

        task.add_done_callback(_done)
        return task

    @classmethod
    def initialize_from_config(cls, enabled: bool | None = None):
        """Initialize the manager from config."""
        logger.info("[HA] Initializing from config...")
        cls.reload_from_config(enabled=enabled)
        cls._initialized = True

    @classmethod
    def _has_real_ha_token(cls) -> bool:
        tok = (cls._token or "").strip()
        return bool(tok) and not tok.startswith("YOUR_") and not tok.startswith("replace-with-")

    @classmethod
    def _get_tts_cache(cls):
        from core.services.tts.cache import TTSCache

        cache_cfg = ConfigManager.instance().get_app_config("tts.cache", {}) or {}
        cache_enabled = bool(cache_cfg.get("enabled", True))
        cache_dir = (
            os.environ.get("TTS_CACHE_DIR", "").strip()
            or str(cache_cfg.get("dir") or "./tts_cache")
        )
        max_chars = int(cache_cfg.get("max_chars", 48))
        max_bytes = int(cache_cfg.get("max_bytes", 64 * 1024 * 1024))
        if (
            cls._tts_cache is None
            or str(cls._tts_cache.cache_dir) != cache_dir
            or cls._tts_cache.enabled != cache_enabled
            or cls._tts_cache.max_chars != max_chars
            or cls._tts_cache.max_bytes != max_bytes
        ):
            cls._tts_cache = TTSCache(
                cache_dir=cache_dir,
                enabled=cache_enabled,
                max_chars=max_chars,
                max_bytes=max_bytes,
            )
        return cls._tts_cache

    @classmethod
    def reload_from_config(cls, enabled: bool | None = None):
        """Refresh HA / L1 / L2 OCG / TTS configuration from config.py and env."""
        config_manager = ConfigManager.instance()
        if not cls._reload_listener_registered:
            config_manager.add_reload_listener(
                lambda _old, _new: cls.reload_from_config()
            )
            cls._reload_listener_registered = True

        config = config_manager.get_app_config("ha", {})
        cfg_enabled = config.get("enabled")
        if enabled is not None:
            cls._enabled = enabled
        elif cfg_enabled is not None:
            cls._enabled = bool(cfg_enabled)
        else:
            env_enabled = os.environ.get("HA_ENABLE", "1")
            cls._enabled = env_enabled.strip().lower() in ("1", "true", "yes", "on")

        env_base_url = os.environ.get("HA_BASE_URL", "").strip()
        cls._base_url = (env_base_url or config.get("base_url") or cls._base_url).rstrip("/")
        env_token = os.environ.get("HA_TOKEN", "").strip()
        cls._token = env_token or str(config.get("token", "") or "")
        previous_default_agent = cls._default_agent_id
        cls._default_agent_id = str(config.get("agent_id", "") or "").strip()
        cls._conversation_id = config.get("conversation_id", "")
        cls._language = config.get("language", "")
        cls._response_timeout = int(config.get("response_timeout", 60))
        cls._input_mode = str(config.get("input_mode", "local_asr")).strip().lower()
        cls._exit_keywords = config.get("exit_keywords", ["退出", "停止", "再见"])
        cls._rule_prompt = str(config.get("rule_prompt", "") or "")

        # L1 local-intent fast path & L2 routing mode (OCG direct vs HA agent)
        env_prefer_local = os.environ.get("HA_PREFER_LOCAL_INTENTS", "").strip().lower()
        if env_prefer_local in ("1", "true", "yes", "on"):
            cls._prefer_local_intents = True
        elif env_prefer_local in ("0", "false", "no", "off"):
            cls._prefer_local_intents = False
        else:
            cls._prefer_local_intents = bool(config.get("prefer_local_intents", False))

        cls._local_agent_id = str(
            config.get("local_agent_id", "conversation.home_assistant")
            or "conversation.home_assistant"
        ).strip()

        l2_cfg = config_manager.get_app_config("l2", {}) or {}
        env_l2_mode = os.environ.get("L2_MODE", "").strip().lower()
        cls._l2_mode = (
            env_l2_mode
            or str(l2_cfg.get("mode", "ha_agent") or "ha_agent").strip().lower()
        )
        cls._fallback_to_ocg = bool(l2_cfg.get("fallback_to_ocg", True))

        env_tts_voice = os.environ.get("DOUBAO_TTS_VOICE", "").strip()
        cls._tts_speaker = env_tts_voice or config.get("tts_speaker")
        cls._session_tts_speakers = {
            str(key): str(value)
            for key, value in (config.get("session_tts_speakers") or {}).items()
            if key and value
        }
        try:
            configured_idle = float(
                config.get("conversation_idle_seconds")
                if config.get("conversation_idle_seconds") is not None
                else cls._conversation_idle_seconds
            )
        except (TypeError, ValueError):
            configured_idle = cls._conversation_idle_seconds
        cls._conversation_idle_seconds = configured_idle

        # 默认会话键 = config 里的默认 agent（空 => 交给 HA 的默认 agent）。
        #
        # 只有在当前没有被唤醒词路由覆盖时才跟随新的默认值：否则配置热重载
        # 会把进行中的对话切到另一个 agent，那一轮的 conversation_id 也就
        # 找不到了（表现为"多轮对话中途丢上下文"）。
        if cls._agent_id == previous_default_agent:
            cls._agent_id = cls._default_agent_id
            cls._session_key = cls._agent_id

        # 配置可能已经修正了 agent_id，重新给它们一次机会
        cls._invalid_agent_ids.clear()
        cls._conversation_agents = None

        if cls._enabled:
            logger.info(
                f"[HA] Enabled, base_url={cls._base_url}, "
                f"agent_id={cls._agent_id or '(default)'}, "
                f"prefer_local={cls._prefer_local_intents}, "
                f"l2_mode={cls._l2_mode}, input_mode={cls._input_mode}"
            )

    @classmethod
    def set_agent_id(cls, agent_id: str):
        """Route the next conversation to a different HA agent at runtime."""
        agent_id = (agent_id or "").strip()
        if agent_id != cls._agent_id:
            logger.info(f"[HA] Agent id updated: {cls._agent_id!r} -> {agent_id!r}")
        cls._agent_id = agent_id
        cls._session_key = agent_id

    @classmethod
    def reset_session(cls):
        """把路由恢复成配置里的默认 agent（新一次唤醒前调用）。

        注意：**不清空** `_conversation_ids`。每个 agent 的 conversation_id
        要跨唤醒保留，否则用户重新唤醒一次，模型就丢掉上一轮上下文。
        唯一的例外是空闲超过 `ha.conversation_idle_seconds` 的会话，见
        `_resolve_conversation_id()`。
        """
        cls._agent_id = cls._default_agent_id
        cls._session_key = cls._agent_id
        cls._conversation_id = ConfigManager.instance().get_app_config(
            "ha.conversation_id", ""
        )

    @classmethod
    def forget_conversation(cls, agent_id: str | None = None) -> None:
        """丢弃某个 agent（默认当前会话）的多轮上下文，下一轮重新开始。"""
        from core.services.llm.ocg import OCGClient

        key = cls._session_key if agent_id is None else agent_id
        if cls._conversation_ids.pop(key, None):
            logger.info(f"[HA] 已清除 {key or '(HA 默认 agent)'} 的对话上下文")
        OCGClient.reset_session(key or "default")

    @classmethod
    def get_session_key(cls) -> str:
        return cls._session_key

    @classmethod
    def uses_xiaoai_asr(cls) -> bool:
        return cls._input_mode == "xiaoai_asr"

    @classmethod
    def is_enabled(cls) -> bool:
        if not cls._initialized:
            cls.initialize_from_config()
        return cls._enabled

    @classmethod
    def is_connected(cls) -> bool:
        # HA is reached over HTTP; connectivity is checked per request.
        return cls._enabled

    @classmethod
    async def _get_session(cls) -> aiohttp.ClientSession:
        if cls._session is None or cls._session.closed:
            cls._session = aiohttp.ClientSession()
        return cls._session

    @classmethod
    async def close(cls):
        from core.services.llm.ocg import OCGClient

        if cls._session and not cls._session.closed:
            await cls._session.close()
        cls._session = None
        await OCGClient.close()

    # ---- conversation id bookkeeping ----

    @classmethod
    def _resolve_conversation_id(cls, agent_id: str) -> str:
        """取该 agent 仍然有效的 conversation_id（空闲过期则丢弃）。"""
        entry = cls._conversation_ids.get(agent_id)
        if not entry:
            return cls._conversation_id

        conversation_id, used_at = entry
        idle = cls._conversation_idle_seconds
        if idle and idle > 0 and (time.monotonic() - used_at) > idle:
            cls._conversation_ids.pop(agent_id, None)
            logger.info(
                f"[HA] {agent_id or '(HA 默认 agent)'} 的对话空闲超过 "
                f"{idle:.0f}s，下一轮开启新会话"
            )
            return cls._conversation_id
        return conversation_id or cls._conversation_id

    @classmethod
    def _remember_conversation_id(cls, agent_id: str, conversation_id: str) -> None:
        if conversation_id:
            cls._conversation_ids[agent_id] = (conversation_id, time.monotonic())

    # ---- HA HTTP ----

    @classmethod
    async def _request_conversation(
        cls, text: str, agent_id: str, conversation_id: str
    ) -> tuple[int, object]:
        """调用 conversation/process。

        返回 ``(status, data)``：成功时 data 是响应 JSON，失败时是响应正文
        （字符串，已截断）。调用方据此区分"agent 不存在"和其他错误。
        """
        payload: dict = {"text": text}
        if agent_id:
            payload["agent_id"] = agent_id
        if conversation_id:
            payload["conversation_id"] = conversation_id
        if cls._language:
            payload["language"] = cls._language

        url = f"{cls._base_url}/api/conversation/process"
        headers = {
            "Authorization": f"Bearer {cls._token}",
            "Content-Type": "application/json",
        }

        try:
            session = await cls._get_session()
            timeout = aiohttp.ClientTimeout(total=cls._response_timeout)
            async with session.post(
                url, json=payload, headers=headers, timeout=timeout
            ) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    return resp.status, body[:300]
                return resp.status, await resp.json()
        except asyncio.TimeoutError:
            logger.error(
                f"[HA] conversation/process timed out after {cls._response_timeout}s"
            )
            return 0, f"timeout after {cls._response_timeout}s"
        except aiohttp.ClientError as exc:
            logger.error(
                f"[HA] conversation/process request error: {type(exc).__name__}: {exc}"
            )
            return 0, f"{type(exc).__name__}: {exc}"

    @classmethod
    async def _fetch_conversation_agents(cls) -> list[str]:
        """列出 HA 中的 conversation 实体，用于配置校验和报错提示。"""
        try:
            session = await cls._get_session()
            headers = {"Authorization": f"Bearer {cls._token}"}
            timeout = aiohttp.ClientTimeout(total=10)
            async with session.get(
                f"{cls._base_url}/api/states", headers=headers, timeout=timeout
            ) as resp:
                if resp.status != 200:
                    logger.warning(
                        f"[HA] 获取实体列表失败: HTTP {resp.status}"
                    )
                    return []
                states = await resp.json()
        except Exception as exc:
            logger.warning(
                f"[HA] 获取实体列表失败: {type(exc).__name__}: {exc}"
            )
            return []

        agents = sorted(
            str(state.get("entity_id", ""))
            for state in states or []
            if isinstance(state, dict)
            and str(state.get("entity_id", "")).startswith("conversation.")
        )
        cls._conversation_agents = agents
        return agents

    @classmethod
    async def verify_agent_routes(cls) -> None:
        """启动时校验配置里的 agent_id 是否存在于 HA（只告警，不阻断启动）。"""
        if not cls._enabled or not cls._has_real_ha_token():
            return

        candidates: set[str] = set()
        if cls._default_agent_id:
            candidates.add(cls._default_agent_id)
        candidates.update(str(key) for key in cls._session_tts_speakers if key)
        try:
            from core.utils.config_loader import load_config_module

            routes = getattr(load_config_module(), "AGENT_ROUTES", None)
            if isinstance(routes, dict):
                candidates.update(
                    str(value) for value in routes.values() if value
                )
        except Exception as exc:
            logger.debug(f"[HA] 读取 AGENT_ROUTES 失败: {exc}")

        if cls._l2_mode == "external_hub":
            logger.info("[HA] l2_mode=external_hub: skipping legacy HA conversation agent_id validation")
            return

        agents = await cls._fetch_conversation_agents()
        if not agents:
            return

        valid = set(agents)
        for agent_id in sorted(candidates):
            if agent_id not in valid:
                logger.error(
                    f"[HA] 配置里的 agent_id {agent_id!r} 在 HA 中不存在，"
                    "相关唤醒词会收到 HTTP 400 (invalid agent ID)"
                )
        logger.info(f"[HA] HA 中可用的 conversation agent: {', '.join(agents)}")

    @staticmethod
    def _extract_speech(data: dict) -> tuple[str, dict]:
        response = data.get("response") or {}
        speech = response.get("speech") or {}
        reply = ""
        for kind in ("plain", "ssml"):
            value = (speech.get(kind) or {}).get("speech")
            if value:
                reply = str(value)
                break
        return reply, response

    @classmethod
    async def _try_l1_local_intent(cls, text: str) -> Optional[tuple[str, bool]]:
        """L1 fast path: try Home Assistant's built-in local intent engine first.

        Returns ``(reply, continue_conversation)`` when a local intent matched,
        or ``None`` when the utterance should escalate to L2.
        """
        if not cls._prefer_local_intents or not cls._has_real_ha_token():
            return None
        if not looks_like_home_intent(text):
            logger.debug("[L1] Skipped HA local intent probe for non-device chat turn")
            return None

        local_agent = cls._local_agent_id or "conversation.home_assistant"
        status, body = await cls._request_conversation(text, local_agent, "")
        if status != 200 or not isinstance(body, dict):
            logger.debug(
                f"[L1] Local intent check skipped/failed (HTTP {status}): {body}"
            )
            return None

        reply, response = cls._extract_speech(body)
        response_type = str(response.get("response_type") or "").lower()
        error_code = str(((response.get("data") or {}).get("code")) or "").lower()

        if response_type == "error" or error_code == "no_intent_match":
            logger.debug(
                f"[L1] Local intent miss (type={response_type!r}, code={error_code!r}); escalating to L2"
            )
            return None

        if reply:
            logger.info(f"[L1] Local intent matched ({local_agent}): {reply[:100]}")
            return reply, True
        return None

    # Action-execution filler categories (Layer-1 Request-Ack: immediate affirmative commitment,
    # NEVER waiting phrasing like "等下/稍等/等一等").
    ACT_FILLER_CATEGORIES: frozenset[str] = frozenset({
        "light_on", "light_off", "light_dim", "light_color", "light_adjust",
        "ac_on", "ac_off", "ac_heat", "ac_cool", "ac_temp_up", "ac_temp_down",
        "ac_wind_swing", "ac_adjust", "home_act", "cal_write", "mem_save", "setup",
    })
    # Pure Layer-1 Request-Ack prefixes ONLY (must be followed by punctuation/space).
    # Strictly EXCLUDES Layer-2 completion markers ("好了/好啦/OK了/搞定/行了/调好了/开好了")!
    _LAYER1_ACK_PREFIX_RE = re.compile(
        r"^(好嘞|好的|好呀|好啊|好哦|好|行呀|行啊|行|嗯呐|嗯嗯|嗯|收到|没问题|ok|OK|Ok)[，,、！!\s]+"
    )

    # Natural, equal-companion spoken filler pools partitioned by fine-grained Scheme B+ action/query intent
    # (JEV type-safe query_target / act_target -> pool -> 2-turn anti-repeat shuffle).
    # - 17 Action pools (Layer-1 Request-Ack): 0 waiting words ("等/稍等"), crisp affirmative commitment.
    # - 6 Query/General pools: natural lookup/thinking pacing.
    THINKING_FILLER_POOLS: dict[str, tuple[str, ...]] = {
        "light_on": (
            "好嘞，这就给你开灯",
            "好，我帮你把灯打开",
            "行，我这就去开灯",
            "没问题，把灯打开",
            "OK，这就给你开灯",
        ),
        "light_off": (
            "好嘞，这就给你关灯",
            "好，我帮你把灯关上",
            "行，我这就去关灯",
            "没问题，把灯关了",
            "这就帮你把灯关上",
        ),
        "light_dim": (
            "好，我帮你调下亮度",
            "好嘞，这就帮你调亮度",
            "行，这就给你调亮度",
            "没问题，我把亮度调一下",
            "这就给你调下灯光亮度",
        ),
        "light_color": (
            "好，我帮你调下色温",
            "好嘞，这就给你调色温",
            "行，我帮你换下灯光模式",
            "没问题，把灯光调一下",
            "OK，这就给你调下灯光",
        ),
        "light_adjust": (
            "好嘞，我帮你调下灯",
            "行，我这就去调灯",
            "好，我给你把灯弄好",
            "没问题，这就帮你调灯",
            "这就去给你调下灯",
        ),
        "ac_on": (
            "好嘞，这就给你开空调",
            "好，我帮你把空调打开",
            "行，我这就去开空调",
            "没问题，把空调打开",
            "OK，这就给你开空调",
        ),
        "ac_off": (
            "好嘞，这就给你关空调",
            "好，我帮你把空调关了",
            "行，我这就去关空调",
            "没问题，把空调关上",
            "这就帮你把空调关了",
        ),
        "ac_heat": (
            "好嘞，我给你开制热",
            "好，这就帮你切制热",
            "行，我把制热打开",
            "没问题，给你调到制热",
            "这就给你把制热打开",
        ),
        "ac_cool": (
            "好嘞，我给你开制冷",
            "好，这就帮你切制冷",
            "行，我把制冷打开",
            "没问题，给你调到制冷",
            "这就给你把制冷打开",
        ),
        "ac_temp_up": (
            "好，我把温度调高点",
            "好嘞，这就调高一点",
            "行，我帮你调暖和点",
            "没问题，把空调调高点",
            "OK，给你调高点温度",
        ),
        "ac_temp_down": (
            "好，我把温度调低点",
            "好嘞，这就调低一点",
            "行，我帮你调凉快点",
            "没问题，把空调调低点",
            "OK，给你调低点温度",
        ),
        "ac_wind_swing": (
            "好，我帮你调下风",
            "好嘞，这就给你调风速",
            "行，我帮你把风调一下",
            "没问题，调一下空调风",
            "这就给你调下风向",
        ),
        "ac_adjust": (
            "好，我帮你调下空调",
            "好嘞，我给你把空调弄好",
            "行，我这就去调空调",
            "没问题，帮你调下空调",
            "OK，这就给你调空调",
        ),
        "home_act": (
            "好，我这就帮你调",
            "好嘞，我马上去调",
            "行，这就给你调好",
            "没问题，马上给你弄好",
            "OK，这就帮你调一下",
        ),
        "home_query": (
            "稍等，我帮你看一下",
            "等一等，我看一下哈",
            "等下，我帮你看看",
            "稍等哈，我帮你查查",
            "我帮你看一眼哈",
        ),
        "cal_read": (
            "稍等，我帮你看下日历",
            "等一下，我看看日程",
            "等下，我翻一下日历",
            "我帮你查下日程哈",
            "等一等，我看下日历哈",
        ),
        "cal_write": (
            "好，我帮你改下日历",
            "好嘞，这就帮你改好日程",
            "行，我帮你把日程弄好",
            "没问题，这就给你改日程",
            "OK，帮你把日历改一下",
        ),
        "weather": (
            "等一等，我查下天气哈",
            "等一下，我帮你查查天气",
            "稍等，我看一下天气",
            "我帮你看一眼天气",
            "等下，我查一下天气",
        ),
        "search": (
            "等下，我帮你查查哈",
            "稍等，我帮你查一下",
            "等一等，我查查看",
            "稍等哈，我查查",
            "嗯，我帮你查查看啊",
            "等下，我查查看哈",
        ),
        "mem_recall": (
            "嗯，让我想想",
            "等一下，我想想啊",
            "让我想一下哈",
            "稍等，我想想看",
            "等一等，我想一下哈",
        ),
        "mem_save": (
            "好嘞，我记下来",
            "嗯，我帮你记上",
            "行，我记一下啊",
            "好，我帮你记着",
            "没问题，这就记下来",
        ),
        "setup": (
            "好，我帮你设好",
            "好嘞，这就帮你定好",
            "行，我这就帮你弄好",
            "没问题，帮你定一下",
            "OK，这就给你设好",
        ),
        "general": (
            "稍等，我帮你看一下",
            "等一等，我看一下哈",
            "等下，我看看啊",
            "稍等哈，我看一眼",
            "等我一下，我看看",
        ),
    }
    THINKING_FILLER_PHRASES: tuple[str, ...] = tuple(
        dict.fromkeys(p for pool in THINKING_FILLER_POOLS.values() for p in pool)
    )
    _filler_bags: dict[str, list[str]] = {}
    _last_filler_phrase: str = ""
    _recent_filler_phrases: list[str] = []

    # Adjacency-pair companion wakeup reply pools partitioned by trigger speech-act (0ms cache-first, 2-turn anti-repeat).
    WAKEUP_ACT_POOLS: dict[str, tuple[str, ...]] = {
        "presence": (
            "在呢",
            "我在呢，你说",
            "嗯，我在",
            "哎，在呢",
            "在呀，你说",
        ),
        "greeting": (
            "哎，我在呢",
            "你好呀，怎么啦？",
            "在呢，怎么啦？",
            "嗯，我在，你说",
            "哎，在呢，你说",
        ),
        "summon": (
            "来啦，你说",
            "哎，来啦",
            "来啦来啦，怎么啦？",
            "好嘞，来啦",
            "嗯，来啦，你说",
        ),
        "call": (
            "哎，怎么啦？",
            "嗯，你说",
            "在呢，怎么啦？",
            "哎，在呢",
            "怎么啦？",
        ),
    }
    WAKEUP_ACK_PHRASES: tuple[str, ...] = tuple(
        dict.fromkeys(p for pool in WAKEUP_ACT_POOLS.values() for p in pool)
    )
    _wakeup_bags: dict[str, list[str]] = {}
    _recent_wakeup_phrases: list[str] = []

    @classmethod
    def classify_wakeup_act(cls, text: str) -> str:
        """Classify a closed-set wakeup keyword into its dialogue adjacency-pair speech act (0ms)."""
        t = (text or "").strip().lower()
        if not t:
            return "call"
        if any(cue in t for cue in ("在吗", "在不在", "还在吗", "在么", "醒着吗", "睡了吗")):
            return "presence"
        if any(cue in t for cue in ("你好", "您好", "哈喽", "hello", "早安", "早上好", "晚上好", "下午好", "嗨")):
            return "greeting"
        if any(cue in t for cue in ("过来", "帮我")) or t.startswith("来"):
            return "summon"
        return "call"

    @classmethod
    def pick_wakeup_reply(
        cls,
        text: str,
        custom_call_pool: list[str] | tuple[str, ...] | None = None,
    ) -> str:
        """Pick an adjacency-pair matched wakeup acknowledgement using 2-turn anti-repeat shuffle."""
        import random

        act = cls.classify_wakeup_act(text)
        if act == "call" and custom_call_pool:
            pool = [str(p).strip() for p in custom_call_pool if str(p).strip()]
        else:
            pool = list(cls.WAKEUP_ACT_POOLS.get(act) or cls.WAKEUP_ACT_POOLS["call"])
        if not pool:
            return ""
        if len(pool) == 1:
            return pool[0]

        bag_key = f"custom:{act}" if (act == "call" and custom_call_pool) else act
        bag = [p for p in cls._wakeup_bags.get(bag_key, []) if p in pool]
        if not bag:
            bag = list(pool)
            random.shuffle(bag)
            recent_set = set(cls._recent_wakeup_phrases[-2:])
            if len(bag) > 2 and bag[0] in recent_set:
                for idx in range(1, len(bag)):
                    if bag[idx] not in recent_set:
                        bag[0], bag[idx] = bag[idx], bag[0]
                        break
            elif len(bag) > 1 and cls._recent_wakeup_phrases and bag[0] == cls._recent_wakeup_phrases[-1]:
                bag.append(bag.pop(0))
        phrase = bag.pop(0)
        cls._wakeup_bags[bag_key] = bag
        cls._recent_wakeup_phrases = (cls._recent_wakeup_phrases + [phrase])[-2:]
        return phrase

    @classmethod
    def _resolve_filler_category(
        cls,
        tool_names: list[str] | None,
        category: str = "",
    ) -> str:
        clean_cat = (category or "").strip().lower()
        cat_aliases = {
            "home": "home_query",
            "home_light": "light_adjust",
            "home_ac": "ac_adjust",
            "calendar": "cal_read",
            "memory": "mem_recall",
        }
        clean_cat = cat_aliases.get(clean_cat, clean_cat)
        if clean_cat in cls.THINKING_FILLER_POOLS:
            return clean_cat
        names = [str(n or "").lower() for n in (tool_names or [])]
        if any("calendar" in n or "caldav" in n for n in names):
            return "cal_read"
        if any("weather" in n for n in names):
            return "weather"
        if any("search" in n or "web" in n for n in names):
            return "search"
        if any("save_memory" in n for n in names):
            return "mem_save"
        if any("memory" in n or "recall" in n for n in names):
            return "mem_recall"
        if any(k in n for n in names for k in ("dispatch_hub_task", "cron", "schedule", "automation", "scene", "setup")):
            return "setup"
        if any("light__hasslightset" in n for n in names):
            return "light_adjust"
        if any("climate__hassclimate" in n for n in names):
            return "ac_adjust"
        if any(
            n in (
                "speaker_control",
                "homeassistant__call_action",
                "intent__hassturnon",
                "intent__hassturnoff",
            )
            for n in names
        ):
            return "home_act"
        if any("home" in n or "ha_" in n or "history" in n or "device" in n for n in names):
            return "home_query"
        return "general"

    @classmethod
    def _pick_cached_filler(
        cls,
        tool_names: list[str] | None,
        cache: Any,
        speaker_id: str,
        category: str = "",
    ) -> Optional[tuple[str, bytes]]:
        """Pick a context-matched cached PCM filler using shuffle-without-immediate-repeat."""
        import random

        cat = cls._resolve_filler_category(tool_names, category=category)
        pool = cls.THINKING_FILLER_POOLS.get(cat) or cls.THINKING_FILLER_POOLS["general"]
        cached_map: dict[str, bytes] = {}
        for p in pool:
            pcm = cache.get(p, speaker=speaker_id, sample_rate=24000)
            if pcm:
                cached_map[p] = pcm
        if not cached_map:
            for p in cls.THINKING_FILLER_PHRASES:
                pcm = cache.get(p, speaker=speaker_id, sample_rate=24000)
                if pcm:
                    cached_map[p] = pcm
        if not cached_map:
            return None

        bag = [p for p in cls._filler_bags.get(cat, []) if p in cached_map]
        if not bag:
            bag = list(cached_map.keys())
            random.shuffle(bag)
            recent = list(cls._recent_filler_phrases[-2:])
            if cls._last_filler_phrase and cls._last_filler_phrase not in recent:
                recent.append(cls._last_filler_phrase)
            recent_set = set(recent)
            if len(bag) > 2 and bag[0] in recent_set:
                for idx in range(1, len(bag)):
                    if bag[idx] not in recent_set:
                        bag[0], bag[idx] = bag[idx], bag[0]
                        break
            if len(bag) > 3 and cls._last_filler_phrase and bag[1] == cls._last_filler_phrase:
                for idx in range(2, len(bag)):
                    if bag[idx] != cls._last_filler_phrase:
                        bag[1], bag[idx] = bag[idx], bag[1]
                        break
            elif len(bag) > 1 and bag[0] == cls._last_filler_phrase:
                bag.append(bag.pop(0))
        phrase = bag.pop(0)
        cls._filler_bags[cat] = bag
        cls._last_filler_phrase = phrase
        cls._recent_filler_phrases = (cls._recent_filler_phrases + [phrase])[-2:]
        return phrase, cached_map[phrase]

    @classmethod
    def strip_redundant_ack_prefix(
        cls,
        first_clause: str,
        filler_category: str,
        filler_text: str = "",
    ) -> str:
        """Strip a redundant Layer-1 request-ack prefix when a cached filler was just spoken.

        Preserves two crisp pragmatic layers:
          - Layer 1 (Cached filler): Request-Ack ("好，我帮你把灯打开" / "行，这就去调空调")
          - Layer 2 (Formal reply): State-Confirmation ("工作灯开回来了。" / "好啦，调到25度了。" / "OK了，...")
        Therefore:
          - Pure Layer-1 prefixes ("好，/好的，/好嘞，/行，/嗯，/收到，/没问题，/OK，") are stripped
            after an action filler so the speaker never acknowledges the same request twice.
          - Layer-2 completion markers ("好了，/好啦，/OK了，/搞定，/行了，/开好了，/调好了，")
            and failure reports are ALWAYS preserved untouched.
          - For non-action (query/general) fillers, only strip when the reply opens with the
            exact same root word as the filler (e.g. "嗯，让我想想" -> "嗯，我记得...").
        """
        raw = (first_clause or "").strip()
        if not raw or not filler_category:
            return first_clause
        m = cls._LAYER1_ACK_PREFIX_RE.match(raw)
        if not m:
            return first_clause
        head = m.group(1)
        remainder = raw[m.end() :].lstrip()
        # Require at least 2 alphanumeric/CJK chars left so short confirmations ("好的。") are never gutted
        effective_chars = re.sub(r"[\W_]+", "", remainder)
        if len(effective_chars) < 2:
            return first_clause
        if filler_category in cls.ACT_FILLER_CATEGORIES:
            return remainder
        # Dynamic 4B bridge: if the bridge itself opened with a Layer-1 request-ack
        # (e.g. "好，给你调到24度" / "行，这就帮你删日程"), treat as action-layer ack and strip
        # any redundant Layer-1 ack on the formal reply; otherwise only strip exact same-root head.
        ft = (filler_text or "").strip()
        fm = cls._LAYER1_ACK_PREFIX_RE.match(ft)
        if filler_category == "dynamic_bridge" and fm:
            return remainder
        if fm and fm.group(1).lower()[:1] == head.lower()[:1]:
            return remainder
        return first_clause

    @classmethod
    async def prewarm_filler_cache(cls) -> int:
        """Silently pre-synthesize thinking fillers into disk 24kHz PCM cache at startup."""
        from core.services.tts.doubao_bidi import (
            is_doubao_v3_voice,
            synthesize_v3_pcm_bytes,
        )

        if os.environ.get("THINKING_FILLER_ENABLED", "1").strip().lower() in (
            "0", "false", "no", "off"
        ):
            return 0
        api_key, speaker_id, speed, volume, instructions = cls._resolve_tts_runtime_params()
        if (
            not api_key
            or api_key.startswith("YOUR_")
            or api_key.startswith("replace-with-")
            or not is_doubao_v3_voice(speaker_id)
        ):
            return 0
        cache = cls._get_tts_cache()
        # In external_hub mode, Track 0 4B generates live contextual DynamicBridgeChunks on demand;
        # startup prewarm only needs 0ms wakeup & exit ack pools (no static bridge/filler pools).
        base_phrases = (
            cls.WAKEUP_ACK_PHRASES
            if cls._l2_mode == "external_hub"
            else (*cls.THINKING_FILLER_PHRASES, *cls.WAKEUP_ACK_PHRASES)
        )
        phrases_to_warm: list[str] = list(dict.fromkeys(base_phrases))
        try:
            from core.utils.config_loader import load_config_module

            cfg_mod = load_config_module()
            for attr in ("WAKEUP_CUSTOM_CALL_POOL", "WAKEUP_EXIT_REPLY_POOL"):
                for p in getattr(cfg_mod, attr, None) or ():
                    ps = str(p).strip()
                    if ps and ps not in phrases_to_warm:
                        phrases_to_warm.append(ps)
        except Exception:
            pass

        warmed = 0
        for phrase in phrases_to_warm:
            if cache.get(phrase, speaker=speaker_id, sample_rate=24000):
                continue
            pcm = await synthesize_v3_pcm_bytes(
                phrase,
                api_key=api_key,
                speaker=speaker_id,
                sample_rate=24000,
                speed=speed,
                volume=volume,
                instructions=instructions,
            )
            if pcm:
                cache.put(phrase, speaker=speaker_id, pcm=pcm, sample_rate=24000)
                warmed += 1
        if warmed:
            logger.info(
                f"[TTS] Pre-warmed {warmed}/{len(phrases_to_warm)} cached speech phrases (wakeup acks) into 24kHz PCM cache"
            )
        return warmed

    @classmethod
    async def _process_via_ocg(
        cls, text: str, on_sentence: Any = None
    ) -> tuple[Optional[str], bool]:
        """L2 direct OpenCode Go (OCG) path via DMIT VPS relay or direct endpoint."""
        import random
        from core.services.llm.ocg import OCGClient
        from core.services.tts.doubao_bidi import CachedPcmChunk

        filler_enabled = os.environ.get("THINKING_FILLER_ENABLED", "1").strip().lower() not in (
            "0", "false", "no", "off"
        )
        filler_task: Optional[asyncio.Task] = None
        pushed_filler: list[tuple[str, str]] = []
        first_clause_seen = [False]

        def _wrapped_on_sentence(chunk: Any) -> None:
            if on_sentence is None:
                return
            if isinstance(chunk, str):
                cleaned = chunk.strip()
                if cleaned and not first_clause_seen[0]:
                    first_clause_seen[0] = True
                    if pushed_filler:
                        f_cat, f_phrase = pushed_filler[-1]
                        deduped = cls.strip_redundant_ack_prefix(cleaned, f_cat, f_phrase)
                        if deduped != cleaned:
                            logger.info(
                                f"[TTS-Bidi] Deduped Layer-1 ack after filler ({f_cat}): "
                                f"{cleaned[:32]!r} -> {deduped[:32]!r}"
                            )
                            chunk = deduped
            on_sentence(chunk)

        def _on_tool_start(tool_names: list[str]) -> None:
            nonlocal filler_task
            if not filler_enabled:
                return
            cache = cls._get_tts_cache()
            _, speaker_id, _, _, _ = cls._resolve_tts_runtime_params()
            resolved_cat = cls._resolve_filler_category(tool_names)
            picked = cls._pick_cached_filler(tool_names, cache, speaker_id)

            # In streaming mode, push the pre-cached 24kHz PCM directly onto the SAME
            # FIFO queue so DoubaoBidiSession writes it straight to PcmStreamPlayer (0ms,
            # zero WS buffering, zero channel collision, full WebRTC AEC3 barge-in!).
            if on_sentence is not None:
                if picked:
                    phrase, pcm = picked
                    pushed_filler.append((resolved_cat, phrase))
                    try:
                        on_sentence(CachedPcmChunk(text=phrase, pcm=pcm))
                    except Exception:
                        pass
                else:
                    # Cache still cold: kick off background prewarm; skip sending tiny filler
                    # into Doubao Bidi WS (which would buffer it for 2-3s until main text).
                    try:
                        cls._spawn_bg(cls.prewarm_filler_cache())
                    except Exception:
                        pass
                return

            if filler_task is not None:
                return
            cat = resolved_cat
            phrase = random.choice(cls.THINKING_FILLER_POOLS.get(cat) or cls.THINKING_FILLER_PHRASES)

            async def _play_filler() -> None:
                try:
                    await cls.play_response_with_tts(phrase)
                except Exception as exc:
                    logger.debug(f"[HA] Thinking filler skipped: {exc}")

            filler_task = asyncio.create_task(_play_filler())

        reply = await OCGClient.chat(
            text,
            session_key=cls._session_key or "default",
            on_tool_start=_on_tool_start if filler_enabled else None,
            on_sentence=_wrapped_on_sentence if on_sentence is not None else None,
        )
        if filler_task is not None and not filler_task.done():
            try:
                await asyncio.wait_for(filler_task, timeout=2.5)
            except Exception:
                pass
        cls.last_error_kind = OCGClient.last_error_kind
        return reply, (not OCGClient.last_should_end)

    @classmethod
    async def _process_via_external_hub(
        cls,
        text: str,
        on_sentence: Any = None,
        on_mood: Any = None,
        upstream_ms: float = 0.0,
    ) -> tuple[Optional[str], bool]:
        """Delegate turn to host-native 3-track hybrid hub (MLX edge + cloud + Hermes)."""
        from core.services.external_hub import ExternalHubClient
        from core.services.tts.doubao_bidi import CachedPcmChunk, DynamicBridgeChunk

        filler_enabled = os.environ.get("THINKING_FILLER_ENABLED", "1").strip().lower() not in (
            "0", "false", "no", "off"
        )
        pushed_filler: list[tuple[str, str]] = []
        first_clause_seen = [False]

        def _wrapped_on_sentence(chunk: Any) -> None:
            if on_sentence is None:
                return
            if isinstance(chunk, str):
                cleaned = chunk.strip()
                if cleaned and not first_clause_seen[0]:
                    first_clause_seen[0] = True
                    if pushed_filler:
                        f_cat, f_phrase = pushed_filler[-1]
                        deduped = cls.strip_redundant_ack_prefix(cleaned, f_cat, f_phrase)
                        if deduped != cleaned:
                            logger.info(
                                f"[TTS-Bidi] Deduped Layer-1 ack after filler ({f_cat}): "
                                f"{cleaned[:32]!r} -> {deduped[:32]!r}"
                            )
                            chunk = deduped
            on_sentence(chunk)

        def _on_bridge(bridge_text: str) -> None:
            if not filler_enabled or on_sentence is None:
                return
            clean = (bridge_text or "").strip()
            if not clean:
                return
            pushed_filler.append(("dynamic_bridge", clean))
            try:
                on_sentence(DynamicBridgeChunk(text=clean))
            except Exception:
                pass

        def _on_tool_start(tool_names: list[str], category: str = "") -> None:
            if not filler_enabled or on_sentence is None:
                return
            cache = cls._get_tts_cache()
            _, speaker_id, _, _, _ = cls._resolve_tts_runtime_params()
            resolved_cat = cls._resolve_filler_category(tool_names, category=category)
            picked = cls._pick_cached_filler(tool_names, cache, speaker_id, category=category)
            if picked:
                phrase, pcm = picked
                pushed_filler.append((resolved_cat, phrase))
                try:
                    on_sentence(CachedPcmChunk(text=phrase, pcm=pcm))
                except Exception:
                    pass
            else:
                try:
                    cls._spawn_bg(cls.prewarm_filler_cache())
                except Exception:
                    pass

        reply = await ExternalHubClient.chat_stream(
            text,
            session_key=cls._session_key or "default",
            on_tool_start=_on_tool_start if filler_enabled else None,
            on_bridge=_on_bridge if filler_enabled else None,
            on_sentence=_wrapped_on_sentence if on_sentence is not None else None,
            on_mood=on_mood,
            upstream_ms=upstream_ms,
        )
        cls.last_error_kind = ExternalHubClient.last_error_kind
        cls.last_turn_action = ExternalHubClient.last_turn_action
        cls.last_extend_timeout_s = ExternalHubClient.last_extend_timeout_s
        return reply, (not ExternalHubClient.last_should_end)

    @classmethod
    async def process(
        cls,
        text: str,
        on_sentence: Any = None,
        on_mood: Any = None,
        upstream_ms: float = 0.0,
    ) -> tuple[Optional[str], bool]:
        """Route text through external_hub (host 3-track hybrid) OR L1/L2 OCG/HA.

        Returns ``(reply_text, continue_conversation)``, or ``(None, False)`` on failure.
        """
        from core.services.external_hub import ExternalHubClient
        from core.services.llm.ocg import OCGClient

        cls.last_error_kind = None

        if not cls.is_enabled():
            logger.warning("[HA] HA is disabled, cannot process text")
            return None, False

        # Step 0: Host-native 3-track hybrid hub (Apple M6 MLX edge + cloud + Hermes)
        if cls._l2_mode == "external_hub" and ExternalHubClient.is_configured():
            reply, cont = await cls._process_via_external_hub(
                text, on_sentence=on_sentence, on_mood=on_mood, upstream_ms=upstream_ms
            )
            if reply is not None or cls.last_error_kind != "request_failed":
                return reply, cont
            if cls._fallback_to_ocg and OCGClient.is_configured():
                logger.warning("[HA] External hub unreachable; falling back to built-in OCGClient")
                return await cls._process_via_ocg(text, on_sentence=on_sentence)
            return None, False

        # Step 1: L1 deterministic local HA intent fast path (< 200ms, offline capable)
        l1_hit = await cls._try_l1_local_intent(text)
        if l1_hit is not None:
            return l1_hit

        # Step 2: L2 direct OpenCode Go (OCG) mode — works even without HA token!
        if cls._l2_mode == "ocg_direct" and OCGClient.is_configured():
            return await cls._process_via_ocg(text, on_sentence=on_sentence)

        if not cls._has_real_ha_token():
            if cls._fallback_to_ocg and OCGClient.is_configured():
                logger.info(
                    "[HA] HA token not configured; routing directly to OpenCode Go (OCG)"
                )
                return await cls._process_via_ocg(text, on_sentence=on_sentence)
            logger.error("[HA] Long-lived access token is not configured")
            cls.last_error_kind = "request_failed"
            return None, False

        # 本次请求用的 agent：优先当前会话路由到的 agent，失败时回退到
        # config 里的默认 agent（避免一个写错的 agent_id 让整个会话每轮都 400）。
        requested_agent = cls._session_key or cls._default_agent_id
        candidates: list[str] = []
        if requested_agent and requested_agent not in cls._invalid_agent_ids:
            candidates.append(requested_agent)
        if (
            cls._default_agent_id
            and cls._default_agent_id not in candidates
            and cls._default_agent_id not in cls._invalid_agent_ids
        ):
            candidates.append(cls._default_agent_id)
        if not candidates:
            # 没有可用的显式 agent（或已知都无效）：交给 HA 的默认 agent
            candidates = [""]

        agent_id = candidates[0]
        data: dict = {}
        for agent_id in candidates:
            conversation_id = cls._resolve_conversation_id(agent_id)
            status, body = await cls._request_conversation(
                text, agent_id, conversation_id
            )

            if (
                status != 200
                and conversation_id
                and not _is_invalid_agent_error(status, body)
            ):
                # 复用的 conversation_id 已失效（HA 重启/会话被清理）：
                # 丢掉它，用新会话重试一次，而不是让整轮对话失败。
                logger.warning(
                    f"[HA] HA 拒绝了 conversation_id {conversation_id!r}"
                    f"（HTTP {status}: {body}），改用新会话重试"
                )
                cls._conversation_ids.pop(agent_id, None)
                status, body = await cls._request_conversation(
                    text, agent_id, cls._conversation_id
                )

            if status == 200 and isinstance(body, dict):
                data = body
                break

            if _is_invalid_agent_error(status, body):
                cls._invalid_agent_ids.add(agent_id)
                agents = cls._conversation_agents
                if agents is None:
                    agents = await cls._fetch_conversation_agents()
                hint = (
                    f" 当前 HA 中可用的 agent: {', '.join(agents)}"
                    if agents
                    else " （未能从 HA 查询到任何 conversation 实体）"
                )
                logger.error(
                    f"[HA] HA 拒绝了 agent_id={agent_id!r}（HTTP {status}: {body}）。"
                    "该对话实体可能已被改名或删除，请用 HA「开发者工具 → 动作 → "
                    "conversation.process」确认实体 ID，并修正 config.py 的 "
                    f"ha.agent_id / AGENT_ROUTES。{hint}"
                )
                continue

            logger.error(
                f"[HA] conversation/process failed: HTTP {status}: {body}"
            )
            if cls._fallback_to_ocg and OCGClient.is_configured():
                logger.warning("[HA] Falling back to direct OpenCode Go (OCG) client")
                return await cls._process_via_ocg(text)
            cls.last_error_kind = "request_failed"
            return None, False
        else:
            logger.error(
                "[HA] 所有候选 conversation agent 都被 HA 拒绝，无法继续对话"
            )
            if cls._fallback_to_ocg and OCGClient.is_configured():
                logger.warning("[HA] Falling back to direct OpenCode Go (OCG) client")
                return await cls._process_via_ocg(text)
            cls.last_error_kind = "request_failed"
            return None, False

        if agent_id != requested_agent:
            logger.warning(
                f"[HA] 已回退到 {agent_id or '(HA 默认 agent)'} 继续对话"
            )
            cls._agent_id = agent_id
            cls._session_key = agent_id

        reply, response = cls._extract_speech(data)

        new_conversation_id = data.get("conversation_id")
        if new_conversation_id:
            cls._remember_conversation_id(agent_id, str(new_conversation_id))

        continue_conversation = bool(data.get("continue_conversation", False))
        if reply:
            logger.info(
                f"[HA] Reply (continue={continue_conversation}): {reply[:100]}"
            )
        else:
            cls.last_error_kind = "no_speech"
            logger.warning(
                "[HA] conversation/process returned no speech text: "
                f"response_type={response.get('response_type')!r}, "
                f"language={response.get('language')!r}, "
                f"data={json.dumps(response.get('data'), ensure_ascii=False)[:300]}"
            )
        return (reply or None), continue_conversation

    @classmethod
    async def send(cls, text: str, wait_response: bool = True) -> Optional[str]:
        """Send text to HA / OCG and return the spoken reply (or None)."""
        full_text = text
        if cls._rule_prompt and cls._l2_mode == "ha_agent":
            full_text = text + "\n" + cls._rule_prompt
        reply, _continue = await cls.process(full_text)
        return reply

    @classmethod
    async def send_with_status(
        cls,
        text: str,
        on_sentence: Any = None,
        on_mood: Any = None,
        upstream_ms: float = 0.0,
    ) -> tuple[Optional[str], bool]:
        """Send text to HA / OCG and return ``(reply_text, continue_conversation)``."""
        full_text = text
        if cls._rule_prompt and cls._l2_mode == "ha_agent":
            full_text = text + "\n" + cls._rule_prompt
        return await cls.process(
            full_text,
            on_sentence=on_sentence,
            on_mood=on_mood,
            upstream_ms=upstream_ms,
        )

    @classmethod
    async def send_and_play_reply(
        cls, text: str, wait_response: bool = True
    ) -> Optional[str]:
        """Send text to HA / OCG and play the reply through TTS."""
        reply = await cls.send(text, wait_response=wait_response)
        if reply:
            await cls.play_response_with_tts(reply)
        return reply

    @classmethod
    def get_tts_speaker_for_session_key(
        cls, session_key: str | None = None
    ) -> Optional[str]:
        """Resolve the TTS speaker for the current agent."""
        target = session_key or cls._session_key
        if target:
            for agent_id, speaker in cls._session_tts_speakers.items():
                if agent_id in target:
                    return speaker
        return cls._tts_speaker

    @classmethod
    def _resolve_tts_runtime_params(
        cls,
        tts_speaker: str | None = None,
        prosody: dict[str, Any] | None = None,
    ) -> tuple[str, str, float, float, list[str] | None]:
        """Resolve (api_key, speaker_id, speed, volume, instructions) with optional prosody override."""
        tts_config = ConfigManager.instance().get_app_config("tts.doubao", {}) or {}
        api_key = (
            os.environ.get("DOUBAO_TTS_API_KEY", "").strip()
            or str(tts_config.get("api_key") or "").strip()
        )
        speaker_id = (
            tts_speaker
            or cls.get_tts_speaker_for_session_key()
            or os.environ.get("DOUBAO_TTS_VOICE", "").strip()
            or tts_config.get("default_speaker", "zh_female_xiaohe_uranus_bigtts")
        )
        try:
            speed = float(
                os.environ.get("DOUBAO_TTS_SPEED")
                or tts_config.get("speed", 1.0)
            )
        except (TypeError, ValueError):
            speed = 1.0
        volume = 1.0
        raw_instructions = (
            os.environ.get("DOUBAO_TTS_INSTRUCTIONS", "").strip()
            or tts_config.get("instructions")
        )
        if isinstance(raw_instructions, str) and raw_instructions:
            # Seed-TTS 3.0 voice_settings.instructions expects official bracketed tags
            # (e.g. "[warm],[relaxed]" or "[warm];[relaxed]"); split cleanly on , / ;
            normalized = (
                raw_instructions.replace("；", ";")
                .replace("，", ",")
                .replace(";", ",")
            )
            instructions: list[str] | None = list(
                dict.fromkeys(
                    part.strip()
                    for part in normalized.split(",")
                    if part.strip()
                )
            )
        elif isinstance(raw_instructions, list):
            instructions = list(
                dict.fromkeys(
                    str(x).strip() for x in raw_instructions if str(x).strip()
                )
            )
        else:
            instructions = None

        if prosody:
            if prosody.get("speed") is not None:
                speed = max(0.75, min(1.3, float(prosody["speed"])))
            if prosody.get("volume") is not None:
                volume = max(0.4, min(1.5, float(prosody["volume"])))
            if prosody.get("instructions"):
                instructions = [
                    str(x).strip()
                    for x in prosody["instructions"]
                    if str(x).strip()
                ]
        return api_key, speaker_id, speed, volume, instructions

    @classmethod
    def build_bidi_tts_session(
        cls,
        tts_speaker: str | None = None,
        prosody: dict[str, Any] | None = None,
    ):
        """Create a DoubaoBidiSession when Doubao TTS 3.0 WS streaming is eligible, else None."""
        from core.services.tts.doubao_bidi import (
            DoubaoBidiSession,
            bidi_tts_enabled,
            is_doubao_v3_voice,
        )

        if not bidi_tts_enabled():
            return None
        resolved_voice = tts_speaker or cls.get_tts_speaker_for_session_key()
        if resolved_voice == cls.XIAOAI_TTS_SPEAKER:
            return None
        api_key, speaker_id, speed, volume, instructions = cls._resolve_tts_runtime_params(
            tts_speaker=resolved_voice,
            prosody=prosody,
        )
        if (
            not api_key
            or api_key.startswith("YOUR_")
            or api_key.startswith("replace-with-")
            or not is_doubao_v3_voice(speaker_id)
        ):
            return None
        return DoubaoBidiSession(
            api_key=api_key,
            speaker=speaker_id,
            sample_rate=24000,
            speed=speed,
            volume=volume,
            instructions=instructions,
        )

    @classmethod
    async def play_response_with_tts(
        cls,
        text: str,
        tts_speaker: str | None = None,
        playback_token: int | None = None,
        prosody: dict[str, Any] | None = None,
    ) -> bool:
        """Synthesize text via Doubao TTS (with disk LRU PCM cache) and play it.

        Flow:
        1. If speaker == "xiaoai": play via native XiaoAI TTS.
        2. Check local disk LRU PCM cache -> 0ms offline-capable hit!
        3. Call Doubao TTS (direct from LAN, never via VPS) and atomically persist
           short phrases to the cache on clean completion.
        4. On failure: fall back to XiaoAI native TTS.
        """
        from core.ref import get_speaker

        resolved_tts_speaker = tts_speaker or cls.get_tts_speaker_for_session_key()

        # Special value: use XiaoAI native TTS directly
        if resolved_tts_speaker == cls.XIAOAI_TTS_SPEAKER:
            speaker = get_speaker()
            if not speaker:
                return False
            return bool(await speaker.play(text=text, blocking=True))

        from core.services.tts.doubao import DoubaoTTS

        tts_config = ConfigManager.instance().get_app_config("tts.doubao", {}) or {}
        api_key = (
            os.environ.get("DOUBAO_TTS_API_KEY", "").strip()
            or str(tts_config.get("api_key") or "").strip()
        )
        speaker_id = (
            resolved_tts_speaker
            or os.environ.get("DOUBAO_TTS_VOICE", "").strip()
            or tts_config.get("default_speaker", "zh_female_xiaohe_uranus_bigtts")
        )
        sample_rate = 24000

        # 1. Zero-latency disk LRU cache check (works even offline!)
        cache = cls._get_tts_cache()
        cached_pcm = cache.get(text, speaker=speaker_id, sample_rate=sample_rate)
        if cached_pcm:
            try:
                import open_xiaoai_server

                logger.info(
                    f"[TTS] Cache hit ({len(cached_pcm)} bytes, speaker={speaker_id}): {text[:40]}"
                )
                await open_xiaoai_server.play_pcm(
                    cached_pcm,
                    sample_rate=sample_rate,
                    playback_token=playback_token,
                )
                return True
            except Exception as exc:
                logger.warning(
                    f"[TTS] Cached PCM playback failed ({exc}); falling through"
                )

        if not api_key or api_key.startswith("YOUR_") or api_key.startswith("replace-with-"):
            logger.warning(
                "[HA] Doubao API Key not configured, "
                "falling back to XiaoAI native TTS"
            )
            speaker = get_speaker()
            if not speaker:
                return False
            return bool(await speaker.play(text=text, blocking=True))

        cache_path = cache.prepare_cache_path(
            text, speaker=speaker_id, sample_rate=sample_rate
        )
        try:
            # Explicit resource_id from config overrides auto-detection.
            tts = DoubaoTTS(
                speaker=speaker_id,
                resource_id=tts_config.get("resource_id"),
            )
            resolved_format = tts.resolve_audio_format(text)
            use_stream = tts_config.get("stream", False)
            _, _, speed, _, context_texts = cls._resolve_tts_runtime_params(
                tts_speaker=speaker_id,
                prosody=prosody,
            )

            import open_xiaoai_server

            if use_stream:
                await open_xiaoai_server.tts_stream_play(
                    text,
                    api_key=api_key,
                    resource_id=tts.resource_id,
                    speaker=speaker_id,
                    speed=speed,
                    format=resolved_format,
                    sample_rate=sample_rate,
                    context_texts=context_texts,
                    playback_token=playback_token,
                    cache_path=cache_path,
                )
            else:
                await open_xiaoai_server.tts_play(
                    text,
                    api_key=api_key,
                    resource_id=tts.resource_id,
                    speaker=speaker_id,
                    speed=speed,
                    format=resolved_format,
                    sample_rate=sample_rate,
                    context_texts=context_texts,
                    playback_token=playback_token,
                    cache_path=cache_path,
                )
            return True
        except Exception as exc:
            logger.error(f"[HA] TTS playback error: {type(exc).__name__}: {exc}")
            speaker = get_speaker()
            if not speaker:
                return False
            return bool(await speaker.play(text=text, blocking=True))
