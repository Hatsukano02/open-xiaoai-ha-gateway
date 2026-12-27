import asyncio
import os
from typing import Literal

import open_xiaoai_server

from core.ref import get_xiaoai, set_speaker
from core.utils.base import json_decode, json_encode
from core.utils.logger import logger


class CommandResult:
    def __init__(self, stdout: str, stderr: str, exit_code: int):
        self.stdout = stdout
        self.stderr = stderr
        self.exit_code = exit_code


class SpeakerManager:
    status: Literal["playing", "paused", "idle"] = "idle"

    def __init__(self):
        self._bg_tasks: set[asyncio.Task] = set()
        set_speaker(self)

    def _spawn_bg(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)

        def _done(t: asyncio.Task) -> None:
            self._bg_tasks.discard(t)
            if not t.cancelled():
                try:
                    t.exception()
                except Exception:
                    pass

        task.add_done_callback(_done)
        return task

    async def get_playing(self, sync=False):
        """获取播放状态"""
        if sync:
            # 同步远端最新状态
            res = await self.run_shell("mphelper mute_stat")
            if res and "1" in res.stdout:
                self.status = "playing"
            elif res and "2" in res.stdout:
                self.status = "paused"
        return self.status

    async def set_playing(self, playing=True):
        """播放/暂停"""
        command = "mphelper play" if playing else "mphelper pause"
        res = await self.run_shell(command)
        return bool(res and '"code": 0' in res.stdout)

    async def play(
        self,
        text=None,
        url=None,
        buffer=None,
        server_file=None,
        blocking=True,
        timeout=10 * 60 * 1000,
    ):
        """
        播放文字、音频链接、音频流

        参数:
            text: 文字内容
            url: 音频链接
            buffer: 音频流
            server_file: 服务端本地音频文件路径
            timeout: 超时时长（毫秒），默认10分钟
            blocking: 是否阻塞运行
        """
        if server_file is not None:
            return await self.play_server_file(
                file_path=server_file,
                blocking=blocking,
            )

        if buffer is not None:
            return get_xiaoai().on_output_data(buffer)

        if blocking:
            command = (
                f"miplayer -f '{url}'"
                if url
                else f"/usr/sbin/tts_play.sh '{text.replace("'", "'\\''") or '你好'}'"
            )
            res = await self.run_shell(command, timeout=timeout)
            return res.exit_code == 0

        if url:
            data = json_encode({"url": url, "type": 1})
            command = f"ubus call mediaplayer player_play_url '{data}'"
        else:
            data = json_encode({"text": text or "你好", "save": 0})
            command = f"ubus call mibrain text_to_speech '{data}'"

        res = await self.run_shell(command, timeout=timeout)
        return '"code": 0' in res.stdout if res else False

    async def play_server_file(
        self,
        file_path: str,
        blocking: bool = True,
        sample_rate: int = 24000,
    ) -> bool:
        """播放服务端本地音频文件（解码为 PCM 后推流到音箱）"""
        if not file_path:
            raise ValueError("file_path is required")

        if not os.path.isfile(file_path):
            raise FileNotFoundError(file_path)

        logger.info(
            f"[Speaker] Playing local file via Rust audio pipeline: {file_path}, "
            f"sample_rate={sample_rate}"
        )

        if blocking:
            await open_xiaoai_server.play_audio_file(file_path, sample_rate=sample_rate)
            return True

        self._spawn_bg(
            open_xiaoai_server.play_audio_file(file_path, sample_rate=sample_rate)
        )
        return True

    async def stop_device_audio(self) -> None:
        """
        停止设备上的全部播放链路。
        aplay 不立即重启，由 Rust 侧 ensure_player_ready() 在首次
        发送音频数据时按需启动，避免空 buffer 导致 underrun。
        """
        await self.run_shell(
            "killall tts_play.sh miplayer 2>/dev/null; mphelper pause"
        )
        await open_xiaoai_server.stop_playing()

    async def wake_up(self, awake=True, silent=True):
        """
        （取消）唤醒小爱

        参数:
            awake: 是否唤醒
            silent: 是否静默唤醒
        """

        if awake:
            if silent:
                command = 'ubus call pnshelper event_notify \'{"src":1,"event":0}\''
            else:
                command = 'ubus call pnshelper event_notify \'{"src":0,"event":0}\''
        else:
            command = """
                ubus call pnshelper event_notify '{"src":3, "event":7}'
                sleep 0.1
                ubus call pnshelper event_notify '{"src":3, "event":8}'
            """
        res = await self.run_shell(command)
        return bool(res and '"code": 0' in res.stdout)

    async def ask_xiaoai(self, text: str, silent=False):
        """
        把文字指令交给原来的小爱执行

        参数:
            text: 文字指令
            silent: 是否静默执行
        """

        data = {"nlp": 1, "nlp_text": text}
        if not silent:
            data["tts"] = 1

        command = f"ubus call mibrain ai_service '{json_encode(data)}'"
        res = await self.run_shell(command)
        return '"code": 0' in res.stdout

    async def abort_xiaoai(self):
        """
        中断原来小爱的运行

        注意：重启需要大约 1-2s 的时间，在此期间无法使用小爱音箱自带的 TTS 服务
        """
        # Stop current audio playback first, then restart xiaoai voice service
        res = await self.run_shell("/etc/init.d/mico_aivs_lab restart >/dev/null 2>&1")
        return res.exit_code == 0

    async def get_boot(self):
        """获取启动分区"""
        res = await self.run_shell("echo $(fw_env -g boot_part)")
        return res.stdout.strip()

    async def set_boot(self, boot_part: Literal["boot0", "boot1"]):
        """设置启动分区"""
        command = f"fw_env -s boot_part {boot_part} >/dev/null 2>&1 && echo $(fw_env -g boot_part)"
        res = await self.run_shell(command)
        return boot_part in res.stdout

    async def get_device(self):
        """获取设备型号、序列号信息"""
        res = await self.run_shell("echo $(micocfg_model) $(micocfg_sn)")
        info = res.stdout.strip().split(" ")
        return {
            "model": info[0] if len(info) > 0 else "unknown",
            "sn": info[1] if len(info) > 1 else "unknown",
        }

    async def get_mic(self):
        """获取麦克风状态"""
        res = await self.run_shell("[ ! -f /tmp/mipns/mute ] && echo on || echo off")
        status = "off"
        if "on" in res.stdout:
            status = "on"
        return status

    async def set_mic(self, on=True):
        """打开/关闭麦克风"""
        if on:
            command = (
                'ubus -t1 -S call pnshelper event_notify \'{"src":3, "event":7}\' 2>&1'
            )
        else:
            command = (
                'ubus -t1 -S call pnshelper event_notify \'{"src":3, "event":8}\' 2>&1'
            )
        res = await self.run_shell(command)
        return '"code":0' in res.stdout

    async def airplay_duck(self, percent: int = 20) -> bool:
        """Duck OH2P AirPlay 2 volume (`airplay_vol`) on wakeup."""
        clamped = max(0, min(100, int(percent)))
        try:
            raw = await get_xiaoai().call_remote(
                "airplay_duck", {"percent": clamped}, timeout=3000
            )
            data = json_decode(raw) or {}
            if isinstance(data, dict) and data.get("ok"):
                logger.debug(f"[Speaker] airplay_duck({clamped}%) -> {data}")
                return True
        except Exception as exc:
            logger.debug(
                f"[Speaker] Structured airplay_duck unavailable ({exc}); trying amixer fallback"
            )
        res = await self.run_shell(
            f"amixer -c 0 sset airplay_vol {clamped}% >/dev/null 2>&1"
        )
        return res.exit_code == 0

    async def airplay_restore(self, percent: int = 100) -> bool:
        """Restore OH2P AirPlay 2 volume (`airplay_vol`) after conversation exit."""
        clamped = max(0, min(100, int(percent)))
        try:
            raw = await get_xiaoai().call_remote(
                "airplay_restore", {"percent": clamped}, timeout=3000
            )
            data = json_decode(raw) or {}
            if isinstance(data, dict) and data.get("ok"):
                logger.debug(f"[Speaker] airplay_restore({clamped}%) -> {data}")
                return True
        except Exception as exc:
            logger.debug(
                f"[Speaker] Structured airplay_restore unavailable ({exc}); trying amixer fallback"
            )
        res = await self.run_shell(
            f"amixer -c 0 sset airplay_vol {clamped}% >/dev/null 2>&1"
        )
        return res.exit_code == 0

    async def get_volume(self) -> int | None:
        """Read current hardware master volume (0-100) from OH2P via ubus/mphelper."""
        import re

        res = await self.run_shell(
            "ubus -t 2 call mediaplayer player_get_play_status 2>/dev/null || mphelper volume_get 2>/dev/null"
        )
        out = (res.stdout or "").strip() if res else ""
        if not out:
            return getattr(self, "_last_volume", None)

        # ubus returns {"info": "{\"volume\": 80, ...}"} or raw JSON {"volume": 80}
        vol: int | None = None
        parsed = json_decode(out)
        if isinstance(parsed, dict):
            info = parsed.get("info")
            if isinstance(info, str):
                inner = json_decode(info)
                if isinstance(inner, dict) and inner.get("volume") is not None:
                    try:
                        vol = int(inner["volume"])
                    except (TypeError, ValueError):
                        vol = None
            elif parsed.get("volume") is not None:
                try:
                    vol = int(parsed["volume"])
                except (TypeError, ValueError):
                    vol = None
        if vol is None:
            m = re.search(r'"volume"\s*:\s*(\d{1,3})', out)
            if m:
                vol = int(m.group(1))
            elif out.isdigit():
                vol = int(out)

        if vol is not None:
            clamped = max(0, min(100, vol))
            self._last_volume = clamped
            return clamped
        return getattr(self, "_last_volume", None)

    @staticmethod
    def _mphelper_ok(res: CommandResult | None) -> bool:
        if res is None or res.exit_code != 0:
            return False
        out = (res.stdout or "").strip()
        if not out:
            return True
        parsed = json_decode(out)
        if isinstance(parsed, dict) and "code" in parsed:
            try:
                return int(parsed["code"]) == 0
            except (TypeError, ValueError):
                return False
        return '"code": 0' in out or '"code":0' in out or '"code"' not in out

    async def set_volume(self, percent: int) -> bool:
        """Set speaker master volume (0-100) with exit_code + JSON code verification."""
        clamped = max(0, min(100, int(percent)))
        res = await self.run_shell(f"mphelper volume_set {clamped}")
        ok = self._mphelper_ok(res)
        if ok:
            self._last_volume = clamped
        else:
            logger.warning(
                f"[Speaker] set_volume({clamped}) failed: exit={getattr(res, 'exit_code', -1)} out={(getattr(res, 'stdout', '') or '')[:120]}"
            )
        return ok

    async def adjust_volume(self, delta: int) -> bool:
        """Increase or decrease speaker volume by an exact delta (fallback to hardware steps)."""
        cur = await self.get_volume()
        if cur is not None:
            floor = 5 if (delta < 0 and cur > 5) else 0
            target = max(floor, min(100, cur + int(delta)))
            return await self.set_volume(target)
        cmd = "mphelper volume_up" if delta >= 0 else "mphelper volume_down"
        steps = max(1, min(3, round(abs(int(delta)) / 10)))
        ok = True
        for _ in range(steps):
            res = await self.run_shell(cmd)
            if not self._mphelper_ok(res):
                ok = False
                break
        return ok

    async def get_state(self) -> dict:
        """Return canonical hardware state snapshot for Unified WorldState."""
        vol = await self.get_volume()
        playing = await self.get_playing(sync=False)
        return {
            "ok": True,
            "connected": True,
            "volume": vol,
            "muted": bool(vol == 0) if vol is not None else None,
            "playing": playing,
        }

    async def execute_control(self, action: str, value: int | None = None) -> dict:
        """Single synchronous closed-loop hardware control entrypoint for OH2P speaker."""
        act = str(action or "").strip().lower()
        try:
            val = int(value) if value is not None else None
        except (TypeError, ValueError):
            return {"ok": False, "action": act, "error": f"invalid numeric value: {value!r}"}

        if act == "get_state":
            state = await self.get_state()
            return {**state, "action": "get_state"}

        before_vol = await self.get_volume()
        try:
            if act == "volume_set":
                if val is None:
                    return {
                        "ok": False,
                        "action": act,
                        "before_volume": before_vol,
                        "error": "volume_set requires an explicit integer value (0-100)",
                    }
                target = max(0, min(100, val))
                ok = await self.set_volume(target)
                after_vol = await self.get_volume() if ok else before_vol
                logger.info(f"[Speaker] control(volume_set, {target}) -> ok={ok} ({before_vol} -> {after_vol})")
                return {
                    "ok": ok,
                    "action": act,
                    "before_volume": before_vol,
                    "after_volume": after_vol if after_vol is not None else (target if ok else before_vol),
                    "volume": after_vol if after_vol is not None else (target if ok else before_vol),
                    **({} if ok else {"error": f"mphelper volume_set {target} failed"}),
                }
            if act in ("volume_up", "volume_down"):
                step = max(5, min(30, abs(val) if val is not None else 10))
                delta = step if act == "volume_up" else -step
                ok = await self.adjust_volume(delta)
                after_vol = await self.get_volume() if ok else before_vol
                logger.info(f"[Speaker] control({act}, {delta:+d}) -> ok={ok} ({before_vol} -> {after_vol})")
                return {
                    "ok": ok,
                    "action": act,
                    "delta": delta,
                    "before_volume": before_vol,
                    "after_volume": after_vol,
                    "volume": after_vol,
                    **({} if ok else {"error": f"mphelper {act} failed"}),
                }
            if act == "mute":
                ok = await self.set_volume(0)
                after_vol = await self.get_volume() if ok else before_vol
                logger.info(f"[Speaker] control(mute) -> ok={ok} ({before_vol} -> {after_vol})")
                return {
                    "ok": ok,
                    "action": act,
                    "before_volume": before_vol,
                    "after_volume": after_vol if after_vol is not None else (0 if ok else before_vol),
                    "volume": after_vol if after_vol is not None else (0 if ok else before_vol),
                    **({} if ok else {"error": "mphelper mute failed"}),
                }
            if act == "pause":
                await self.stop_device_audio()
                return {"ok": True, "action": act, "volume": before_vol}
            if act == "resume":
                ok = await self.set_playing(True)
                return {
                    "ok": ok,
                    "action": act,
                    "volume": before_vol,
                    **({} if ok else {"error": "mphelper play failed"}),
                }
            return {"ok": False, "action": act, "error": f"unsupported speaker action: {act}"}
        except Exception as exc:
            logger.warning(f"[Speaker] execute_control({act}) raised: {exc}")
            return {"ok": False, "action": act, "before_volume": before_vol, "error": str(exc)}

    async def get_capabilities(self) -> dict:
        """Query structured capabilities from Fork #1 client."""
        try:
            raw = await get_xiaoai().call_remote("get_capabilities", None, timeout=3000)
            data = json_decode(raw)
            if isinstance(data, dict):
                return data
        except Exception:
            pass
        return {}

    async def run_shell(self, script: str, timeout=10000):
        """
        执行脚本

        参数:
            script: 脚本内容
            timeout: 超时时间（毫秒）
        """
        res = "unknown"
        try:
            res = await get_xiaoai().run_shell(script, timeout=timeout)
            data = json_decode(res)
            if data:
                return CommandResult(
                    data.get("stdout", ""),
                    data.get("stderr", ""),
                    data.get("exit_code", 0),
                )
        except Exception:
            return CommandResult("error", res, -1)
