#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
王者荣耀斗地主 ADB 实时识别与最高胜率自动出牌程序
====================================================
功能模块：
  1. ADB 控制器 (ADBController)：通过 `adb exec-out screencap -p` 实时获取手机画面，
     并按归一化坐标自动点击选牌、出牌或不出。
  2. 画面识别器 (ScreenRecognizer)：基于王者荣耀斗地主横屏界面（已按 1024x465 / 2.2:1
     常见全面屏比例校准归一化 ROI）实现：
       - 回合检测（识别黄色「出牌」按钮与「不出」按钮）
       - 手牌精准切分与识别（支持 OpenCV 模板匹配 + 可选 RapidOCR 兜底，自动合并 "10"）
       - 上家/下家出牌区检测与地主身份识别
       - 一键从当前截图提取牌面数字模板 (`--extract-templates`)
  3. 最高胜率决策引擎 (WinRateDecisionEngine)：
       - 优先支持加载官方 DouZero (https://github.com/kwai/DouZero) 的
         DouZero-WP (Winning Percentage) 预训练 PyTorch 权重计算精确胜率；
       - 内置零依赖的启发式拆牌 + 胜率评估引擎 (HeuristicWinRateEngine)，
         无需下载权重即可直接运行，支持完整斗地主牌型生成、最少手数拆牌与跟牌/过牌权衡。

依赖安装：
  pip install opencv-python numpy
  # 可选：启用 OCR 兜底或 DouZero 深度学习模型
  # pip install rapidocr-onnxruntime torch

常用运行方式：
  1) 离线测试单张截图：
     python3 hok_ddz_auto.py --test-image phone_screen.jpg
  2) 从自己的手机截图一键提取数字模板（推荐首次运行前执行一次）：
     python3 hok_ddz_auto.py --extract-templates phone_screen.jpg \
       --labels "2,2,A,K,Q,10,10,9,9,8,8,7,6,6,5,4,3" --templates ./templates
  3) 连接手机 ADB 实时识别并仅输出最高胜率建议（安全试跑，不自动点击）：
     python3 hok_ddz_auto.py --templates ./templates --dry-run
  4) 连接手机 ADB 实时识别并全自动出牌：
     python3 hok_ddz_auto.py --templates ./templates --auto

风险提示：
  本程序仅供学习交流、计算机视觉与博弈 AI 研究使用。在联机排位赛中使用自动脚本
  可能违反游戏服务条款并导致账号受限，请谨慎使用。
"""

from __future__ import annotations

import argparse
import collections
import json
import signal
import dataclasses
import itertools
import math
import os
import random
import struct
import subprocess

def _atomic_replace(tmp_path: Path, dst_path: Path, retries: int = 5) -> None:
    """Windows NTFS 下带退避重试的原子替换，规避跨进程读锁引发的 WinError 32。"""
    for i in range(max(1, retries)):
        try:
            tmp_path.replace(dst_path)
            return
        except PermissionError:
            if i == retries - 1:
                raise
            time.sleep(0.05 * (i + 1))


_NO_WIN = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# =============================================================================
# 1. 牌面定义与全局常量
# =============================================================================

# 标准斗地主点数顺序（从大到小用于显示，从小到大用于数值比较）
APP_VERSION = "v65.32"
RANK_ORDER = ["3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2", "SJ", "BJ"]
RANK_TO_VAL = {r: i + 3 for i, r in enumerate(RANK_ORDER)}  # 3..15, SJ=16, BJ=17
VAL_TO_RANK = {v: r for r, v in RANK_TO_VAL.items()}
DISPLAY_NAME = {
    "SJ": "小王",
    "BJ": "大王",
    "10": "10",
}

# DouZero 内部编码映射 (3..14, 17=2, 20=小王, 30=大王 -> 15列)
DOUZERO_COL_INDEX = {r: idx for idx, r in enumerate(RANK_ORDER)}

# 顶部记牌器 15 列顺序（从左到右：大王 -> 3）及实测归一化中心横坐标
COUNTER_RANKS = ["BJ", "SJ", "2", "A", "K", "Q", "J", "10", "9", "8", "7", "6", "5", "4", "3"]
COUNTER_X_CENTERS = [
    0.3594, 0.3984, 0.4307, 0.4546, 0.4785,
    0.5029, 0.5264, 0.5508, 0.5742, 0.5986,
    0.6221, 0.6465, 0.6709, 0.6943, 0.7188,
]

# 内置顶部记牌器 0~4 数字模板（10x14，无需外部文件，实机 90/90 格 100% 准确）
_COUNTER_DIGIT_ASCII = {
    0: ["...####...", ".########.", "##########", "##########", "####..####", "####..####", "####..####",
        "####..####", "####..####", "####..####", "####.#####", "##########", "##########", ".########."],
    1: ["....######", ".#########", "##########", "##########", "##########", "....######", "....######",
        "....######", "....######", "....######", "....######", "....######", "....######", "....######"],
    2: ["...###....", ".########.", "##########", "##########", "###..#####", ".....#####", ".....#####",
        "....#####.", "...#####..", "...####...", "..#####...", ".#########", "##########", "##########"],
    3: ["...####...", "#########.", "#########.", "########..", "...####...", "..#####...", "..#######.",
        "..########", "...#######", "......####", ".....#####", "##########", "#########.", "#########."],
    4: [".....###..", "....#####.", "...######.", "...######.", "..#######.", "..#######.", ".########.",
        ".###.####.", "##########", "##########", "##########", ".#########", ".....####.", ".....####."],
}
COUNTER_DIGIT_TEMPLATES: Dict[int, np.ndarray] = {
    d: np.array([[255 if ch == "#" else 0 for ch in row] for row in rows], dtype=np.uint8)
    for d, rows in _COUNTER_DIGIT_ASCII.items()
}

# 内置对手头像旁蓝框剩余张数 0~9 白字模板（10x14，无需外部文件，直接喂给 DouZero-WP）
_BADGE_DIGIT_ASCII = {
    0: [".######...", "########..", "#########.", "###...###.", "###...####", "###...####", "###...####",
        "###...####", "###...####", "###...####", "###...###.", "#########.", "########..", ".######..."],
    1: [".....#####", "##########", "##########", "##########", "..########", "...#######", "...#######",
        "...#######", "...#######", "...#######", "....######", ".....#####", ".....#####", ".....#####"],
    2: ["..######..", ".########.", "##########", "###...####", "......####", "......####", ".....####.",
        ".....###..", "...#####..", "...#####..", "..####....", "..#######.", ".#########", "##########"],
    3: ["##########", "#########.", "########..", "...#####..", "..#####...", "..#####...", "..######..",
        ".....#####", "......####", ".......###", ".......###", "##########", "##########", "..######.."],
    4: [".....#####", "....######", "...#######", "..########", "..########", "..########", "..#..#####",
        "###..#####", "##########", "##########", "##########", ".....#####", ".....#####", ".....#####"],
    5: ["#########.", "########..", "########..", "###.......", "#####.....", "########..", "##########",
        "##########", "......####", "......####", "......####", "##########", "#########.", ".#######.."],
    6: ["....###...", "...####...", "...###....", "..####....", ".#####....", ".######...", ".########.",
        "##########", "#####..###", "####...###", "####...###", "##########", ".#########", ".########."],
    7: ["##########", "##########", "##########", ".....#####", ".....####.", ".....###..", ".....###..",
        "....####..", "...#####..", "...####...", "..#####...", "..###.....", "..###.....", "..###....."],
    8: ["..######..", ".########.", "##########", "####..####", "##########", "##########", "##########",
        "##########", "#####.####", "####...###", "###....###", "##########", "##########", ".########."],
    9: [".######...", "########..", "#########.", "###...####", "###...####", "###..#####", "##########",
        ".########.", "....#####.", "....#####.", "....###...", "....###...", "....###...", "...###...."],
}
BADGE_DIGIT_TEMPLATES: Dict[int, np.ndarray] = {
    d: np.array([[255 if ch == "#" else 0 for ch in row] for row in rows], dtype=np.uint8)
    for d, rows in _BADGE_DIGIT_ASCII.items()
}

# =============================================================================
# 2. 王者荣耀斗地主界面归一化 ROI 配置（基于 1024x465 全面屏截图实测校准）
#    所有坐标格式均为 (x1, y1, x2, y2)，取值范围 [0.0, 1.0]，自动适配任意分辨率
# =============================================================================

@dataclasses.dataclass(frozen=True)
class LayoutConfig:
    # 底部手牌数字条区域（覆盖牌面左上角数字，避开花色与底边）
    hand_rank_roi: Tuple[float, float, float, float] = (0.115, 0.705, 0.885, 0.795)
    # 底部手牌整体点击高度比例（点击手牌中上部以选中/抬起）
    hand_tap_y: float = 0.84
    # 三个操作按钮区域（不出 / 推荐 / 出牌）
    btn_pass_roi: Tuple[float, float, float, float] = (0.252, 0.568, 0.386, 0.650)
    btn_hint_roi: Tuple[float, float, float, float] = (0.462, 0.568, 0.595, 0.650)
    btn_play_roi: Tuple[float, float, float, float] = (0.612, 0.568, 0.747, 0.650)
    # 自由领出（单独出牌）时仅有一个居中「出牌」按钮，位置与三按钮时的「推荐」重合
    btn_play_lead_roi: Tuple[float, float, float, float] = (0.461, 0.568, 0.595, 0.650)
    # 叫地主/抢地主双按钮区域（实机校准：左侧黄色=叫地主/抢地主，右侧蓝白=不叫/不抢）
    btn_bid_roi: Tuple[float, float, float, float] = (0.332, 0.568, 0.466, 0.650)
    btn_no_bid_roi: Tuple[float, float, float, float] = (0.552, 0.568, 0.686, 0.650)
    # 上家（左侧）与下家（右侧）出牌数字区域
    left_play_rank_roi: Tuple[float, float, float, float] = (0.138, 0.200, 0.405, 0.266)
    right_play_rank_roi: Tuple[float, float, float, float] = (0.500, 0.230, 0.820, 0.296)
    # 顶部记牌器区域（大王..3 的剩余张数）与左上角 3 张地主底牌数字区
    counter_roi: Tuple[float, float, float, float] = (0.335, 0.008, 0.728, 0.086)
    bottom_cards_roi: Tuple[float, float, float, float] = (0.268, 0.008, 0.338, 0.058)
    # 地主徽章检测区域（上家左侧头像旁 / 下家右侧头像旁 / 自己手牌右上角角标）
    landlord_badge_left: Tuple[float, float, float, float] = (0.345, 0.115, 0.395, 0.205)
    landlord_badge_right: Tuple[float, float, float, float] = (0.690, 0.140, 0.790, 0.230)
    landlord_badge_self: Tuple[float, float, float, float] = (0.120, 0.260, 0.175, 0.355)
    # 结算/连胜界面底部按钮（防误触：连胜页点左侧蓝白「再来一局」，普通结算页点右侧黄色「继续游戏」）
    btn_settle_far_right: Tuple[float, float, float, float] = (0.822, 0.878, 0.938, 0.948)   # 黄色：连胜页=分享 / 结算页=继续游戏
    btn_settle_mid_right: Tuple[float, float, float, float] = (0.672, 0.886, 0.780, 0.942)   # 蓝白：连胜页=继续 / 结算页=退出
    btn_streak_again: Tuple[float, float, float, float] = (0.508, 0.896, 0.616, 0.956)       # 蓝白：仅连胜页有「再来一局」


LAYOUT = LayoutConfig()


# =============================================================================
# 3. ADB 手机连接与控制模块
# =============================================================================

class ADBController:
    """通过 ADB 实时截屏与模拟点击控制安卓手机。"""

    def __init__(self, device_id: Optional[str] = None, adb_path: str = "adb"):
        self.adb_path = adb_path
        self.device_id = device_id
        self.width: int = 0
        self.height: int = 0
        self._tap_timeout_streak: int = 0
        self.last_tap_pixel: Optional[Tuple[int, int]] = None

    def _base_cmd(self) -> List[str]:
        cmd = [self.adb_path]
        if self.device_id:
            cmd.extend(["-s", self.device_id])
        return cmd

    def check_connection(self) -> str:
        """检查 ADB 设备连接状态并返回已连接的设备序列号。"""
        res = subprocess.run(
            [self.adb_path, "devices"],
            capture_output=True,
            text=True,
            check=False,
            timeout=8.0,
            creationflags=_NO_WIN,
        )
        if res.returncode != 0:
            raise RuntimeError(f"无法执行 adb 命令，请确认已安装 Android Platform-Tools 并加入 PATH：{res.stderr}")

        devices = []
        for line in res.stdout.splitlines()[1:]:
            parts = line.strip().split()
            if len(parts) >= 2 and parts[1] == "device":
                devices.append(parts[0])

        if (not devices or (self.device_id and self.device_id not in devices)) and self.device_id and ":" in self.device_id:
            # 对 127.0.0.1:16384 等网络 ADB 设备自动先试连一次，免去重启后手动点连接
            try:
                subprocess.run(
                    [self.adb_path, "connect", self.device_id],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=6.0,
                    creationflags=_NO_WIN,
                )
                res2 = subprocess.run(
                    [self.adb_path, "devices"],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=8.0,
                    creationflags=_NO_WIN,
                )
                if res2.returncode == 0:
                    devices = [
                        ln.strip().split()[0]
                        for ln in res2.stdout.splitlines()[1:]
                        if len(ln.strip().split()) >= 2 and ln.strip().split()[1] == "device"
                    ]
            except Exception:
                pass

        if not devices:
            raise RuntimeError("未检测到已授权的 ADB 设备。请开启手机 USB 调试并允许此电脑调试。")

        if self.device_id:
            if self.device_id not in devices:
                raise RuntimeError(f"指定设备 {self.device_id} 未在线，当前在线设备：{devices}")
        else:
            self.device_id = devices[0]
        return self.device_id

    def capture_screen(self, fast_raw: bool = True) -> np.ndarray:
        """
        通过内存管道实时截屏：
        默认使用原始帧缓冲 `screencap`（跳过手机端慢速 PNG 压缩，3K 屏提速 2~4 倍），
        若设备格式不兼容则自动回退到 `screencap -p`。
        """
        if fast_raw:
            try:
                res = subprocess.run(self._base_cmd() + ["exec-out", "screencap"], capture_output=True, check=False, timeout=8, creationflags=_NO_WIN)
            except subprocess.TimeoutExpired:
                raise RuntimeError("ADB 截屏超时 (fast_raw)")
            raw = res.stdout
            if res.returncode == 0 and len(raw) >= 16:
                w, h, fmt = struct.unpack_from("<III", raw, 0)
                if 300 <= w <= 5000 and 300 <= h <= 5000 and fmt == 1:
                    expected = w * h * 4
                    for header_len in (16, 12):
                        if len(raw) >= header_len + expected:
                            rgba = np.frombuffer(raw, dtype=np.uint8, count=expected, offset=header_len).reshape((h, w, 4))
                            self.width, self.height = w, h
                            return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)

        cmd = self._base_cmd() + ["exec-out", "screencap", "-p"]
        try:
            res = subprocess.run(cmd, capture_output=True, check=False, timeout=8, creationflags=_NO_WIN)
        except subprocess.TimeoutExpired:
            raise RuntimeError("ADB 截屏超时 (png)")
        if res.returncode != 0 or not res.stdout:
            raise RuntimeError(f"ADB 截屏失败：{res.stderr.decode('utf-8', errors='ignore')}")

        buf = np.frombuffer(res.stdout, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("ADB 截屏数据解码失败，请检查 USB 连接稳定性。")
        self.height, self.width = img.shape[:2]
        return img

    def tap_sequence_norm(self, points: Sequence[Tuple[float, float]], delay: float = 0.08, jitter: int = 4) -> bool:
        """在单次 adb shell 会话内连续点击多个归一化坐标，大幅降低多张选牌延迟。"""
        if not points:
            return True
        if self.width == 0 or self.height == 0:
            self.capture_screen()
        parts = []
        for idx, (rx, ry) in enumerate(points):
            tx = max(1, min(self.width - 2, int(rx * self.width) + random.randint(-jitter, jitter)))
            ty = max(1, min(self.height - 2, int(ry * self.height) + random.randint(-jitter, jitter)))
            parts.append(f"input tap {tx} {ty}")
            if idx < len(points) - 1:
                parts.append(f"sleep {delay:.2f}")
        try:
            res = subprocess.run(
                self._base_cmd() + ["shell", " && ".join(parts)],
                capture_output=True,
                check=False,
                timeout=max(8.0, len(points) * 2.0 + 4.0),
                creationflags=_NO_WIN,
            )
        except subprocess.TimeoutExpired:
            self._tap_timeout_streak += 1
            print(f"[{time.strftime('%H:%M:%S')}] [ADB超时] 连续点牌超时 ({self._tap_timeout_streak}/2)，已跳过防卡死")
            if self._tap_timeout_streak >= 2:
                self._tap_timeout_streak = 0
                self.reconnect()
            return False
        if res.returncode != 0:
            self._tap_timeout_streak += 1
            print(f"[{time.strftime('%H:%M:%S')}] [ADB点击异常] 连续点牌返回码 {res.returncode} ({self._tap_timeout_streak}/2)")
            if self._tap_timeout_streak >= 2:
                self._tap_timeout_streak = 0
                self.reconnect()
            return False
        self._tap_timeout_streak = 0
        return True

    def tap_pixel(self, x: int, y: int, jitter: int = 4) -> bool:
        """点击指定像素坐标，附加微小随机抖动模拟真人操作。"""
        tx = max(1, min(self.width - 2, x + random.randint(-jitter, jitter)))
        ty = max(1, min(self.height - 2, y + random.randint(-jitter, jitter)))
        self.last_tap_pixel = (tx, ty)
        try:
            res = subprocess.run(
                self._base_cmd() + ["shell", "input", "tap", str(tx), str(ty)],
                capture_output=True,
                check=False,
                timeout=6.0,
                creationflags=_NO_WIN,
            )
        except subprocess.TimeoutExpired:
            self._tap_timeout_streak += 1
            print(f"[{time.strftime('%H:%M:%S')}] [ADB超时] 点击 ({tx}, {ty}) 超时 ({self._tap_timeout_streak}/2)，已跳过防卡死")
            if self._tap_timeout_streak >= 2:
                self._tap_timeout_streak = 0
                self.reconnect()
            return False
        if res.returncode != 0:
            self._tap_timeout_streak += 1
            print(f"[{time.strftime('%H:%M:%S')}] [ADB点击异常] 点击 ({tx}, {ty}) 返回码 {res.returncode} ({self._tap_timeout_streak}/2)")
            if self._tap_timeout_streak >= 2:
                self._tap_timeout_streak = 0
                self.reconnect()
            return False
        self._tap_timeout_streak = 0
        return True

    def tap_norm(self, rx: float, ry: float, jitter: int = 4) -> bool:
        """点击归一化坐标 (rx, ry)。"""
        if self.width == 0 or self.height == 0:
            self.capture_screen()
        return self.tap_pixel(int(rx * self.width), int(ry * self.height), jitter=jitter)

    def reconnect(self) -> bool:
        """模拟器/无线 ADB 临时掉线 (device offline) 时自动 disconnect + connect 恢复。"""
        if not self.device_id or ":" not in self.device_id:
            return False
        try:
            subprocess.run([self.adb_path, "disconnect", self.device_id], capture_output=True, timeout=5, creationflags=_NO_WIN)
            time.sleep(0.5)
            res = subprocess.run([self.adb_path, "connect", self.device_id], capture_output=True, text=True, timeout=6, creationflags=_NO_WIN)
            return "connected" in (res.stdout + res.stderr).lower()
        except Exception:
            return False

    @staticmethod
    def _parse_foreground_package(dumpsys_out: str, package: str) -> Optional[bool]:
        """解析 `dumpsys window` 输出判断目标包名是否在前台；无法判断时保守返回 None。"""
        saw_focus = False
        for ln in (dumpsys_out or "").splitlines():
            if "mCurrentFocus" in ln or "mFocusedApp" in ln:
                saw_focus = True
                if package in ln:
                    return True
        return False if saw_focus else None

    def is_package_foreground(self, package: str = "com.tencent.tmgp.sgame") -> Optional[bool]:
        """检查目标 App 是否仍在前台（返回 False 表示已退出到桌面/其他应用，None 表示探测失败）。"""
        try:
            res = subprocess.run(
                self._base_cmd() + ["shell", "dumpsys", "window"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                timeout=6.0,
                creationflags=_NO_WIN,
            )
            if res.returncode != 0:
                return None
            return self._parse_foreground_package(res.stdout, package)
        except Exception:
            return None

    def launch_package(self, package: str = "com.tencent.tmgp.sgame") -> bool:
        """通过 ADB monkey 重新拉起目标 App。"""
        try:
            res = subprocess.run(
                self._base_cmd() + ["shell", "monkey", "-p", package, "-c", "android.intent.category.LAUNCHER", "1"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                timeout=15.0,
                creationflags=_NO_WIN,
            )
            return res.returncode == 0
        except Exception:
            return False

    def send_keyevent(self, keycode: int = 4) -> bool:
        """通过 ADB 发送系统按键（默认 4 = KEYCODE_BACK 返回键）。"""
        try:
            res = subprocess.run(
                self._base_cmd() + ["shell", "input", "keyevent", str(int(keycode))],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                timeout=6.0,
                creationflags=_NO_WIN,
            )
            return res.returncode == 0
        except Exception:
            return False

    def force_stop_package(self, package: str = "com.tencent.tmgp.sgame") -> bool:
        """通过 ADB 强制结束目标 App，供看门狗严重卡死时自愈重启。"""
        try:
            res = subprocess.run(
                self._base_cmd() + ["shell", "am", "force-stop", package],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                timeout=8.0,
                creationflags=_NO_WIN,
            )
            return res.returncode == 0
        except Exception:
            return False

    def tap_roi_center(self, roi: Tuple[float, float, float, float]) -> bool:
        cx = (roi[0] + roi[2]) / 2.0
        cy = (roi[1] + roi[3]) / 2.0
        return self.tap_norm(cx, cy)



class WindowCapturer:
    """
    Windows 原生零依赖高速窗口抓图（ctypes + user32/gdi32 PrintWindow PW_RENDERFULLCONTENT）：
      - 无需安装 mss / pygetwindow，直接抓取 MuMu 12 / scrcpy 内部渲染子窗口，延迟约 12~30ms（比 ADB 快 25~50 倍）；
      - 自动匹配与 ADB 宽高比一致的内部渲染视口（自动剔除模拟器标题栏与侧边栏），支持窗口被遮挡时后台抓图；
      - 若窗口最小化、黑屏或宽高比不匹配，返回 None 由主循环无缝回退 ADB 截屏，零误识别风险。
    """

    def __init__(self, title_keyword: str, target_aspect: Optional[float] = None):
        self.title_keyword = title_keyword.strip()
        self.target_aspect = target_aspect
        self._cached_hwnd: int = 0
        self._last_info: str = ""
        if os.name != "nt":
            raise RuntimeError("WindowCapturer 原生高速抓图仅支持 Windows 系统。")
        import ctypes
        from ctypes import wintypes
        self._ct = ctypes
        self._wt = wintypes
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
        self._init_win32_types()
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)  # Per-Monitor DPI Aware
        except Exception:
            try:
                self._user32.SetProcessDPIAware()
            except Exception:
                pass

    def set_target_aspect(self, width: int, height: int) -> None:
        if width > 0 and height > 0:
            self.target_aspect = float(width) / float(height)
            self._cached_hwnd = 0

    def _get_client_size(self, hwnd: int) -> Tuple[int, int]:
        rect = self._wt.RECT()
        if not self._user32.GetClientRect(hwnd, self._ct.byref(rect)):
            return 0, 0
        return int(rect.right - rect.left), int(rect.bottom - rect.top)

    def _get_class_name(self, hwnd: int) -> str:
        buf = self._ct.create_unicode_buffer(128)
        self._user32.GetClassNameW(hwnd, buf, 128)
        return buf.value

    def _get_title(self, hwnd: int) -> str:
        n = self._user32.GetWindowTextLengthW(hwnd)
        if n <= 0:
            return ""
        buf = self._ct.create_unicode_buffer(n + 1)
        self._user32.GetWindowTextW(hwnd, buf, n + 1)
        return buf.value

    def _init_win32_types(self) -> None:
        ct = self._ct
        wt = self._wt
        u32 = self._user32
        g32 = self._gdi32

        u32.IsWindow.argtypes = [wt.HWND]
        u32.IsWindow.restype = wt.BOOL
        u32.IsWindowVisible.argtypes = [wt.HWND]
        u32.IsWindowVisible.restype = wt.BOOL
        u32.GetClassNameW.argtypes = [wt.HWND, wt.LPWSTR, ct.c_int]
        u32.GetClassNameW.restype = ct.c_int
        u32.GetWindowTextLengthW.argtypes = [wt.HWND]
        u32.GetWindowTextLengthW.restype = ct.c_int
        u32.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ct.c_int]
        u32.GetWindowTextW.restype = ct.c_int
        u32.EnumWindows.argtypes = [ct.c_void_p, wt.LPARAM]
        u32.EnumWindows.restype = wt.BOOL
        u32.EnumChildWindows.argtypes = [wt.HWND, ct.c_void_p, wt.LPARAM]
        u32.EnumChildWindows.restype = wt.BOOL
        u32.IsIconic.argtypes = [wt.HWND]
        u32.IsIconic.restype = wt.BOOL
        u32.GetClientRect.argtypes = [wt.HWND, ct.POINTER(wt.RECT)]
        u32.GetClientRect.restype = wt.BOOL
        u32.GetDC.argtypes = [wt.HWND]
        u32.GetDC.restype = wt.HDC
        u32.ReleaseDC.argtypes = [wt.HWND, wt.HDC]
        u32.ReleaseDC.restype = ct.c_int
        u32.PrintWindow.argtypes = [wt.HWND, wt.HDC, wt.UINT]
        u32.PrintWindow.restype = wt.BOOL
        u32.SendMessageTimeoutW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM, wt.UINT, wt.UINT, ct.POINTER(ct.c_size_t)]
        u32.SendMessageTimeoutW.restype = wt.LPARAM

        g32.CreateCompatibleDC.argtypes = [wt.HDC]
        g32.CreateCompatibleDC.restype = wt.HDC
        g32.DeleteDC.argtypes = [wt.HDC]
        g32.DeleteDC.restype = wt.BOOL
        g32.CreateCompatibleBitmap.argtypes = [wt.HDC, ct.c_int, ct.c_int]
        g32.CreateCompatibleBitmap.restype = wt.HBITMAP
        g32.SelectObject.argtypes = [wt.HDC, wt.HGDIOBJ]
        g32.SelectObject.restype = wt.HGDIOBJ
        g32.DeleteObject.argtypes = [wt.HGDIOBJ]
        g32.DeleteObject.restype = wt.BOOL
        g32.BitBlt.argtypes = [wt.HDC, ct.c_int, ct.c_int, ct.c_int, ct.c_int, wt.HDC, ct.c_int, ct.c_int, wt.DWORD]
        g32.BitBlt.restype = wt.BOOL
        g32.GetDIBits.argtypes = [wt.HDC, wt.HBITMAP, wt.UINT, wt.UINT, ct.c_void_p, ct.c_void_p, wt.UINT]
        g32.GetDIBits.restype = ct.c_int

    def find_target_hwnd(self) -> int:
        user32 = self._user32
        ct = self._ct
        kw = self.title_keyword.lower()
        WNDENUMPROC = ct.WINFUNCTYPE(self._wt.BOOL, self._wt.HWND, self._wt.LPARAM)

        top_matches: List[Tuple[int, str]] = []
        def _enum_top(hwnd, _lp):
            if user32.IsWindowVisible(hwnd) and not user32.IsIconic(hwnd):
                t = self._get_title(hwnd)
                if t and kw in t.lower():
                    top_matches.append((int(hwnd), t))
            return True

        user32.EnumWindows(WNDENUMPROC(_enum_top), 0)
        if not top_matches:
            return 0

        best_hwnd = 0
        best_score = -1.0
        best_desc = ""
        render_hints = ("nemuwin", "render", "subwin", "opengl", "dx", "sdl", "qt5")

        for top_h, top_title in top_matches:
            cands: List[int] = [top_h]
            def _enum_child(ch, _lp):
                if user32.IsWindowVisible(ch):
                    cands.append(int(ch))
                return True
            user32.EnumChildWindows(top_h, WNDENUMPROC(_enum_child), 0)

            for ch in cands:
                w, h = self._get_client_size(ch)
                if w < 480 or h < 240:
                    continue
                aspect = float(w) / float(h)
                cls = self._get_class_name(ch)
                cls_l = cls.lower()
                is_child = (ch != top_h)

                if self.target_aspect is not None:
                    rel_err = abs(aspect - self.target_aspect) / max(self.target_aspect, 1e-6)
                    if rel_err > 0.06:
                        continue
                    score = (1.0 - rel_err) * 1000.0 + (120.0 if is_child else 0.0)
                else:
                    if aspect < 1.2:
                        continue
                    score = (120.0 if is_child else 0.0) + min(w * h / 1e5, 80.0)

                if any(rh in cls_l for rh in render_hints):
                    score += 60.0
                score += min(w * h / 2e5, 40.0)
                if score > best_score:
                    best_score = score
                    best_hwnd = ch
                    best_desc = f"{top_title} [{cls} {w}x{h}]"

        if best_hwnd:
            self._last_info = best_desc
        return best_hwnd

    def _grab_hwnd(self, hwnd: int) -> Optional[np.ndarray]:
        ct = self._ct
        user32 = self._user32
        gdi32 = self._gdi32

        if not user32.IsWindow(hwnd) or user32.IsIconic(hwnd):
            return None
        # 探测目标窗口 UI 线程是否卡死（SMTO_ABORTIFHUNG=0x0002, 超时 800ms），避免 PrintWindow 同步挂死主循环
        _probe_res = ct.c_size_t(0)
        if not user32.SendMessageTimeoutW(hwnd, 0, 0, 0, 0x0002, 800, ct.byref(_probe_res)):
            return None
        w, h = self._get_client_size(hwnd)
        if w < 480 or h < 240:
            return None
        if self.target_aspect is not None:
            rel_err = abs((float(w) / float(h)) - self.target_aspect) / max(self.target_aspect, 1e-6)
            if rel_err > 0.06:
                return None

        bmi_cls = getattr(self, "_bmi_cls", None)
        if bmi_cls is None:
            class _BITMAPINFOHEADER(ct.Structure):
                _fields_ = [
                    ("biSize", self._wt.DWORD),
                    ("biWidth", self._wt.LONG),
                    ("biHeight", self._wt.LONG),
                    ("biPlanes", self._wt.WORD),
                    ("biBitCount", self._wt.WORD),
                    ("biCompression", self._wt.DWORD),
                    ("biSizeImage", self._wt.DWORD),
                    ("biXPelsPerMeter", self._wt.LONG),
                    ("biYPelsPerMeter", self._wt.LONG),
                    ("biClrUsed", self._wt.DWORD),
                    ("biClrImportant", self._wt.DWORD),
                ]
            self._bmi_cls = _BITMAPINFOHEADER
            bmi_cls = _BITMAPINFOHEADER

        hgdi_err = ct.c_void_p(-1).value
        hwnd_dc = user32.GetDC(hwnd)
        if not hwnd_dc:
            return None
        mem_dc = None
        bmp = None
        old_obj = None
        try:
            mem_dc = gdi32.CreateCompatibleDC(hwnd_dc)
            if not mem_dc:
                return None
            bmp = gdi32.CreateCompatibleBitmap(hwnd_dc, w, h)
            if not bmp:
                return None
            old_obj = gdi32.SelectObject(mem_dc, bmp)
            if not old_obj or old_obj == hgdi_err:
                old_obj = None
                return None
            # PW_CLIENTONLY(1) | PW_RENDERFULLCONTENT(2) = 3，支持硬件加速窗口与遮挡抓取
            ok = user32.PrintWindow(hwnd, mem_dc, 3)
            if not ok:
                ok = user32.PrintWindow(hwnd, mem_dc, 2)
            if not ok:
                gdi32.BitBlt(mem_dc, 0, 0, w, h, hwnd_dc, 0, 0, 0x00CC0020)

            # 按 Win32 GetDIBits 契约先解绑位图再读取像素
            gdi32.SelectObject(mem_dc, old_obj)
            old_obj = None

            bmi = bmi_cls()
            bmi.biSize = ct.sizeof(bmi_cls)
            bmi.biWidth = w
            bmi.biHeight = -h  # top-down DIB
            bmi.biPlanes = 1
            bmi.biBitCount = 32
            bmi.biCompression = 0  # BI_RGB

            buf = ct.create_string_buffer(w * h * 4)
            lines = gdi32.GetDIBits(mem_dc, bmp, 0, h, buf, ct.byref(bmi), 0)
            if lines != h:
                return None
            bgra = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 4))
            bgr = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
            if float(bgr.mean()) < 3.0:
                return None
            return bgr
        finally:
            if mem_dc and old_obj:
                gdi32.SelectObject(mem_dc, old_obj)
            if bmp:
                gdi32.DeleteObject(bmp)
            if mem_dc:
                gdi32.DeleteDC(mem_dc)
            user32.ReleaseDC(hwnd, hwnd_dc)

    def capture(self) -> Optional[np.ndarray]:
        if self._cached_hwnd:
            img = self._grab_hwnd(self._cached_hwnd)
            if img is not None:
                return img
            self._cached_hwnd = 0
        hwnd = self.find_target_hwnd()
        if not hwnd:
            return None
        self._cached_hwnd = hwnd
        return self._grab_hwnd(hwnd)

    @property
    def last_info(self) -> str:
        return self._last_info

class GameStateTracker:
    """
    牌局记牌器与对手出牌追踪器：
    自动追踪本局上家/下家每次新出的牌，结合我方当前手牌，从标准 54 张牌库中扣减，
    实时推算外面（两位对手手中）剩余牌库与潜在炸弹。
    """

    FULL_DECK = {r: (1 if r in ("SJ", "BJ") else 4) for r in RANK_ORDER}

    def __init__(self) -> None:
        self.played_history: List[Tuple[str, Tuple[str, ...]]] = []
        self.played_counts: collections.Counter = collections.Counter()
        self.left_played_all: List[str] = []
        self.right_played_all: List[str] = []
        self.my_played_all: List[str] = []
        self.action_seq_32: List[Tuple[str, ...]] = []
        self.decision_counts: Tuple[int, int] = (0, 0)
        self._pending_seats = set()
        self._recovered: Dict[str, Tuple[str, ...]] = {}
        self.round_history: List[Tuple[Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]] = []
        self.last_my_play: Tuple[str, ...] = ()
        self.bomb_num: int = 0
        self.max_passed_single: List[int] = [0, 0, 0]
        self.max_passed_pair: List[int] = [0, 0, 0]
        self.max_passed_triple: List[int] = [0, 0, 0]
        self.max_passed_bomb: List[int] = [0, 0, 0]
        self.no_low_single_cap: List[int] = [0, 0, 0]   # 若某家三带一/飞机带单最小翼>=10，记录下界，温和降低其持小孤单概率
        self.played_high_single: List[List[str]] = [[], [], []]  # 记录某家打过单A/单2，温和降低其同时还藏同点大牌的概率
        self.opp_bid_strength: Dict[str, int] = {"left": 0, "right": 0}  # -1=不叫/不抢, 0=未知, +1=叫地主, +2=抢地主
        self.had_played_in_game: bool = False  # 标记本局是否已经正式出过牌，用于跨局自动清空上一局叫牌记录
        self._last_left: Tuple[str, ...] = ()
        self._last_right: Tuple[str, ...] = ()
        self._last_hand_size: int = 0
        # None 表示尚无已确认的基准。空元组表示本局已经出完。
        self.expected_hand: Optional[Tuple[str, ...]] = None
        self.pending_remainder: Optional[Tuple[str, ...]] = None
        self._turn_hand: Optional[Tuple[str, ...]] = None
        # 本局识别到的地主三张底牌；用于要不起阶段跨帧保留。
        self.landlord_bottom_cards: Tuple[str, ...] = ()
        self.bid_hand: Tuple[str, ...] = ()
        # 记牌器差值反推补录快照（防对手秒出/特效遮挡导致历史序列漏拍）
        self._last_outside_snap: Optional[Dict[str, int]] = None
        self._last_opp_counts: Optional[Tuple[int, int]] = None
        self._last_played_lens: Tuple[int, int] = (0, 0)
        self._snap_round = -1

    def reset(self, keep_bids: bool = False) -> None:
        self.played_history.clear()
        self.played_counts.clear()
        self.left_played_all.clear()
        self.right_played_all.clear()
        self.my_played_all.clear()
        self.action_seq_32.clear()
        self.decision_counts = (0, 0)
        self._pending_seats.clear()
        self._recovered.clear()
        self.round_history.clear()
        self.last_my_play = ()
        self.bomb_num = 0
        self.max_passed_single = [0, 0, 0]
        self.max_passed_pair = [0, 0, 0]
        self.max_passed_triple = [0, 0, 0]
        self.max_passed_bomb = [0, 0, 0]
        self.no_low_single_cap = [0, 0, 0]
        self.played_high_single = [[], [], []]
        if not keep_bids:
            self.bid_hand = ()
            self.opp_bid_strength = {"left": 0, "right": 0}
        self.had_played_in_game = False
        self._last_left = ()
        self._last_right = ()
        self._last_hand_size = 0
        self.expected_hand = None
        self.pending_remainder = None
        self._turn_hand = None
        self.landlord_bottom_cards = ()
        self._last_outside_snap = None
        self._last_opp_counts = None
        self._last_played_lens = (0, 0)
        self._snap_round = -1

    def resolve_bottom(self, role: str, hand: Sequence[str], observed: Sequence[str]) -> List[str]:
        """同局底牌不变。地主开局优先用包含关系完整的手牌差值，不能跨局取差。"""
        if role == "landlord" and len(hand) == 20 and len(self.bid_hand) == 17 and not self.had_played_in_game:
            delta = collections.Counter(hand) - collections.Counter(self.bid_hand)
            if sum(delta.values()) == 3 and all(n <= self.FULL_DECK.get(k, 0) for k, n in collections.Counter(hand).items()):
                self.landlord_bottom_cards = tuple(delta.elements())
                if len(observed) == 3 and collections.Counter(observed) != delta:
                    print(f"[底牌校验] 识别 {list(observed)}，按本局手牌差值采用 {list(self.landlord_bottom_cards)}")
        if not self.landlord_bottom_cards and len(observed) == 3:
            count = collections.Counter(observed)
            if all(n <= self.FULL_DECK.get(k, 0) for k, n in count.items()):
                if role != "landlord" or len(hand) != 20 or not (count - collections.Counter(hand)):
                    self.landlord_bottom_cards = tuple(observed)
        return list(self.landlord_bottom_cards)

    @classmethod
    def valid_play(cls, cards: Sequence[str]) -> bool:
        """空牌区表示过牌。非空牌区必须整手合法，不能丢掉未知点数后记入历史。"""
        return not cards or (
            all(n <= cls.FULL_DECK.get(r, 0) for r, n in collections.Counter(cards).items())
            and classify_move(cards) is not None
        )

    def round_actions(self, right: Sequence[str], left: Sequence[str]) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
        def resolve(side: str, cards: Sequence[str]) -> Tuple[str, ...]:
            if side in self._recovered:
                return self._recovered[side]
            return tuple(cards) if self.valid_play(cards) else ()
        return resolve("right", right), resolve("left", left)

    def update(self, my_hand: Sequence[str], left_played: Sequence[str], right_played: Sequence[str], *, new_turn: bool = False) -> None:
        # 新开一局检测（仅在无 '?' 完整识别为 17/20 张且已打过牌时才重置，避免局内遮挡恢复误清记牌器）
        if len(my_hand) > 0 and "?" not in my_hand:
            if len(my_hand) in (17, 20) and self.had_played_in_game and self._last_hand_size > 0 and len(my_hand) > self._last_hand_size:
                self.reset()
            self._last_hand_size = len(my_hand)
            if new_turn:
                self._turn_hand = tuple(my_hand)
                if self.pending_remainder is not None:
                    # 复检超时后，下一次已通过校验的画面重新建立基准，不补写未经确认的出牌。
                    self.expected_hand = self._turn_hand
                    self.pending_remainder = None

        # 空闲帧和要不起也会进入此处。无效观测保留该侧之前的去重状态。
        r_clean, l_clean = self.round_actions(right_played, left_played)
        l_tup = tuple(sorted(l_clean, key=RANK_TO_VAL.__getitem__)) if self.valid_play(left_played) else None
        r_tup = tuple(sorted(r_clean, key=RANK_TO_VAL.__getitem__)) if self.valid_play(right_played) else None

        def _is_superset(old_t: Tuple[str, ...], new_t: Tuple[str, ...]) -> bool:
            if not old_t or len(new_t) <= len(old_t):
                return False
            c_old, c_new = collections.Counter(old_t), collections.Counter(new_t)
            return all(c_old[k] <= c_new[k] for k in c_old)

        def _is_proper_subset(new_t: Tuple[str, ...], old_t: Tuple[str, ...]) -> bool:
            if not old_t or len(new_t) >= len(old_t):
                return False
            c_new, c_old = collections.Counter(new_t), collections.Counter(old_t)
            return all(c_new[k] <= c_old[k] for k in c_new)

        # 自己行动后的残影仍属上轮。空帧、明确换牌或下一次己方回合才能开启新记录。
        for side, now, old in (("left", l_tup, self._last_left), ("right", r_tup, self._last_right)):
            if now is None or side not in self._pending_seats:
                continue
            if new_turn or not now or now != old:
                self._pending_seats.discard(side)
                if side == "left":
                    self._last_left = ()
                else:
                    self._last_right = ()

        if l_tup and l_tup != self._last_left:
            if _is_proper_subset(l_tup, self._last_left):
                pass
            else:
                # 若无空帧间隔且新牌型严格包含旧牌型，说明同一手牌由残缺/遮挡补全，回滚旧计数防重复叠加
                if _is_superset(self._last_left, l_tup):
                    self.played_counts.subtract(self._last_left)
                    for c in self._last_left:
                        if c in self.left_played_all:
                            self.left_played_all.remove(c)
                    mv_old = classify_move(self._last_left)
                    if mv_old and mv_old.move_type in ("bomb", "rocket") and self.bomb_num > 0:
                        self.bomb_num -= 1
                    if self.played_history and self.played_history[-1] == ("left", self._last_left):
                        self.played_history.pop()
                self.played_history.append(("left", l_tup))
                self.played_counts.update(l_tup)
                self.left_played_all.extend(l_tup)
                mv_l = classify_move(l_tup)
                if mv_l and mv_l.move_type in ("bomb", "rocket"):
                    self.bomb_num += 1
                self._last_left = l_tup
        elif l_tup == ():
            self._last_left = ()

        if r_tup and r_tup != self._last_right:
            if _is_proper_subset(r_tup, self._last_right):
                pass
            else:
                if _is_superset(self._last_right, r_tup):
                    self.played_counts.subtract(self._last_right)
                    for c in self._last_right:
                        if c in self.right_played_all:
                            self.right_played_all.remove(c)
                    mv_old = classify_move(self._last_right)
                    if mv_old and mv_old.move_type in ("bomb", "rocket") and self.bomb_num > 0:
                        self.bomb_num -= 1
                    if self.played_history and self.played_history[-1] == ("right", self._last_right):
                        self.played_history.pop()
                self.played_history.append(("right", r_tup))
                self.played_counts.update(r_tup)
                self.right_played_all.extend(r_tup)
                mv_r = classify_move(r_tup)
                if mv_r and mv_r.move_type in ("bomb", "rocket"):
                    self.bomb_num += 1
                self._last_right = r_tup
        elif r_tup == ():
            self._last_right = ()

    def record_my_play(self, cards: Sequence[str]) -> None:
        tup = tuple(cards) if cards else ()
        if self._turn_hand is not None:
            self.expected_hand = tuple(_remove_cards(self._turn_hand, tup))
            self.pending_remainder = None
            self._turn_hand = None
        self.last_my_play = tup
        self._pending_seats = {"left", "right"}
        self.action_seq_32.append(tup)
        self.action_seq_32 = self.action_seq_32[-32:]
        if tup:
            self.played_history.append(("self", tup))
            self.played_counts.update(tup)
            self.my_played_all.extend(tup)
            mv_self = classify_move(tup)
            if mv_self and mv_self.move_type in ("bomb", "rocket"):
                self.bomb_num += 1

    def build_aligned_15_actions(
        self,
        cur_right_cards: Sequence[str],
        cur_left_cards: Sequence[str],
    ) -> List[Tuple[str, ...]]:
        """
        构造严格按 3 人固定槽位对齐的最近 15 步动作序列（每 3 步固定为 [我方, 右侧, 左侧]，不出填 ()）。
        确保最后 2 槽永远严格对应 [本轮右侧动作, 本轮左侧动作]，绝不因某家「不出」导致槽位错位！
        """
        r_now, l_now = self.round_actions(cur_right_cards, cur_left_cards)
        flat: List[Tuple[str, ...]] = []
        for my_m, r_m, l_m in self.round_history[-4:]:
            flat.extend([my_m, r_m, l_m])
        flat.extend([self.last_my_play, r_now, l_now])
        if len(flat) < 15:
            flat = [() for _ in range(15 - len(flat))] + flat
        return flat[-15:]

    def record_opponent_bids(self, left_bid: Optional[str], right_bid: Optional[str]) -> bool:
        """记录左右对手在叫牌阶段的表态 ('grab'=2, 'call'=1, 'pass'=-1)，返回是否有新变化。"""
        val_map = {"grab": 2, "call": 1, "pass": -1}
        changed = False
        for side, tag in (("left", left_bid), ("right", right_bid)):
            if tag not in val_map:
                continue
            v = val_map[tag]
            old = self.opp_bid_strength[side]
            if v > 0 and v > old:
                self.opp_bid_strength[side] = v
                changed = True
            elif v < 0 and old == 0:
                self.opp_bid_strength[side] = v
                changed = True
        return changed

    def get_pass_constraints(self, role: str = "") -> Dict[str, List[int]]:
        bid_by_idx = [0, 0, 0]
        if role in ("landlord", "landlord_down", "landlord_up"):
            my_idx = {"landlord": 0, "landlord_down": 1, "landlord_up": 2}[role]
            bid_by_idx[(my_idx + 1) % 3] = self.opp_bid_strength["right"]
            bid_by_idx[(my_idx + 2) % 3] = self.opp_bid_strength["left"]
        return {
            "single": list(self.max_passed_single),
            "pair": list(self.max_passed_pair),
            "triple": list(self.max_passed_triple),
            "bomb": list(self.max_passed_bomb),
            "bid": bid_by_idx,
            "no_low_cap": list(self.no_low_single_cap),
            "high_single": [list(x) for x in self.played_high_single],
        }

    def _record_pass_against(self, passer_idx: int, mover_idx: int, cards: Sequence[str]) -> None:
        if (passer_idx == 0) == (mover_idx == 0) or not cards:
            return
        mv = classify_move(cards)
        if mv is None:
            return
        if mv.move_type == "single" and mv.main_val >= 14:
            self.max_passed_single[passer_idx] = max(self.max_passed_single[passer_idx], mv.main_val)
        elif mv.move_type == "pair" and mv.main_val >= 11:
            self.max_passed_pair[passer_idx] = max(self.max_passed_pair[passer_idx], mv.main_val)
        elif mv.move_type in ("triple", "triple_1", "triple_2") and mv.main_val >= 11:
            self.max_passed_triple[passer_idx] = max(self.max_passed_triple[passer_idx], mv.main_val)
        elif mv.move_type == "bomb":
            self.max_passed_bomb[passer_idx] = max(self.max_passed_bomb[passer_idx], mv.main_val)

    def reconcile_counter_delta(
        self,
        cur_outside: Optional[Dict[str, int]],
        cur_left_n: int,
        cur_right_n: int,
    ) -> Optional[Tuple[str, Tuple[str, ...]]]:
        """
        用相邻两轮「顶部官方记牌器差值 + 左右剩余张数差值」反推补录漏拍的对手出牌：
          - 仅当外牌 15 格全单调不增、且缺口严格只归属于单一对手时才补录（零误归属）；
          - 自动补齐 left_played_all / right_played_all、bomb_num 及 ResNet 的 action_seq_32。
        """
        if not cur_outside or cur_left_n <= 0 or cur_right_n <= 0:
            return None
        backfilled: Optional[Tuple[str, Tuple[str, ...]]] = None
        if (self._last_outside_snap is not None and self._last_opp_counts is not None
                and len(self.round_history) == self._snap_round + 1):
            prev_out = self._last_outside_snap
            prev_l_n, prev_r_n = self._last_opp_counts
            prev_l_len, prev_r_len = self._last_played_lens
            monotonic = all(cur_outside.get(r, 0) <= prev_out.get(r, 0) for r in RANK_ORDER)
            if monotonic and cur_left_n <= prev_l_n and cur_right_n <= prev_r_n:
                delta_cnt = collections.Counter()
                for r in RANK_ORDER:
                    d = prev_out.get(r, 0) - cur_outside.get(r, 0)
                    if d > 0:
                        delta_cnt[r] = d
                obs_l = self.left_played_all[prev_l_len:]
                obs_r = self.right_played_all[prev_r_len:]
                obs_cnt = collections.Counter(obs_l) + collections.Counter(obs_r)
                if all(delta_cnt[r] >= obs_cnt[r] for r in obs_cnt):
                    for r, c in obs_cnt.items():
                        delta_cnt[r] -= c
                    missing: List[str] = []
                    for r in RANK_ORDER:
                        if delta_cnt[r] > 0:
                            missing.extend([r] * delta_cnt[r])
                    miss_l_n = (prev_l_n - cur_left_n) - len(obs_l)
                    miss_r_n = (prev_r_n - cur_right_n) - len(obs_r)
                    if missing and ((miss_l_n == len(missing) and miss_r_n == 0)
                                    or (miss_r_n == len(missing) and miss_l_n == 0)):
                        side = "left" if miss_l_n else "right"
                        observed = obs_l if miss_l_n else obs_r
                        full = tuple(sorted(observed + missing, key=RANK_TO_VAL.__getitem__))
                        if self.valid_play(full):
                            # 局部漏牌要拼回整手，但累计计数只能增加缺失部分。
                            old = classify_move(observed)
                            move = classify_move(full)
                            bombs = ("bomb", "rocket")
                            self.bomb_num += int(move.move_type in bombs) - int(old is not None and old.move_type in bombs)
                            if side == "left":
                                self.left_played_all.extend(missing)
                                self._last_left = full
                            else:
                                self.right_played_all.extend(missing)
                                self._last_right = full
                            self.played_counts.update(missing)
                            self._recovered[side] = full
                            backfilled = (side, full)
        self._snap_round = len(self.round_history)
        self._last_outside_snap = {r: int(cur_outside.get(r, 0)) for r in RANK_ORDER}
        self._last_opp_counts = (int(cur_left_n), int(cur_right_n))
        self._last_played_lens = (len(self.left_played_all), len(self.right_played_all))
        return backfilled

    def build_resnet_actions(self, right: Sequence[str], left: Sequence[str], role: str) -> List[Tuple[str, ...]]:
        """按实际出牌顺序返回截至本次决策的历史，包括过牌。重复识别不写入历史。"""
        r, l = self.round_actions(right, left)
        tail = [r, l]
        if not self.had_played_in_game:
            if not r and not l:
                tail = []
            elif not r and role != "landlord_up":
                tail = [l]
        return (self.action_seq_32 + tail)[-32:]

    def commit_round(self, cur_right_cards: Sequence[str], cur_left_cards: Sequence[str], role: str = "") -> None:
        r_now, l_now = self.round_actions(cur_right_cards, cur_left_cards)
        if role in ("landlord", "landlord_down", "landlord_up"):
            my_idx = {"landlord": 0, "landlord_down": 1, "landlord_up": 2}[role]
            right_idx, left_idx = (my_idx + 1) % 3, (my_idx + 2) % 3
            for p_idx, cards_played in ((right_idx, r_now), (left_idx, l_now)):
                if not cards_played:
                    continue
                mv_p = classify_move(cards_played)
                if mv_p is None:
                    continue
                if mv_p.move_type == "single" and mv_p.cards[0] in ("A", "2"):
                    if mv_p.cards[0] not in self.played_high_single[p_idx]:
                        self.played_high_single[p_idx].append(mv_p.cards[0])
                elif mv_p.move_type in ("triple_1", "plane_1"):
                    c_cnt = collections.Counter(mv_p.cards)
                    kickers = [RANK_TO_VAL[r] for r, n in c_cnt.items() if n == 1]
                    if kickers:
                        min_k = min(kickers)
                        if min_k >= 10:  # 带牌最小翼都 >= 10，说明手里大概率已无 3~8 小孤单
                            self.no_low_single_cap[p_idx] = max(self.no_low_single_cap[p_idx], min(min_k, 11))
            if self.last_my_play and not r_now:
                self._record_pass_against(right_idx, my_idx, self.last_my_play)
            if r_now and not l_now:
                self._record_pass_against(left_idx, right_idx, r_now)
            elif not r_now and self.last_my_play and not l_now:
                self._record_pass_against(left_idx, my_idx, self.last_my_play)
        self.round_history.append((self.last_my_play, r_now, l_now))
        self.action_seq_32 = self.build_resnet_actions(r_now, l_now, role)
        self._recovered.clear()
        self.had_played_in_game = True

    def remaining_outside(self, my_hand: Sequence[str]) -> Dict[str, int]:
        """计算外面（两位对手合计）各点数还剩多少张。"""
        my_cnt = collections.Counter(my_hand)
        rem: Dict[str, int] = {}
        for r in RANK_ORDER:
            left_n = self.FULL_DECK[r] - self.played_counts.get(r, 0) - my_cnt.get(r, 0)
            rem[r] = max(0, left_n)
        return rem

    def format_outside_summary(self, my_hand: Sequence[str]) -> str:
        rem = self.remaining_outside(my_hand)
        key_ranks = ["BJ", "SJ", "2", "A", "K", "Q", "J"]
        key_str = " ".join(f"{DISPLAY_NAME.get(r, r)}:{rem[r]}" for r in key_ranks if rem[r] > 0)
        bombs = [r for r in RANK_ORDER[:13] if rem[r] == 4]
        bomb_str = (" | 潜在炸弹:" + ",".join(bombs)) if bombs else ""
        return f"外面剩余大牌[{key_str or '无'}]{bomb_str}"


# =============================================================================
# 4. 画面视觉识别模块（按钮检测、手牌切分、模板匹配 + 可选 OCR）
# =============================================================================

@dataclasses.dataclass
class DetectedCard:
    rank: str
    cx_norm: float  # 牌面中心归一化 X 坐标（用于 ADB 点击）
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) 像素框
    score: float = 1.0


REF_AR = 2.20

def _x_scale(w: int, h: int) -> float:
    if w <= 0 or h <= 0:
        return 1.0
    return max(0.80, min(1.50, REF_AR / (w / float(h))))

def _adapt_roi(roi: Tuple[float, float, float, float], w: int, h: int) -> Tuple[float, float, float, float]:
    sc = _x_scale(w, h)
    if abs(sc - 1.0) < 0.005:
        return roi
    nx1 = max(0.01, min(0.98, 0.5 + (roi[0] - 0.5) * sc))
    nx2 = max(nx1 + 0.01, min(0.99, 0.5 + (roi[2] - 0.5) * sc))
    return (nx1, roi[1], nx2, roi[3])

def _crop_norm(img: np.ndarray, roi: Tuple[float, float, float, float]) -> Tuple[np.ndarray, int, int]:
    h, w = img.shape[:2]
    r = _adapt_roi(roi, w, h)
    x1, y1 = max(0, int(r[0] * w)), max(0, int(r[1] * h))
    x2, y2 = min(w, int(r[2] * w)), min(h, int(r[3] * h))
    return img[y1:y2, x1:x2], x1, y1


def _binarize_rank_ink(bgr_crop: np.ndarray) -> np.ndarray:
    """仅提取扑克牌上的黑色或红色点数笔画（过滤蓝色「农民」与橙色「地主」角标）。"""
    b = bgr_crop[:, :, 0].astype(np.int16)
    g = bgr_crop[:, :, 1].astype(np.int16)
    r = bgr_crop[:, :, 2].astype(np.int16)
    # 黑字：三通道均暗且近似无色偏
    is_black = (r < 115) & (g < 115) & (b < 115) & (np.abs(r - b) < 35)
    # 红字：兼容小号出牌区抗锯齿红笔画（如红桃/方块4），并用 |g-b|<28 严格排除橙色地主角标
    is_red = (r > 130) & ((r - g) > 42) & ((r - b) > 42) & (g < 145) & (np.abs(g - b) < 28)
    return (is_black | is_red).astype(np.uint8) * 255


class ScreenRecognizer:
    """王者荣耀斗地主画面识别器。"""

    TEMPLATE_SIZE = (28, 36)  # 归一化模板尺寸 (width, height)

    def __init__(self, templates_dir: Optional[str] = None, use_ocr: bool = False, yolo_model_path: Optional[str] = None):
        self.templates: Dict[str, List[np.ndarray]] = collections.defaultdict(list)
        self._bottom_templates = []
        path = (Path(templates_dir) if templates_dir else Path(__file__).resolve().parent.parent / "templates") / "bottom_ranks.npz"
        if path.is_file():
            try:
                with np.load(path, allow_pickle=False) as data:
                    ranks, features = data["ranks"].tolist(), data["features"]
                    if features.shape == (len(ranks), 19, 18) and set(ranks) == set(RANK_ORDER[:13]) | {"joker"}:
                        self._bottom_templates = list(zip(ranks, features.astype(np.float32)))
            except (OSError, KeyError, ValueError) as exc:
                print(f"[警告] 底牌小字模板不可用，回退通用识别：{exc}")
        if templates_dir and os.path.isdir(templates_dir):
            self._load_templates(templates_dir)

        self.yolo_model = None
        self._yolo_model_path = yolo_model_path
        self._yolo_cache_key: Optional[Tuple[int, float]] = None
        self._yolo_cache_ref: Any = None
        self._yolo_cache_boxes: List[Tuple[str, float, float, Tuple[int, int, int, int], float]] = []
        if yolo_model_path and os.path.isfile(yolo_model_path):
            try:
                from ultralytics import YOLO  # type: ignore
                self.yolo_model = YOLO(yolo_model_path)
                print(f"[YOLO11n 视觉引擎] 已成功加载：{yolo_model_path}（替代传统切块模板识别手牌与对手出牌）")
            except Exception as exc:
                print(f"[警告] 加载 YOLO 模型失败，将回退传统模板识别：{exc}", file=sys.stderr)

        self.ocr_engine = None
        if use_ocr:
            try:
                from rapidocr_onnxruntime import RapidOCR  # type: ignore
                self.ocr_engine = RapidOCR()
            except ImportError:
                print("[提示] 未安装 rapidocr-onnxruntime，将仅使用模板匹配。", file=sys.stderr)

    def _yolo_detect_all(self, img: np.ndarray, conf: float = 0.28) -> List[Tuple[str, float, float, Tuple[int, int, int, int], float]]:
        """
        对同一帧画面只跑 1 次 YOLO11n 前向推理（按 id(img) 缓存），
        返回 [(rank, cx_norm, cy_norm, (x1,y1,x2,y2), score), ...]，并做同位置跨类别 NMS 去重。
        """
        if self.yolo_model is None:
            return []
        cache_key = (id(img), round(float(conf), 3))
        if self._yolo_cache_key == cache_key and self._yolo_cache_ref is img:
            return self._yolo_cache_boxes
        h, w = img.shape[:2]
        mode = os.environ.get("HOK_COMPUTE_MODE", "auto")
        device_args = {"device": "cpu"} if mode == "cpu" or (self._yolo_model_path and str(self._yolo_model_path).lower().endswith(".onnx")) else ({"device": 0} if mode == "gpu" else {})
        res = self.yolo_model.predict(img, imgsz=640, conf=conf, iou=0.45, verbose=False, **device_args)
        raw: List[Tuple[str, float, float, Tuple[int, int, int, int], float]] = []
        if res and res[0].boxes is not None and len(res[0].boxes) > 0:
            boxes = res[0].boxes
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy()
            for (x1, y1, x2, y2), sc, ci in zip(xyxy, confs, clss):
                idx = int(ci)
                if not (0 <= idx < len(RANK_ORDER)):
                    continue
                rk = RANK_ORDER[idx]
                bx1, by1, bx2, by2 = max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))
                cx_n = ((bx1 + bx2) / 2.0) / float(w)
                cy_n = ((by1 + by2) / 2.0) / float(h)
                raw.append((rk, cx_n, cy_n, (bx1, by1, bx2, by2), float(sc)))
        # 跨类别去重（同一张牌若同时命中两个相近类，仅保留最高置信度）
        raw.sort(key=lambda t: t[4], reverse=True)
        kept: List[Tuple[str, float, float, Tuple[int, int, int, int], float]] = []
        for item in raw:
            ax1, ay1, ax2, ay2 = item[3]
            a_area = max(1, (ax2 - ax1) * (ay2 - ay1))
            dup = False
            for k in kept:
                bx1, by1, bx2, by2 = k[3]
                inter = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
                if inter / float(min(a_area, max(1, (bx2 - bx1) * (by2 - by1)))) > 0.50:
                    dup = True
                    break
            if not dup:
                kept.append(item)
        self._yolo_cache_key = cache_key
        self._yolo_cache_ref = img
        self._yolo_cache_boxes = kept
        return kept

    def clear_yolo_cache(self) -> None:
        self._yolo_cache_key = None
        self._yolo_cache_ref = None
        self._yolo_cache_boxes = []

    def _load_templates(self, templates_dir: str) -> None:
        """从目录加载模板图片，文件名格式如 `A.png`、`10_1.png`、`SJ.png`。"""
        for path in sorted(Path(templates_dir).glob("*.png")):
            stem = path.stem.split("_")[0].upper()
            if stem in RANK_TO_VAL:
                tpl = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                if tpl is not None:
                    tpl = cv2.resize(tpl, self.TEMPLATE_SIZE, interpolation=cv2.INTER_AREA)
                    self.templates[stem].append(tpl)

    def is_my_turn(self, img: np.ndarray) -> Tuple[bool, bool]:
        """
        严格检测当前是否轮到自己出牌，彻底杜绝将跟牌/加倍误判为「自由领出」：
          - 必须先确认场上已有「地主」徽章，且出牌闹钟在位 (x=0.395~0.455)
          - 检测左侧「不出」按钮中心高白区域 (实测跟牌 ~0.66，自由领出严格 0.000)
          - 只要有「不出」白按钮或右侧黄色按钮，就 100% 锁定跟牌模式 (True, True)
          - 仅当：已有地主 + 闹钟在位 + 无「不出」按钮 + 无右侧黄色按钮 + 中间黄色「出牌」充分亮起，才返回自由领出 (True, False)
        """
        # 直接排除叫/抢地主界面（左侧叫地主按钮亮黄时不是出牌阶段），不再依赖地主徽章防止漏触发
        bid_crop, _, _ = _crop_norm(img, LAYOUT.btn_bid_roi)
        hsv_bid = cv2.cvtColor(bid_crop, cv2.COLOR_BGR2HSV)
        bid_yellow = float(np.count_nonzero(cv2.inRange(hsv_bid, np.array([15, 95, 170]), np.array([36, 255, 255])))) / max(1, hsv_bid.shape[0] * hsv_bid.shape[1])
        if bid_yellow > 0.30:
            return False, False

        def _yellow_ratio(roi: Tuple[float, float, float, float]) -> float:
            crop, _, _ = _crop_norm(img, roi)
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, np.array([15, 95, 170]), np.array([36, 255, 255]))
            return float(np.count_nonzero(mask)) / max(1, hsv.shape[0] * hsv.shape[1])

        right_yellow = _yellow_ratio(LAYOUT.btn_play_roi)
        center_yellow = _yellow_ratio(LAYOUT.btn_play_lead_roi)

        # 左侧「不出」按钮中心纯白占比（严格区分蓝色牌桌 0.000 与白底「不出」按钮 ~0.66）
        pass_inner, _, _ = _crop_norm(img, (0.270, 0.585, 0.365, 0.635))
        hsv_pass = cv2.cvtColor(pass_inner, cv2.COLOR_BGR2HSV)
        white_pass = float(np.count_nonzero(cv2.inRange(hsv_pass, np.array([0, 0, 220]), np.array([180, 55, 255])))) / max(1, hsv_pass.shape[0] * hsv_pass.shape[1])

        # 闹钟橙色边框检测（过滤加倍/结算等非出牌画面）
        clock_crop, _, _ = _crop_norm(img, (0.395, 0.540, 0.455, 0.655))
        hsv_clk = cv2.cvtColor(clock_crop, cv2.COLOR_BGR2HSV)
        clock_orange = float(np.count_nonzero(cv2.inRange(hsv_clk, np.array([8, 120, 180]), np.array([28, 255, 255])))) / max(1, hsv_clk.shape[0] * hsv_clk.shape[1])

        if clock_orange < 0.12:
            return False, False

        # 只要出现白底「不出」按钮或右侧黄色「出牌」按钮，就是强制跟牌模式
        if white_pass > 0.30 or right_yellow > 0.45:
            # 若按钮还在淡入（右侧黄色不足 0.45 且尚未完全出现），先等下一帧
            if right_yellow > 0.45 or (white_pass > 0.45 and center_yellow > 0.45):
                return True, True
            return False, False

        # 动画过渡保护
        if right_yellow > 0.10 or white_pass > 0.15:
            return False, False

        # 仅在 5 个条件全部满足时，才确认为自由领出
        if center_yellow > 0.55 and right_yellow <= 0.10 and white_pass <= 0.15:
            # 炸弹动画也能同时点亮闹钟和出牌区域。检查白色钟面、按钮两翼和深色文字。
            button, _, _ = _crop_norm(img, LAYOUT.btn_play_lead_roi)
            bh, bw = button.shape[:2]
            if bh < 5 or bw < 8 or np.mean(clock_crop.min(axis=2) > 190) < 0.08:
                return False, False
            hsv = cv2.cvtColor(button, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, (15, 95, 170), (36, 255, 255))
            text = hsv[int(bh*.15):int(bh*.85), int(bw*.28):int(bw*.72), 2]
            wings = min(np.mean(mask[:, :bw//4] > 0), np.mean(mask[:, -bw//4:] > 0))
            if wings < 0.40 or np.mean(text < 140) < 0.055:
                return False, False
            return True, False
        return False, False

    def detect_role(self, img: np.ndarray, fallback_role: Optional[str] = None) -> str:
        """
        检测己方身份：
          - 'landlord'      (地主)
          - 'landlord_down' (地主下家，即左侧上家是地主)
          - 'landlord_up'   (地主上家，即右侧下家是地主)
        """
        def _has_orange_badge(roi: Tuple[float, float, float, float]) -> float:
            crop, _, _ = _crop_norm(img, roi)
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            orange = cv2.inRange(hsv, np.array([8, 120, 160]), np.array([28, 255, 255]))
            return float(np.count_nonzero(orange)) / max(1, orange.size)

        left_score = _has_orange_badge(LAYOUT.landlord_badge_left)
        right_score = _has_orange_badge(LAYOUT.landlord_badge_right)
        self_score = _has_orange_badge(LAYOUT.landlord_badge_self)

        # 辅助校验：检查自己最右侧手牌右上角的斜角标（橙色=地主，蓝色=农民），避免头像被特效/称号挡住时误判
        hand_blobs = self.segment_rank_blobs(img, LAYOUT.hand_rank_roi)
        if hand_blobs:
            last_x2 = hand_blobs[-1][2]
            h_img, w_img = img.shape[:2]
            rx1 = min(w_img - 2, last_x2 + int(w_img * 0.015))
            rx2 = min(w_img, last_x2 + int(w_img * 0.075))
            ry1, ry2 = int(h_img * 0.695), int(h_img * 0.785)
            if rx2 > rx1 + 4:
                ribbon = img[ry1:ry2, rx1:rx2]
                hsv_r = cv2.cvtColor(ribbon, cv2.COLOR_BGR2HSV)
                rib_orange = float(np.count_nonzero(cv2.inRange(hsv_r, np.array([8, 120, 160]), np.array([28, 255, 255])))) / max(1, hsv_r.shape[0] * hsv_r.shape[1])
                rib_blue = float(np.count_nonzero(cv2.inRange(hsv_r, np.array([95, 110, 140]), np.array([125, 255, 255])))) / max(1, hsv_r.shape[0] * hsv_r.shape[1])
                if rib_orange > 0.12 and rib_orange > rib_blue * 1.5:
                    return "landlord"

        if self_score > 0.08 and self_score >= max(left_score, right_score):
            return "landlord"
        if left_score >= right_score and left_score > 0.04:
            return "landlord_down"
        if right_score > 0.04:
            return "landlord_up"
        if fallback_role in ("landlord", "landlord_up", "landlord_down"):
            return fallback_role
        return "landlord_down"

    def has_landlord_decided(self, img: np.ndarray) -> bool:
        """检查场上是否已有任意玩家亮出「地主」橙色徽章（未亮出则说明仍在叫/抢地主阶段）。"""
        for roi in (LAYOUT.landlord_badge_left, LAYOUT.landlord_badge_right, LAYOUT.landlord_badge_self):
            crop, _, _ = _crop_norm(img, roi)
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            orange = cv2.inRange(hsv, np.array([8, 120, 160]), np.array([28, 255, 255]))
            if float(np.count_nonzero(orange)) / max(1, orange.size) > 0.05:
                return True
        return False

    def detect_bid_type(self, img: np.ndarray) -> str:
        """精准区分当前按钮是「叫地主」('call') 还是「抢地主」('grab')。"""
        crop, _, _ = _crop_norm(img, (0.365, 0.582, 0.435, 0.638))
        if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 10:
            return "call"
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        ink = (gray < 135).astype(np.uint8)
        cs = ink.sum(axis=0)
        raw, in_s, st = [], False, 0
        for x, v in enumerate(cs):
            if v >= 1 and not in_s:
                in_s, st = True, x
            elif v == 0 and in_s:
                in_s = False
                if x - st >= 2:
                    raw.append((st, x))
        if in_s and len(cs) - st >= 2:
            raw.append((st, len(cs)))
        if not raw:
            return "call"
        H, W = img.shape[:2]
        sc = _x_scale(W, H)
        merge_gap = max(3, int(3 * W / 1024.0 * sc))
        max_cw = max(14, int(0.022 * W * sc))
        merged = []
        for s, e in raw:
            if merged and s - merged[-1][1] <= merge_gap and e - merged[-1][0] <= max_cw:
                merged[-1] = (merged[-1][0], e)
            else:
                merged.append((s, e))
        s0, e0 = merged[0]
        sub = ink[:, s0:e0]
        ys = np.where(sub.any(axis=1))[0]
        if len(ys) == 0:
            return "call"
        g = cv2.resize(sub[int(ys.min()):int(ys.max()) + 1, :].astype(np.float32), (14, 14), interpolation=cv2.INTER_AREA).flatten()
        grab_rows = [
            ".###...#####..", ".###..#######.", "#########.###.", "#########..##.",
            ".############.", ".###..#######.", ".####.#######.", ".#######...##.",
            "#####.##...##.", "####..##...##.", ".###..##...##.", ".###..##......",
            ".###..########", ".###..########",
        ]
        call_rows = [
            "######.##..###", "#########..###", "#########..###", "##..#####..###",
            "##..#####..###", "##..#####..###", "##..#####..###", "##..######.###",
            "##..##########", "##..##########", "###.##########", "######.....###",
            "######.....###", "...........###",
        ]
        t_grab = np.array([1.0 if ch == "#" else 0.0 for r in grab_rows for ch in r], dtype=np.float32)
        t_call = np.array([1.0 if ch == "#" else 0.0 for r in call_rows for ch in r], dtype=np.float32)
        def _ncc(a: np.ndarray, b: np.ndarray) -> float:
            a = a - a.mean(); b = b - b.mean()
            den = float(np.sqrt((a * a).sum() * (b * b).sum()))
            return float((a * b).sum() / den) if den > 1e-5 else 0.0
        return "grab" if _ncc(g, t_grab) > _ncc(g, t_call) else "call"

    def is_bidding_turn(self, img: np.ndarray) -> bool:
        """检测当前是否处于轮到自己「叫地主 / 抢地主」的阶段（左侧黄色按钮 + 右侧蓝白按钮，且尚无地主）。"""
        if self.has_landlord_decided(img):
            return False
        bid_crop, _, _ = _crop_norm(img, LAYOUT.btn_bid_roi)
        hsv_bid = cv2.cvtColor(bid_crop, cv2.COLOR_BGR2HSV)
        yellow_r = float(np.count_nonzero(cv2.inRange(hsv_bid, np.array([15, 95, 170]), np.array([36, 255, 255])))) / max(1, bid_crop.shape[0] * bid_crop.shape[1])
        nobid_crop, _, _ = _crop_norm(img, LAYOUT.btn_no_bid_roi)
        hsv_nb = cv2.cvtColor(nobid_crop, cv2.COLOR_BGR2HSV)
        # 右侧「不叫/不抢」按钮主体为高亮度白/浅蓝
        bright_r = float(np.count_nonzero(cv2.inRange(hsv_nb, np.array([0, 0, 210]), np.array([180, 90, 255])))) / max(1, nobid_crop.shape[0] * nobid_crop.shape[1])
        if yellow_r <= 0.45 or bright_r <= 0.40:
            return False
        # 开场动画和选区页也有黄白色块。叫抢时记牌器可能尚未显示，但下方有整排手牌。
        cards, _, _ = _crop_norm(img, (.21, .85, .79, .93))
        return bool(cards.size and np.mean(cards.min(axis=2) > 170) > .40)

    def detect_opponent_bids(self, img: np.ndarray) -> Tuple[Optional[str], Optional[str]]:
        """
        在叫地主/抢地主阶段精准识别左右两家的表态气泡（零 OCR、实机 100% 分离）：
          - 叫地主：白字「叫」+ 黄字「地主」（yr>=0.08, wr>=0.03, 宽>=0.082W, 无上方x2倍）-> 'call'
          - 抢地主：白字「抢」+ 黄字「地主」+ 上方黄色「x2倍」（x2_yr>=0.06）-> 'grab'
          - 不叫/不抢：纯黄2字（yr>=0.08, wr<0.03, 宽 0.045~0.082W）-> 'pass'
        """
        if self.has_landlord_decided(img):
            return None, None
        w_img = float(img.shape[1])

        def _check_side(main_roi: Tuple[float, float, float, float], x2_roi: Tuple[float, float, float, float]) -> Optional[str]:
            c, _, _ = _crop_norm(img, main_roi)
            hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
            ym = cv2.inRange(hsv, np.array([18, 120, 180]), np.array([34, 255, 255]))
            wm = cv2.inRange(hsv, np.array([0, 0, 225]), np.array([180, 40, 255]))
            yr = float(np.count_nonzero(ym)) / max(1, ym.size)
            if yr < 0.08 or yr > 0.45:
                return None
            ys_y, xs_y = np.where(ym > 0)
            yx1 = int(xs_y.min())
            px2 = min(c.shape[1], yx1 + int(0.036 * w_img))
            # 仅检测黄色气泡首字内部纯白占比（叫/抢=0.29~0.36，不叫/不抢严格 0.000，彻底免疫右侧角色白衣领干扰）
            first_char = wm[int(ys_y.min()):int(ys_y.max()) + 1, yx1:px2]
            wr_first = float(np.count_nonzero(first_char)) / max(1, first_char.size)
            if wr_first >= 0.18:
                cx2, _, _ = _crop_norm(img, x2_roi)
                hsv2 = cv2.cvtColor(cx2, cv2.COLOR_BGR2HSV)
                x2_yr = float(np.count_nonzero(cv2.inRange(hsv2, np.array([18, 120, 180]), np.array([34, 255, 255])))) / max(1, cx2.shape[0] * cx2.shape[1])
                return "grab" if x2_yr >= 0.06 else "call"
            return "pass"

        l_bid = _check_side((0.285, 0.295, 0.415, 0.405), (0.310, 0.215, 0.400, 0.295))
        r_bid = _check_side((0.645, 0.295, 0.775, 0.405), (0.665, 0.215, 0.760, 0.295))
        return l_bid, r_bid

    def is_double_card_empty(self, img: np.ndarray) -> bool:
        """检测「加倍卡 剩余0」灰显按钮 + 居中闹钟。"""
        bid_crop, _, _ = _crop_norm(img, LAYOUT.btn_bid_roi)
        hsv_bid = cv2.cvtColor(bid_crop, cv2.COLOR_BGR2HSV)
        gray_r = float(np.count_nonzero((hsv_bid[:, :, 1] < 55) & (hsv_bid[:, :, 2] > 140) & (hsv_bid[:, :, 2] < 245))) / max(1, bid_crop.shape[0] * bid_crop.shape[1])
        clk_crop, _, _ = _crop_norm(img, (0.480, 0.545, 0.540, 0.655))
        hsv_clk = cv2.cvtColor(clk_crop, cv2.COLOR_BGR2HSV)
        org_r = float(np.count_nonzero(cv2.inRange(hsv_clk, np.array([8, 120, 160]), np.array([28, 255, 255])))) / max(1, clk_crop.shape[0] * clk_crop.shape[1])
        return gray_r > 0.50 and org_r > 0.12

    def is_double_turn(self, img: np.ndarray) -> bool:
        """检测是否处于「加倍 / 不加倍」阶段（兼容有加倍卡黄按钮与加倍卡剩余0灰按钮，严防对局中误触发）。"""
        if not self.has_landlord_decided(img):
            return False
        # 1. 对局一旦出过牌，顶部记牌器总余牌必 < 34（农民开局37、地主开局34），绝不可能是加倍阶段！
        tc = self.recognize_top_counter(img)
        if tc is not None and sum(tc.values()) < 34:
            return False
        # 快速排除明显的局中画面。按钮命中后由主循环按身份严格检查手牌，空手牌需留图。
        hand_cards = self.recognize_hand(img)
        if 0 < len(hand_cards) < 16:
            return False
        # 2. 检测与「加倍/不加倍」(x=0.332~0.686) 完全无重叠的左右边缘：左侧「不出」左半(0.260~0.320) 或右侧「出牌」右半(0.695~0.742)
        pass_far_l, _, _ = _crop_norm(img, (0.260, 0.585, 0.320, 0.635))
        if float(np.count_nonzero(cv2.inRange(cv2.cvtColor(pass_far_l, cv2.COLOR_BGR2HSV), np.array([0, 0, 220]), np.array([180, 55, 255])))) / max(1, pass_far_l.shape[0] * pass_far_l.shape[1]) > 0.25:
            return False
        rplay_far_r, _, _ = _crop_norm(img, (0.695, 0.580, 0.742, 0.640))
        if float(np.count_nonzero(cv2.inRange(cv2.cvtColor(rplay_far_r, cv2.COLOR_BGR2HSV), np.array([15, 95, 170]), np.array([36, 255, 255])))) / max(1, rplay_far_r.shape[0] * rplay_far_r.shape[1]) > 0.25:
            return False

        nobid_crop, _, _ = _crop_norm(img, LAYOUT.btn_no_bid_roi)
        hsv_nb = cv2.cvtColor(nobid_crop, cv2.COLOR_BGR2HSV)
        bright_r = float(np.count_nonzero(cv2.inRange(hsv_nb, np.array([0, 0, 210]), np.array([180, 90, 255])))) / max(1, nobid_crop.shape[0] * nobid_crop.shape[1])
        if bright_r <= 0.40:
            return False
        bid_crop, _, _ = _crop_norm(img, LAYOUT.btn_bid_roi)
        hsv_bid = cv2.cvtColor(bid_crop, cv2.COLOR_BGR2HSV)
        yellow_r = float(np.count_nonzero(cv2.inRange(hsv_bid, np.array([15, 95, 170]), np.array([36, 255, 255])))) / max(1, bid_crop.shape[0] * bid_crop.shape[1])
        return yellow_r > 0.45 or self.is_double_card_empty(img)

    def is_pass_only_turn(self, img: np.ndarray) -> bool:
        """检测是否处于「要不起」单按钮界面（闹钟在位 + 居中蓝白「要不起」按钮亮起 + 无任何黄色按钮）。"""
        clock_crop, _, _ = _crop_norm(img, (0.395, 0.540, 0.455, 0.655))
        hsv_clk = cv2.cvtColor(clock_crop, cv2.COLOR_BGR2HSV)
        clock_orange = float(np.count_nonzero(cv2.inRange(hsv_clk, np.array([8, 120, 180]), np.array([28, 255, 255])))) / max(1, hsv_clk.shape[0] * hsv_clk.shape[1])
        if clock_orange < 0.12:
            return False

        # 确保左/中/右三个黄色按钮位均无黄色
        for roi in (LAYOUT.btn_bid_roi, LAYOUT.btn_play_lead_roi, LAYOUT.btn_play_roi):
            c, _, _ = _crop_norm(img, roi)
            hsv_c = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
            if float(np.count_nonzero(cv2.inRange(hsv_c, np.array([15, 95, 170]), np.array([36, 255, 255])))) / max(1, hsv_c.shape[0] * hsv_c.shape[1]) > 0.25:
                return False

        # 检测居中「要不起」按钮内部高白占比
        center_inner, _, _ = _crop_norm(img, (0.480, 0.585, 0.575, 0.635))
        hsv_ci = cv2.cvtColor(center_inner, cv2.COLOR_BGR2HSV)
        white_center = float(np.count_nonzero(cv2.inRange(hsv_ci, np.array([0, 0, 220]), np.array([180, 55, 255])))) / max(1, hsv_ci.shape[0] * hsv_ci.shape[1])
        return white_center > 0.45

    _POPUP_X_TEMPLATES: Optional[List[Tuple[int, np.ndarray]]] = None

    @classmethod
    def _get_popup_x_templates(cls) -> List[Tuple[int, np.ndarray]]:
        if cls._POPUP_X_TEMPLATES is None:
            tmpls: List[Tuple[int, np.ndarray]] = []
            for sz in (14, 16, 18, 22, 26, 30, 34):
                t = np.zeros((sz, sz), dtype=np.uint8)
                m = max(2, sz // 6)
                th = max(2, round(sz / 6.5))
                cv2.line(t, (m, m), (sz - 1 - m, sz - 1 - m), 255, th, cv2.LINE_AA)
                cv2.line(t, (sz - 1 - m, m), (m, sz - 1 - m), 255, th, cv2.LINE_AA)
                tmpls.append((sz, t))
            cls._POPUP_X_TEMPLATES = tmpls
        return cls._POPUP_X_TEMPLATES

    @staticmethod
    def _hsv_ratio(hsv: np.ndarray, rx1: float, ry1: float, rx2: float, ry2: float, hlo: int, hhi: int, slo: int, vlo: int) -> float:
        h, w = hsv.shape[:2]
        sub = hsv[int(h * ry1):int(h * ry2), int(w * rx1):int(w * rx2)]
        if sub.size == 0:
            return 0.0
        return float(((sub[:, :, 0] >= hlo) & (sub[:, :, 0] <= hhi) & (sub[:, :, 1] >= slo) & (sub[:, :, 2] >= vlo)).mean())

    def detect_health_popup(self, img: np.ndarray) -> Optional[Tuple[str, float, float]]:
        """检测「呵护双眼 请您休息一下」健康系统提醒弹窗（蓝确定 + 蓝帮助 + 金前往营地）。"""
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        b1 = self._hsv_ratio(hsv, 0.455, 0.615, 0.540, 0.675, 95, 118, 90, 120)
        b2 = self._hsv_ratio(hsv, 0.555, 0.615, 0.640, 0.675, 95, 118, 90, 120)
        gd = self._hsv_ratio(hsv, 0.658, 0.615, 0.742, 0.675, 16, 34, 80, 130)
        if b1 >= 0.55 and b2 >= 0.55 and gd >= 0.45:
            return ("health_popup", 0.498, 0.645)
        return None

    def find_popup_close_x(self, img: np.ndarray) -> Optional[Tuple[float, float, float]]:
        """
        在屏幕右上角区域 (x: 0.62..0.97, y: 0.03..0.42) 动态搜索任意形状/位置弹窗的白色关闭 X。
        返回 (score, cx_norm, cy_norm) 或 None。
        """
        h, w = img.shape[:2]
        x1, x2 = int(w * 0.58), int(w * 0.97)
        y1, y2 = int(h * 0.03), int(h * 0.44)
        roi = img[y1:y2, x1:x2]
        if roi.size == 0:
            return None
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        wmask = ((hsv[:, :, 2] >= 185) & (hsv[:, :, 1] <= 70)).astype(np.uint8) * 255
        best_sc = 0.0
        best_cx = 0.0
        best_cy = 0.0
        for sz, tmpl in self._get_popup_x_templates():
            if wmask.shape[0] < sz or wmask.shape[1] < sz:
                continue
            res = cv2.matchTemplate(wmask, tmpl, cv2.TM_CCOEFF_NORMED)
            _, maxv, _, maxloc = cv2.minMaxLoc(res)
            if maxv > best_sc:
                best_sc = float(maxv)
                best_cx = (x1 + maxloc[0] + sz * 0.5) / w
                best_cy = (y1 + maxloc[1] + sz * 0.5) / h
        if best_sc >= 0.62:
            return (best_sc, best_cx, best_cy)
        return None

    # 右侧橙色横幅中“王者斗地主”的字形。以 1024×460 为基准，蓝通道 >158 的 64×14 位掩码。
    _DDZ_LABEL = np.unpackbits(np.frombuffer(bytes.fromhex(
        "000000000000000000000000000000001fe1f908412401800300660641bf1ff8"
        "0300660041fd01800303ff18412501801fe07004412501800301fe0041250ff0"
        "0301821ff12501800300fe00c1a401800300820043a081803ff0c600403f9ff8"
        "00000000000000000000000000000000"
    ), dtype=np.uint8)).reshape(14, 64)

    def _find_right_ddz(self, img: np.ndarray, hsv: np.ndarray) -> Optional[Tuple[float, float, float]]:
        """在玩法大厅上方寻找文字中心，避开礼物图标和下方的玩法大厅按钮。"""
        h, w = img.shape[:2]
        x0, y0 = round(w * .54), round(h * .56)
        blue = img[y0:round(h * .70), x0:round(w * .82), 0]
        if not blue.size:
            return None
        for scale in (1024.0 / w, 460.0 / h):
            area = cv2.resize(blue, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            if area.shape[0] < 14 or area.shape[1] < 64:
                continue
            scores = cv2.matchTemplate(area, self._DDZ_LABEL, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(scores)
            if score < .55:
                continue
            cx = (x0 + (x + 32) / scale) / w
            cy = (y0 + (y + 7) / scale) / h
            orange = self._hsv_ratio(hsv, cx-.033, cy-.026, cx+.033, cy+.026, 5, 29, 80, 115)
            if orange >= .40:
                return cx, cy, score
        return None

    @staticmethod
    def looks_like_login_background(img: np.ndarray) -> bool:
        return bool(np.mean((img[:, :, 0] > 235) & (img[:, :, 1] > 235) & (img[:, :, 2] > 235)) >= .72)

    def detect_non_game_nav(self, img: np.ndarray, in_table: bool = False) -> Optional[Tuple[str, float, float, str]]:
        """
        非对局场景全自动导航状态机（按安全优先级检测）：
          1. qq_qr_login  : QQ 扫码授权页（不点击，返回告警）
          2. login_choose : 登录方式选择页 -> 点最右蓝色「与安卓好友玩(QQ)」
          3. start_game   : 选区「开始游戏 START」页 -> 点「开始游戏」
          4. lobby_popup_x: 暗底活动弹窗（不限形状与数量）-> 动态定位右上角白色 X 关闭
          5. main_lobby_ddz / main_lobby_swap: 王者主大厅 -> 若显示王者斗地主则直入，若显示王者麻将则先点左侧切换按钮 ⇄
          6. ddz_lobby    : 斗地主排位赛大厅 -> 点右下角「开始匹配」
        返回 (action_id, cx_norm, cy_norm, desc) 或 None。
        """
        h, w = img.shape[:2]
        if self.looks_like_login_background(img):
            # 启动白屏不代表登录失效。只定位二维码，不读取二维码内容。
            if np.mean(img[:, :, 1] < 100) >= .003:
                try:
                    found, corners = cv2.QRCodeDetector().detect(img)
                    if found and cv2.contourArea(corners) >= (.12 * min(h, w)) ** 2:
                        return ("qq_qr_login", 0.0, 0.0, "QQ 扫码授权登录页")
                except cv2.error:
                    pass
            return None

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # 2. 登录方式选择页（左双绿微信 + 右双蓝QQ）
        lg_grn = self._hsv_ratio(hsv, 0.16, 0.75, 0.48, 0.82, 55, 85, 90, 110)
        lg_blu = self._hsv_ratio(hsv, 0.51, 0.75, 0.83, 0.82, 95, 118, 90, 110)
        if lg_grn >= 0.40 and lg_blu >= 0.45:
            return ("login_choose", 0.760, 0.785, "登录页 -> 点击「与安卓好友玩(QQ)」")

        # 3. 选区「开始游戏 START」页
        st_gld = self._hsv_ratio(hsv, 0.40, 0.73, 0.60, 0.83, 15, 32, 60, 120)
        st_ext = self._hsv_ratio(hsv, 0.895, 0.015, 0.942, 0.065, 95, 122, 60, 90)
        if st_gld >= 0.48 and st_ext >= 0.70:
            return ("start_game", 0.500, 0.780, "选区页 -> 点击「开始游戏」")

        # 4. 大厅暗底活动弹窗（动态定位右上角白色 X，适配任意形状与连续多弹窗）
        top_v = float(hsv[int(h * 0.02):int(h * 0.09), int(w * 0.05):int(w * 0.88), 2].mean())
        bot_v = float(hsv[int(h * 0.91):int(h * 0.98), int(w * 0.10):int(w * 0.85), 2].mean())
        if (not in_table) and top_v <= 68.0 and bot_v <= 95.0:
            found_x = self.find_popup_close_x(img)
            if found_x is not None:
                sc, xcx, xcy = found_x
                return ("lobby_popup_x", xcx, xcy, f"大厅活动弹窗 -> 关闭右上角 X (匹配度 {sc:.2f})")

        # 5. 王者荣耀主大厅（亮底 + 金色对战/排位主横幅）
        lob_bar = self._hsv_ratio(hsv, 0.36, 0.70, 0.64, 0.81, 14, 34, 65, 120)
        if top_v >= 70.0 and lob_bar >= 0.35:
            # 新大厅右侧入口优先，未命中时仍兼容旧版左侧入口和切换按钮。
            right_ddz = self._find_right_ddz(img, hsv)
            if right_ddz is not None:
                cx, cy, score = right_ddz
                return ("main_lobby_ddz", cx, cy, f"王者荣耀主大厅 -> 右侧「王者斗地主」(匹配度 {score:.2f})")
        if top_v >= 70.0 and lob_bar >= 0.55:
            ico_red = (
                self._hsv_ratio(hsv, 0.242, 0.585, 0.298, 0.675, 0, 22, 110, 140)
                + self._hsv_ratio(hsv, 0.242, 0.585, 0.298, 0.675, 165, 180, 110, 140)
            )
            ico_grn = self._hsv_ratio(hsv, 0.242, 0.585, 0.298, 0.675, 50, 95, 80, 110)
            if ico_red >= 0.20 and ico_grn < 0.08:
                return ("main_lobby_ddz", 0.310, 0.645, "王者荣耀主大厅 -> 点击「王者斗地主」")
            if ico_grn >= 0.12:
                return ("main_lobby_swap", 0.223, 0.654, "王者荣耀主大厅(当前非斗地主) -> 点击切换按钮 ⇄")

        # 6. 斗地主排位赛大厅（右下橙金「开始匹配」+ 右上蓝色「5v5排位」）
        ddz_btn = self._hsv_ratio(hsv, 0.78, 0.86, 0.94, 0.95, 8, 28, 130, 170)
        ddz_5v5 = self._hsv_ratio(hsv, 0.855, 0.02, 0.94, 0.08, 95, 118, 90, 150)
        if ddz_btn >= 0.42 and ddz_5v5 >= 0.55:
            return ("ddz_lobby", 0.860, 0.905, "斗地主大厅 -> 点击「开始匹配」")

        return None

    def detect_settlement_action(self, img: np.ndarray) -> Optional[Tuple[str, Tuple[float, float, float, float]]]:
        """
        严格识别对局结束界面（连胜展示页 / 普通结算页），返回 (动作标签, 安全点击ROI) 或 None：
          - 必须无顶部记牌器 + 右下角黄色按钮在位 + 中右蓝白按钮在位 + 右下角含深色文字（彻底排除对局中手牌/桌角误判）
          - 若中左位置同时存在蓝白「再来一局」按钮 -> 判定为连胜页，点「再来一局」，绝不误触右侧黄色「分享」
          - 否则 -> 判定为普通结算页，点右侧黄色「继续游戏」，绝不误触左侧「退出」
        """
        if self.is_my_turn(img)[0]:
            return None

        def _yr(roi: Tuple[float, float, float, float]) -> float:
            c, _, _ = _crop_norm(img, roi)
            hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
            return float(np.count_nonzero(cv2.inRange(hsv, np.array([15, 95, 170]), np.array([36, 255, 255])))) / max(1, c.shape[0] * c.shape[1])

        def _wr(roi: Tuple[float, float, float, float]) -> float:
            c, _, _ = _crop_norm(img, roi)
            hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
            return float(np.count_nonzero(cv2.inRange(hsv, np.array([0, 0, 210]), np.array([180, 75, 255])))) / max(1, c.shape[0] * c.shape[1])

        y_fr = _yr(LAYOUT.btn_settle_far_right)
        if y_fr < 0.55:
            return None
        w_mr = _wr(LAYOUT.btn_settle_mid_right)
        if w_mr < 0.55:
            return None
        c_fr, _, _ = _crop_norm(img, LAYOUT.btn_settle_far_right)
        dark_fr = float((cv2.cvtColor(c_fr, cv2.COLOR_BGR2GRAY) < 110).mean())
        if not (0.03 <= dark_fr <= 0.35):
            return None

        # 按钮间隙校验：真实结算/连胜页按钮之间有明显非白色空隙；对局底部连续白手牌间隙纯白占比极高
        w_gap2 = _wr((0.788, 0.896, 0.815, 0.946))
        if w_gap2 > 0.45:
            return None

        w_sp = _wr(LAYOUT.btn_streak_again)
        if w_sp > 0.55:
            w_gap1 = _wr((0.625, 0.896, 0.662, 0.946))
            if w_gap1 > 0.35:
                return None
            return ("连胜页·再来一局", LAYOUT.btn_streak_again)
        return ("结算页·继续游戏", LAYOUT.btn_settle_far_right)

    def detect_settlement_result(self, img: np.ndarray, settle_label: str = "") -> str:
        """
        识别结算页胜负（实测 4 张真图分离度 21 倍）：
          - 连胜页：必为 'win'
          - 普通结算页：检测左上角横幅 ROI (0.045, 0.025, 0.195, 0.115) 暖红橙色占比
            胜利横幅('地主胜利'/'农民胜利') warm_ratio ≈ 0.39；失败横幅('地主失败'/'农民失败') ≈ 0.018
        """
        if "连胜" in settle_label:
            return "win"
        crop, _, _ = _crop_norm(img, (0.045, 0.025, 0.195, 0.115))
        if crop.size == 0:
            return "unknown"
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        m1 = cv2.inRange(hsv, np.array([0, 110, 150]), np.array([25, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([162, 110, 150]), np.array([180, 255, 255]))
        warm_ratio = float(np.count_nonzero(m1 | m2)) / max(1, crop.shape[0] * crop.shape[1])
        return "win" if warm_ratio >= 0.15 else "lose"

    def segment_rank_blobs(
        self,
        img: np.ndarray,
        roi: Tuple[float, float, float, float],
        merge_gap_ratio: float = 0.0045,
        min_blob_width_ratio: float = 0.007,
        max_merge_width_ratio: float = 0.036,
    ) -> List[Tuple[int, int, int, int, np.ndarray]]:
        """
        将给定牌面数字条区域沿水平方向切分为单张牌的墨水连通区间，
        自动合并 "10" 的左右两位数字（间距极小）。
        返回列表：[(x1, y1, x2, y2, binary_patch), ...]
        """
        h, w = img.shape[:2]
        crop, ox, oy = _crop_norm(img, roi)
        # 过滤掉非白底区域（如人物背景、蓝色“农民”斜角标）
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        # 仅保留位于白色牌面上的列（每列至少 35% 像素为亮白色）
        white_col = (gray > 195).mean(axis=0) > 0.12

        ink = _binarize_rank_ink(crop)
        ink[:, ~white_col] = 0
        col_counts = (ink > 0).sum(axis=0)

        raw_spans: List[Tuple[int, int]] = []
        in_span = False
        start = 0
        for x, cnt in enumerate(col_counts):
            if cnt >= 2 and not in_span:
                in_span = True
                start = x
            elif cnt < 2 and in_span:
                in_span = False
                if x - start >= 3:
                    raw_spans.append((start, x))
        if in_span and len(col_counts) - start >= 3:
            raw_spans.append((start, len(col_counts)))

        # 合并相邻极近的笔画块（如 "1" 和 "0" 组成 "10"）
        merge_gap_px = max(3, int(w * merge_gap_ratio))
        merged: List[Tuple[int, int]] = []
        for s, e in raw_spans:
            if merged and (s - merged[-1][1]) <= merge_gap_px:
                prev_s, _ = merged[-1]
                # 防止误合并两张紧邻牌：合并后宽度不超过 0.036 * W
                if (e - prev_s) <= int(w * max_merge_width_ratio):
                    merged[-1] = (prev_s, e)
                    continue
            merged.append((s, e))

        min_w_px = max(3, int(w * min_blob_width_ratio))
        results = []
        for s, e in merged:
            if (e - s) < min_w_px:
                continue
            sub_ink = ink[:, s:e]
            row_has_ink = (sub_ink > 0).any(axis=1)
            ys = np.where(row_has_ink)[0]
            if len(ys) == 0:
                continue
            # 只取顶部第一个连续纵向笔画块，遇到空白间隙即截断，彻底排除下方花色符号（♠♥♣♦）混入
            y_top = int(ys[0])
            y_bot = y_top + 1
            blank_run = 0
            for yy in range(y_top, len(row_has_ink)):
                if row_has_ink[yy]:
                    y_bot = yy + 1
                    blank_run = 0
                else:
                    blank_run += 1
                    if blank_run >= 2 and (y_bot - y_top) >= 10:
                        break
            if (y_bot - y_top) < 8:
                continue
            patch = sub_ink[y_top:y_bot, :]
            results.append((ox + s, oy + y_top, ox + e, oy + y_bot, patch))
        return results

    def _match_patch(
        self,
        patch: np.ndarray,
        bgr_patch: Optional[np.ndarray] = None,
        min_score: float = 0.45,
    ) -> Tuple[str, float]:
        """用模板匹配识别单个牌面二值块；若无模板且启用 OCR 则使用 OCR 兜底。"""
        if self.templates:
            resized = cv2.resize(patch, self.TEMPLATE_SIZE, interpolation=cv2.INTER_AREA)
            best_rank, best_score = "?", -1.0
            for rank, tpl_list in self.templates.items():
                for tpl in tpl_list:
                    res = cv2.matchTemplate(resized, tpl, cv2.TM_CCOEFF_NORMED)
                    score = float(res[0, 0])
                    if score > best_score:
                        best_score = score
                        best_rank = rank
            if best_score >= min_score:
                # 大小王字形相同、仅靠颜色区分：大王红字 (BJ)，小王黑字 (SJ)
                if best_rank in ("SJ", "BJ") and bgr_patch is not None and bgr_patch.size > 0:
                    b = bgr_patch[:, :, 0].astype(np.int16)
                    g = bgr_patch[:, :, 1].astype(np.int16)
                    r = bgr_patch[:, :, 2].astype(np.int16)
                    red_px = int(np.count_nonzero((r > 135) & ((r - g) > 50) & ((r - b) > 50) & (g < 110)))
                    blk_px = int(np.count_nonzero((r < 115) & (g < 115) & (b < 115) & (np.abs(r - b) < 35)))
                    best_rank = "BJ" if red_px > max(4, int(blk_px * 0.35)) else "SJ"
                return best_rank, best_score

        if self.ocr_engine is not None and bgr_patch is not None:
            padded = cv2.copyMakeBorder(bgr_patch, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=(245, 245, 245))
            ocr_res, _ = self.ocr_engine(padded)
            if ocr_res:
                raw_txt = ocr_res[0][1].strip().upper()
                norm_txt = raw_txt.replace("O", "0").replace("I", "1").replace("L", "1")
                if norm_txt in RANK_TO_VAL:
                    return norm_txt, float(ocr_res[0][2])
        return "?", 0.0

    def recognize_hand(self, img: np.ndarray) -> List[DetectedCard]:
        """
        识别底部手牌序列及每张牌的点击位置：
          - 若已加载 YOLO11n 模型，优先直接从整图 YOLO 检测结果中提取底部手牌区 (cy >= 0.65) 按左到右排序；
          - 未加载 YOLO 或无检出时自动无缝回退传统切块 + 模板匹配。
        """
        if self.yolo_model is not None:
            dets = [d for d in self._yolo_detect_all(img) if d[2] >= 0.65 and 0.10 <= d[1] <= 0.90]
            if dets:
                # 1) 纵向行带过滤：剔除漂浮在出牌区下沿 (明显高于底部手牌行中位 y) 的残留飞牌
                if len(dets) >= 3:
                    ys = sorted(d[2] for d in dets)
                    med_cy = ys[len(ys) // 2]
                    band = [d for d in dets if (med_cy - 0.085) <= d[2] <= (med_cy + 0.085)]
                    if band:
                        dets = band
                dets.sort(key=lambda d: d[1])
                # 2) 边缘孤立乱序残影过滤：若最右/最左端单张与相邻牌间距异常(>0.14)且违反手牌从大到小牌序，剔除残影
                while len(dets) >= 3:
                    r_last = RANK_TO_VAL.get(dets[-1][0], -1)
                    r_prev = RANK_TO_VAL.get(dets[-2][0], -1)
                    if (dets[-1][1] - dets[-2][1]) > 0.14 and r_last > r_prev:
                        dets.pop()
                        continue
                    r_first = RANK_TO_VAL.get(dets[0][0], -1)
                    r_next = RANK_TO_VAL.get(dets[1][0], -1)
                    if (dets[1][1] - dets[0][1]) > 0.14 and r_first < r_next:
                        dets.pop(0)
                        continue
                    break
                return [DetectedCard(rank=d[0], cx_norm=d[1], bbox=d[3], score=d[4]) for d in dets]
        """
        传统识别路径：
          1. 纯白无偏色牌底过滤 + 最小字高过滤 + 居中手牌主连续簇优先，杜绝残局1张牌被左右人物米白服饰顶掉；
          2. 选出居中主簇后再对前 2 张做竖排 JOKER 底部 (y=0.855~0.940) K/E/R 笔画特判；
          3. 自动过滤最右侧「地主/农民」角标或桌边产生的假 '?' 噪点。
        """
        h, w = img.shape[:2]
        min_h = max(8, int(h * 0.042))
        blobs = self.segment_rank_blobs(img, LAYOUT.hand_rank_roi)
        cands: List[Tuple[DetectedCard, np.ndarray]] = []
        for x1, y1, x2, y2, patch in blobs:
            if (y2 - y1) < min_h:
                continue
            low_crop = img[int(h * 0.855):int(h * 0.940), x1:x2]
            if low_crop.size > 0:
                lb = low_crop[:, :, 0].astype(np.int16)
                lg = low_crop[:, :, 1].astype(np.int16)
                lr = low_crop[:, :, 2].astype(np.int16)
                low_white = float((((lr + lg + lb) // 3) > 190).mean())
                pure_white = float(((lr > 195) & (lg > 195) & (lb > 195) & ((np.maximum(np.maximum(lr, lg), lb) - np.minimum(np.minimum(lr, lg), lb)) < 28)).mean())
                if low_white < 0.25 or pure_white < 0.22:
                    continue
            bgr_patch = img[y1:y2, x1:x2]
            rank, score = self._match_patch(patch, bgr_patch)
            cx_norm = ((x1 + x2) / 2.0) / w
            cands.append((DetectedCard(rank=rank, cx_norm=cx_norm, bbox=(x1, y1, x2, y2), score=score), low_crop))

        # 选出居中手牌主连续簇（有效点数 + 靠近屏幕水平中心 0.50 加权）
        if len(cands) >= 2:
            max_gap = int(w * 0.09)
            clusters: List[List[Tuple[DetectedCard, np.ndarray]]] = []
            for item in cands:
                if not clusters or (item[0].bbox[0] - clusters[-1][-1][0].bbox[0]) > max_gap:
                    clusters.append([item])
                else:
                    clusters[-1].append(item)
            def _cl_score(cl: List[Tuple[DetectedCard, np.ndarray]]) -> float:
                valid_n = sum(1 for c, _ in cl if c.rank != "?")
                min_dist = min(abs(c.cx_norm - 0.50) for c, _ in cl)
                center_bonus = 25.0 if min_dist <= 0.14 else (-20.0 * min_dist)
                return valid_n * 10.0 + len(cl) * 2.0 + center_bonus
            main_cl = max(clusters, key=_cl_score)
        else:
            main_cl = cands

        cards: List[DetectedCard] = []
        for idx, (card, low_crop) in enumerate(main_cl):
            rank, score = card.rank, card.score
            if idx <= 1 and rank in ("J", "SJ", "BJ", "?") and low_crop.size > 0:
                low_ink = _binarize_rank_ink(low_crop)
                if float(np.count_nonzero(low_ink)) / low_ink.size > 0.12:
                    b = low_crop[:, :, 0].astype(np.int16)
                    g = low_crop[:, :, 1].astype(np.int16)
                    r = low_crop[:, :, 2].astype(np.int16)
                    red_px = int(np.count_nonzero((r > 135) & ((r - g) > 50) & ((r - b) > 50) & (g < 110)))
                    blk_px = int(np.count_nonzero((r < 115) & (g < 115) & (b < 115) & (np.abs(r - b) < 35)))
                    rank = "BJ" if red_px > max(4, int(blk_px * 0.35)) else "SJ"
                    score = 0.99
            cards.append(DetectedCard(rank=rank, cx_norm=card.cx_norm, bbox=card.bbox, score=score))

        # 过滤手牌最右端因「地主/农民」斜角标或桌沿产生的假 '?' 噪点
        while len(cards) >= 2 and cards[-1].rank == "?":
            prev_x1 = cards[-2].bbox[0]
            last_x1 = cards[-1].bbox[0]
            if (last_x1 - prev_x1) > int(w * 0.044) or cards[-1].score < 0.20:
                cards.pop()
            else:
                break
        return cards

    @staticmethod
    def _centered_bottom(img: np.ndarray) -> bool:
        h, w = img.shape[:2]
        center = img[int(.016*h):int(.083*h), int(.470*w):int(.530*w)]
        return bool(center.size and np.mean(center.min(axis=2) > 175) > .48)

    @staticmethod
    def has_table_strip(img: np.ndarray) -> bool:
        """尾手确认前检查官方记牌器底色，避免把全屏动画当成手牌。"""
        h, w = img.shape[:2]
        band = img[int(.052*h):int(.082*h), int(.35*w):int(.725*w)]
        if band.size and np.mean(band.min(axis=2) > 150) >= .55:
            return True
        # 无记牌器的牌桌，底牌位于正中间，左右两侧保留蓝色底框。
        if not ScreenRecognizer._centered_bottom(img):
            return False
        edges = img[int(.016*h):int(.083*h), int(.463*w):int(.537*w)]
        pad = max(1, int(.004*w))
        return bool(np.mean(edges[:, :pad].min(axis=2) < 140) > .65
                    and np.mean(edges[:, -pad:].min(axis=2) < 140) > .65)

    def recognize_top_counter(self, img: np.ndarray) -> Optional[Dict[str, int]]:
        """
        直接读取屏幕顶部官方 15 格记牌器（大王..3 各自在外剩余张数 0~4）。
        返回 Dict[rank, count]；若当前画面无记牌器（如叫地主阶段）则返回 None。
        """
        h, w = img.shape[:2]
        # 检查记牌器数字行是否呈亮白/浅灰底（无记牌器时为深蓝背景）
        strip = img[int(h * 0.052):int(h * 0.082), int(w * 0.350):int(w * 0.725)]
        if strip.size == 0 or float(cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).mean()) < 165.0:
            return None

        half_w = max(4, int(round(0.0068 * w)))
        y1, y2 = int(round(0.053 * h)), int(round(0.081 * h))
        result: Dict[str, int] = {}

        for rank, cx_norm in zip(COUNTER_RANKS, COUNTER_X_CENTERS):
            cx = int(round(cx_norm * w))
            cell = img[y1:y2, max(0, cx - half_w):min(w, cx + half_w)]
            if cell.size == 0:
                return None
            bg = np.percentile(cell.reshape(-1, 3), 90, axis=0)
            dist = np.linalg.norm(cell.astype(np.float32) - bg, axis=2)
            dmax = float(dist.max())
            if dmax < 15.0:
                result[rank] = 0
                continue
            norm = (dist / dmax * 255.0).astype(np.uint8)
            mask = (norm > 105).astype(np.uint8) * 255
            ys, xs = np.where(mask > 0)
            if len(ys) == 0:
                result[rank] = 0
                continue
            patch = cv2.resize(norm[ys.min():ys.max() + 1, xs.min():xs.max() + 1], (10, 14), interpolation=cv2.INTER_AREA)
            best_d, best_s = 0, -1.0
            for d, tpl in COUNTER_DIGIT_TEMPLATES.items():
                if rank in ("BJ", "SJ") and d > 1:
                    continue
                s = float(cv2.matchTemplate(patch, tpl, cv2.TM_CCOEFF_NORMED)[0, 0])
                if s > best_s:
                    best_s, best_d = s, d
            result[rank] = best_d

        # 合理性校验：外面总张数应在 1..37 张之间（拦截纯白画面全 0 字典）
        if not (1 <= sum(result.values()) <= 37):
            return None
        return result

    def recognize_landlord_bottom_cards(self, img: np.ndarray) -> List[str]:
        """精准识别左上角 3 张地主明底牌（3 个固定槽位 + 放宽小字红黑墨水阈值 + 竖排大小王检测）。"""
        h, w = img.shape[:2]
        if self._bottom_templates and 2.10 <= w / h <= 2.30:
            # 仅缩放顶部条。小字与手牌的字体不同，槽位内滑动匹配，容许 3~4 像素偏移。
            strip = cv2.resize(img[:max(1, round(h * 46 / 460))], (1024, 46), interpolation=cv2.INTER_AREA)
            values = []
            normal = np.mean(strip[7:39, 281:339].min(axis=2) > 175) > .43
            centers = (290, 309, 328) if normal else (490, 509, 528)
            for cx in centers:
                patch = strip[4:30, cx-13:cx+13, 1]
                ink = (245.0 - patch.astype(np.float32)).clip(0, 220)
                scores = {}
                for name, tpl in self._bottom_templates:
                    sc = float(cv2.matchTemplate(ink, tpl, cv2.TM_CCOEFF_NORMED).max())
                    scores[name] = max(sc, scores.get(name, -1.0))
                first, second = sorted(scores, key=scores.get, reverse=True)[:2]
                if scores[first] < 0.74 or scores[first] - scores[second] < 0.05:
                    return []
                if first == "joker":
                    color = strip[7:39, cx-9:cx+9].astype(np.int16)
                    red = (color[:, :, 2] - color[:, :, 0] > 55) & (color[:, :, 1] < 180)
                    first = "BJ" if np.count_nonzero(red) > 10 else "SJ"
                values.append(first)
            return values
        y1, y2 = int(0.015 * h), int(0.084 * h)
        sh = max(4, y2 - y1)
        top_h = max(6, int(sh * 0.56))
        slots = [(0.273, 0.291), (0.293, 0.311), (0.312, 0.330)]
        res: List[str] = []
        for rx1, rx2 in slots:
            sx1, sx2 = int(rx1 * w), int(rx2 * w)
            crop = img[y1:y2, sx1:sx2]
            if crop.size == 0:
                continue
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            if float((gray > 195).mean()) < 0.35:
                continue
            b, g, r = crop[:, :, 0].astype(np.int16), crop[:, :, 1].astype(np.int16), crop[:, :, 2].astype(np.int16)
            is_blk = (r < 165) & (g < 165) & (b < 165) & (np.abs(r - b) < 40)
            is_red = (r > 125) & ((r - g) > 30) & ((r - b) > 30) & (g < 160)
            ink = (is_blk | is_red).astype(np.uint8) * 255
            f_ys, f_xs = np.where(ink > 0)
            if len(f_xs) == 0:
                continue
            fw = int(f_xs.max() - f_xs.min() + 1)
            fh = int(f_ys.max() - f_ys.min() + 1)
            if fh >= int(0.048 * h) and (fh / max(1, fw)) >= 3.3:
                res.append("BJ" if int(is_red.sum()) > int(is_blk.sum()) else "SJ")
                continue
            top_ink = ink[:top_h, :].copy()
            top_ink[:, 0] = 0
            n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(top_ink, connectivity=8)
            if n_lbl <= 1:
                continue
            clean_ink = np.zeros_like(top_ink)
            for cid in range(1, n_lbl):
                if stats[cid, cv2.CC_STAT_AREA] >= 6 and stats[cid, cv2.CC_STAT_HEIGHT] >= 6:
                    clean_ink[lbls == cid] = 255
            t_ys, t_xs = np.where(clean_ink > 0)
            if len(t_xs) == 0:
                continue
            x0, x1 = int(t_xs.min()), int(t_xs.max() + 1)
            yt0, yt1 = int(t_ys.min()), int(t_ys.max() + 1)
            if (x1 - x0) < 3 or (yt1 - yt0) < 6:
                continue
            patch = clean_ink[yt0:yt1, x0:x1]
            bgr_patch = crop[yt0:yt1, x0:x1]
            rk, _ = self._match_patch(patch, bgr_patch, min_score=0.26)
            if rk != "?":
                res.append(rk)
        return res

    def recognize_opponent_card_counts(
        self,
        img: np.ndarray,
        total_outside: Optional[int] = None,
    ) -> Tuple[Optional[int], Optional[int]]:
        """
        精准定位左上/右上蓝框/红框(≤2张报警)余牌徽章，连续灰度模板匹配(防1280p把0认成8) + 唯一合法解交叉校验。
        """
        H, W = img.shape[:2]

        def _read_one(roi: Tuple[float, float, float, float]) -> Tuple[Optional[int], float]:
            crop, _, _ = _crop_norm(img, roi)
            if crop.size == 0:
                return None, 0.0
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
            R, G, B = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
            lum = 0.299 * R + 0.587 * G + 0.114 * B
            ch, cw = lum.shape
            if ch < 12 or cw < 18:
                return None, 0.0

            mid_y1, mid_y2 = int(ch * 0.20), int(ch * 0.82)
            bw = min(cw - 1, max(14, int(round(0.0195 * W))))

            best_bx, best_score, best_mode = -1, -1e9, "blue"
            for bx in range(0, cw - bw):
                inr_l = lum[mid_y1:mid_y2, bx + 3:bx + bw - 3]
                if inr_l.size == 0:
                    continue
                med_l = float(np.median(inr_l))
                if med_l < 65.0 or med_l > 248.0:
                    continue
                b_thr = max(122.0, min(152.0, med_l + 22.0)) if med_l <= 175.0 else 198.0
                lb = max(float((lum[mid_y1:mid_y2, bx] > b_thr).mean()), float((lum[mid_y1:mid_y2, bx + 1] > b_thr).mean()))
                if lb < 0.50:
                    continue
                rb = max(float((lum[mid_y1:mid_y2, bx + bw - 1] > b_thr).mean()), float((lum[mid_y1:mid_y2, bx + bw - 2] > b_thr).mean()))
                inr_r = R[mid_y1:mid_y2, bx + 3:bx + bw - 3]
                inr_g = G[mid_y1:mid_y2, bx + 3:bx + bw - 3]
                inr_b = B[mid_y1:mid_y2, bx + 3:bx + bw - 3]
                blue_f = float(((inr_b > 110.0) & ((inr_b - inr_r) > 18.0)).mean())
                red_f = float(((inr_r > 145.0) & ((inr_r - inr_b) > 15.0) & ((inr_r - inr_g) > 15.0)).mean())
                # <=2张报警牌闪烁为浅粉白底时，中位亮度>205，改以深色描边轮廓作为前景特征
                pale_alert = (
                    (med_l > 205.0)
                    and (rb >= 0.50)
                    and float((inr_r - inr_b).mean()) >= 2.0
                    and (med_l - float(np.percentile(inr_l, 4)) >= 35.0)
                )
                fill = max(blue_f, red_f)
                if fill < 0.55 and not pale_alert:
                    continue
                bot_b = float((lum[mid_y2:, bx + 2:bx + bw - 2] > b_thr).mean(axis=1).max())
                if bot_b < 0.38 and fill < 0.85 and not pale_alert:
                    continue
                if not pale_alert and (float(np.percentile(inr_l, 96)) - med_l < 25.0):
                    continue
                sc = (lb + rb + bot_b) * 20.0 + (0.90 if pale_alert else fill) * 60.0
                if sc > best_score:
                    best_score, best_bx = sc, bx
                    best_mode = "pale" if pale_alert else ("red" if red_f > blue_f else "blue")

            if best_bx < 0:
                return None, 0.0

            pad_x = max(2, int(bw * 0.12))
            pad_y = max(3, int(ch * 0.22))
            sub_l = lum[pad_y:ch - pad_y, best_bx + pad_x:best_bx + bw - pad_x]
            if sub_l.size == 0:
                return None, 0.0
            if best_mode == "pale":
                med_sub = float(np.median(sub_l))
                outline = (sub_l < med_sub - 22.0).astype(np.uint8) * 255
                h_s, w_s = outline.shape
                padded = np.zeros((h_s + 2, w_s + 2), dtype=np.uint8)
                padded[1:-1, 1:-1] = outline
                ff = padded.copy()
                ff_mask = np.zeros((h_s + 4, w_s + 4), dtype=np.uint8)
                cv2.floodFill(ff, ff_mask, (0, 0), 128)
                norm = (ff[1:-1, 1:-1] != 128).astype(np.float32)
                fg = norm > 0.5
            else:
                lo = float(np.percentile(sub_l, 25))
                hi = float(np.percentile(sub_l, 97))
                if hi - lo < 25.0:
                    return None, 0.0
                norm = np.clip((sub_l - lo) / (hi - lo), 0.0, 1.0)
                fg = norm > 0.54
            sh, sw = fg.shape
            cs = fg.sum(axis=0)
            spans, in_b, st = [], False, 0
            for x, v in enumerate(cs):
                if v >= 2 and not in_b:
                    in_b, st = True, x
                elif v < 2 and in_b:
                    in_b = False
                    if x - st >= 2:
                        spans.append((st, x))
            if in_b and sw - st >= 2:
                spans.append((st, sw))
            if not spans:
                return None, 0.0

            digits, min_conf = [], 1.0
            for s, e in spans[:2]:
                ys = np.where(fg[:, s:e].any(axis=1))[0]
                if len(ys) == 0:
                    continue
                yt, yb = int(ys.min()), int(ys.max()) + 1
                dh, dw = yb - yt, e - s
                if dh < max(5, int(sh * 0.42)):
                    continue
                g = (cv2.resize(norm[yt:yb, s:e], (10, 14), interpolation=cv2.INTER_AREA) * 255.0).astype(np.uint8)
                best_d, best_s = 0, -1.0
                scores_map: Dict[int, float] = {}
                for d, tpl in BADGE_DIGIT_TEMPLATES.items():
                    sc = float(cv2.matchTemplate(g, tpl, cv2.TM_CCOEFF_NORMED)[0, 0])
                    if d == 1 and (dh / float(dw)) >= 2.0:
                        sc += 0.15
                    scores_map[d] = sc
                    if sc > best_s:
                        best_s, best_d = sc, d
                if best_d in (0, 8):
                    hole = float(g[5:9, 4:6].mean())
                    ring = float(np.concatenate([g[1:3, 3:7].ravel(), g[11:13, 3:7].ravel()]).mean())
                    if ring - hole > 120.0 and hole < 60.0:
                        best_d = 0
                        best_s = max(best_s, scores_map[0] + 0.20)
                digits.append(str(best_d))
                min_conf = min(min_conf, best_s)
            if not digits:
                return None, 0.0
            val = int("".join(digits))
            return (val, min_conf) if 1 <= val <= 20 else (None, 0.0)

        left_n, l_conf = _read_one((0.430, 0.128, 0.560, 0.196))
        right_n, r_conf = _read_one((0.780, 0.158, 0.930, 0.224))

        if total_outside is not None and 2 <= total_outside <= 37:
            if left_n is not None and right_n is None and 1 <= (total_outside - left_n) <= 20:
                right_n = total_outside - left_n
            elif right_n is not None and left_n is None and 1 <= (total_outside - right_n) <= 20:
                left_n = total_outside - right_n
            elif left_n is not None and right_n is not None and (left_n + right_n) != total_outside:
                can_l = 1 <= (total_outside - right_n) <= 20
                can_r = 1 <= (total_outside - left_n) <= 20
                if can_r and not can_l:
                    right_n = total_outside - left_n
                elif can_l and not can_r:
                    left_n = total_outside - right_n
                elif can_l and l_conf < 0.72 and r_conf >= l_conf:
                    left_n = total_outside - right_n
                elif can_r and r_conf < 0.72 and l_conf > r_conf:
                    right_n = total_outside - left_n
        return left_n, right_n

    def recognize_played_area(self, img: np.ndarray, roi: Tuple[float, float, float, float], use_yolo: bool = True) -> List[str]:
        """
        识别上家或下家出牌区的牌面（优先 YOLO11n 整图推理，天然支持小号红4、10 与两行折行牌）。
        """
        if use_yolo and self.yolo_model is not None and roi in (LAYOUT.left_play_rank_roi, LAYOUT.right_play_rank_roi):
            is_left = (roi == LAYOUT.left_play_rank_roi)
            x_min, x_max = (0.10, 0.475) if is_left else (0.48, 0.86)
            y_min, y_max = (0.18, 0.395) if is_left else (0.20, 0.395)
            dets = [d for d in self._yolo_detect_all(img) if x_min <= d[1] <= x_max and y_min <= d[2] <= y_max]
            def _tpl_topk_non_joker(box: Tuple[int, int, int, int]) -> Tuple[List[str], bool]:
                dx1, dy1, dx2, dy2 = box
                crop = img[dy1:dy2, dx1:dx2]
                if crop.size == 0:
                    return [], False
                ink = _binarize_rank_ink(crop)
                ys, xs = np.where(ink > 0)
                if len(ys) < 6:
                    return [], False
                tight = ink[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
                th, tw = tight.shape[:2]
                # 几何特征区分 '4' 与 'A'：'4' 左下象限悬空无笔画，'A' 左下象限必有左脚笔画
                is_four_shape = False
                if th >= 6 and tw >= 4:
                    bl = tight[int(th * 0.72):, :max(1, int(tw * 0.44))]
                    br = tight[int(th * 0.72):, int(tw * 0.44):]
                    bl_r = float(np.count_nonzero(bl)) / max(1, bl.size)
                    br_r = float(np.count_nonzero(br)) / max(1, br.size)
                    if bl_r < 0.08 and br_r > 0.15:
                        is_four_shape = True
                ranked: List[Tuple[float, str]] = []
                if self.templates:
                    resized = cv2.resize(tight, self.TEMPLATE_SIZE, interpolation=cv2.INTER_AREA)
                    for rk_t, tpls in self.templates.items():
                        if rk_t in ("SJ", "BJ"):
                            continue
                        best_s = max(float(cv2.matchTemplate(resized, t, cv2.TM_CCOEFF_NORMED)[0, 0]) for t in tpls)
                        ranked.append((best_s, rk_t))
                    ranked.sort(reverse=True)
                top_r = [rk_t for _, rk_t in ranked[:5]]
                if is_four_shape:
                    if "4" in top_r:
                        top_r.remove("4")
                    top_r.insert(0, "4")
                return top_r, is_four_shape

            def _fix_yolo_joker(det_list: List[Tuple[str, float, float, Tuple[int, int, int, int], float]]) -> List[str]:
                out_r = [d[0] for d in det_list]
                h_im = img.shape[0]
                for idx_d, (rk_d, _, _, box_d, _sc_d) in enumerate(det_list):
                    if rk_d not in ("J", "SJ", "BJ"):
                        continue
                    dx1, dy1, dx2, dy2 = box_d
                    ker_band = img[min(h_im, dy2 + int(h_im * 0.055)):min(h_im, dy2 + int(h_im * 0.115)), dx1:dx2]
                    if ker_band.size == 0:
                        continue
                    ker_ink = _binarize_rank_ink(ker_band)
                    ker_ratio = float(np.count_nonzero(ker_ink)) / ker_ink.size
                    if len(det_list) <= 2 and ker_ratio > 0.12:
                        # 正向校验：单出/王炸时下方确有竖排 OKER 墨迹 -> 确认为大王/小王
                        kb = ker_band[:, :, 0].astype(np.int16)
                        kg = ker_band[:, :, 1].astype(np.int16)
                        kr = ker_band[:, :, 2].astype(np.int16)
                        red_px = int(np.count_nonzero((kr > 135) & ((kr - kg) > 60) & ((kr - kb) > 60) & (kg < 105) & ((kg - kb) < 30)))
                        blk_px = int(np.count_nonzero((kr < 115) & (kg < 115) & (kb < 115) & (np.abs(kr - kb) < 35)))
                        out_r[idx_d] = "BJ" if red_px > max(3, int(blk_px * 0.35)) else "SJ"
                    elif rk_d in ("SJ", "BJ") and ker_ratio < 0.06:
                        # 反向物理校验：下方纯白无 OKER 墨迹 -> 绝非大小王（如最左黑桃4撞脸小王），按几何+模板+合法牌型修正
                        cands, is_four_shape = _tpl_topk_non_joker(box_d)
                        neighbors = []
                        if idx_d + 1 < len(out_r) and out_r[idx_d + 1] not in ("SJ", "BJ"):
                            neighbors.append(out_r[idx_d + 1])
                        if idx_d - 1 >= 0 and out_r[idx_d - 1] not in ("SJ", "BJ"):
                            neighbors.append(out_r[idx_d - 1])
                        ordered_cands: List[str] = []
                        for c_rk in (["4"] if is_four_shape else []) + neighbors + cands:
                            if c_rk not in ordered_cands:
                                ordered_cands.append(c_rk)
                        chosen = None
                        for c_rk in ordered_cands:
                            trial = list(out_r)
                            trial[idx_d] = c_rk
                            if classify_move(trial) is not None:
                                chosen = c_rk
                                break
                        if chosen is None and ordered_cands:
                            chosen = ordered_cands[0]
                        if chosen is not None:
                            out_r[idx_d] = chosen
                return out_r

            def _repair_low_conf_move(det_list: List[Tuple[str, float, float, Tuple[int, int, int, int], float]], ranks: List[str]) -> Optional[List[str]]:
                low_idxs = [i for i, d in enumerate(det_list) if d[4] < 0.45]
                if not low_idxs or len(low_idxs) > 2:
                    return None
                # 优先修复置信度最低的那张橙框卡
                low_idxs.sort(key=lambda i: det_list[i][4])
                bi = low_idxs[0]
                cands, is_four_shape = _tpl_topk_non_joker(det_list[bi][3])
                neighbors = []
                if bi - 1 >= 0 and ranks[bi - 1] not in ("SJ", "BJ"):
                    neighbors.append(ranks[bi - 1])
                if bi + 1 < len(ranks) and ranks[bi + 1] not in ("SJ", "BJ"):
                    neighbors.append(ranks[bi + 1])
                ordered: List[str] = []
                for c_rk in (["4"] if is_four_shape else []) + neighbors + cands:
                    if c_rk != ranks[bi] and c_rk not in ordered:
                        ordered.append(c_rk)
                for c_rk in ordered:
                    trial = list(ranks)
                    trial[bi] = c_rk
                    if classify_move(trial) is not None:
                        return trial
                return None

            if dets:
                # 先按行(第1行/第2行)再按从左到右排序
                dets.sort(key=lambda d: (0 if d[2] < (0.27 if is_left else 0.295) else 1, d[1]))
                y_ranks = _fix_yolo_joker(dets)
                if len(dets) >= 7 and (len(dets) >= 8 or max(d[2] for d in dets) - min(d[2] for d in dets) > .033):
                    # 放大局部重新检测，保留整帧缓存。只接受有两排实框的完整合法牌型。
                    ih, iw = img.shape[:2]
                    x0, x1 = (round(iw*.059), round(iw*.498)) if is_left else (round(iw*.45), round(iw*.96))
                    y0, y1 = round(ih*.098), round(ih*.457)
                    old_cache = (self._yolo_cache_key, self._yolo_cache_ref, self._yolo_cache_boxes)
                    try:
                        zoom = self._yolo_detect_all(img[y0:y1, x0:x1], conf=.38)
                    finally:
                        self._yolo_cache_key, self._yolo_cache_ref, self._yolo_cache_boxes = old_cache
                    rows = [[], []]
                    for rank, zx, zy, _, score in zoom:
                        cx, cy = (x0 + zx*(x1-x0))/iw, (y0 + zy*(y1-y0))/ih
                        if x_min <= cx <= x_max and y_min <= cy <= y_max:
                            rows[int(cy >= (.27 if is_left else .295))].append((cx, rank, score))
                    if len(rows[0]) == 8 and rows[1] and len(rows[1]) <= 8:
                        ordered = sorted(rows[0]) + sorted(rows[1])
                        ranks = [item[1] for item in ordered]
                        if (len(ranks) >= len(dets) and min(item[2] for item in ordered) >= .5
                                and sum(c in set(y_ranks) for c in ranks) >= len(ranks)-2
                                and GameStateTracker.valid_play(ranks)):
                            return ranks
                if classify_move(y_ranks) is not None:
                    return y_ranks
                # 若偶发折行/小号牌漏 1 张导致非合法牌型，先回退低置信度 0.14 复检找回漏框
                self._yolo_cache_key = None
                self._yolo_cache_ref = None
                dets2 = [d for d in self._yolo_detect_all(img, conf=0.14) if x_min <= d[1] <= x_max and y_min <= d[2] <= y_max]
                if dets2:
                    dets2.sort(key=lambda d: (0 if d[2] < (0.27 if is_left else 0.295) else 1, d[1]))
                    y_ranks2 = _fix_yolo_joker(dets2)
                    if classify_move(y_ranks2) is not None:
                        return y_ranks2
                    repaired2 = _repair_low_conf_move(dets2, y_ranks2)
                    if repaired2 is not None:
                        return repaired2
                repaired1 = _repair_low_conf_move(dets, y_ranks)
                if repaired1 is not None:
                    return repaired1
                # YOLO 对超长折行牌(如11~12张顺子/连对)偶发漏框导致非合法牌型时，尝试传统模板兜底：仅当模板结果无'?'且为合法牌型时采纳
                yolo_fallback_ranks = y_ranks
            else:
                return []
        else:
            yolo_fallback_ranks = None
        blobs = self.segment_rank_blobs(img, roi, merge_gap_ratio=0.0044, min_blob_width_ratio=0.005, max_merge_width_ratio=0.027)
        if not blobs:
            return yolo_fallback_ranks if yolo_fallback_ranks is not None else []
        h_img = img.shape[0]
        filtered_blobs = []
        for b_item in blobs:
            bx1, by1, bx2, by2, _ = b_item
            body = img[min(h_img - 1, by2):min(h_img, by2 + max(14, int(h_img * 0.105))), bx1:bx2]
            if body.size > 0:
                bb, bg, br = body[:, :, 0].astype(np.int16), body[:, :, 1].astype(np.int16), body[:, :, 2].astype(np.int16)
                pw = float(((br > 192) & (bg > 192) & (bb > 192) & ((np.maximum(np.maximum(br, bg), bb) - np.minimum(np.minimum(br, bg), bb)) < 25)).mean())
                if pw < 0.20:
                    continue
            filtered_blobs.append(b_item)
        blobs = filtered_blobs
        if not blobs:
            return yolo_fallback_ranks if yolo_fallback_ranks is not None else []
        max_h = max((y2 - y1) for (_, y1, _, y2, _) in blobs)
        ranks = []
        for x1, y1, x2, y2, patch in blobs:
            # 过滤明显矮于牌面数字高度的角标/花边噪点（如右上角地主斜角标阴影）
            is_row2_roi = (roi[1] >= 0.265)
            min_play_h = max(12, int(img.shape[0] * 0.037)) if is_row2_roi else 12
            if (y2 - y1) < max(min_play_h, int(max_h * 0.78)):
                continue
            bgr_patch = img[y1:y2, x1:x2]
            rank, score = self._match_patch(patch, bgr_patch, min_score=0.38)

            # 对手出牌区的大王/小王区分：JOKER 竖排字母会延伸到数字下方 y2+0.055h ~ y2+0.115h，普通牌（包括 J）该处只有白底
            if rank in ("J", "SJ", "BJ", "?") and len(blobs) <= 2:
                ker_band = img[min(img.shape[0], y2 + int(img.shape[0] * 0.055)):min(img.shape[0], y2 + int(img.shape[0] * 0.115)), x1:x2]
                if ker_band.size > 0:
                    ker_ink = _binarize_rank_ink(ker_band)
                    if float(np.count_nonzero(ker_ink)) / ker_ink.size > 0.12:
                        b = ker_band[:, :, 0].astype(np.int16)
                        g = ker_band[:, :, 1].astype(np.int16)
                        r = ker_band[:, :, 2].astype(np.int16)
                        red_px = int(np.count_nonzero((r > 135) & ((r - g) > 60) & ((r - b) > 60) & (g < 105) & ((g - b) < 30)))
                        blk_px = int(np.count_nonzero((r < 115) & (g < 115) & (b < 115) & (np.abs(r - b) < 35)))
                        rank = "BJ" if red_px > max(3, int(blk_px * 0.35)) else "SJ"
                        score = 0.99

            ranks.append((x1, rank, score))
        w_img = img.shape[1]
        # 抗纯白人物皮肤干扰：只剔除「孤立的」极低分 '?'；紧贴真牌 (<=0.042W) 时保留 '?' 触发特效重抓
        if self.templates:
            adj_tol = int(w_img * 0.042)
            valid_xs = [it[0] for it in ranks if it[1] != "?"]
            ranks = [
                it for it in ranks
                if not (it[1] == "?" and it[2] < 0.28 and not any(abs(it[0] - vx) <= adj_tol for vx in valid_xs))
            ]
        if len(ranks) >= 2:
            max_gap = int(w_img * 0.065)
            clusters: List[List[Tuple[int, str, float]]] = []
            for it in ranks:
                if not clusters or (it[0] - clusters[-1][-1][0]) > max_gap:
                    clusters.append([it])
                else:
                    clusters[-1].append(it)
            ranks = max(clusters, key=lambda c: sum(1 for x in c if x[1] != "?") * 10 + len(c))
        row1 = [r for (_, r, _) in ranks]
        cv_final = row1
        if len(row1) >= 8:
            row2_roi = None
            if roi == LAYOUT.left_play_rank_roi:
                row2_roi = (0.138, 0.268, 0.405, 0.326)
            elif roi == LAYOUT.right_play_rank_roi:
                row2_roi = (0.500, 0.298, 0.820, 0.356)
            if row2_roi is not None:
                row2 = [c for c in self.recognize_played_area(img, row2_roi) if c != "?"]
                if row2:
                    cv_final = row1 + row2
        if yolo_fallback_ranks is not None:
            if cv_final and "?" not in cv_final and classify_move(cv_final) is not None:
                return cv_final
            return yolo_fallback_ranks
        return cv_final

    def extract_templates_from_image(
        self,
        image_path: str,
        labels: List[str],
        output_dir: str,
        roi: Tuple[float, float, float, float] = LAYOUT.hand_rank_roi,
    ) -> int:
        """从一张已知手牌标签的截图中自动切分并保存标准二值模板。"""
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"无法读取图像：{image_path}")
        blobs = self.segment_rank_blobs(img, roi)
        if len(blobs) != len(labels):
            raise ValueError(
                f"切分出的牌面数量 ({len(blobs)}) 与提供的标签数量 ({len(labels)}) 不一致。\n"
                f"请检查截图是否为横屏完整画面，或核对 --labels 顺序（从左到右）。"
            )
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        saved = 0
        for (_, _, _, _, patch), label in zip(blobs, labels):
            rank = label.strip().upper()
            if rank not in RANK_TO_VAL:
                raise ValueError(f"非法牌面标签：{label}（允许值：{RANK_ORDER}）")
            resized = cv2.resize(patch, self.TEMPLATE_SIZE, interpolation=cv2.INTER_AREA)
            fname = f"{rank}.png"
            idx = 2
            while (out / fname).exists():
                fname = f"{rank}_{idx}.png"
                idx += 1
            cv2.imwrite(str(out / fname), resized)
            saved += 1
        return saved

    def grab_missing_templates(self, img: np.ndarray, output_dir: str) -> int:
        """从实时画面切分手牌，交互式只补录识别失败或想新增的牌面模板（如 J、SJ、BJ）。"""
        blobs = self.segment_rank_blobs(img, LAYOUT.hand_rank_roi)
        if not blobs:
            print("未在手牌区域检测到牌面，请确认手机正停留在斗地主对局界面。")
            return 0

        preview = []
        for idx, (x1, y1, x2, y2, patch) in enumerate(blobs, 1):
            rank, score = self._match_patch(patch, img[y1:y2, x1:x2])
            preview.append(f"{idx}:{rank}")
        print(f"当前共切分出 {len(blobs)} 张手牌（从左到右）：")
        print("  " + "  ".join(preview))
        print("请输入要补录的牌面（两种写法任选其一，直接回车取消）：")
        print("  写法1（只补缺失的序号）：例如  1=BJ 2=SJ 6=J")
        print("  写法2（全部按顺序输入）：例如  BJ,SJ,2,A,K,J,10,...")
        user_in = input("请输入 > ").strip()
        if not user_in:
            return 0

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        saved = 0

        def _save_one(rank: str, patch: np.ndarray) -> None:
            nonlocal saved
            resized = cv2.resize(patch, self.TEMPLATE_SIZE, interpolation=cv2.INTER_AREA)
            fname = f"{rank}.png"
            n = 2
            while (out / fname).exists():
                fname = f"{rank}_{n}.png"
                n += 1
            cv2.imwrite(str(out / fname), resized)
            saved += 1

        if "=" in user_in:
            for token in user_in.replace(",", " ").split():
                if "=" not in token:
                    continue
                idx_s, rank_s = token.split("=", 1)
                idx = int(idx_s.strip())
                rank = rank_s.strip().upper()
                if not (1 <= idx <= len(blobs)) or rank not in RANK_TO_VAL:
                    print(f"[跳过无效项] {token}（有效序号 1~{len(blobs)}，有效点数 {RANK_ORDER}）")
                    continue
                _save_one(rank, blobs[idx - 1][4])
        else:
            labels = [x.strip().upper() for x in user_in.split(",") if x.strip()]
            if len(labels) != len(blobs):
                print(f"错误：输入数量 ({len(labels)}) 与切分数量 ({len(blobs)}) 不一致。")
                return 0
            for (_, _, _, _, patch), rank in zip(blobs, labels):
                if rank in RANK_TO_VAL:
                    _save_one(rank, patch)
        return saved


# =============================================================================
# 5. 完整斗地主牌型判定与合法出牌生成器
# =============================================================================

@dataclasses.dataclass(frozen=True)
class Move:
    move_type: str  # pass, single, pair, triple, triple_1, triple_2, straight, pair_chain, plane, plane_1, plane_2, quad_2, quad_2pair, bomb, rocket
    cards: Tuple[str, ...]  # 按点数排序的牌元组
    main_val: int  # 主牌型大小值（用于同牌型比大小）
    length: int = 1  # 顺子/连对/飞机的连续节数

    def display(self) -> str:
        if self.move_type == "pass":
            return "不出"
        if self.move_type == "unknown":
            return "待确认（强制跟牌，未完整识别对手牌型）"
        return " ".join(DISPLAY_NAME.get(c, c) for c in self.cards)


def classify_move(cards: Sequence[str]) -> Optional[Move]:
    """判定一组牌是否构成合法斗地主牌型，返回 Move 或 None。"""
    if not cards:
        return Move("pass", (), 0, 0)

    vals = sorted(RANK_TO_VAL[c] for c in cards)
    cnt = collections.Counter(vals)
    n = len(vals)
    sorted_cards = tuple(VAL_TO_RANK[v] for v in vals)

    # 王炸
    if n == 2 and vals == [RANK_TO_VAL["SJ"], RANK_TO_VAL["BJ"]]:
        return Move("rocket", sorted_cards, 99, 1)
    # 单张
    if n == 1:
        return Move("single", sorted_cards, vals[0], 1)
    # 对子
    if n == 2 and len(cnt) == 1:
        return Move("pair", sorted_cards, vals[0], 1)
    # 三张
    if n == 3 and len(cnt) == 1:
        return Move("triple", sorted_cards, vals[0], 1)
    # 炸弹
    if n == 4 and len(cnt) == 1:
        return Move("bomb", sorted_cards, vals[0], 1)
    # 三带一
    if n == 4 and sorted(cnt.values()) == [1, 3]:
        tri_v = [v for v, c in cnt.items() if c == 3][0]
        return Move("triple_1", sorted_cards, tri_v, 1)
    # 三带二
    if n == 5 and sorted(cnt.values()) == [2, 3]:
        tri_v = [v for v, c in cnt.items() if c == 3][0]
        return Move("triple_2", sorted_cards, tri_v, 1)
    # 四带二单
    if n == 6 and 4 in cnt.values():
        quad_v = [v for v, c in cnt.items() if c == 4][0]
        return Move("quad_2", sorted_cards, quad_v, 1)
    # 四带二对
    if n == 8 and sorted(cnt.values()) == [2, 2, 4]:
        quad_v = [v for v, c in cnt.items() if c == 4][0]
        return Move("quad_2pair", sorted_cards, quad_v, 1)

    max_straight_val = RANK_TO_VAL["A"]  # 2 和大小王不能进顺子/连对/飞机

    # 顺子 (>=5张连续单牌)
    if n >= 5 and len(cnt) == n and max(vals) <= max_straight_val:
        if vals[-1] - vals[0] == n - 1:
            return Move("straight", sorted_cards, vals[0], n)

    # 连对 (>=3对连续对子)
    if n >= 6 and n % 2 == 0 and all(c == 2 for c in cnt.values()):
        uniq = sorted(cnt.keys())
        if uniq[-1] <= max_straight_val and uniq[-1] - uniq[0] == len(uniq) - 1:
            return Move("pair_chain", sorted_cards, uniq[0], len(uniq))

    # 飞机（不带 / 带单 / 带对）
    triples = sorted(v for v, c in cnt.items() if c >= 3 and v <= max_straight_val)
    if len(triples) >= 2:
        # 枚举最长连续三张序列
        for seg_len in range(len(triples), 1, -1):
            for i in range(len(triples) - seg_len + 1):
                seg = triples[i : i + seg_len]
                if seg[-1] - seg[0] == seg_len - 1:
                    rem = n - seg_len * 3
                    if rem == 0:
                        return Move("plane", sorted_cards, seg[0], seg_len)
                    if rem == seg_len:
                        return Move("plane_1", sorted_cards, seg[0], seg_len)
                    if rem == seg_len * 2:
                        rem_cnt = cnt.copy()
                        for v in seg:
                            rem_cnt[v] -= 3
                        if all(c % 2 == 0 for c in rem_cnt.values()):
                            return Move("plane_2", sorted_cards, seg[0], seg_len)
    return None


def can_beat(candidate: Move, rival: Optional[Move]) -> bool:
    """判断 candidate 是否能压过 rival。"""
    if rival is None or rival.move_type == "pass":
        return candidate.move_type != "pass"
    if candidate.move_type == "pass":
        return True
    if rival.move_type == "rocket":
        return False
    if candidate.move_type == "rocket":
        return True
    if candidate.move_type == "bomb":
        if rival.move_type != "bomb":
            return True
        return candidate.main_val > rival.main_val
    return (
        candidate.move_type == rival.move_type
        and candidate.length == rival.length
        and candidate.main_val > rival.main_val
    )


def _remove_cards(hand: Sequence[str], played: Sequence[str]) -> List[str]:
    rem = collections.Counter(played)
    out: List[str] = []
    for c in hand:
        if rem[c] > 0:
            rem[c] -= 1
        else:
            out.append(c)
    return out


def is_unbeatable_move(mv: Move, outside_counts: Dict[str, int]) -> bool:
    """结合顶部记牌器/外面剩余牌，严格判断某手牌是否全场绝对最大（无人能管）。"""
    if mv.move_type == "pass":
        return False
    if mv.move_type == "rocket":
        return True
    if outside_counts.get("SJ", 0) >= 1 and outside_counts.get("BJ", 0) >= 1:
        return False
    max_out_bomb = max((RANK_TO_VAL[r] for r in RANK_ORDER[:13] if outside_counts.get(r, 0) >= 4), default=0)
    if mv.move_type == "bomb":
        return max_out_bomb < mv.main_val
    if max_out_bomb > 0:
        return False
    if mv.move_type == "single":
        return not any(c >= 1 and RANK_TO_VAL[r] > mv.main_val for r, c in outside_counts.items() if r in RANK_TO_VAL)
    if mv.move_type == "pair":
        return not any(c >= 2 and RANK_TO_VAL[r] > mv.main_val for r, c in outside_counts.items() if r in RANK_TO_VAL)
    if mv.move_type in ("triple", "triple_1", "triple_2"):
        return not any(c >= 3 and RANK_TO_VAL[r] > mv.main_val for r, c in outside_counts.items() if r in RANK_TO_VAL)
    if mv.move_type == "straight":
        for st in range(mv.main_val + 1, 16 - mv.length):
            if all(outside_counts.get(VAL_TO_RANK[st + k], 0) >= 1 for k in range(mv.length)):
                return False
        return True
    if mv.move_type == "pair_chain":
        for st in range(mv.main_val + 1, 16 - mv.length):
            if all(outside_counts.get(VAL_TO_RANK[st + k], 0) >= 2 for k in range(mv.length)):
                return False
        return True
    if mv.move_type in ("plane", "plane_1", "plane_2"):
        total_out = sum(outside_counts.values())
        for st in range(mv.main_val + 1, 16 - mv.length):
            if not all(outside_counts.get(VAL_TO_RANK[st + k], 0) >= 3 for k in range(mv.length)):
                continue
            if mv.move_type == "plane":
                return False
            if mv.move_type == "plane_1" and total_out >= 4 * mv.length:
                return False
            if mv.move_type == "plane_2":
                out_pairs = sum(
                    outside_counts.get(r, 0) // 2
                    for r in RANK_ORDER
                    if not (st <= RANK_TO_VAL[r] < st + mv.length)
                )
                if out_pairs >= mv.length:
                    return False
        return True
    return False


def find_guaranteed_win_move(
    hand: Sequence[str],
    rival: Optional[Move],
    outside_counts: Dict[str, int],
    enemy_min_cards: int,
    prefer_bomb: bool = False,
) -> Optional[Move]:
    """
    通用递归必胜拆牌求解器（支持 1 步 / 2 步 / 3 步过桥 / N 步连锁必胜，< 2ms）：
      1. 自由领出：
         - 整手一次出完 -> 直接必胜；
         - 出一手全场绝对最大牌 M -> 保留领出权，递归判断剩余手牌是否必胜；
         - 外面无炸弹/王炸时，出弱牌 M（单/对/三，且张数 < 敌方最少余牌防对方一脚走完），
           只要剩余手牌中有同牌型同长度绝对最大回收牌 C，且去掉 M+C 后剩余手牌必胜 -> 先出 M 100% 必胜！
           （例：4 J J 2 外面最大 A 无炸弹 -> 自动算出先出 4 -> 用 2 回收 -> 甩对 J 必胜）
      2. 跟牌回合：
         - 若有一手能直接走完，或有一手全场绝对最大压制牌 M 且剩余手牌必胜 -> 直接压死必胜！
    """
    if not hand or len(hand) > 14:
        return None
    has_out_bomb = (
        (outside_counts.get("SJ", 0) >= 1 and outside_counts.get("BJ", 0) >= 1)
        or any(outside_counts.get(r, 0) >= 4 for r in RANK_ORDER[:13])
    )
    memo: Dict[Tuple[Tuple[str, ...], int], Optional[Move]] = {}

    def _solve_free(h_tuple: Tuple[str, ...], enemy_floor: int) -> Optional[Move]:
        # 同一手余牌可由抢权或过桥到达，两条路径的敌方余牌下限不同。
        key = (h_tuple, enemy_floor)
        if key in memo:
            return memo[key]
        if not h_tuple:
            return None
        whole = classify_move(h_tuple)
        if whole is not None and whole.move_type != "pass":
            memo[key] = whole
            return whole

        moves = generate_legal_moves(h_tuple, None)
        unbeat = [m for m in moves if is_unbeatable_move(m, outside_counts)]
        if prefer_bomb:
            unbeat.sort(key=lambda m: (1 if m.move_type in ("bomb", "rocket") else 0, len(m.cards)), reverse=True)
        else:
            unbeat.sort(key=lambda m: (0 if m.move_type in ("bomb", "rocket") else 1, len(m.cards)), reverse=True)

        # 分支 A：先出全场绝对最大牌 M，持续掌控领出权
        for m in unbeat:
            rem = tuple(sorted(_remove_cards(h_tuple, m.cards), key=lambda c: RANK_TO_VAL[c]))
            if _solve_free(rem, enemy_floor) is not None:
                memo[key] = m
                return m

        # 分支 B：安全过桥（无外部炸弹/王炸 + 敌方无法靠压 M 直接走完 + 手里有同型绝杀回收牌 C）
        if not has_out_bomb and unbeat and enemy_floor > 1:
            unbeat_by_sig: Dict[Tuple[str, int], List[Move]] = {}
            for c in unbeat:
                if c.move_type in ("single", "pair", "triple"):
                    unbeat_by_sig.setdefault((c.move_type, c.length), []).append(c)
            if unbeat_by_sig:
                for m in moves:
                    if m.move_type not in ("single", "pair", "triple"):
                        continue
                    if len(m.cards) >= enemy_floor:
                        continue
                    cands_c = unbeat_by_sig.get((m.move_type, m.length))
                    if not cands_c or is_unbeatable_move(m, outside_counts):
                        continue
                    rem_after_m = _remove_cards(h_tuple, m.cards)
                    for c in cands_c:
                        if c.main_val <= m.main_val:
                            continue
                        # 过桥回收牌 C 必须严格大于外面所有同牌型牌（不能同点平手，否则对手拿同点 2/对2 顶死就收不回）
                        _need_n = 1 if c.move_type == "single" else (2 if c.move_type == "pair" else 3)
                        if any(cnt >= _need_n and RANK_TO_VAL[rk] >= c.main_val for rk, cnt in outside_counts.items() if rk in RANK_TO_VAL):
                            continue
                        rem_c = _remove_cards(rem_after_m, c.cards)
                        if len(rem_c) == len(rem_after_m) - len(c.cards):
                            rem_t = tuple(sorted(rem_c, key=lambda x: RANK_TO_VAL[x]))
                            # 在我方收回牌权前，每家最多跟一次同型牌。按最少余牌防下一轮被走完。
                            if _solve_free(rem_t, enemy_floor - len(m.cards)) is not None:
                                memo[key] = m
                                return m

        memo[key] = None
        return None

    h_sorted = tuple(sorted(hand, key=lambda c: RANK_TO_VAL[c]))
    if rival is None or rival.move_type == "pass":
        return _solve_free(h_sorted, enemy_min_cards)

    legal = generate_legal_moves(h_sorted, rival)
    for m in legal:
        if m.move_type != "pass" and len(m.cards) == len(h_sorted):
            return m
    unbeat_follow = [m for m in legal if m.move_type != "pass" and is_unbeatable_move(m, outside_counts)]
    if prefer_bomb:
        unbeat_follow.sort(key=lambda m: (1 if m.move_type in ("bomb", "rocket") else 0, len(m.cards)), reverse=True)
    for m in unbeat_follow:
        rem = tuple(sorted(_remove_cards(h_sorted, m.cards), key=lambda c: RANK_TO_VAL[c]))
        if _solve_free(rem, enemy_min_cards) is not None:
            return m
    return None


def generate_legal_moves(hand: Sequence[str], rival: Optional[Move] = None) -> List[Move]:
    """根据当前手牌与对手上轮出牌，生成全部合法可出牌型。"""
    cnt = collections.Counter(RANK_TO_VAL[c] for c in hand)
    uniq_vals = sorted(cnt.keys())
    max_seq = RANK_TO_VAL["A"]
    moves: List[Move] = []

    def _add(mtype: str, vals_list: List[int], main_v: int, length: int = 1) -> None:
        m = Move(mtype, tuple(VAL_TO_RANK[v] for v in sorted(vals_list)), main_v, length)
        if can_beat(m, rival):
            moves.append(m)

    # 1. 跟牌时允许不出
    if rival is not None and rival.move_type != "pass":
        moves.append(Move("pass", (), 0, 0))

    # 2. 王炸 & 炸弹（任何时候都可生成，除对手出王炸）
    if cnt[RANK_TO_VAL["SJ"]] >= 1 and cnt[RANK_TO_VAL["BJ"]] >= 1:
        _add("rocket", [RANK_TO_VAL["SJ"], RANK_TO_VAL["BJ"]], 99, 1)
    for v in uniq_vals:
        if cnt[v] == 4:
            _add("bomb", [v] * 4, v, 1)

    target_type = None if (rival is None or rival.move_type == "pass") else rival.move_type

    # 3. 单张
    if target_type in (None, "single"):
        for v in uniq_vals:
            _add("single", [v], v)

    # 4. 对子
    if target_type in (None, "pair"):
        for v in uniq_vals:
            if cnt[v] >= 2:
                _add("pair", [v, v], v)

    # 5. 三张 / 三带一 / 三带二
    if target_type in (None, "triple", "triple_1", "triple_2"):
        triples = [v for v in uniq_vals if cnt[v] >= 3]
        for tv in triples:
            if target_type in (None, "triple"):
                _add("triple", [tv] * 3, tv)
            if target_type in (None, "triple_1"):
                for kv in uniq_vals:
                    if kv != tv:
                        _add("triple_1", [tv] * 3 + [kv], tv)
            if target_type in (None, "triple_2"):
                for kv in uniq_vals:
                    if kv != tv and cnt[kv] >= 2:
                        _add("triple_2", [tv] * 3 + [kv, kv], tv)

    # 6. 顺子
    if target_type in (None, "straight"):
        seq_vals = [v for v in uniq_vals if v <= max_seq]
        req_len = rival.length if target_type == "straight" and rival else None
        for i in range(len(seq_vals)):
            run = [seq_vals[i]]
            for j in range(i + 1, len(seq_vals)):
                if seq_vals[j] == run[-1] + 1:
                    run.append(seq_vals[j])
                    if len(run) >= 5 and (req_len is None or len(run) == req_len):
                        _add("straight", list(run), run[0], len(run))
                else:
                    break

    # 7. 连对
    if target_type in (None, "pair_chain"):
        pair_vals = [v for v in uniq_vals if cnt[v] >= 2 and v <= max_seq]
        req_len = rival.length if target_type == "pair_chain" and rival else None
        for i in range(len(pair_vals)):
            run = [pair_vals[i]]
            for j in range(i + 1, len(pair_vals)):
                if pair_vals[j] == run[-1] + 1:
                    run.append(pair_vals[j])
                    if len(run) >= 3 and (req_len is None or len(run) == req_len):
                        cards_v = [v for v in run for _ in range(2)]
                        _add("pair_chain", cards_v, run[0], len(run))
                else:
                    break

    # 8. 飞机（不带 / 带单 / 带对）
    if target_type in (None, "plane", "plane_1", "plane_2"):
        tri_vals = [v for v in uniq_vals if cnt[v] >= 3 and v <= max_seq]
        req_len = rival.length if target_type in ("plane", "plane_1", "plane_2") and rival else None
        for i in range(len(tri_vals)):
            run = [tri_vals[i]]
            for j in range(i + 1, len(tri_vals)):
                if tri_vals[j] == run[-1] + 1:
                    run.append(tri_vals[j])
                    k = len(run)
                    if k >= 2 and (req_len is None or k == req_len):
                        base = [v for v in run for _ in range(3)]
                        if target_type in (None, "plane"):
                            _add("plane", base, run[0], k)
                        # 带单翼（限制组合爆炸，优先取小单牌）
                        if target_type in (None, "plane_1"):
                            # 优先保留单张/对子作为带牌，每点最多展开 k 张，避免前面三条/炸弹把后面散牌截断
                            wing_ranks = sorted((u for u in uniq_vals if u not in run), key=lambda u: (cnt[u], u))
                            pool = [v for v in wing_ranks for _ in range(min(cnt[v], k))]
                            seen_wings = set()
                            for comb in itertools.combinations(pool[:12], k):
                                sc = tuple(sorted(comb))
                                if sc not in seen_wings:
                                    seen_wings.add(sc)
                                    _add("plane_1", base + list(sc), run[0], k)
                        # 带对翼
                        if target_type in (None, "plane_2"):
                            pair_pool = [v for v in uniq_vals if v not in run and cnt[v] >= 2]
                            for comb in itertools.combinations(pair_pool[:8], k):
                                wings = [v for v in comb for _ in range(2)]
                                _add("plane_2", base + wings, run[0], k)
                else:
                    break

    # 9. 四带二
    if target_type in (None, "quad_2", "quad_2pair"):
        quads = [v for v in uniq_vals if cnt[v] == 4]
        for qv in quads:
            if target_type in (None, "quad_2"):
                wing_ranks = sorted((u for u in uniq_vals if u != qv), key=lambda u: (cnt[u], u))
                pool = [v for v in wing_ranks for _ in range(min(cnt[v], 2))]
                for comb in set(tuple(sorted(c)) for c in itertools.combinations(pool[:12], 2)):
                    _add("quad_2", [qv] * 4 + list(comb), qv)
            if target_type in (None, "quad_2pair"):
                pair_pool = [v for v in uniq_vals if v != qv and cnt[v] >= 2]
                for comb in itertools.combinations(pair_pool[:8], 2):
                    _add("quad_2pair", [qv] * 4 + [comb[0], comb[0], comb[1], comb[1]], qv)

    # 去重
    unique_moves = list(dict.fromkeys(moves))
    return unique_moves


# =============================================================================
# 6. 最高胜率决策引擎（DouZero-WP 深度模型 + 内置启发式胜率引擎）
# =============================================================================

def _estimate_hand_structure(hand_counts: Dict[int, int]) -> Tuple[int, float]:
    """
    评估剩余手牌的「最少出牌手数 (min_hands)」与「牌力控制分 (control_score)」。
    采用贪心拆牌：优先提取王炸、炸弹、长顺子、连对、三张，再结算对子与单张。
    """
    cnt = dict(hand_counts)
    hands = 0
    control = 0.0

    # 1. 王炸
    if cnt.get(16, 0) >= 1 and cnt.get(17, 0) >= 1:
        cnt[16] -= 1
        cnt[17] -= 1
        hands += 1
        control += 4.5

    # 2. 炸弹
    for v in range(3, 16):
        if cnt.get(v, 0) == 4:
            cnt[v] = 0
            hands += 1
            control += 3.2 + (v - 3) * 0.08

    # 3. 顺子（优先保留长顺子，避免拆散三张或高价值对子）
    while True:
        best_run: List[int] = []
        cur: List[int] = []
        for v in range(3, 15):  # 3..A
            if cnt.get(v, 0) >= 1:
                cur.append(v)
                if len(cur) > len(best_run):
                    best_run = list(cur)
            else:
                cur = []
        if len(best_run) >= 5:
            # 仅当顺子不会破坏超过 2 个已有对子/三张时提取
            broken_pairs = sum(1 for v in best_run if cnt[v] >= 2)
            if broken_pairs <= len(best_run) // 2:
                for v in best_run:
                    cnt[v] -= 1
                hands += 1
                control += 0.35 + (best_run[-1] - 7) * 0.06
                continue
        break

    # 4. 连对
    while True:
        best_p: List[int] = []
        cur_p: List[int] = []
        for v in range(3, 15):
            if cnt.get(v, 0) >= 2:
                cur_p.append(v)
                if len(cur_p) > len(best_p):
                    best_p = list(cur_p)
            else:
                cur_p = []
        if len(best_p) >= 3:
            for v in best_p:
                cnt[v] -= 2
            hands += 1
            control += 0.5
        else:
            break

    # 5. 三张、对子、单张结算（三张可免费带走 1 张小单或 1 个小对）
    triples = [v for v in range(3, 16) if cnt.get(v, 0) == 3]
    pairs = [v for v in range(3, 16) if cnt.get(v, 0) == 2]
    singles = [v for v in range(3, 18) if cnt.get(v, 0) == 1]

    hands += len(triples)
    # 三张带走弱单牌或弱对子，显著降低总手数
    free_slots = len(triples)
    low_singles = [v for v in singles if v <= 12]
    low_pairs = [v for v in pairs if v <= 11]
    while free_slots > 0 and (low_singles or low_pairs):
        if low_singles:
            singles.remove(low_singles.pop(0))
        else:
            pairs.remove(low_pairs.pop(0))
        free_slots -= 1

    hands += len(pairs) + len(singles)

    # 控制力加权：大牌（A、2、大小王）提升控场胜率，过多小孤单扣分
    for v in triples:
        control += 0.4 + max(0, v - 10) * 0.18
    for v in pairs:
        if v == 15:  # 对2
            control += 2.2
        elif v == 14:  # 对A
            control += 1.2
        elif v >= 12:
            control += 0.5
        else:
            control -= 0.15
    for v in singles:
        if v == 17:  # 大王
            control += 2.3
        elif v == 16:  # 小王
            control += 1.6
        elif v == 15:  # 单2
            control += 1.15
        elif v == 14:  # 单A
            control += 0.55
        elif v <= 10:
            control -= 0.45  # 小孤单明显拖累胜率
        else:
            control -= 0.10

    return hands, control


def evaluate_bid_landlord(hand: Sequence[str]) -> Tuple[str, float, str]:
    """
    根据 17 张起手牌评估「叫地主 / 抢地主」胜率与建议：
      返回 (动作建议: '抢地主' / '叫地主' / '不叫', 估计地主胜率, 评分理由)
    """
    valid = [c for c in hand if c in RANK_TO_VAL]
    if not valid:
        return "不叫", 0.35, "未识别到有效手牌"

    cnt = collections.Counter(RANK_TO_VAL[c] for c in valid)
    min_hands, ctrl = _estimate_hand_structure(cnt)

    score = 0.0
    notes: List[str] = []

    has_bj = cnt.get(RANK_TO_VAL["BJ"], 0) >= 1
    has_sj = cnt.get(RANK_TO_VAL["SJ"], 0) >= 1
    n_2 = cnt.get(RANK_TO_VAL["2"], 0)
    n_a = cnt.get(RANK_TO_VAL["A"], 0)
    bombs = [VAL_TO_RANK[v] for v in range(3, 16) if cnt.get(v, 0) == 4]

    if has_bj and has_sj:
        score += 8.0
        notes.append("有王炸(+8)")
    else:
        if has_bj:
            score += 4.0
            notes.append("有大王(+4)")
        if has_sj:
            score += 3.0
            notes.append("有小王(+3)")

    if n_2 > 0:
        score += n_2 * 2.0 + (0.5 if n_2 == 2 else (1.5 if n_2 >= 3 else 0.0))
        notes.append(f"{n_2}张2")
    if n_a > 0:
        score += n_a * 0.8
    if bombs:
        score += len(bombs) * 4.5
        notes.append(f"炸弹{','.join(bombs)}")

    # 手牌整洁度奖惩（17张牌 5~6 手极强，9 手以上偏散）
    if min_hands <= 5:
        score += 2.5
    elif min_hands == 6:
        score += 1.5
    elif min_hands == 7:
        score += 0.5
    elif min_hands >= 9:
        score -= (min_hands - 8) * 1.2
    notes.append(f"约{min_hands}手")

    # 极端无大牌保护：无王、无炸弹且 2 不足 2 张时，叫地主胜率偏低
    if not has_bj and not has_sj and not bombs and n_2 < 2:
        score -= 2.5

    est_wp = 1.0 / (1.0 + math.exp(-(score - 6.8) * 0.42))
    est_wp = max(0.15, min(0.92, est_wp))

    if score >= 9.8:
        action = "抢地主"
    elif score >= 7.8:
        action = "叫地主"
    else:
        action = "不叫"
    return action, est_wp, f"综合分 {score:.1f}（{'，'.join(notes)}）"


def evaluate_double(
    hand: Sequence[str],
    role: str = "landlord_down",
    landlord_bottom_cards: Optional[Sequence[str]] = None,
) -> Tuple[str, float, str]:
    """
    评估「加倍 / 不加倍」决策（考虑加倍卡珍贵度，仅在明确高胜率优势牌型时建议加倍）：
      返回 ('加倍' / '不加倍', 估计胜率, 理由)
    """
    _, base_wp, base_reason = evaluate_bid_landlord(hand)
    valid = [c for c in hand if c in RANK_TO_VAL]
    cnt = collections.Counter(RANK_TO_VAL[c] for c in valid)
    min_hands, ctrl_score = _estimate_hand_structure(cnt)

    # 农民视角：若地主底牌翻出双 2 或大小王，降低加倍意愿
    ll_danger = 0
    if role != "landlord" and landlord_bottom_cards:
        ll_danger = sum(1 for c in landlord_bottom_cards if c in ("BJ", "SJ", "2"))

    adj_wp = base_wp - (0.08 * ll_danger)
    # 严选「几乎必胜局」才消耗加倍卡（不要求一手走完，但需高胜率 + 紧凑手数 + 强控牌/炸弹）
    has_rocket = (cnt.get(16, 0) >= 1 and cnt.get(17, 0) >= 1)
    bomb_cnt = sum(1 for v in range(3, 16) if cnt.get(v, 0) == 4)
    big_ctrl = cnt.get(15, 0) + cnt.get(16, 0) + cnt.get(17, 0)
    has_strong_ctrl = has_rocket or bomb_cnt >= 1 or big_ctrl >= 3
    should_double = (
        (role == "landlord" and adj_wp >= 0.90 and min_hands <= 7 and ctrl_score >= 5.5 and has_strong_ctrl)
        or (role != "landlord" and adj_wp >= 0.90 and ll_danger == 0 and min_hands <= 6 and ctrl_score >= 7.0 and has_strong_ctrl)
    )
    action = "加倍" if should_double else "不加倍"
    extra = f"，地主底牌含{ll_danger}张大牌" if ll_danger > 0 else ""
    return action, max(0.10, min(0.95, adj_wp)), f"{base_reason}{extra}"


class HeuristicWinRateEngine:
    """
    内置零依赖最高胜率决策引擎：
    结合手数变化 (delta min_hands)、控场权夺取、炸弹保留与对手剩余牌压迫度，
    输出每个合法动作的估计胜率并选择最高胜率出牌。
    """

    def evaluate_moves(
        self,
        hand: Sequence[str],
        rival: Optional[Move],
        role: str = "landlord_down",
        rival_cards_left: int = 15,
        outside_cards: Optional[Dict[str, int]] = None,
        landlord_bottom_cards: Optional[Sequence[str]] = None,
        rival_is_teammate: bool = False,
    ) -> List[Tuple[Move, float, str]]:
        legal_moves = generate_legal_moves(hand, rival)
        if not legal_moves:
            return [(Move("pass", (), 0, 0), 0.5, "无合法可出牌型")]

        base_cnt = collections.Counter(RANK_TO_VAL[c] for c in hand)
        base_hands, base_ctrl = _estimate_hand_structure(base_cnt)
        is_leading = rival is None or rival.move_type == "pass"

        scored: List[Tuple[Move, float, str]] = []
        for move in legal_moves:
            if move.move_type == "pass":
                # 评估「不出」：对手牌少时过牌风险大，对手牌多时保留好牌型
                urgency_penalty = max(0.0, (10 - rival_cards_left) * 0.45)
                if rival and rival.move_type in ("bomb", "rocket"):
                    urgency_penalty *= 0.4
                # 农民配合：若对手上轮出牌其实是农民队友出的中大牌，倾向放行不压死队友
                teammate_bonus = 0.0
                if rival_is_teammate and rival and rival.move_type != "pass":
                    if rival.main_val >= 12 or rival.length >= 5 or rival.move_type in ("bomb", "rocket"):
                        teammate_bonus = 1.6
                    else:
                        teammate_bonus = 0.6
                raw_score = base_ctrl - base_hands * 1.35 - urgency_penalty - 0.55 + teammate_bonus
                reason = "放行农民队友控场" if teammate_bonus >= 1.0 else f"保留完整牌型（剩余约 {base_hands} 手）"
            else:
                rem_cnt = base_cnt.copy()
                for c in move.cards:
                    rem_cnt[RANK_TO_VAL[c]] -= 1
                    if rem_cnt[RANK_TO_VAL[c]] == 0:
                        del rem_cnt[RANK_TO_VAL[c]]

                # 直接出完获胜 -> 胜率 100%
                if not rem_cnt:
                    scored.append((move, 0.999, "最后一手直接获胜"))
                    continue

                rem_hands, rem_ctrl = _estimate_hand_structure(rem_cnt)
                hands_reduced = base_hands - rem_hands

                # 核心评分：出牌后剩余手数越少、残局控场分越高，胜率越高
                raw_score = rem_ctrl - rem_hands * 1.35

                # 主动领出策略：优先清理小长牌/三带/连对，避免先浪费炸弹或单2
                if is_leading:
                    if move.move_type in ("straight", "pair_chain", "plane", "plane_1", "plane_2"):
                        raw_score += 0.95 + 0.12 * len(move.cards)
                    elif move.move_type in ("triple_1", "triple_2"):
                        raw_score += 0.80
                    elif move.move_type in ("bomb", "rocket") and rem_hands > 1:
                        raw_score -= 3.2
                    # 领出时倾向先出小牌，留大牌控场
                    if move.move_type in ("single", "pair") and move.main_val >= 15 and rem_hands > 1:
                        raw_score -= 1.2
                else:
                    # 跟牌压制策略：抢回牌权有额外收益，但不宜拆烂手牌或乱交炸弹
                    initiative_bonus = 0.75 if rival_cards_left > 5 else 1.65
                    raw_score += initiative_bonus
                    if move.move_type in ("bomb", "rocket") and rival_cards_left > 6 and rem_hands > 2:
                        raw_score -= 2.4
                    # 压制长顺子/连对时，尽量用最小代价压住
                    if move.move_type in ("straight", "pair_chain"):
                        raw_score -= (move.main_val - (rival.main_val if rival else 3)) * 0.18

                # 结合外面剩余牌库判断：若当前单牌/对子在外面已经无更大牌，属于「绝杀顶大」加分
                if outside_cards and move.move_type in ("single", "pair"):
                    need = 1 if move.move_type == "single" else 2
                    higher_exists = any(
                        outside_cards.get(r, 0) >= need
                        for r in RANK_ORDER
                        if RANK_TO_VAL[r] > move.main_val
                    )
                    if not higher_exists:
                        raw_score += 0.65

                # 地主底牌感知（农民视角）：若地主底牌里含大牌且记牌器显示仍未出完，避免轻易送小单给地主控场
                if role != "landlord" and landlord_bottom_cards and outside_cards:
                    ll_big_alive = [
                        c for c in landlord_bottom_cards
                        if c in ("BJ", "SJ", "2", "A") and outside_cards.get(c, 0) > 0
                    ]
                    if ll_big_alive and is_leading and move.move_type == "single" and move.main_val <= 10:
                        raw_score -= 0.25 * min(2, len(ll_big_alive))

                # 额外奖励：不增加总手数的顺畅出牌
                raw_score += hands_reduced * 0.35
                reason = f"出牌后剩余约 {rem_hands} 手，牌力分 {rem_ctrl:+.1f}"

            # Logistic 映射到 (0.05, 0.95) 作为估计胜率
            win_prob = 1.0 / (1.0 + math.exp(-(raw_score + 6.5) * 0.28))
            win_prob = max(0.05, min(0.95, win_prob))
            scored.append((move, win_prob, reason))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored


# =============================================================================
# 6B. 位压缩 45-bit 整数 Alpha-Beta 残局求解器（跨采样/跨回合持久化置换表）
# =============================================================================

_EG_RANK_TO_IDX: Dict[str, int] = {r: i for i, r in enumerate(RANK_ORDER)}
_EG_BIT_UNIT: Tuple[int, ...] = tuple(1 << (i * 3) for i in range(15))
_EG_MTYPE_TO_ID: Dict[str, int] = {
    "pass": 0, "single": 1, "pair": 2, "triple": 3, "triple_1": 4, "triple_2": 5,
    "straight": 6, "pair_chain": 7, "plane": 8, "plane_1": 9, "plane_2": 10,
    "quad_2": 11, "quad_2pair": 12, "bomb": 13, "rocket": 14,
}


def _eg_cards_to_bits(cards: Sequence[str]) -> int:
    b = 0
    for c in cards:
        idx = _EG_RANK_TO_IDX.get(c)
        if idx is not None:
            b += _EG_BIT_UNIT[idx]
    return b


class BitpackedEndgameSolver:
    """
    45-bit 位压缩整数 Alpha-Beta 残局精确求解器（二元胜负完全信息博弈）：
      - 每家手牌压缩为单个 45-bit Python int（15 点数 × 3 bit），出牌即 O(1) 整数减法；
      - 置换表键为纯整数 4 元组 (meta, h0, h1, h2)，数学上与具体对局无关，
        可跨 PIMC 采样、跨回合、跨局持久化复用，自动按上限淘汰最旧 25%。
    """

    def __init__(self, max_tt_size: int = 350000):
        self.tt: Dict[Tuple[int, int, int, int], int] = {}
        self.max_tt_size = max_tt_size
        self.hits = 0
        self.misses = 0

    def _trim_tt(self) -> None:
        if len(self.tt) > self.max_tt_size:
            drop_n = self.max_tt_size // 4
            for k in list(itertools.islice(self.tt, drop_n)):
                del self.tt[k]

    @staticmethod
    def _gen_moves(
        h_bits: int,
        h_len: int,
        er_type: int,
        er_val: int,
        er_len: int,
        opp_min_len: int,
        farmer_pass_first: bool,
    ) -> List[Tuple[int, int, int, int, int, int]]:
        cnt = [
            (h_bits) & 7, (h_bits >> 3) & 7, (h_bits >> 6) & 7,
            (h_bits >> 9) & 7, (h_bits >> 12) & 7, (h_bits >> 15) & 7,
            (h_bits >> 18) & 7, (h_bits >> 21) & 7, (h_bits >> 24) & 7,
            (h_bits >> 27) & 7, (h_bits >> 30) & 7, (h_bits >> 33) & 7,
            (h_bits >> 36) & 7, (h_bits >> 39) & 7, (h_bits >> 42) & 7,
        ]
        uniq = [i for i in range(15) if cnt[i]]
        moves: List[Tuple[int, int, int, int, int, int]] = []
        if not uniq:
            return moves
        bomb_pri = 80 if opp_min_len <= 2 else -40

        if er_type != 0:
            moves.append((1000 if farmer_pass_first else -60, 0, 0, 0, 0, 0))
        if er_type == 14:
            return moves

        # 王炸
        if cnt[13] and cnt[14]:
            mb = _EG_BIT_UNIT[13] + _EG_BIT_UNIT[14]
            if h_len == 2:
                return [(9999, 14, 99, 1, 2, mb)]
            moves.append((bomb_pri - 5, 14, 99, 1, 2, mb))

        # 炸弹
        for v in uniq:
            if cnt[v] == 4 and (er_type != 13 or v > er_val):
                mb = _EG_BIT_UNIT[v] * 4
                if h_len == 4:
                    return [(9999, 13, v, 1, 4, mb)]
                moves.append((bomb_pri, 13, v, 1, 4, mb))

        if er_type == 13:
            moves.sort(key=lambda x: x[0], reverse=True)
            return moves

        # 单张
        if er_type == 0 or er_type == 1:
            min_v = er_val if er_type == 1 else -1
            hi_u = uniq[-1]
            for v in uniq:
                if v > min_v:
                    mb = _EG_BIT_UNIT[v]
                    if h_len == 1:
                        return [(9999, 1, v, 1, 1, mb)]
                    if opp_min_len == 1 and er_type == 0 and v < hi_u:
                        pri = -35 + v
                    else:
                        pri = 5 + (v if opp_min_len == 1 else (14 - v) // 3)
                    moves.append((pri, 1, v, 1, 1, mb))

        # 对子
        if er_type == 0 or er_type == 2:
            min_v = er_val if er_type == 2 else -1
            for v in uniq:
                if cnt[v] >= 2 and v > min_v:
                    mb = _EG_BIT_UNIT[v] * 2
                    if h_len == 2:
                        return [(9999, 2, v, 1, 2, mb)]
                    moves.append((16 + (v // 4 if opp_min_len <= 2 else 0), 2, v, 1, 2, mb))

        # 三张 / 三带一 / 三带二
        if er_type in (0, 3, 4, 5):
            min_v = er_val if er_type in (3, 4, 5) else -1
            for tv in uniq:
                if cnt[tv] >= 3 and tv > min_v:
                    base_b = _EG_BIT_UNIT[tv] * 3
                    if er_type == 0 or er_type == 3:
                        if h_len == 3:
                            return [(9999, 3, tv, 1, 3, base_b)]
                        moves.append((22, 3, tv, 1, 3, base_b))
                    if (er_type == 0 or er_type == 4) and h_len >= 4:
                        for kv in uniq:
                            if kv != tv:
                                mb = base_b + _EG_BIT_UNIT[kv]
                                if h_len == 4:
                                    return [(9999, 4, tv, 1, 4, mb)]
                                moves.append((30 + (8 if cnt[kv] == 1 else 0) - (kv // 4), 4, tv, 1, 4, mb))
                    if (er_type == 0 or er_type == 5) and h_len >= 5:
                        for kv in uniq:
                            if kv != tv and cnt[kv] >= 2:
                                mb = base_b + _EG_BIT_UNIT[kv] * 2
                                if h_len == 5:
                                    return [(9999, 5, tv, 1, 5, mb)]
                                moves.append((36 + (8 if cnt[kv] == 2 else 0) - (kv // 4), 5, tv, 1, 5, mb))

        # 顺子
        if (er_type == 0 or er_type == 6) and h_len >= 5:
            req_len = er_len if er_type == 6 else 0
            min_v = er_val if er_type == 6 else -1
            for start in range(8):
                if start <= min_v or cnt[start] == 0:
                    continue
                mb = _EG_BIT_UNIT[start]
                length = 1
                for nxt in range(start + 1, 12):
                    if cnt[nxt] == 0:
                        break
                    mb += _EG_BIT_UNIT[nxt]
                    length += 1
                    if length >= 5:
                        if req_len == 0 or length == req_len:
                            if h_len == length:
                                return [(9999, 6, start, length, length, mb)]
                            moves.append((length * 8, 6, start, length, length, mb))
                        if req_len and length >= req_len:
                            break

        # 连对
        if (er_type == 0 or er_type == 7) and h_len >= 6:
            req_len = er_len if er_type == 7 else 0
            min_v = er_val if er_type == 7 else -1
            for start in range(10):
                if start <= min_v or cnt[start] < 2:
                    continue
                mb = _EG_BIT_UNIT[start] * 2
                length = 1
                for nxt in range(start + 1, 12):
                    if cnt[nxt] < 2:
                        break
                    mb += _EG_BIT_UNIT[nxt] * 2
                    length += 1
                    if length >= 3:
                        nc = length * 2
                        if req_len == 0 or length == req_len:
                            if h_len == nc:
                                return [(9999, 7, start, length, nc, mb)]
                            moves.append((nc * 8, 7, start, length, nc, mb))
                        if req_len and length >= req_len:
                            break

        # 飞机（不带 / 带单 / 带对）
        if er_type in (0, 8, 9, 10) and h_len >= 6:
            req_len = er_len if er_type in (8, 9, 10) else 0
            min_v = er_val if er_type in (8, 9, 10) else -1
            for start in range(11):
                if start <= min_v or cnt[start] < 3:
                    continue
                base_b = _EG_BIT_UNIT[start] * 3
                k = 1
                for nxt in range(start + 1, 12):
                    if cnt[nxt] < 3:
                        break
                    base_b += _EG_BIT_UNIT[nxt] * 3
                    k += 1
                    if k >= 2:
                        if req_len and k != req_len:
                            if k > req_len:
                                break
                            continue
                        if er_type == 0 or er_type == 8:
                            nc = k * 3
                            if h_len == nc:
                                return [(9999, 8, start, k, nc, base_b)]
                            moves.append((nc * 8, 8, start, k, nc, base_b))
                        if (er_type == 0 or er_type == 9) and h_len >= k * 4:
                            nc = k * 4
                            wing_ranks = sorted((u for u in uniq if not (start <= u < start + k)), key=lambda u: (cnt[u], u))
                            pool = [u for u in wing_ranks for _ in range(min(cnt[u], k))]
                            seen = set()
                            for comb in itertools.combinations(pool[:12], k):
                                sc = tuple(sorted(comb))
                                if sc not in seen:
                                    seen.add(sc)
                                    wb = base_b
                                    for wv in sc:
                                        wb += _EG_BIT_UNIT[wv]
                                    if h_len == nc:
                                        return [(9999, 9, start, k, nc, wb)]
                                    moves.append((nc * 8, 9, start, k, nc, wb))
                        if (er_type == 0 or er_type == 10) and h_len >= k * 5:
                            nc = k * 5
                            pair_pool = [u for u in uniq if not (start <= u < start + k) and cnt[u] >= 2]
                            for comb in itertools.combinations(pair_pool[:8], k):
                                wb = base_b
                                for wv in comb:
                                    wb += _EG_BIT_UNIT[wv] * 2
                                if h_len == nc:
                                    return [(9999, 10, start, k, nc, wb)]
                                moves.append((nc * 8, 10, start, k, nc, wb))
                        if req_len and k >= req_len:
                            break

        # 四带二
        if er_type in (0, 11, 12) and h_len >= 6:
            min_v = er_val if er_type in (11, 12) else -1
            for qv in uniq:
                if cnt[qv] == 4 and qv > min_v:
                    base_b = _EG_BIT_UNIT[qv] * 4
                    if (er_type == 0 or er_type == 11) and h_len >= 6:
                        wing_ranks = sorted((u for u in uniq if u != qv), key=lambda u: (cnt[u], u))
                        pool = [u for u in wing_ranks for _ in range(min(cnt[u], 2))]
                        seen = set()
                        for comb in itertools.combinations(pool[:12], 2):
                            sc = tuple(sorted(comb))
                            if sc not in seen:
                                seen.add(sc)
                                wb = base_b + _EG_BIT_UNIT[sc[0]] + _EG_BIT_UNIT[sc[1]]
                                if h_len == 6:
                                    return [(9999, 11, qv, 1, 6, wb)]
                                moves.append((24, 11, qv, 1, 6, wb))
                    if (er_type == 0 or er_type == 12) and h_len >= 8:
                        pair_pool = [u for u in uniq if u != qv and cnt[u] >= 2]
                        for comb in itertools.combinations(pair_pool[:8], 2):
                            wb = base_b + _EG_BIT_UNIT[comb[0]] * 2 + _EG_BIT_UNIT[comb[1]] * 2
                            if h_len == 8:
                                return [(9999, 12, qv, 1, 8, wb)]
                            moves.append((28, 12, qv, 1, 8, wb))

        moves.sort(key=lambda x: x[0], reverse=True)
        return moves

    def solve(
        self,
        h0: int, h1: int, h2: int,
        n0: int, n1: int, n2: int,
        cur: int, last_p: int,
        er_type: int, er_val: int, er_len: int,
        deadline: float,
        node_limit: int = 80000,
    ) -> Tuple[Optional[int], int]:
        tt = self.tt
        nodes = 0
        aborted = False
        gen_moves = self._gen_moves
        perf = time.perf_counter

        def _ab(
            c: int, lp: int, et: int, ev: int, el: int,
            b0: int, b1: int, b2: int, l0: int, l1: int, l2: int,
        ) -> int:
            nonlocal nodes, aborted
            nodes += 1
            if nodes > node_limit or ((nodes & 255) == 0 and perf() > deadline):
                aborted = True
                return 0
            if c == lp:
                et = 0
                ev = 0
                el = 0
            meta = (c << 18) | (lp << 16) | (et << 12) | ((ev & 127) << 5) | (el & 31)
            key = (meta, b0, b1, b2)
            cached = tt.get(key)
            if cached is not None:
                self.hits += 1
                return cached
            self.misses += 1

            is_max = (c == 0)
            if c == 0:
                hb, hl = b0, l0
                opp_min = l1 if l1 < l2 else l2
            elif c == 1:
                hb, hl = b1, l1
                opp_min = l0
            else:
                hb, hl = b2, l2
                opp_min = l0

            farmer_pass_first = (et != 0 and c != 0 and lp != 0)
            moves = gen_moves(hb, hl, et, ev, el, opp_min, farmer_pass_first)
            if moves and moves[0][0] == 9999:
                res = 1 if is_max else -1
                tt[key] = res
                return res

            nxt = 1 if c == 0 else (2 if c == 1 else 0)
            if is_max:
                best = -1
                for _, mt, mv_v, ml, nc, mb in moves:
                    if mt == 0:
                        v = _ab(nxt, lp, et, ev, el, b0, b1, b2, l0, l1, l2)
                    else:
                        v = _ab(nxt, 0, mt, mv_v, ml, b0 - mb, b1, b2, l0 - nc, l1, l2)
                    if aborted:
                        return 0
                    if v == 1:
                        tt[key] = 1
                        return 1
                tt[key] = best
                return best
            else:
                best = 1
                for _, mt, mv_v, ml, nc, mb in moves:
                    if mt == 0:
                        v = _ab(nxt, lp, et, ev, el, b0, b1, b2, l0, l1, l2)
                    elif c == 1:
                        v = _ab(nxt, 1, mt, mv_v, ml, b0, b1 - mb, b2, l0, l1 - nc, l2)
                    else:
                        v = _ab(nxt, 2, mt, mv_v, ml, b0, b1, b2 - mb, l0, l1, l2 - nc)
                    if aborted:
                        return 0
                    if v == -1:
                        tt[key] = -1
                        return -1
                tt[key] = best
                return best

        res = _ab(cur, last_p, er_type, er_val, er_len, h0, h1, h2, n0, n1, n2)
        self._trim_tt()
        return (None if aborted else res), nodes


class DouZeroWPEngine:
    """
    内嵌版 DouZero-WP 深度强化学习推理引擎（无需安装或克隆 DouZero 仓库）：
    直接兼容官方 baselines/douzero_WP/ 预训练权重：
      - landlord.ckpt
      - landlord_up.ckpt
      - landlord_down.ckpt
    安装 CPU 版 PyTorch 后传入 `--douzero-dir ./models` 即可自动启用。
    """

    def __init__(self, model_dir: str, adp_mode: bool = False, resnet_weight: float = 0.90):
        self.available = False
        self.resnet_weight: float = max(0.0, min(1.0, float(resnet_weight)))
        self.adp_mode = adp_mode
        self.model_dir = Path(model_dir)
        self.models: Dict[str, object] = {}
        self.resnet_models: Dict[str, object] = {}
        self._endgame_solver = BitpackedEndgameSolver(max_tt_size=350000)
        # 1200 局自博弈留出验证标定的 4 组 Platt Scaling 参数（ECE 降至 7.5%~9.7%，严格单调递增永不倒挂）
        self.platt_params: Dict[str, Tuple[float, float]] = {
            "landlord_open": (7.676819, 0.526850),
            "farmer_open": (3.847946, -0.971170),
            "landlord_play": (9.738542, 0.342157),
            "farmer_play": (8.933572, -0.883057),
        }
        _platt_json = self.model_dir / "platt_calib.json"
        if _platt_json.is_file():
            try:
                _pd = json.loads(_platt_json.read_text(encoding="utf-8")).get("params", {})
                for _bk in ("landlord_open", "farmer_open", "landlord_play", "farmer_play"):
                    if _bk in _pd and "a" in _pd[_bk] and "b" in _pd[_bk]:
                        self.platt_params[_bk] = (max(0.1, float(_pd[_bk]["a"])), float(_pd[_bk]["b"]))
            except Exception:
                pass
        try:
            import torch  # type: ignore
            import torch.nn as nn  # type: ignore
            import torch.nn.functional as F  # type: ignore
            self.torch = torch
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        except ImportError:
            print("[提示] 未安装 PyTorch（可运行 pip install torch --index-url https://download.pytorch.org/whl/cpu），将使用内置胜率引擎。", file=sys.stderr)
            return

        class _DouZeroNet(nn.Module):
            def __init__(self, x_dim: int):
                super().__init__()
                self.lstm = nn.LSTM(162, 128, batch_first=True)
                self.dense1 = nn.Linear(x_dim + 128, 512)
                self.dense2 = nn.Linear(512, 512)
                self.dense3 = nn.Linear(512, 512)
                self.dense4 = nn.Linear(512, 512)
                self.dense5 = nn.Linear(512, 512)
                self.dense6 = nn.Linear(512, 1)

            def forward(self, z, x):
                lstm_out, _ = self.lstm(z)
                lstm_out = lstm_out[:, -1, :]
                h = torch.cat([lstm_out, x], dim=-1)
                h = F.relu(self.dense1(h))
                h = F.relu(self.dense2(h))
                h = F.relu(self.dense3(h))
                h = F.relu(self.dense4(h))
                h = F.relu(self.dense5(h))
                return self.dense6(h)

        sub_dir = self.model_dir / ("adp" if adp_mode else "wp")
        search_base = sub_dir if sub_dir.is_dir() else (self.model_dir if not adp_mode else sub_dir)
        role_specs = {
            "landlord": (373, ["landlord.ckpt", "landlord_weights.ckpt"]),
            "landlord_up": (484, ["landlord_up.ckpt", "landlord_up_weights.ckpt"]),
            "landlord_down": (484, ["landlord_down.ckpt", "landlord_down_weights.ckpt"]),
        }

        loaded = 0
        for role, (x_dim, candidates) in role_specs.items():
            ckpt_path = next((search_base / name for name in candidates if (search_base / name).is_file()), None)
            if ckpt_path is None:
                continue
            try:
                net = _DouZeroNet(x_dim)
                state = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
                if isinstance(state, dict) and "model_state_dict" in state:
                    state = state["model_state_dict"]
                net.load_state_dict(state, strict=True)
                net.eval()
                net.to(self.device)
                self.models[role] = net
                loaded += 1
            except Exception as exc:
                print(f"[警告] 加载 DouZero 权重 {ckpt_path.name} 失败：{exc}", file=sys.stderr)

        # 自动加载 models/ 下的独立叫地主神经网络 (bid_sl.onnx)：优先 onnxruntime，未安装时自动回退 OpenCV DNN（兼容 Python 3.15）
        self.bid_sl_ort = None
        self.bid_sl_cv2 = None
        bid_onnx = next((p for p in (self.model_dir / "bid" / "bid_sl.onnx", self.model_dir / "bid_sl.onnx") if p.is_file()), self.model_dir / "bid" / "bid_sl.onnx")
        if bid_onnx.is_file():
            try:
                import onnxruntime as ort  # type: ignore
                self.bid_sl_ort = ort.InferenceSession(str(bid_onnx), providers=["CPUExecutionProvider"])
                print(f"[叫地主AI] 已加载 (onnxruntime)：{bid_onnx}")
            except Exception as exc_ort:
                try:
                    net = cv2.dnn.readNetFromONNX(str(bid_onnx))
                    net.setInput(np.zeros((1, 60), dtype=np.float32))
                    _ = float(net.forward().reshape(-1)[0])
                    self.bid_sl_cv2 = net
                    print(f"[叫地主AI] 已加载 (OpenCV DNN 引擎，无需 onnxruntime)：{bid_onnx}")
                except Exception as exc_cv2:
                    print(
                        f"[警告] 加载 {bid_onnx.name} 失败，将回退 MC 叫地主 (ort: {exc_ort}; cv2.dnn: {exc_cv2})",
                        file=sys.stderr,
                    )

        # 自动加载 models/resnet/ 下的 DouZero-ResNet 权重（Vincentzyx/Douzero_Resnet / AlphaDou baseline/best），启用双模型集成投票
        class _ResBasicBlock(nn.Module):
            expansion = 1
            def __init__(self, in_planes: int, planes: int, stride: int = 1):
                super().__init__()
                self.conv1 = nn.Conv1d(in_planes, planes, kernel_size=(3,), stride=(stride,), padding=1, bias=False)
                self.bn1 = nn.BatchNorm1d(planes)
                self.conv2 = nn.Conv1d(planes, planes, kernel_size=(3,), stride=(1,), padding=1, bias=False)
                self.bn2 = nn.BatchNorm1d(planes)
                self.shortcut = nn.Sequential()
                if stride != 1 or in_planes != self.expansion * planes:
                    self.shortcut = nn.Sequential(
                        nn.Conv1d(in_planes, self.expansion * planes, kernel_size=(1,), stride=(stride,), bias=False),
                        nn.BatchNorm1d(self.expansion * planes),
                    )
            def forward(self, x):
                out = F.relu(self.bn1(self.conv1(x)))
                out = self.bn2(self.conv2(out))
                return F.relu(out + self.shortcut(x))

        class _DouZeroResNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.in_planes = 80
                self.conv1 = nn.Conv1d(40, 80, kernel_size=(3,), stride=(2,), padding=1, bias=False)
                self.bn1 = nn.BatchNorm1d(80)
                self.layer1 = self._make_layer(_ResBasicBlock, 80, 2, stride=2)
                self.layer2 = self._make_layer(_ResBasicBlock, 160, 2, stride=2)
                self.layer3 = self._make_layer(_ResBasicBlock, 320, 2, stride=2)
                self.linear1 = nn.Linear(320 * 4 + 15 * 4, 1024)
                self.linear2 = nn.Linear(1024, 512)
                self.linear3 = nn.Linear(512, 256)
                self.linear4 = nn.Linear(256, 1)
            def _make_layer(self, block, planes, num_blocks, stride):
                layers = []
                for s in [stride] + [1] * (num_blocks - 1):
                    layers.append(block(self.in_planes, planes, s))
                    self.in_planes = planes * block.expansion
                return nn.Sequential(*layers)
            def forward(self, z, x):
                out = F.relu(self.bn1(self.conv1(z)))
                out = self.layer3(self.layer2(self.layer1(out))).flatten(1, 2)
                out = torch.cat([x, x, x, x, out], dim=-1)
                out = F.leaky_relu(self.linear1(out))
                out = F.leaky_relu(self.linear2(out))
                out = F.leaky_relu(self.linear3(out))
                return F.leaky_relu(self.linear4(out))

        res_dir = self.model_dir / "resnet"
        if res_dir.is_dir():
            res_loaded = 0
            for role, (_, candidates) in role_specs.items():
                r_path = next((res_dir / name for name in candidates if (res_dir / name).is_file()), None)
                if r_path is None:
                    continue
                try:
                    rnet = _DouZeroResNet()
                    rstate = torch.load(str(r_path), map_location="cpu", weights_only=False)
                    if isinstance(rstate, dict) and "model_state_dict" in rstate:
                        rstate = rstate["model_state_dict"]
                    rnet.load_state_dict(rstate, strict=True)
                    rnet.eval()
                    rnet.to(self.device)
                    self.resnet_models[role] = rnet
                    res_loaded += 1
                except Exception as exc:
                    print(f"[警告] 加载 DouZero-ResNet 权重 {r_path.name} 失败：{exc}", file=sys.stderr)
            if res_loaded > 0:
                print(f"[DouZero-ResNet] 已加载 {res_loaded}/3 个角色权重（目录：{res_dir} | 设备：{self.device}），启用双模型集成投票！")

        if loaded == 3:
            self.available = True
            tag = "ADP" if self.adp_mode else "WP"
            print(f"[DouZero-{tag}] 成功加载全部 3 个角色预训练权重（目录：{search_base} | 设备：{self.device}）")
        elif loaded > 0:
            self.available = True
            print(f"[DouZero-WP] 已加载 {loaded}/3 个角色权重，其余角色将自动回退内置引擎。")
        else:
            print(f"[提示] 目录 {self.model_dir} 中未找到 landlord.ckpt / landlord_up.ckpt / landlord_down.ckpt，将使用内置引擎。", file=sys.stderr)

    @staticmethod
    def _cards_to_onehot(cards: Sequence[str]) -> np.ndarray:
        """将牌列表编码为 DouZero 标准的 54 维 one-hot 向量 (4x13 + 小王 + 大王)。"""
        vec = np.zeros(54, dtype=np.float32)
        cnt = collections.Counter(c for c in cards if c in DOUZERO_COL_INDEX)
        for rank, c in cnt.items():
            idx = DOUZERO_COL_INDEX[rank]
            if idx < 13:
                for k in range(min(c, 4)):
                    vec[idx * 4 + k] = 1.0
            elif rank == "SJ":
                vec[52] = 1.0
            elif rank == "BJ":
                vec[53] = 1.0
        return vec

    @staticmethod
    def _counts_to_onehot(counts: Dict[str, int]) -> np.ndarray:
        vec = np.zeros(54, dtype=np.float32)
        for rank, c in counts.items():
            if rank not in DOUZERO_COL_INDEX or c <= 0:
                continue
            idx = DOUZERO_COL_INDEX[rank]
            if idx < 13:
                for k in range(min(int(c), 4)):
                    vec[idx * 4 + k] = 1.0
            elif rank == "SJ":
                vec[52] = 1.0
            elif rank == "BJ":
                vec[53] = 1.0
        return vec

    @staticmethod
    def _num_cards_onehot(n: int, max_n: int) -> np.ndarray:
        vec = np.zeros(max_n, dtype=np.float32)
        if 1 <= n <= max_n:
            vec[n - 1] = 1.0
        elif n > max_n:
            vec[max_n - 1] = 1.0
        return vec

    def _platt_wp(self, qf: float, role: str, is_open: bool = False) -> float:
        """严格单调 Platt Scaling 真实胜率映射（a > 0，保证排序与显示胜率 100% 同序不倒挂）。"""
        bk = ("landlord_open" if role == "landlord" else "farmer_open") if is_open else (
            "landlord_play" if role == "landlord" else "farmer_play"
        )
        a, b = self.platt_params.get(bk, (8.5, 0.0))
        z = max(-30.0, min(30.0, a * qf + b))
        return max(0.01, min(0.995, 1.0 / (1.0 + math.exp(-z))))

    def evaluate_moves(
        self,
        hand: Sequence[str],
        rival: Optional[Move],
        role: str,
        outside_cards: Dict[str, int],
        aligned_15_actions: Sequence[Tuple[str, ...]],
        cur_left_cards: Sequence[str],
        cur_right_cards: Sequence[str],
        left_played_all: Sequence[str],
        right_played_all: Sequence[str],
        left_left_n: int,
        right_left_n: int,
        bomb_num: int = 0,
        rem_landlord_bottom: Sequence[str] = (),
        enable_search: bool = True,
        pass_constraints: Optional[Dict[str, List[int]]] = None,
        my_played_all: Sequence[str] = (),
        bottom_cards: Sequence[str] = (),
        action_seq_32: Sequence[Tuple[str, ...]] = (),
        is_open: bool = False,
        timings: Optional[Dict[str, float]] = None,
    ) -> Optional[List[Tuple[Move, float, str]]]:
        """用 DouZero-WP 神经网络评估全部合法动作并按预测胜率降序返回。"""
        if not self.available or role not in self.models:
            return None

        legal_moves = generate_legal_moves(hand, rival)
        if not legal_moves:
            return [(Move("pass", (), 0, 0), 0.5, "DouZero: 无合法牌型")]

        my_hand_vec = self._cards_to_onehot(hand)
        other_hand_vec = self._counts_to_onehot(outside_cards)
        last_action_vec = self._cards_to_onehot(rival.cards if (rival and rival.move_type != "pass") else ())
        bomb_vec = np.zeros(15, dtype=np.float32)
        bomb_vec[min(max(bomb_num, 0), 14)] = 1.0

        # 构造严格按 [我方, 右侧, 左侧] 3人槽位对齐的最近 15 步历史序列 z_seq -> (5, 162)
        recent = list(aligned_15_actions[-15:])
        pad = 15 - len(recent)
        seq_vecs = [np.zeros(54, dtype=np.float32) for _ in range(pad)] + [
            self._cards_to_onehot(cards) for cards in recent
        ]
        z_single = np.concatenate(seq_vecs, axis=0).reshape(5, 162)

        # 按角色拼装静态状态特征（不含 my_action 的前缀）
        if role == "landlord":
            # 逆时针顺序：right = 下家(landlord_down)，left = 上家(landlord_up)
            up_played = self._cards_to_onehot(left_played_all)
            down_played = self._cards_to_onehot(right_played_all)
            up_left_vec = self._num_cards_onehot(left_left_n, 17)
            down_left_vec = self._num_cards_onehot(right_left_n, 17)
            state_prefix = np.concatenate(
                [my_hand_vec, other_hand_vec, last_action_vec, up_played, down_played, up_left_vec, down_left_vec, bomb_vec]
            )  # 319 维 + 54 维 action = 373 维
        else:
            # 农民视角：landlord_down 时左侧(left)是地主、右侧(right)是队友；landlord_up 时右侧(right)是地主、左侧(left)是队友
            if role == "landlord_down":
                ll_played = self._cards_to_onehot(left_played_all)
                tm_played = self._cards_to_onehot(right_played_all)
                ll_n, tm_n = left_left_n, right_left_n
                ll_side, tm_side = "left", "right"
            else:
                ll_played = self._cards_to_onehot(right_played_all)
                tm_played = self._cards_to_onehot(left_played_all)
                ll_n, tm_n = right_left_n, left_left_n
                ll_side, tm_side = "right", "left"

            # 直接用本轮桌面实时牌面确定地主与队友刚打出的动作（没出牌/要不起就是空 ()，绝不拿上几轮旧牌顶替！）
            cur_l_clean = tuple(c for c in cur_left_cards if c in DOUZERO_COL_INDEX)
            cur_r_clean = tuple(c for c in cur_right_cards if c in DOUZERO_COL_INDEX)
            last_ll = cur_l_clean if ll_side == "left" else cur_r_clean
            last_tm = cur_r_clean if ll_side == "left" else cur_l_clean
            state_prefix = np.concatenate(
                [
                    my_hand_vec,
                    other_hand_vec,
                    ll_played,
                    tm_played,
                    last_action_vec,
                    self._cards_to_onehot(last_ll),
                    self._cards_to_onehot(last_tm),
                    self._num_cards_onehot(ll_n, 20),
                    self._num_cards_onehot(tm_n, 17),
                    bomb_vec,
                ]
            )  # 430 维 + 54 维 action = 484 维

        n_actions = len(legal_moves)
        x_batch = np.zeros((n_actions, state_prefix.shape[0] + 54), dtype=np.float32)
        for i, mv in enumerate(legal_moves):
            x_batch[i, : state_prefix.shape[0]] = state_prefix
            x_batch[i, state_prefix.shape[0] :] = self._cards_to_onehot(mv.cards)
        z_batch = np.repeat(z_single[None, :, :], n_actions, axis=0)

        if timings is not None:
            _stage_start = time.perf_counter()
        net = self.models[role]
        with self.torch.no_grad():
            z_t = self.torch.from_numpy(z_batch).to(self.device)
            x_t = self.torch.from_numpy(x_batch).to(self.device)
            q_vals = np.atleast_1d(net(z_t, x_t).squeeze(-1).cpu().numpy())
            del z_t, x_t
        if timings is not None:
            timings["primary"] = (time.perf_counter() - _stage_start) * 1000.0

        # 若已加载 DouZero-ResNet，则同步构造 env_res._get_obs_resnet (z:[N,40,54], x:[N,15]) 进行双模型集成投票
        q_res_vals = None
        if role in self.resnet_models:
            ll_n_r = len(hand) if role == "landlord" else (left_left_n if role == "landlord_down" else right_left_n)
            up_n_r = len(hand) if role == "landlord_up" else (left_left_n if role == "landlord" else right_left_n)
            dn_n_r = len(hand) if role == "landlord_down" else (right_left_n if role == "landlord" else left_left_n)
            num_left_54 = np.concatenate([
                self._num_cards_onehot(ll_n_r, 20),
                self._num_cards_onehot(up_n_r, 17),
                self._num_cards_onehot(dn_n_r, 17),
            ])
            btm_54 = self._cards_to_onehot(bottom_cards)
            ll_p54 = self._cards_to_onehot(my_played_all if role == "landlord" else (left_played_all if role == "landlord_down" else right_played_all))
            up_p54 = self._cards_to_onehot(my_played_all if role == "landlord_up" else (left_played_all if role == "landlord" else right_played_all))
            dn_p54 = self._cards_to_onehot(my_played_all if role == "landlord_down" else (right_played_all if role == "landlord" else left_played_all))

            # 调用方传入完整序列，包含当前左右家动作和显式过牌。
            seq_tail = list(reversed(action_seq_32[-32:]))
            pad32 = 32 - len(seq_tail)

            static39 = np.zeros((39, 54), dtype=np.float32)
            static39[0] = num_left_54
            static39[1] = my_hand_vec
            static39[2] = other_hand_vec
            static39[3] = btm_54
            static39[4] = ll_p54
            static39[5] = up_p54
            static39[6] = dn_p54
            if pad32 > 0:
                static39[7 : 7 + pad32] = -1.0
            for idx_s, act_s in enumerate(seq_tail):
                static39[7 + pad32 + idx_s] = self._cards_to_onehot(act_s)

            z_res = np.zeros((n_actions, 40, 54), dtype=np.float32)
            z_res[:, 1:, :] = static39[None, :, :]
            for i, mv in enumerate(legal_moves):
                z_res[i, 0, :] = self._cards_to_onehot(mv.cards)
            x_single_res = np.array(
                [1.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 5.0, -4.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
                if role == "landlord"
                else [1.0, 0.2, 1.0, 1.0, 3.5, 1.0, 1.0, 5.0, 4.0, 1.035, 1.0, 0.15, 1.0, 2.5, 1.2],
                dtype=np.float32,
            )
            x_res = np.repeat(x_single_res[None, :], n_actions, axis=0)
            if timings is not None:
                _stage_start = time.perf_counter()
            rnet = self.resnet_models[role]
            with self.torch.no_grad():
                q_res_vals = np.atleast_1d(rnet(self.torch.from_numpy(z_res).to(self.device), self.torch.from_numpy(x_res).to(self.device)).squeeze(-1).cpu().numpy())
            if timings is not None:
                timings["resnet"] = (time.perf_counter() - _stage_start) * 1000.0

        # 排序必须严格按原始未截断的 Q 值 (qf)！绝不能按截断后的 0.99 排序，否则高胜率局面会因平局误选列表第 0 位的「不出」
        ll_n_now = left_left_n if role == "landlord_down" else (right_left_n if role == "landlord_up" else 0)
        ll_full_known = (role != "landlord") and (1 <= ll_n_now <= 3) and (len(rem_landlord_bottom) == ll_n_now)
        opp_check_map = dict(collections.Counter(rem_landlord_bottom)) if ll_full_known else outside_cards
        ll_last_val = RANK_TO_VAL.get(rem_landlord_bottom[0]) if (role == "landlord_up" and right_left_n == 1 and len(rem_landlord_bottom) == 1) else None

        outside_consistent = ll_full_known or (
            left_left_n > 0 and right_left_n > 0 and sum(outside_cards.values()) == left_left_n + right_left_n
        )
        tm_n_now = right_left_n if role == "landlord_down" else (left_left_n if role == "landlord_up" else 0)
        tm_holds = (role == "landlord_down" and bool(cur_right_cards) and not cur_left_cards) or (role == "landlord_up" and bool(cur_left_cards) and not cur_right_cards)
        let_tm_win = (outside_consistent and role != "landlord" and tm_n_now == 1 and tm_holds and rival is not None and rival.move_type != "pass" and is_unbeatable_move(rival, opp_check_map))
        is_adp = getattr(self, "adp_mode", False)

        enemy_min_n = min(left_left_n, right_left_n) if role == "landlord" else (left_left_n if role == "landlord_down" else right_left_n)
        if timings is not None and enable_search and outside_consistent:
            _stage_start = time.perf_counter()
        forced_win_mv = find_guaranteed_win_move(
            hand=hand,
            rival=rival,
            outside_counts=opp_check_map,
            enemy_min_cards=enemy_min_n,
            prefer_bomb=is_adp,
        ) if (enable_search and outside_consistent) else None
        if timings is not None and enable_search and outside_consistent:
            timings["chain"] = (time.perf_counter() - _stage_start) * 1000.0

        raw_scored: List[Tuple[int, float, Move, float, str]] = []
        hand_len = len(hand)
        for idx_mv, (mv, q) in enumerate(zip(legal_moves, np.atleast_1d(q_vals))):
            qf_base = float(q)
            p_base = max(0.01, min(0.995, (math.tanh(qf_base / 1.5) + 1.0) / 2.0)) if is_adp else max(0.01, min(0.995, (qf_base + 1.0) / 2.0))
            if q_res_vals is not None:
                qf_res = float(q_res_vals[idx_mv])
                p_res = max(0.01, min(0.995, (math.tanh(qf_res / 1.5) + 1.0) / 2.0))
                p_res_disp = max(0.01, min(0.995, (math.tanh(qf_res / (0.25 if qf_res >= 0.0 else 0.12)) + 1.0) / 2.0))
                w_res = max(0.0, min(1.0, float(getattr(self, "resnet_weight", 0.90))))
                base_wp = (1.0 - w_res) * p_base + w_res * p_res
                # 排序键 qf 严格保留已验证的 10:90 融合公式；对外展示及加倍卡使用严格单调 Platt Scaling 真实胜率
                qf = 2.0 * base_wp - 1.0
                disp_wp = self._platt_wp(qf, role, is_open=is_open) if not is_adp else base_wp
                _rw_pct = int(round(w_res * 100))
                model_note = f"{'ADP' if is_adp else 'WP'}+ResNet({100-_rw_pct}:{_rw_pct}) ({'ADP' if is_adp else 'WP'} {p_base*100:.0f}% | Res {p_res_disp*100:.0f}%)"
            else:
                base_wp = p_base
                disp_wp = p_base
                qf = qf_base
                model_note = f"DouZero-{'ADP' if is_adp else 'WP'} 评分 {qf:+.3f}"
            if mv.move_type != "pass" and len(mv.cards) == hand_len:
                raw_scored.append((2, qf + 100.0, mv, 1.0, f"最后一手直接获胜 ({'ADP' if is_adp else 'WP'} {qf:+.3f})"))
            elif forced_win_mv is not None and mv == forced_win_mv:
                tag = "残局明牌必胜链" if ll_full_known else "残局数学必胜链"
                raw_scored.append((1, qf + 60.0, mv, 0.999, f"{tag} ({'ADP' if is_adp else 'WP'} {qf:+.3f})"))
            elif (
                outside_consistent
                and not is_adp
                and mv.move_type != "pass"
                and hand_len <= 14
                and is_unbeatable_move(mv, opp_check_map)
                and classify_move(_remove_cards(hand, mv.cards)) is not None
            ):
                tag = "残局明牌必胜" if ll_full_known else "残局必胜抢权"
                raw_scored.append((1, qf + 50.0, mv, 0.999, f"{tag} ({'ADP' if is_adp else 'WP'} {qf:+.3f})"))
            elif not is_adp and let_tm_win and mv.move_type == "pass":
                raw_scored.append((1, qf + 40.0, mv, 0.999, f"放队友报单必胜 ({'ADP' if is_adp else 'WP'} {qf:+.3f})"))
            elif ll_last_val is not None and mv.move_type == "single" and mv.main_val < ll_last_val:
                raw_scored.append((-1, qf - 2.5, mv, disp_wp, f"避送地主明单 ({'ADP' if is_adp else 'WP'} {qf:+.3f})"))
            elif (
                not is_adp
                and role == "landlord_up"
                and right_left_n == 1
                and mv.move_type == "single"
                and mv.main_val < max((RANK_TO_VAL[c] for c in hand), default=0)
            ):
                # 地主报单铁律：地主上家绝不送非最大单张，强制顶最大单或转打对子/长牌
                raw_scored.append((-1, qf - 2.0, mv, disp_wp, f"防送报单地主 ({'ADP' if is_adp else 'WP'} {qf:+.3f})"))
            elif (
                not is_adp
                and role == "landlord_up"
                and right_left_n == 2
                and (rival is None or rival.move_type == "pass")
                and mv.move_type == "pair"
                and mv.main_val < 14
            ):
                # 地主报双提示：领出时避免轻易送小对子给地主一脚走完
                raw_scored.append((0, qf - 0.65, mv, disp_wp, f"防送报双小对 ({'ADP' if is_adp else 'WP'} {qf:+.3f})"))
            else:
                tie_q = qf + (0.012 * len(mv.cards) if (qf >= 0.95 and mv.move_type in ("triple_1", "triple_2", "plane_1", "plane_2")) else 0.0)
                raw_scored.append((0, tie_q, mv, disp_wp, model_note))

        raw_scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        ranked = [(mv, wp, reason) for (_, _, mv, wp, reason) in raw_scored]
        if enable_search and len(ranked) >= 2 and ranked[0][1] < 0.998:
            # 纯胜率残局 Alpha-Beta 仅在 WP 模式启用；ADP 模式直接走 ADP 自身 3 模型的 2 步前瞻
            if timings is not None and not is_adp:
                _stage_start = time.perf_counter()
            solved = None if is_adp else self._solve_endgame_pimc(
                ranked=ranked, hand=hand, rival=rival, role=role,
                outside_cards=outside_cards, cur_left_cards=cur_left_cards,
                cur_right_cards=cur_right_cards, left_n=left_left_n,
                right_n=right_left_n, rem_landlord_bottom=rem_landlord_bottom,
                budget_ms=900.0,
                pass_constraints=pass_constraints,
            )
            if timings is not None and not is_adp:
                timings["pimc"] = (time.perf_counter() - _stage_start) * 1000.0

            if solved is not None:
                ranked = solved
            elif is_adp and len(self.models) == 3:
                # 200 局严格复式 A/B 实锤 (11-86-3, p=0.0287)：WP 模式关闭中局 PIMC 2/4 步深瞻后
                # 综合胜率净涨 +4.0% (54.0% vs 46.0%)、严格零和 +0.370/局、提速 7.5 倍 (30.9ms vs 232.8ms)！
                # 仅在 ADP 模式保留 2 步前瞻；WP 模式完整保留 WP+ResNet(20:80) + 数学必胜链 + 45-bit Alpha-Beta 残局精算。
                if timings is not None:
                    _stage_start = time.perf_counter()
                la = self._enhance_with_2ply_lookahead(
                    ranked=ranked, hand=hand, rival=rival, role=role,
                    outside_cards=outside_cards, aligned_15_actions=aligned_15_actions,
                    cur_left_cards=cur_left_cards, cur_right_cards=cur_right_cards,
                    left_played_all=left_played_all, right_played_all=right_played_all,
                    left_n=left_left_n, right_n=right_left_n, bomb_num=bomb_num,
                    rem_landlord_bottom=rem_landlord_bottom, budget_ms=750.0,
                    pass_constraints=pass_constraints,
                    my_played_all=my_played_all,
                    bottom_cards=bottom_cards,
                    action_seq_32=action_seq_32,
                )
                if timings is not None:
                    timings["lookahead"] = (time.perf_counter() - _stage_start) * 1000.0

                if la is not None:
                    ranked = la
        return ranked

    @staticmethod
    def _pass_penalty(
        hands: List[List[str]],
        my_idx: int,
        pc: Optional[Dict[str, List[int]]],
        use_role_prior: bool = True,
    ) -> float:
        """
        低副作用软暗牌推断打分（分数越低越贴近真实牌局）：
          1. 按对手剩余手牌数做衰减（手牌>=15张早期过牌多为保牌型，权重仅 0.25x，防“演戏/憋牌”反杀）；
          2. 零视觉误判风险的地主高牌软先验（仅在 use_role_prior=True 的 ~65% 样本启用，保留 ~35% 多样性样本覆盖农民天胡）。
        """
        pen = 0.0
        if pc:
            ps_arr = pc.get("single", [0, 0, 0])
            pp_arr = pc.get("pair", [0, 0, 0])
            pt_arr = pc.get("triple", [0, 0, 0])
            pb_arr = pc.get("bomb", [0, 0, 0])
            for p in range(3):
                if p == my_idx:
                    continue
                h_len = len(hands[p])
                # 早期余牌多时过牌往往是为了保顺子/牌型而非无大牌，衰减权重防止过度自信
                decay = 1.0 if h_len <= 10 else (0.5 if h_len <= 14 else 0.25)
                cnt = collections.Counter(hands[p])
                ps = ps_arr[p]
                if ps >= 14:
                    w = 3.0 if ps >= 15 else 1.8
                    for r, c in cnt.items():
                        if RANK_TO_VAL[r] > ps:
                            pen += w * c * decay
                pp = pp_arr[p]
                if pp >= 11:
                    w_p = 2.0 if pp >= 13 else (1.2 if h_len <= 8 else 0.4)
                    for r, c in cnt.items():
                        if c >= 2 and RANK_TO_VAL[r] > pp and r not in ("SJ", "BJ"):
                            pen += w_p * decay
                pt = pt_arr[p]
                if pt >= 11:
                    for r, c in cnt.items():
                        if c >= 3 and RANK_TO_VAL[r] > pt:
                            pen += 1.8 * decay
                pb = pb_arr[p]
                if pb > 0:
                    for r, c in cnt.items():
                        if c == 4 and RANK_TO_VAL[r] > pb:
                            pen += 4.5 * decay
                    if cnt.get("SJ", 0) >= 1 and cnt.get("BJ", 0) >= 1:
                        pen += 4.5 * decay
                # 温和出牌/顶牌习惯推断（低权重防过拟合，仅作用于 65% 推断样本）：
                # (1) 三带一/飞机带高单翼 -> 温和降低持 3~8 小孤单的概率
                low_cap = pc.get("no_low_cap", [0, 0, 0])[p]
                if low_cap >= 10:
                    loose_low = sum(1 for r, c in cnt.items() if c == 1 and RANK_TO_VAL[r] < min(low_cap, 9))
                    if loose_low > 0:
                        pen += 0.45 * min(3, loose_low) * decay
                # (2) 主动打过单 A / 单 2 -> 温和降低其手里恰好还藏着另一张同点大牌（拆对顶牌较少见，权重仅 0.55 防反被演）
                hs_list = pc.get("high_single", [[], [], []])[p]
                for hr in hs_list:
                    if cnt.get(hr, 0) >= 1:
                        pen += 0.55 * decay

        # 温和叫牌+身份软先验（仅在 65% 推断样本中生效，留 35% 均匀样本防“演戏/藏炸弹”反杀）
        if use_role_prior:
            bid_arr = pc.get("bid", [0, 0, 0]) if pc else [0, 0, 0]
            other_idxs = [p for p in range(3) if p != my_idx]
            p_a, p_b = other_idxs[0], other_idxs[1]
            big_a = sum(1 for c in hands[p_a] if c in ("BJ", "SJ", "2"))
            big_b = sum(1 for c in hands[p_b] if c in ("BJ", "SJ", "2"))
            # 1) 叫/抢地主气泡信号（地主视角同样受益！谁抢过地主、谁不叫，温和倾斜大牌概率）
            ba, bb = bid_arr[p_a], bid_arr[p_b]
            if ba > bb and (ba - bb) >= 1:
                if big_a == 0 and big_b >= 2:
                    pen += 1.6 if (ba - bb) >= 2 else 1.0
                elif big_a < big_b:
                    pen += 0.5
            elif bb > ba and (bb - ba) >= 1:
                if big_b == 0 and big_a >= 2:
                    pen += 1.6 if (bb - ba) >= 2 else 1.0
                elif big_b < big_a:
                    pen += 0.5
            # 2) 农民视角默认地主高牌先验（若队友没抢过地主，地主大概率大牌更多）
            if my_idx != 0:
                tm_idx = 2 if my_idx == 1 else 1
                ll_big = sum(1 for c in hands[0] if c in ("BJ", "SJ", "2"))
                tm_big = sum(1 for c in hands[tm_idx] if c in ("BJ", "SJ", "2"))
                if bid_arr[tm_idx] < 2:  # 队友未强抢地主时启用地主高牌先验
                    if ll_big == 0 and tm_big >= 3:
                        pen += 2.0
                    elif ll_big < tm_big and len(hands[0]) >= len(hands[tm_idx]):
                        pen += 0.7
        return pen

    @staticmethod
    def _sample_three_hands(
        my_hand: Sequence[str],
        role: str,
        outside_cards: Dict[str, int],
        left_n: int,
        right_n: int,
        rem_landlord_bottom: Sequence[str],
        rng: random.Random,
        pass_constraints: Optional[Dict[str, List[int]]] = None,
        use_role_prior: bool = True,
    ) -> Optional[List[List[str]]]:
        role_idx = {"landlord": 0, "landlord_down": 1, "landlord_up": 2}[role]
        right_idx = (role_idx + 1) % 3
        left_idx = (role_idx + 2) % 3
        if sum(outside_cards.values()) != left_n + right_n or left_n <= 0 or right_n <= 0:
            return None
        base_hands: List[List[str]] = [[], [], []]
        base_hands[role_idx] = list(my_hand)
        pool: List[str] = []
        for r in RANK_ORDER:
            c = outside_cards.get(r, 0)
            if c > 0:
                pool.extend([r] * c)
        need = [0, 0, 0]
        need[right_idx] = right_n
        need[left_idx] = left_n
        if role_idx != 0 and rem_landlord_bottom:
            for c in rem_landlord_bottom:
                if c in pool and need[0] > 0:
                    pool.remove(c)
                    base_hands[0].append(c)
                    need[0] -= 1
        if len(pool) != need[right_idx] + need[left_idx]:
            return None
        has_pc = False
        if pass_constraints:
            for k_pc, v_pc in pass_constraints.items():
                if k_pc == "high_single":
                    if any(len(sub) > 0 for sub in v_pc):
                        has_pc = True
                        break
                elif any(x != 0 for x in v_pc):
                    has_pc = True
                    break
        want_infer = (has_pc or use_role_prior) and need[right_idx] > 0 and need[left_idx] > 0
        tries = (8 if has_pc else 6) if want_infer else 1
        best_hands, best_pen = None, 1e9
        for _ in range(tries):
            hands = [list(h) for h in base_hands]
            rng.shuffle(pool)
            hands[right_idx].extend(pool[:need[right_idx]])
            hands[left_idx].extend(pool[need[right_idx]:])
            pen = (
                DouZeroWPEngine._pass_penalty(hands, role_idx, pass_constraints, use_role_prior=use_role_prior)
                if want_infer
                else 0.0
            )
            if pen < best_pen:
                best_pen, best_hands = pen, hands
                if pen <= 0.01:
                    break
        return best_hands

    def _solve_endgame_pimc(
        self,
        ranked: List[Tuple[Move, float, str]],
        hand: Sequence[str],
        rival: Optional[Move],
        role: str,
        outside_cards: Dict[str, int],
        cur_left_cards: Sequence[str],
        cur_right_cards: Sequence[str],
        left_n: int,
        right_n: int,
        rem_landlord_bottom: Sequence[str],
        budget_ms: float = 900.0,
        pass_constraints: Optional[Dict[str, List[int]]] = None,
    ) -> Optional[List[Tuple[Move, float, str]]]:
        """残局 PIMC + 位压缩 45-bit Alpha-Beta 精确搜索（持久化置换表，总余牌 <= 26 且三家各 <= 12 张自动触发）。"""
        total_cards = len(hand) + left_n + right_n
        if len(ranked) < 2 or total_cards > 26 or len(hand) > 12 or left_n > 12 or right_n > 12:
            return None
        _cnt_h = collections.Counter(hand)
        if any(_cnt_h[r] > GameStateTracker.FULL_DECK.get(r, 4) for r in _cnt_h):
            return None
        solver = getattr(self, "_endgame_solver", None)
        if solver is None:
            solver = BitpackedEndgameSolver(max_tt_size=350000)
            self._endgame_solver = solver

        my_idx = {"landlord": 0, "landlord_down": 1, "landlord_up": 2}[role]
        is_ll = (my_idx == 0)
        eff_rival = None if (rival is None or rival.move_type == "pass") else rival
        if eff_rival is None:
            last_p_init = my_idx
            er_t0, er_v0, er_l0 = 0, 0, 0
        else:
            if cur_left_cards:
                last_p_init = (my_idx + 2) % 3
            elif cur_right_cards:
                last_p_init = (my_idx + 1) % 3
            else:
                last_p_init = (my_idx + 2) % 3
            er_t0 = _EG_MTYPE_TO_ID[eff_rival.move_type]
            er_v0 = 99 if er_t0 == 14 else (eff_rival.main_val - 3)
            er_l0 = eff_rival.length

        ll_n_now = left_n if role == "landlord_down" else (right_n if role == "landlord_up" else 0)
        exact_known = (role != "landlord" and 1 <= ll_n_now <= 3 and len(rem_landlord_bottom) == ll_n_now)
        num_samples = 1 if exact_known else (32 if total_cards <= 16 else (24 if total_cards <= 21 else 16))

        top_k = len(ranked) if total_cards <= 16 else 4
        cand_indices = list(range(min(top_k, len(ranked))))
        for i, (mv, _, _) in enumerate(ranked):
            if mv.move_type == "pass" and i not in cand_indices:
                cand_indices.append(i)
                break

        # 预编码候选动作的位掩码，避免在采样循环里重复编码
        cand_meta = []
        for orig_i in cand_indices:
            mv = ranked[orig_i][0]
            if mv.move_type == "pass":
                cand_meta.append((0, 0, 0, 0, 0))
            else:
                mt = _EG_MTYPE_TO_ID[mv.move_type]
                mv_v = 99 if mt == 14 else (mv.main_val - 3)
                cand_meta.append((mt, mv_v, mv.length, len(mv.cards), _eg_cards_to_bits(mv.cards)))

        wins = [0] * len(cand_indices)
        done = [0] * len(cand_indices)
        deadline = time.perf_counter() + budget_ms / 1000.0
        rng = random.Random(hash(tuple(hand)) ^ total_cards)
        completed = 0
        hits_before = solver.hits
        misses_before = solver.misses
        nxt_p = (my_idx + 1) % 3

        for s_i in range(num_samples):
            if time.perf_counter() > deadline:
                break
            use_prior = (s_i < int(num_samples * 0.65))
            hands = self._sample_three_hands(
                hand, role, outside_cards, left_n, right_n,
                rem_landlord_bottom, rng, pass_constraints if use_prior else None,
                use_role_prior=use_prior,
            )
            if hands is None:
                return None

            b0 = _eg_cards_to_bits(hands[0])
            b1 = _eg_cards_to_bits(hands[1])
            b2 = _eg_cards_to_bits(hands[2])
            n0, n1, n2 = len(hands[0]), len(hands[1]), len(hands[2])

            s_wins = [False] * len(cand_indices)
            ok = True
            for ci, (mt, mv_v, ml, nc, mb) in enumerate(cand_meta):
                if time.perf_counter() > deadline:
                    ok = False
                    break
                if mt == 0:
                    v, _ = solver.solve(b0, b1, b2, n0, n1, n2, nxt_p, last_p_init, er_t0, er_v0, er_l0, deadline, node_limit=80000)
                else:
                    if my_idx == 0:
                        if n0 == nc:
                            v = 1
                        else:
                            v, _ = solver.solve(b0 - mb, b1, b2, n0 - nc, n1, n2, 1, 0, mt, mv_v, ml, deadline, node_limit=80000)
                    elif my_idx == 1:
                        if n1 == nc:
                            v = -1
                        else:
                            v, _ = solver.solve(b0, b1 - mb, b2, n0, n1 - nc, n2, 2, 1, mt, mv_v, ml, deadline, node_limit=80000)
                    else:
                        if n2 == nc:
                            v = -1
                        else:
                            v, _ = solver.solve(b0, b1, b2 - mb, n0, n1, n2 - nc, 0, 2, mt, mv_v, ml, deadline, node_limit=80000)
                if v is None:
                    ok = False
                    break
                s_wins[ci] = (v > 0) if is_ll else (v < 0)
            if ok:
                for ci in range(len(cand_indices)):
                    done[ci] += 1
                    if s_wins[ci]:
                        wins[ci] += 1
                completed += 1

        min_need = 1 if exact_known else 3
        if completed < min_need:
            return None

        dh = solver.hits - hits_before
        dm = solver.misses - misses_before
        tt_pct = int(round(dh / float(max(1, dh + dm)) * 100.0))
        tt_tag = f"·TT{tt_pct}%" if (dh + dm) >= 200 else ""

        idx_map = {orig_i: ci for ci, orig_i in enumerate(cand_indices)}
        re_scored = []
        for orig_i, (mv, wp, reason) in enumerate(ranked):
            ci = idx_map.get(orig_i)
            if ci is None or done[ci] < min_need:
                re_scored.append((wp - 0.5, mv, wp, reason))
            else:
                er = wins[ci] / float(done[ci])
                # 非明牌时取消 24 局一票否决（野排队友非完美 Alpha-Beta 配合），仅真明牌允许 99.8% 强锁
                if exact_known:
                    guar = (er >= 0.999)
                else:
                    guar = False
                if is_ll or exact_known:
                    w_er = 0.65 if done[ci] >= 24 else min(0.65, 0.30 + 0.015 * done[ci])
                else:
                    w_er = 0.45 if done[ci] >= 24 else min(0.45, 0.25 + 0.010 * done[ci])
                b_wp = (0.998 if exact_known else 0.992) if guar else max(0.01, min(0.99, w_er * er + (1.0 - w_er) * wp))
                s_key = (20.0 + wp) if guar else (b_wp * 10.0)
                tag = ("残局明牌精算必胜" if exact_known else f"残局精算必胜({done[ci]}局{tt_tag})") if guar else f"残局精算{er*100:.0f}%({done[ci]}局{tt_tag})"
                re_scored.append((s_key, mv, b_wp, f"{tag} | {reason}"))
        re_scored.sort(key=lambda x: x[0], reverse=True)
        return [(mv, wp, rsn) for (_, mv, wp, rsn) in re_scored]

    def _eval_greedy_one(
        self,
        role: str,
        hand: Sequence[str],
        rival: Optional[Move],
        outside_cards: Dict[str, int],
        aligned_15_actions: Sequence[Tuple[str, ...]],
        cur_left_cards: Sequence[str],
        cur_right_cards: Sequence[str],
        left_played_all: Sequence[str],
        right_played_all: Sequence[str],
        left_n: int,
        right_n: int,
        bomb_num: int,
    ) -> Optional[Tuple[Move, float]]:
        recs = self.evaluate_moves(
            hand=hand, rival=rival, role=role, outside_cards=outside_cards,
            aligned_15_actions=aligned_15_actions, cur_left_cards=cur_left_cards,
            cur_right_cards=cur_right_cards, left_played_all=left_played_all,
            right_played_all=right_played_all, left_left_n=left_n, right_left_n=right_n,
            bomb_num=bomb_num, enable_search=False,
        )
        if not recs:
            return None
        return recs[0][0], recs[0][1]

    def _eval_greedy_batch(
        self,
        role: str,
        states: List[Dict],
    ) -> List[Optional[Tuple[Move, float]]]:
        """
        将同一角色的多个模拟状态拼成一个大 Batch 一次性喂给 PyTorch 推理，
        将 16 组样本的数十次小推理合并为 1 次前向传播，耗时降低 5~10 倍。
        """
        if not states or not self.available or role not in self.models:
            return [None] * len(states)
        is_adp = getattr(self, "adp_mode", False)
        x_rows: List[np.ndarray] = []
        z_rows: List[np.ndarray] = []
        slices: List[Tuple[int, int, List[Move]]] = []
        results: List[Optional[Tuple[Move, float]]] = [None] * len(states)

        for idx, st in enumerate(states):
            hand = st["hand"]
            rival = st["rival"]
            legal = generate_legal_moves(hand, rival)
            if not legal:
                results[idx] = (Move("pass", (), 0, 0), 0.5)
                continue
            hand_len = len(hand)
            win_mv = next((m for m in legal if m.move_type != "pass" and len(m.cards) == hand_len), None)
            if win_mv is not None:
                results[idx] = (win_mv, 1.0)
                continue

            my_hand_vec = self._cards_to_onehot(hand)
            other_vec = self._counts_to_onehot(st["outside"])
            last_act_vec = self._cards_to_onehot(rival.cards if (rival and rival.move_type != "pass") else ())
            bomb_vec = np.zeros(15, dtype=np.float32)
            bomb_vec[min(max(st["bomb_num"], 0), 14)] = 1.0

            recent = list(st["aligned15"][-15:])
            pad = 15 - len(recent)
            seq_vecs = [np.zeros(54, dtype=np.float32) for _ in range(pad)] + [self._cards_to_onehot(c) for c in recent]
            z_single = np.concatenate(seq_vecs, axis=0).reshape(5, 162)

            if role == "landlord":
                prefix = np.concatenate([
                    my_hand_vec, other_vec, last_act_vec,
                    self._cards_to_onehot(st["left_played_all"]),
                    self._cards_to_onehot(st["right_played_all"]),
                    self._num_cards_onehot(st["left_n"], 17),
                    self._num_cards_onehot(st["right_n"], 17),
                    bomb_vec,
                ])
            else:
                if role == "landlord_down":
                    ll_p, tm_p = self._cards_to_onehot(st["left_played_all"]), self._cards_to_onehot(st["right_played_all"])
                    ll_n, tm_n = st["left_n"], st["right_n"]
                    last_ll, last_tm = st["cur_left"], st["cur_right"]
                else:
                    ll_p, tm_p = self._cards_to_onehot(st["right_played_all"]), self._cards_to_onehot(st["left_played_all"])
                    ll_n, tm_n = st["right_n"], st["left_n"]
                    last_ll, last_tm = st["cur_right"], st["cur_left"]
                prefix = np.concatenate([
                    my_hand_vec, other_vec, ll_p, tm_p, last_act_vec,
                    self._cards_to_onehot(last_ll), self._cards_to_onehot(last_tm),
                    self._num_cards_onehot(ll_n, 20), self._num_cards_onehot(tm_n, 17),
                    bomb_vec,
                ])

            start = len(x_rows)
            for mv in legal:
                x_rows.append(np.concatenate([prefix, self._cards_to_onehot(mv.cards)]))
                z_rows.append(z_single)
            slices.append((idx, start, legal))

        if x_rows:
            x_batch = np.stack(x_rows, axis=0).astype(np.float32)
            z_batch = np.stack(z_rows, axis=0).astype(np.float32)
            net = self.models[role]
            q_parts: List[np.ndarray] = []
            chunk_sz = 2048
            with self.torch.no_grad():
                for c0 in range(0, len(x_batch), chunk_sz):
                    zb_t = self.torch.from_numpy(z_batch[c0 : c0 + chunk_sz]).to(self.device)
                    xb_t = self.torch.from_numpy(x_batch[c0 : c0 + chunk_sz]).to(self.device)
                    q_parts.append(np.atleast_1d(net(zb_t, xb_t).squeeze(-1).cpu().numpy()))
            q_arr = np.concatenate(q_parts, axis=0)
            p_wp_arr = np.clip((np.tanh(q_arr / 1.5) + 1.0) / 2.0, 0.01, 0.995) if is_adp else np.clip((q_arr + 1.0) / 2.0, 0.01, 0.995)

            # GPU 模式下同步调用 ResNet 做 20:80 双模型深瞻估值，大幅提升模拟对手与叶节点精度
            use_res_batch = (self.device.type == "cuda" and role in self.resnet_models and all("seq32" in states[i] for i, _, _ in slices))
            if use_res_batch:
                z_res_list: List[np.ndarray] = []
                x_s = np.array(
                    [1.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 5.0, -4.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
                    if role == "landlord"
                    else [1.0, 0.2, 1.0, 1.0, 3.5, 1.0, 1.0, 5.0, 4.0, 1.035, 1.0, 0.15, 1.0, 2.5, 1.2],
                    dtype=np.float32,
                )
                for idx, _start, legal in slices:
                    st = states[idx]
                    h_len = len(st["hand"])
                    ln, rn = st["left_n"], st["right_n"]
                    ll_n_r = h_len if role == "landlord" else (ln if role == "landlord_down" else rn)
                    up_n_r = h_len if role == "landlord_up" else (ln if role == "landlord" else rn)
                    dn_n_r = h_len if role == "landlord_down" else (rn if role == "landlord" else ln)
                    num_left_54 = np.concatenate([
                        self._num_cards_onehot(ll_n_r, 20),
                        self._num_cards_onehot(up_n_r, 17),
                        self._num_cards_onehot(dn_n_r, 17),
                    ])
                    my_p = st.get("my_played_all", ())
                    lp, rp = st["left_played_all"], st["right_played_all"]
                    static39 = np.zeros((39, 54), dtype=np.float32)
                    static39[0] = num_left_54
                    static39[1] = self._cards_to_onehot(st["hand"])
                    static39[2] = self._counts_to_onehot(st["outside"])
                    static39[3] = self._cards_to_onehot(st.get("bottom_cards", ()))
                    static39[4] = self._cards_to_onehot(my_p if role == "landlord" else (lp if role == "landlord_down" else rp))
                    static39[5] = self._cards_to_onehot(my_p if role == "landlord_up" else (lp if role == "landlord" else rp))
                    static39[6] = self._cards_to_onehot(my_p if role == "landlord_down" else (rp if role == "landlord" else lp))
                    seq_tail = list(reversed(st["seq32"][-32:]))
                    pad32 = 32 - len(seq_tail)
                    if pad32 > 0:
                        static39[7 : 7 + pad32] = -1.0
                    for idx_s, act_s in enumerate(seq_tail):
                        static39[7 + pad32 + idx_s] = self._cards_to_onehot(act_s)
                    for mv in legal:
                        z_one = np.empty((40, 54), dtype=np.float32)
                        z_one[0] = self._cards_to_onehot(mv.cards)
                        z_one[1:] = static39
                        z_res_list.append(z_one)

                z_res_all = np.stack(z_res_list, axis=0)
                rnet = self.resnet_models[role]
                qr_parts: List[np.ndarray] = []
                with self.torch.no_grad():
                    for c0 in range(0, len(z_res_all), chunk_sz):
                        zr_t = self.torch.from_numpy(z_res_all[c0 : c0 + chunk_sz]).to(self.device)
                        xr_t = self.torch.from_numpy(np.repeat(x_s[None, :], len(zr_t), axis=0)).to(self.device)
                        qr_parts.append(np.atleast_1d(rnet(zr_t, xr_t).squeeze(-1).cpu().numpy()))
                qr_arr = np.concatenate(qr_parts, axis=0)
                p_res_arr = np.clip((np.tanh(qr_arr / 1.5) + 1.0) / 2.0, 0.01, 0.995)
                score_arr = 0.20 * p_wp_arr + 0.80 * p_res_arr
            else:
                score_arr = p_wp_arr

            for idx, start, legal in slices:
                sub_s = score_arr[start : start + len(legal)]
                best_i = int(np.argmax(sub_s))
                results[idx] = (legal[best_i], float(sub_s[best_i]))
        return results

    def _enhance_with_2ply_lookahead(
        self,
        ranked: List[Tuple[Move, float, str]],
        hand: Sequence[str],
        rival: Optional[Move],
        role: str,
        outside_cards: Dict[str, int],
        aligned_15_actions: Sequence[Tuple[str, ...]],
        cur_left_cards: Sequence[str],
        cur_right_cards: Sequence[str],
        left_played_all: Sequence[str],
        right_played_all: Sequence[str],
        left_n: int,
        right_n: int,
        bomb_num: int,
        rem_landlord_bottom: Sequence[str],
        budget_ms: float = 850.0,
        pass_constraints: Optional[Dict[str, List[int]]] = None,
        my_played_all: Sequence[str] = (),
        bottom_cards: Sequence[str] = (),
        action_seq_32: Sequence[Tuple[str, ...]] = (),
    ) -> Optional[List[Tuple[Move, float, str]]]:
        """
        自适应批量并行深度前瞻（收益最优化设计，避免边际收益递减）：
          - 仅当手牌 <= 17 且前两名胜率差 <= 12% 时触发，最多细算前 4 个候选；
          - 中局 (手牌 11~17 张)：暗牌多，采用 16 组 Batch 并行 × 1 整轮 (2-Ply) 降方差；
          - 中后期 (手牌 <= 10 张)：明牌信息充分，自动升档为 16 组 Batch 并行 × 2 整轮 (4-Ply) 深度争夺牌权。
        """
        is_gpu = (getattr(self, "device", None) is not None and self.device.type == "cuda")
        gap_lim = 0.14 if is_gpu else 0.12
        if len(hand) > 17 or len(ranked) < 2 or (ranked[0][1] - ranked[1][1]) > gap_lim:
            return None
        top_wp = ranked[0][1]
        gap12 = top_wp - ranked[1][1]
        min_opp_n = min(left_n, right_n)
        max_cands = 5 if is_gpu else 4
        cand_count = max(2, sum(1 for _, wp, _ in ranked[:max_cands] if (top_wp - wp) <= gap_lim))
        num_rounds = 2 if len(hand) <= (12 if is_gpu else 10) else 1
        if is_gpu:
            # 三档动态算力分配：生死焦灼手拉满 48 组降方差，顺风/明朗手降到 16 组提速，其余维持 32 组零回归
            if min_opp_n <= 5 or (0.32 <= top_wp <= 0.68 and gap12 <= 0.04):
                num_samples = 48
                budget_ms = max(budget_ms, 950.0)
            elif (top_wp >= 0.78 or top_wp <= 0.22) and gap12 >= 0.05 and min_opp_n > 6:
                num_samples = 16
            else:
                num_samples = 32
        else:
            num_samples = 16

        idx_to_role = {0: "landlord", 1: "landlord_down", 2: "landlord_up"}
        my_idx = {"landlord": 0, "landlord_down": 1, "landlord_up": 2}[role]
        p1_idx, p2_idx = (my_idx + 1) % 3, (my_idx + 2) % 3
        p1_role, p2_role = idx_to_role[p1_idx], idx_to_role[p2_idx]
        eff_rival = None if (rival is None or rival.move_type == "pass") else rival
        last_p_init = my_idx if eff_rival is None else (p2_idx if cur_left_cards else (p1_idx if cur_right_cards else p2_idx))

        deadline = time.perf_counter() + budget_ms / 1000.0
        rng = random.Random(hash(tuple(hand)) ^ (left_n * 7 + right_n))

        # 一次性采样 16 组暗牌分布，构造成 (sample, cand) 轨迹列表进行整轮 Batch 并行推演
        trajs: List[Dict] = []
        for s_i in range(num_samples):
            use_prior = (s_i < int(num_samples * 0.65))
            hands = self._sample_three_hands(hand, role, outside_cards, left_n, right_n, rem_landlord_bottom, rng, pass_constraints if use_prior else None, use_role_prior=use_prior)
            if hands is None:
                return None
            h1_base, h2_base = hands[p1_idx], hands[p2_idx]
            for ci in range(cand_count):
                cand = ranked[ci][0]
                my_next = list(hand) if cand.move_type == "pass" else _remove_cards(hand, cand.cards)
                trajs.append({
                    "ci": ci,
                    "my_h": my_next,
                    "h1": list(h1_base),
                    "h2": list(h2_base),
                    "lp_all": list(left_played_all),
                    "rp_all": list(right_played_all),
                    "mp_all": list(my_played_all) + (list(cand.cards) if cand.move_type != "pass" else []),
                    "cur_l": tuple(cur_left_cards),
                    "cur_r": tuple(cur_right_cards),
                    "last_act_my": tuple(cand.cards),
                    "aligned": list(aligned_15_actions[-14:]) + [tuple(cand.cards)],
                    "seq32": list(action_seq_32[-31:]) + [tuple(cand.cards)],
                    "last_p": last_p_init if cand.move_type == "pass" else my_idx,
                    "last_mv": eff_rival if cand.move_type == "pass" else cand,
                    "bomb": bomb_num + (1 if cand.move_type in ("bomb", "rocket") else 0),
                    "done": False,
                    "score": 0.5,
                })

        completed_rounds = 0
        for r_idx in range(num_rounds):
            if time.perf_counter() > deadline:
                break

            # Step 1: 右家 p1 批量应手
            active = [t for t in trajs if not t["done"]]
            if active:
                p1_states = [{
                    "hand": t["h1"],
                    "rival": None if t["last_p"] == p1_idx else t["last_mv"],
                    "outside": dict(collections.Counter(t["my_h"] + t["h2"])),
                    "aligned15": t["aligned"],
                    "cur_left": t["last_act_my"],
                    "cur_right": t["cur_l"],
                    "left_played_all": t["mp_all"],
                    "right_played_all": t["lp_all"],
                    "left_n": len(t["my_h"]),
                    "right_n": len(t["h2"]),
                    "bomb_num": t["bomb"],
                    "my_played_all": t["rp_all"],
                    "bottom_cards": bottom_cards,
                    "seq32": t["seq32"],
                } for t in active]
                p1_res = self._eval_greedy_batch(p1_role, p1_states)
                for t, res in zip(active, p1_res):
                    if res is None:
                        t["done"] = True
                        continue
                    m1 = res[0]
                    t["m1_cards"] = tuple(m1.cards)
                    if m1.move_type != "pass":
                        t["h1"] = _remove_cards(t["h1"], m1.cards)
                        t["rp_all"] = t["rp_all"] + list(m1.cards)
                        t["last_p"], t["last_mv"] = p1_idx, m1
                        if m1.move_type in ("bomb", "rocket"):
                            t["bomb"] += 1
                    t["aligned"] = t["aligned"][-14:] + [tuple(m1.cards)]
                    t["seq32"] = t["seq32"][-31:] + [tuple(m1.cards)]
                    if not t["h1"]:
                        t["done"] = True
                        t["score"] = 0.99 if (my_idx != 0 and p1_idx != 0) else 0.01

            if time.perf_counter() > deadline:
                break

            # Step 2: 左家 p2 批量应手
            active = [t for t in trajs if not t["done"]]
            if active:
                p2_states = [{
                    "hand": t["h2"],
                    "rival": None if t["last_p"] == p2_idx else t["last_mv"],
                    "outside": dict(collections.Counter(t["my_h"] + t["h1"])),
                    "aligned15": t["aligned"],
                    "cur_left": t["m1_cards"],
                    "cur_right": t["last_act_my"],
                    "left_played_all": t["rp_all"],
                    "right_played_all": t["mp_all"],
                    "left_n": len(t["h1"]),
                    "right_n": len(t["my_h"]),
                    "bomb_num": t["bomb"],
                    "my_played_all": t["lp_all"],
                    "bottom_cards": bottom_cards,
                    "seq32": t["seq32"],
                } for t in active]
                p2_res = self._eval_greedy_batch(p2_role, p2_states)
                for t, res in zip(active, p2_res):
                    if res is None:
                        t["done"] = True
                        continue
                    m2 = res[0]
                    t["m2_cards"] = tuple(m2.cards)
                    if m2.move_type != "pass":
                        t["h2"] = _remove_cards(t["h2"], m2.cards)
                        t["lp_all"] = t["lp_all"] + list(m2.cards)
                        t["last_p"], t["last_mv"] = p2_idx, m2
                        if m2.move_type in ("bomb", "rocket"):
                            t["bomb"] += 1
                    t["aligned"] = t["aligned"][-14:] + [tuple(m2.cards)]
                    t["seq32"] = t["seq32"][-31:] + [tuple(m2.cards)]
                    if not t["h2"]:
                        t["done"] = True
                        t["score"] = 0.99 if (my_idx != 0 and p2_idx != 0) else 0.01

            if time.perf_counter() > deadline:
                break

            # Step 3: 回到我方批量评估（若还有下一轮则顺便走出最优应手继续推演）
            active = [t for t in trajs if not t["done"]]
            if active:
                my_states = [{
                    "hand": t["my_h"],
                    "rival": None if t["last_p"] == my_idx else t["last_mv"],
                    "outside": dict(collections.Counter(t["h1"] + t["h2"])),
                    "aligned15": t["aligned"],
                    "cur_left": t["m2_cards"],
                    "cur_right": t["m1_cards"],
                    "left_played_all": t["lp_all"],
                    "right_played_all": t["rp_all"],
                    "left_n": len(t["h2"]),
                    "right_n": len(t["h1"]),
                    "bomb_num": t["bomb"],
                    "my_played_all": t["mp_all"],
                    "bottom_cards": bottom_cards,
                    "seq32": t["seq32"],
                } for t in active]
                my_res = self._eval_greedy_batch(role, my_states)
                for t, res in zip(active, my_res):
                    if res is None:
                        t["done"] = True
                        continue
                    mm, wp_m = res
                    t["score"] = wp_m
                    if r_idx < num_rounds - 1:
                        t["cur_l"] = t["m2_cards"]
                        t["last_act_my"] = tuple(mm.cards)
                        if mm.move_type != "pass":
                            t["my_h"] = _remove_cards(t["my_h"], mm.cards)
                            t["mp_all"] = t["mp_all"] + list(mm.cards)
                            t["last_p"], t["last_mv"] = my_idx, mm
                            if mm.move_type in ("bomb", "rocket"):
                                t["bomb"] += 1
                        t["aligned"] = t["aligned"][-14:] + [tuple(mm.cards)]
                        t["seq32"] = t["seq32"][-31:] + [tuple(mm.cards)]
                        if not t["my_h"]:
                            t["done"] = True
                            t["score"] = 0.995
            completed_rounds += 1

        if completed_rounds == 0:
            return None

        sum_scores = [0.0] * cand_count
        cnt_scores = [0] * cand_count
        for t in trajs:
            ci = t["ci"]
            sum_scores[ci] += t["score"]
            cnt_scores[ci] += 1
        if min(cnt_scores) == 0:
            return None

        # 明牌越多（外面余牌 <= 18）越信任深度前瞻，中局平衡神经网络先验与前瞻结果
        w_la = 0.65 if sum(outside_cards.values()) <= 18 else 0.55
        ply_tag = (f"GPU·{completed_rounds * 2}步双模深瞻" if (is_gpu and len(self.resnet_models) == 3) else (f"{completed_rounds * 2}步深瞻" if completed_rounds >= 2 else "批量前瞻"))
        top_reranked = []
        for ci in range(cand_count):
            mv, wp, rsn = ranked[ci]
            la_wp = sum_scores[ci] / float(cnt_scores[ci])
            blended = max(0.01, min(0.995, w_la * la_wp + (1.0 - w_la) * wp))
            top_reranked.append((mv, blended, f"{ply_tag}({num_samples}组){la_wp*100:.0f}% | {rsn}"))
        top_reranked.sort(key=lambda x: x[1], reverse=True)
        return top_reranked + ranked[cand_count:]

    def evaluate_bid_mc(
        self,
        hand_17: Sequence[str],
        num_samples: int = 50,
        call_thresh: Optional[float] = None,
        grab_thresh: Optional[float] = None,
        is_grab: bool = False,
    ) -> Optional[Tuple[str, float, str]]:
        """
        优先调用独立叫地主神经网络 (bid_sl.onnx / bid_weights_new.pkl, <2ms)；
        缺失时自动回退 DouZero-WP 地主模型 50 组底牌蒙特卡洛抽样评估。
        """
        valid = [c for c in hand_17 if c in DOUZERO_COL_INDEX]
        if len(valid) < 10:
            return None

        if self.bid_sl_ort is not None or self.bid_sl_cv2 is not None:
            cnt = collections.Counter(valid)
            x60 = np.zeros((1, 60), dtype=np.float32)
            for col, r in enumerate(RANK_ORDER):
                c = min(4, cnt.get(r, 0))
                for row in range(c):
                    x60[0, row * 15 + col] = 1.0
            if self.bid_sl_ort is not None:
                score = float(self.bid_sl_ort.run(None, {"x": x60})[0][0][0])
            else:
                self.bid_sl_cv2.setInput(x60)
                score = float(self.bid_sl_cv2.forward().reshape(-1)[0])
            is_adp = getattr(self, "adp_mode", False)
            ct = (0.16 if is_adp else 0.0) if call_thresh is None else call_thresh
            gt = (0.26 if is_adp else 0.00) if grab_thresh is None else grab_thresh
            wp = max(0.05, min(0.98, (math.tanh(score * 2.5) + 1.0) / 2.0))
            act = ("抢地主" if score > gt else "不抢") if is_grab else ("叫地主" if score > ct else "不叫")
            th_used = gt if is_grab else ct
            return act, wp, f"叫地主AI({'ADP' if is_adp else 'WP'}) 评分 {score:+.3f} (阈值 {th_used:+.2f})"

        if not self.available or "landlord" not in self.models:
            return None

        # 构造外面剩余的 37 张牌池
        full_cnt = collections.Counter(GameStateTracker.FULL_DECK)
        full_cnt.subtract(collections.Counter(valid))
        pool: List[str] = []
        for r, c in full_cnt.items():
            if c > 0:
                pool.extend([r] * c)
        if len(pool) < 3:
            return None

        heur = HeuristicWinRateEngine()
        up_left_vec = self._num_cards_onehot(17, 17)
        down_left_vec = self._num_cards_onehot(17, 17)
        zero_54 = np.zeros(54, dtype=np.float32)
        bomb_vec = np.zeros(15, dtype=np.float32)
        bomb_vec[0] = 1.0

        x_rows: List[np.ndarray] = []
        sample_slices: List[Tuple[int, int]] = []

        for _ in range(num_samples):
            bottom_3 = random.sample(pool, 3)
            h20 = valid + bottom_3
            # 计算外面 34 张农民总牌
            out_cnt = collections.Counter(pool)
            for b in bottom_3:
                out_cnt[b] -= 1

            # 预筛前 16 个较优开局动作以控制单次 CPU 批量推理耗时在 100ms 内
            cand_ranked = heur.evaluate_moves(h20, None, role="landlord")[:16]
            if not cand_ranked:
                continue
            my_hand_vec = self._cards_to_onehot(h20)
            other_vec = self._counts_to_onehot(dict(out_cnt))
            prefix = np.concatenate([my_hand_vec, other_vec, zero_54, zero_54, zero_54, up_left_vec, down_left_vec, bomb_vec])

            start_idx = len(x_rows)
            for mv, _, _ in cand_ranked:
                x_rows.append(np.concatenate([prefix, self._cards_to_onehot(mv.cards)]))
            sample_slices.append((start_idx, len(x_rows)))

        if not x_rows:
            return None

        x_batch = np.stack(x_rows, axis=0).astype(np.float32)
        z_batch = np.zeros((len(x_rows), 5, 162), dtype=np.float32)
        net = self.models["landlord"]
        with self.torch.no_grad():
            q_vals = net(self.torch.from_numpy(z_batch).to(self.device), self.torch.from_numpy(x_batch).to(self.device)).squeeze(-1).cpu().numpy()
        q_arr = np.atleast_1d(q_vals)

        sample_wps: List[float] = []
        for s, e in sample_slices:
            best_q = float(q_arr[s:e].max())
            wp = max(0.01, min(0.99, (best_q + 1.0) / 2.0))
            sample_wps.append(wp)

        mean_wp = float(np.mean(sample_wps))
        if is_grab:
            action = "抢地主" if mean_wp >= 0.70 else "不抢"
        else:
            action = "叫地主" if mean_wp >= 0.63 else "不叫"
        return action, mean_wp, f"DouZero-WP {len(sample_wps)}组随机底牌模拟均胜率 {mean_wp*100:.1f}%"

    def evaluate_double_nn(
        self,
        hand: Sequence[str],
        role: str,
        outside_cards: Dict[str, int],
        landlord_bottom_cards: Optional[Sequence[str]] = None,
    ) -> Optional[Tuple[str, float, str]]:
        """
        用已加载的 DouZero-WP 模型直接评估「加倍 / 不加倍」：
        地主直接评估 20 张精确起手胜率；农民评估 17 张起手胜率并结合地主底牌大牌风险校正。
        """
        if not self.available or role not in self.models:
            return None
        valid = [c for c in hand if c in DOUZERO_COL_INDEX]
        if len(valid) < 15:
            return None

        ranked = self.evaluate_moves(
            hand=valid,
            rival=None,
            role=role,
            outside_cards=outside_cards,
            aligned_15_actions=[],
            cur_left_cards=[],
            cur_right_cards=[],
            left_played_all=[],
            right_played_all=[],
            left_left_n=20 if role == "landlord_down" else 17,
            right_left_n=20 if role == "landlord_up" else 17,
            bomb_num=0,
            bottom_cards=landlord_bottom_cards or (),
            enable_search=False,
            is_open=True,
        )
        if not ranked:
            return None
        top_wp = ranked[0][1]
        ll_danger = 0
        if role != "landlord" and landlord_bottom_cards:
            ll_danger = sum(1 for c in landlord_bottom_cards if c in ("BJ", "SJ", "2"))
        adj_wp = max(0.05, min(0.99, top_wp - 0.06 * ll_danger))

        # 结合起手牌型结构与硬控力严选「几乎必胜局」（非必须一手走完，但需高胜率 + 少手数 + 控牌/炸弹）
        cnt_v = collections.Counter(RANK_TO_VAL[c] for c in valid if c in RANK_TO_VAL)
        min_hands, _ = _estimate_hand_structure(cnt_v)
        has_rocket = (cnt_v.get(16, 0) >= 1 and cnt_v.get(17, 0) >= 1)
        bomb_cnt = sum(1 for v in range(3, 16) if cnt_v.get(v, 0) == 4)
        big_ctrl = cnt_v.get(15, 0) + cnt_v.get(16, 0) + cnt_v.get(17, 0)
        has_strong_ctrl = has_rocket or bomb_cnt >= 1 or big_ctrl >= 3

        if role == "landlord":
            should_double = (
                (adj_wp >= 0.84 and min_hands <= 7 and has_strong_ctrl)
                or (adj_wp >= 0.90 and min_hands <= 8)
            )
        else:
            # 农民防地主底牌翻大牌与队友不确定性，门槛更严：地主底牌无 2/王 + 高胜率 + 紧凑手数 + 硬控力
            should_double = (
                (ll_danger == 0 and adj_wp >= 0.86 and min_hands <= 6 and has_strong_ctrl)
                or (ll_danger == 0 and adj_wp >= 0.91 and min_hands <= 7)
            )

        action = "加倍" if should_double else "不加倍"
        extra = f"，地主底牌含{ll_danger}张大牌" if ll_danger > 0 else ""
        ctrl_s = f"{min_hands}手/控牌{big_ctrl}" + (f"/炸{bomb_cnt}" if bomb_cnt else "") + ("/王炸" if has_rocket else "")
        return action, adj_wp, f"严选加倍评估 {top_wp*100:.1f}% ({ctrl_s}{extra})"


# =============================================================================
# 7. 自动出牌主控循环
# =============================================================================

class YoloAutoLabeler:
    """自动伪标注采集器：对通过物理校验的干净帧自动输出标准 YOLO (15类点数) 训练图与标签，异常帧自动归档到 hard_cases/。"""

    CLASS_NAMES = list(RANK_ORDER)  # 0=3 .. 12=2, 13=SJ, 14=BJ
    CLASS_TO_ID = {r: i for i, r in enumerate(CLASS_NAMES)}

    def __init__(self, out_dir: str, max_images: int = 0, hard_only: bool = False):
        self.root = Path(out_dir)
        self.img_dir = self.root / "images" / "train"
        self.lbl_dir = self.root / "labels" / "train"
        self.val_dir = self.root / "images" / "val"
        self.hard_dir = self.root / "hard_cases"
        self.hard_only = bool(hard_only)
        self.hard_dir.mkdir(parents=True, exist_ok=True)
        if not self.hard_only:
            self.img_dir.mkdir(parents=True, exist_ok=True)
            self.lbl_dir.mkdir(parents=True, exist_ok=True)
        self.max_images = 0 if self.hard_only else max(0, int(max_images))
        self._last_hard_t = 0.0
        self._last_hard_reason = ""
        exts = {".jpg", ".jpeg", ".png"}
        ex_tr = sum(1 for f in self.img_dir.iterdir() if f.is_file() and f.suffix.lower() in exts) if self.img_dir.is_dir() else 0
        ex_va = sum(1 for f in self.val_dir.iterdir() if f.is_file() and f.suffix.lower() in exts) if self.val_dir.is_dir() else 0
        self.existing_clean = ex_tr + ex_va
        self._last_sig: Optional[Tuple] = None
        self.saved_clean = 0
        self.saved_hard = 0
        self._limit_notified = False
        if not self.hard_only:
            self._write_meta()

    @property
    def total_clean(self) -> int:
        return self.existing_clean + self.saved_clean

    def reached_limit(self) -> bool:
        return self.max_images > 0 and self.total_clean >= self.max_images

    def _write_meta(self) -> None:
        (self.root / "classes.txt").write_text("\n".join(self.CLASS_NAMES) + "\n", encoding="utf-8")
        yaml_txt = (
            f"path: {self.root.resolve().as_posix()}\n"
            "train: images/train\n"
            "val: images/val\n"
            f"nc: {len(self.CLASS_NAMES)}\n"
            f"names: {self.CLASS_NAMES}\n"
        )
        (self.root / "data.yaml").write_text(yaml_txt, encoding="utf-8")

    def dump_clean(
        self,
        img: np.ndarray,
        hand_cards: Sequence[DetectedCard],
        recognizer: "ScreenRecognizer",
        sig: Tuple,
    ) -> bool:
        if self.hard_only or self.reached_limit():
            return False
        if sig == self._last_sig:
            return False
        if not hand_cards or any(c.rank not in self.CLASS_TO_ID for c in hand_cards):
            return False
        h, w = img.shape[:2]
        lines: List[str] = []
        for c in hand_cards:
            x1, y1, x2, y2 = c.bbox
            cid = self.CLASS_TO_ID[c.rank]
            cx = ((x1 + x2) / 2.0) / w
            cy = ((y1 + y2) / 2.0) / h
            bw = max(1, x2 - x1) / float(w)
            bh = max(1, y2 - y1) / float(h)
            lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        # 顺带标注左右对手出牌区已高置信度识别的牌面框
        for roi in (LAYOUT.left_play_rank_roi, LAYOUT.right_play_rank_roi):
            blobs = recognizer.segment_rank_blobs(img, roi, merge_gap_ratio=0.0044, min_blob_width_ratio=0.005, max_merge_width_ratio=0.027)
            for x1, y1, x2, y2, patch in blobs:
                bgr_p = img[y1:y2, x1:x2]
                rank, sc = recognizer._match_patch(patch, bgr_p, min_score=0.52)
                if rank in self.CLASS_TO_ID and sc >= 0.52:
                    cid = self.CLASS_TO_ID[rank]
                    cx = ((x1 + x2) / 2.0) / w
                    cy = ((y1 + y2) / 2.0) / h
                    bw = max(1, x2 - x1) / float(w)
                    bh = max(1, y2 - y1) / float(h)
                    lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        stem = f"ddz_{time.strftime('%Y%m%d_%H%M%S')}_{self.saved_clean:04d}"
        ok, enc = cv2.imencode(".jpg", img)
        if not ok:
            print("[YOLO采集] 警告：图像编码失败，跳过本次保存。", file=sys.stderr)
            return False
        (self.img_dir / f"{stem}.jpg").write_bytes(enc.tobytes())
        (self.lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        self._last_sig = sig
        self.saved_clean += 1
        lim_str = f"/{self.max_images}" if self.max_images > 0 else ""
        print(f"  [YOLO采集] 已保存干净样本 #{self.total_clean}{lim_str} ({len(lines)}个框) -> {stem}.jpg")
        if self.reached_limit() and not self._limit_notified:
            self._limit_notified = True
            print(f"  [YOLO采集] 已达到采集上限 ({self.total_clean}/{self.max_images} 张)，本局打完后将自动停止续局！")
        return True

    def dump_hard(self, img: np.ndarray, reason: str) -> None:
        """保存原始抓图的首个异常帧。保存失败不得影响下一帧复检。"""
        now_t = time.perf_counter()
        if reason == self._last_hard_reason and now_t - self._last_hard_t < 3.0:
            return
        self._last_hard_t, self._last_hard_reason = now_t, reason
        try:
            count = sum(1 for p in self.hard_dir.glob("hard_*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
            if count >= 2000:
                if not getattr(self, "_hard_full_warned", False):
                    print("[警告] 疑难集已达 2000 张，暂停留图，不删除已有样本")
                    self._hard_full_warned = True
                return
            name = f"hard_{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns()}_{self.saved_hard:04d}.png"
            ok, data = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok:
                raise ValueError("PNG 编码失败")
            dest = self.hard_dir / name
            tmp = dest.with_suffix(".png.tmp")
            try:
                tmp.write_bytes(data.tobytes())
                _atomic_replace(tmp, dest)
            finally:
                tmp.unlink(missing_ok=True)
            self.saved_hard += 1
            print(f"[疑难集] 已保存异常原图 {img.shape[1]}×{img.shape[0]} ({reason}) -> {name}")
        except (OSError, ValueError, cv2.error) as exc:
            print(f"[警告] 疑难集留图失败，继续复检：{exc}", file=sys.stderr)


class HealthKickGuard:
    """
    王者荣耀健康系统「预警 -> 打完本局(+N把) -> 局间静候 15 分钟强退」状态机：
      - extra_games < 0 : 功能关闭，收到未强退预警弹窗后照常继续挂机；
      - extra_games >= 0: 点完预警「确定」且游戏未退出时激活，打完当前局并最多再开 N 把后，
                          停在结算页/大厅暂停匹配并挂起冻结看门狗，静候 15 分钟强退弹窗；
      - max_wait_sec    : 静候超时兜底（默认 30 分钟），防止系统未强退导致死等。
    """

    def __init__(self, extra_games: int = 0, max_wait_sec: float = 1800.0):
        self.extra_games: int = int(extra_games)
        self.max_wait_sec: float = float(max_wait_sec)
        self.active: bool = False
        self.extra_left: int = 0
        self.current_game_counted: bool = False
        self.parked_since: float = 0.0
        self.park_logged: bool = False

    def reset(self) -> None:
        self.active = False
        self.extra_left = 0
        self.current_game_counted = False
        self.parked_since = 0.0
        self.park_logged = False

    def update_config(self, extra_games: int) -> Optional[str]:
        new_v = int(extra_games)
        if new_v == self.extra_games:
            return None
        self.extra_games = new_v
        if new_v < 0 and self.active:
            self.reset()
            return "[健康预警解除] 已在控制面板关闭「预警后等强退」，立即恢复正常挂机。"
        return None

    def on_warning_not_kicked(self, in_game: bool) -> Optional[str]:
        if self.extra_games < 0:
            return None
        if not self.active:
            self.active = True
            self.extra_left = max(0, int(self.extra_games))
            self.current_game_counted = bool(in_game)
            self.parked_since = 0.0
            self.park_logged = False
            if self.extra_left == 0:
                return "[健康预警接管] 点「确定」后游戏未退出（预警提醒），将打完当前局后立刻停在局间静候 15 分钟强制下线！"
            return f"[健康预警接管] 点「确定」后游戏未退出（预警提醒），将打完当前局并再多打 {self.extra_left} 把后停在局间静候 15 分钟强制下线！"
        return None

    def on_game_ended(self) -> None:
        self.current_game_counted = False

    def on_game_started(self) -> Optional[str]:
        if self.active and (not self.current_game_counted):
            self.current_game_counted = True
            if self.extra_left > 0:
                self.extra_left -= 1
                return f"[健康预警倒计时] 已新开一局，本局结束后剩余可再开 {self.extra_left} 把（归零后将停在局间静候强退）"
        return None

    def is_parked(self) -> bool:
        return bool(self.active and self.extra_left <= 0 and self.parked_since > 0.0)

    def should_block_new_game(self, now_t: float) -> Tuple[bool, Optional[str]]:
        if not self.active:
            return False, None
        if self.extra_games < 0:
            self.reset()
            return False, "[健康预警解除] 已关闭预警待机，恢复正常匹配。"
        if self.extra_left > 0:
            return False, None
        if self.parked_since <= 0.0:
            self.parked_since = now_t
        if (now_t - self.parked_since) >= self.max_wait_sec:
            mins = int(self.max_wait_sec // 60)
            self.reset()
            return False, f"[健康预警超时解除] 局间静候 {mins} 分钟仍未触发强制下线，自动恢复正常挂机！"
        if not self.park_logged:
            self.park_logged = True
            mins = int(self.max_wait_sec // 60)
            return True, f"[健康预警待机] 已安全结束对局，暂停新开匹配，静候 15 分钟强制下线弹窗（冻结看门狗已自动挂起，最长等待 {mins} 分钟）..."
        return True, None

    def check_timeout(self, now_t: float) -> Optional[str]:
        if self.is_parked() and (now_t - self.parked_since) >= self.max_wait_sec:
            mins = int(self.max_wait_sec // 60)
            self.reset()
            return f"[健康预警超时解除] 局间静候 {mins} 分钟仍未触发强制下线，自动恢复正常挂机！"
        return None


class NavigationLog:
    """导航命令日志和异常现场。ADB 成功仅表示命令发出，页面是否变化由后续帧判断。"""

    def __init__(self, root: Path, adb: ADBController):
        self.directory = root / "logs"
        self.adb = adb
        self.after_id: Optional[str] = None
        self.last_click: Optional[Dict] = None
        self.failed_action = ""
        self.failures = 0

    def _write(self, **event) -> None:
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            with (self.directory / "navigation.jsonl").open("a", encoding="utf-8") as fp:
                event.update(version=APP_VERSION, timestamp=time.strftime("%Y-%m-%d %H:%M:%S"))
                fp.write(json.dumps(event, ensure_ascii=False) + "\n")
        except (OSError, TypeError, ValueError) as exc:
            print(f"[警告] 导航记录写入失败 {exc}", file=sys.stderr)

    def tap(self, action: str, x: float, y: float, desc: str, jitter: int = 3,
            roi: Optional[Tuple[float, float, float, float]] = None) -> bool:
        start = time.perf_counter()
        error = None
        self.adb.last_tap_pixel = None
        try:
            if roi is None:
                ok = bool(self.adb.tap_norm(x, y, jitter=jitter))
            else:
                ok = bool(self.adb.tap_roi_center(roi))
        except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
            ok = False
            error = type(exc).__name__
        elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
        if ok or action != self.failed_action:
            self.failures = 0
        if not ok:
            self.failed_action = action
            self.failures += 1
        pixel = self.adb.last_tap_pixel
        self.last_click = dict(action=action, target=[round(x, 5), round(y, 5)], pixel=pixel,
                               adb_ok=ok, time=time.strftime("%Y-%m-%d %H:%M:%S"))
        self._write(event="tap", **self.last_click, description=desc, elapsed_ms=elapsed_ms,
                    error=error, failures=self.failures)
        result = "已发送" if ok else f"失败，连续 {self.failures} 次"
        print(f"[{time.strftime('%H:%M:%S')}] [自动导航] {desc} | 目标=({x:.4f},{y:.4f}) "
              f"像素={pixel} ADB={result} 耗时={elapsed_ms:.1f}ms")
        return ok

    def incident(self, reason: str, frame: np.ndarray, source: str, *, follow_up: bool = True) -> None:
        ident = f"nav_{time.time_ns()}_{reason}"
        self.after_id = ident if follow_up else None
        self._save(ident, "before", frame, source)

    def follow_up(self, frame: np.ndarray, source: str) -> None:
        if self.after_id is not None:
            ident, self.after_id = self.after_id, None
            self._save(ident, "after", frame, source)

    def _save(self, ident: str, phase: str, frame: np.ndarray, source: str) -> None:
        info = dict(event="incident", incident=ident, phase=phase, source=source, last_click=self.last_click)
        try:
            # 只检测几何图形，不解码。疑似扫码页不写入长期留档。
            if ScreenRecognizer.looks_like_login_background(frame) or cv2.QRCodeDetector().detect(frame)[0]:
                self._write(**info, image=None, skipped="possible_login")
                print("[卡死现场] 疑似登录画面，已跳过截图")
                return
            folder = self.directory / "stalls"
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / f"{ident}_{phase}.jpg"
            ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                raise ValueError("JPEG 编码失败")
            target.write_bytes(data.tobytes())
            self._write(**info, image=f"stalls/{target.name}")
            print(f"[卡死现场] {target}")
            # 仅轮转本程序生成的截图，最多 60 张。
            saved = sorted(p for p in folder.glob("nav_" + "[0-9]" * 19 + "_*.jpg")
                           if p.name.endswith(("_before.jpg", "_after.jpg")))
            for old in saved[:-60]:
                old.unlink()
        except (OSError, ValueError, cv2.error) as exc:
            print(f"[警告] 卡死现场保存失败 {exc}", file=sys.stderr)
            self._write(**info, error=type(exc).__name__)


class AutoPlayBot:
    """整合 ADB 采集、画面识别、最高胜率推理与自动点击出牌。"""

    def __init__(
        self,
        adb: Optional[ADBController],
        recognizer: ScreenRecognizer,
        douzero_dir: Optional[str] = None,
        adp_mode: bool = False,
        dump_yolo_dir: Optional[str] = None,
        yolo_max: int = 0,
        hard_only: bool = False,
        auto_click: bool = False,
        window_capturer: Optional[WindowCapturer] = None,
        allow_bid: bool = True,
        allow_double: bool = True,
        auto_continue: bool = False,
        freeze_watchdog_sec: float = 180.0,
        rest_every_min: float = 0.0,
        rest_duration_min: float = 15.0,
        health_warn_extra_games: int = 0,
        bid_call_th: Optional[float] = None,
        bid_grab_th: Optional[float] = None,
        resnet_weight: float = 0.90,
    ):
        self.adb = adb
        self.window_capturer = window_capturer
        self.recognizer = recognizer
        self.auto_click = auto_click
        self.allow_bid = allow_bid
        self.allow_double = allow_double
        self.auto_continue = auto_continue
        self.freeze_watchdog_sec = max(0.0, float(freeze_watchdog_sec))
        self.rest_every_min = max(0.0, float(rest_every_min))
        self.rest_duration_min = max(1.0, float(rest_duration_min))
        self.health_warn_extra_games = int(health_warn_extra_games)
        self.bid_call_th: Optional[float] = float(bid_call_th) if bid_call_th is not None else None
        self.bid_grab_th: Optional[float] = float(bid_grab_th) if bid_grab_th is not None else None
        self.resnet_weight: float = max(0.0, min(1.0, float(resnet_weight)))
        self.tracker = GameStateTracker()
        self.last_outside: Dict[str, int] = {}
        self.last_counter_source: str = "自算"
        self.last_hand_error: Optional[str] = None
        self._final_deferred = False
        self._unresolved_counts = (None, None)
        self._post_raw: Optional[np.ndarray] = None
        self._post_scaled: Optional[np.ndarray] = None
        self.last_decision_ms: Dict[str, float] = {}
        self.last_bottom_cards: List[str] = []
        self.last_rival_source: str = ""
        self.heuristic_engine = HeuristicWinRateEngine()
        self.douzero_engine = DouZeroWPEngine(douzero_dir, adp_mode=adp_mode, resnet_weight=self.resnet_weight) if douzero_dir else None
        self.yolo_labeler = YoloAutoLabeler(dump_yolo_dir, max_images=yolo_max, hard_only=hard_only) if dump_yolo_dir else None

    @property
    def last_opp_counts(self) -> Tuple[int, int]:
        return self.tracker.decision_counts

    def decide_from_image(
        self,
        img: np.ndarray,
        manual_hand: Optional[List[str]] = None,
        manual_rival: Optional[List[str]] = None,
        locked_role: Optional[str] = None,
    ) -> Tuple[bool, List[DetectedCard], Optional[Move], List[Tuple[Move, float, str]]]:
        """对单帧画面执行完整识别与最高胜率决策。"""
        self.last_decision_ms = times = {}
        self.last_rival_source = ""
        self.last_counter_source = "本帧未读"
        self.last_outside = {}
        self.last_bottom_cards = []
        self._unresolved_counts = (None, None)
        visual_start = time.perf_counter()
        # 3K/2K 高分辨率画面先缩放至宽 1024 再做视觉识别（像素量减少约 9 倍，识别精度不变）
        if img.shape[1] > 1080:
            scale = 1024.0 / img.shape[1]
            img = cv2.resize(img, (1024, int(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        self.recognizer.clear_yolo_cache()

        can_play, can_pass = self.recognizer.is_my_turn(img)
        role = locked_role if locked_role in ("landlord", "landlord_up", "landlord_down") else self.recognizer.detect_role(img)

        detected_cards = self.recognizer.recognize_hand(img)
        top_counter = self.recognizer.recognize_top_counter(img)
        times["vision"] = (time.perf_counter() - visual_start) * 1000.0
        self.last_hand_error = None
        if manual_hand:
            # 命令行手工指定的离线测试牌不依赖截图的手牌和记牌器。
            hand_ranks = manual_hand
        else:
            hand_ranks = [c.rank for c in detected_cards]
            self.last_hand_error = self._check_current_hand(tuple(hand_ranks), top_counter)
            if self.last_hand_error:
                # 不让误识别覆盖上一手、消耗对家去重标志、修改计数或送进模型。
                return False, detected_cards, None, []

        # 无论是否轮到自己，都持续识别上家与下家出牌区并更新记牌器
        visual_start = time.perf_counter()
        left_cards = self.recognizer.recognize_played_area(img, LAYOUT.left_play_rank_roi)
        right_cards = self.recognizer.recognize_played_area(img, LAYOUT.right_play_rank_roi)
        times["vision"] += (time.perf_counter() - visual_start) * 1000.0

        rival_move: Optional[Move] = None
        rival_unresolved = False
        if manual_rival is not None:
            rival_move = classify_move(manual_rival)
        elif can_play and not can_pass and (left_cards or right_cards):
            # 自由领出须桌面已清空；即使按钮误判，仍不能对着对手的炸弹出单张。
            rival_unresolved = True
        elif can_pass:
            # 只要有「不出」按钮，或桌面上左右对手出牌区仍有牌，都强制按跟牌处理，绝不当成自由领出
            rival_raw = left_cards if left_cards else right_cards
            if rival_raw and all(c in RANK_TO_VAL for c in rival_raw):
                rival_move = classify_move(rival_raw)
            if rival_move is None or not all(self.tracker.valid_play(c) for c in (left_cards, right_cards)):
                rival_unresolved = True

        if rival_unresolved:
            # 仅供诊断，不能用失败帧推进记牌或改变上次可信张数。
            self._unresolved_counts = self.recognizer.recognize_opponent_card_counts(
                img, total_outside=sum(top_counter.values()) if top_counter is not None else None
            )
            if top_counter is not None:
                self.last_outside = top_counter
                self.last_counter_source = "顶部记牌器"
            raw_hint = f"左={left_cards} 右={right_cards}"
            ranked_moves = [(Move("pass", (), 0, 0), 0.5, f"跟牌状态但对手牌型未完整识别({raw_hint})，禁止乱出")]
            return can_play, detected_cards, Move("unknown", (), 0, 0), ranked_moves

        self.tracker.update(hand_ranks, left_cards, right_cards, new_turn=can_play)

        # 优先直读屏幕顶部官方记牌器，不可见时自动回退到自算记牌器
        if top_counter is not None:
            outside = top_counter
            self.last_counter_source = "顶部记牌器"
        else:
            outside = self.tracker.remaining_outside(hand_ranks)
            self.last_counter_source = "自算"
        self.last_outside = outside
        visual_start = time.perf_counter()
        self.last_bottom_cards = self.tracker.resolve_bottom(
            role, hand_ranks, self.recognizer.recognize_landlord_bottom_cards(img)
        )

        # 优先直读屏幕左右对手蓝框里的精确剩余张数（并结合顶部记牌器总数交叉校验），读不到时再回退估算
        total_out = sum(outside.values()) if top_counter is not None else None
        obs_l, obs_r = self.recognizer.recognize_opponent_card_counts(img, total_outside=total_out)
        times["vision"] += (time.perf_counter() - visual_start) * 1000.0
        left_init = 20 if role == "landlord_down" else 17
        right_init = 20 if role == "landlord_up" else 17
        left_left_n = obs_l if obs_l is not None else max(1, left_init - len(self.tracker.left_played_all))
        right_left_n = obs_r if obs_r is not None else max(1, right_init - len(self.tracker.right_played_all))
        if self.tracker.had_played_in_game:
            left_left_n, right_left_n = self._clamp_monotonic_opp_counts(
                left_left_n, right_left_n, self.last_opp_counts, total_out
            )
        self.tracker.decision_counts = (left_left_n, right_left_n)
        if top_counter is not None:
            _bf = self.tracker.reconcile_counter_delta(outside, left_left_n, right_left_n)
            if _bf is not None:
                _side_cn = "左家" if _bf[0] == "left" else "右家"
                print(f"[记牌器差值补录] 补回漏拍的{_side_cn}出牌：{''.join(_bf[1])}")

        right_cards, left_cards = self.tracker.round_actions(right_cards, left_cards)
        if manual_rival is None and can_pass and (left_cards or right_cards):
            rival_move = classify_move(left_cards or right_cards)

        # 判断当前要压的牌来自左家还是右家，以及对方的身份（方便终端核对是否误判）
        rival_from_left = bool(left_cards)
        rival_from_right = (not rival_from_left) and bool(right_cards)
        if rival_move is None or rival_move.move_type in ("pass", "unknown"):
            self.last_rival_source = ""
        elif rival_from_left:
            if role == "landlord":
                self.last_rival_source = "左家·农民上家"
            elif role == "landlord_down":
                self.last_rival_source = "左家·地主"
            else:
                self.last_rival_source = "左家·农民队友"
        elif rival_from_right:
            if role == "landlord":
                self.last_rival_source = "右家·农民下家"
            elif role == "landlord_up":
                self.last_rival_source = "右家·地主"
            else:
                self.last_rival_source = "右家·农民队友"
        else:
            self.last_rival_source = "手动指定"

        rival_is_teammate = (
            (role == "landlord_up" and rival_from_left)
            or (role == "landlord_down" and rival_from_right)
        )

        # 优先使用 DouZero-WP 深度学习胜率模型；未提供权重或未装 torch 时无缝回退内置启发式引擎
        ranked_moves = None
        if self.douzero_engine is not None and self.douzero_engine.available:
            ranked_moves = self.douzero_engine.evaluate_moves(
                hand=hand_ranks,
                rival=rival_move,
                role=role,
                outside_cards=outside,
                aligned_15_actions=self.tracker.build_aligned_15_actions(right_cards, left_cards),
                cur_left_cards=left_cards,
                cur_right_cards=right_cards,
                left_played_all=self.tracker.left_played_all,
                right_played_all=self.tracker.right_played_all,
                left_left_n=left_left_n,
                right_left_n=right_left_n,
                bomb_num=self.tracker.bomb_num,
                rem_landlord_bottom=self._calc_rem_landlord_bottom(role, outside, ll_left_n=(left_left_n if role == "landlord_down" else right_left_n)),
                pass_constraints=self.tracker.get_pass_constraints(role),
                my_played_all=self.tracker.my_played_all,
                bottom_cards=self.last_bottom_cards or list(self.tracker.landlord_bottom_cards),
                action_seq_32=self.tracker.build_resnet_actions(right_cards, left_cards, role),
                timings=times,
            )

        if ranked_moves is None:
            rival_cards_left = left_left_n if rival_from_left else right_left_n
            ranked_moves = self.heuristic_engine.evaluate_moves(
                hand_ranks,
                rival_move,
                role=role,
                rival_cards_left=rival_cards_left,
                outside_cards=outside,
                landlord_bottom_cards=self.last_bottom_cards,
                rival_is_teammate=rival_is_teammate,
            )
        return can_play, detected_cards, rival_move, ranked_moves

    @staticmethod
    def _calc_diff_tap_points(
        img: np.ndarray,
        detected_cards: List[DetectedCard],
        move_cards: Sequence[str],
    ) -> List[Tuple[float, float]]:
        """
        基于当前帧每张手牌自身的 YOLO/切块 bbox.y1 相对高度（75 分位未抬起基线 + 绝对高度兜底），
        精确计算当前画面与目标出牌的差量点击坐标：只点「漏抬的目标牌」或「误抬的非目标牌」。
        彻底弃用易被左侧已抬起大牌白顶横向串扰的固定 y 亮白条，避免密集手牌 2->4->6 雪球误点。
        """
        ch, cw = img.shape[:2]
        need_by_rank = collections.Counter(move_cards)
        by_rank: Dict[str, List[int]] = {}
        y1_norms: List[float] = []
        for idx, card in enumerate(detected_cards):
            by_rank.setdefault(card.rank, []).append(idx)
            if card.bbox and len(card.bbox) == 4 and ch > 0:
                y1_norms.append(float(card.bbox[1]) / float(ch))

        # 用 75 分位数作为未抬起基线（抗单张框抖动）；实测真机未抬起 y1≈0.715、抬起 y1≈0.687（抬升 dy≈0.027）
        # 若全员已抬起（如残局全选 y1 < 0.700）则回落到实测未抬起基线 0.715
        if len(y1_norms) >= 2:
            ys_sorted = sorted(y1_norms)
            y_down_norm = ys_sorted[min(len(ys_sorted) - 1, int(len(ys_sorted) * 0.75))]
            if y_down_norm < 0.700:
                y_down_norm = 0.715
        elif len(y1_norms) == 1:
            y_down_norm = 0.715
        else:
            y_down_norm = 0.715

        # 实测抬升量 dy≈0.027（13px@465p），取正中点 0.015（双边各留 ~6px 裕度，彻底避开 ±2px 抖动且 100% 命中真抬起）
        raised_y_thr = y_down_norm - 0.015

        def _white_ratio_strip(x_lo: int, x_hi: int) -> float:
            strip = img[int(ch * 0.672):int(ch * 0.696), max(0, x_lo):min(cw, x_hi)]
            if strip.size == 0:
                return 0.0
            sb, sg, sr = strip[:, :, 0].astype(np.int16), strip[:, :, 1].astype(np.int16), strip[:, :, 2].astype(np.int16)
            return float(((sr > 205) & (sg > 205) & (sb > 205) & ((np.maximum(np.maximum(sr, sg), sb) - np.minimum(np.minimum(sr, sg), sb)) < 22)).mean())

        fix_pts: List[Tuple[float, float]] = []
        for r, idxs in by_rank.items():
            need = need_by_rank.get(r, 0)
            raised_i, down_i = [], []
            for idx in idxs:
                card = detected_cards[idx]
                if card.bbox and len(card.bbox) == 4 and ch > 0:
                    is_raised = (float(card.bbox[1]) / float(ch)) <= raised_y_thr
                else:
                    cx_px = int(card.cx_norm * cw)
                    pw_c = _white_ratio_strip(cx_px - 4, cx_px + 5)
                    pw_r = _white_ratio_strip(cx_px + 4, cx_px + 16) if r in ("BJ", "SJ") else 0.0
                    is_raised = max(pw_c, pw_r) > 0.20
                if is_raised:
                    raised_i.append(idx)
                else:
                    down_i.append(idx)
            if len(raised_i) < need:
                for idx in down_i[:need - len(raised_i)]:
                    fix_pts.append((detected_cards[idx].cx_norm, LAYOUT.hand_tap_y))
            elif len(raised_i) > need:
                for idx in raised_i[-(len(raised_i) - need):]:
                    fix_pts.append((detected_cards[idx].cx_norm, LAYOUT.hand_tap_y))
        fix_pts.sort(key=lambda p: p[0])
        return fix_pts

    @staticmethod
    def _pick_play_button_center(img: Optional[np.ndarray], is_lead: bool) -> Tuple[float, float]:
        """优先按 is_lead 选择出牌键；若检测到另一位置的黄色出牌键更亮则自动纠偏，避免点偏到「推荐」。"""
        def _yr(roi: Tuple[float, float, float, float]) -> float:
            if img is None:
                return 0.0
            c, _, _ = _crop_norm(img, roi)
            if c.size == 0:
                return 0.0
            hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
            return float(np.count_nonzero(cv2.inRange(hsv, np.array([15, 95, 170]), np.array([36, 255, 255])))) / max(1, c.shape[0] * c.shape[1])

        play_roi = LAYOUT.btn_play_lead_roi if is_lead else LAYOUT.btn_play_roi
        if img is not None:
            y_lead = _yr(LAYOUT.btn_play_lead_roi)
            y_follow = _yr(LAYOUT.btn_play_roi)
            if is_lead and y_lead < 0.25 and y_follow > 0.40:
                play_roi = LAYOUT.btn_play_roi
            elif (not is_lead) and y_follow < 0.25 and y_lead > 0.40:
                play_roi = LAYOUT.btn_play_lead_roi
        return (play_roi[0] + play_roi[2]) / 2.0, (play_roi[1] + play_roi[3]) / 2.0

    def _verify_remaining(self, frame: np.ndarray, expected: Sequence[str]) -> bool:
        """最多复读两帧，容忍出牌动画。只复读，不补点。"""
        self._final_deferred = False
        target = collections.Counter(expected)
        for attempt in range(3):
            if attempt:
                time.sleep(0.20)
                frame = self._capture_after_tap()
            self.recognizer.clear_yolo_cache()
            if not target and self.recognizer.has_table_strip(frame) is False:
                # 无牌桌时不识别角色衣物，也不把空检测或胜负当成出牌回执。
                if attempt < 2:
                    continue
                self._final_deferred = True
                return False
            observed = tuple(c.rank for c in self.recognizer.recognize_hand(frame))
            if collections.Counter(observed) == target:
                return True
        reason = f"应剩[{' '.join(expected)}]，复检[{' '.join(observed)}]"
        if self.yolo_labeler is not None:
            raw = self._post_raw if self._post_scaled is frame and self._post_raw is not None else frame
            self.yolo_labeler.dump_hard(raw, reason)
        print(f"[出牌未确认] {reason}，本手不写入牌谱")
        return False

    def _confirm_pass(self, forced: bool = False, hand: Sequence[str] = ()) -> bool:
        roi = LAYOUT.btn_play_lead_roi if forced else LAYOUT.btn_pass_roi
        if self.adb is None or not self.adb.tap_roi_center(roi):
            return False
        time.sleep(0.48)
        try:
            frame = self._capture_after_tap()
            if self.recognizer.is_pass_only_turn(frame) or self.recognizer.is_my_turn(frame)[0]:
                return False
            return not hand or self._verify_remaining(frame, hand)
        except Exception as exc:
            print(f"[过牌未确认] {exc}")
            return False

    def _capture_after_tap(self) -> np.ndarray:
        frame = self.window_capturer.capture() if self.window_capturer is not None else None
        if frame is None:
            frame = self.adb.capture_screen(fast_raw=True)
        raw = frame
        if frame.shape[1] > 1080:
            scale = 1024.0 / frame.shape[1]
            frame = cv2.resize(frame, (1024, int(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        if self.yolo_labeler is not None:
            self._post_raw, self._post_scaled = raw, frame
        return frame

    def execute_move(
        self,
        move: Move,
        detected_cards: List[DetectedCard],
        is_lead: bool = False,
        cur_img: Optional[np.ndarray] = None,
    ) -> bool:
        """
        通过 ADB 稳健选中目标手牌并点击「出牌」或「不出」：
          1. 进入后先基于当前帧检测已抬起状态，仅点击差量牌（避免主循环重试时把已选中的牌反手按下去）；
          2. 点完「出牌」后自动复检一次：若仍在本回合，再按差量精准补点并补点亮黄的「出牌」键。
        """
        if self.adb is None:
            return False
        if move.move_type == "pass":
            return self._confirm_pass(hand=tuple(c.rank for c in detected_cards))

        # 校验目标牌点数是否全部在当前识别手牌中
        need_cnt = collections.Counter(move.cards)
        have_cnt = collections.Counter(c.rank for c in detected_cards)
        if any(have_cnt[r] < n for r, n in need_cnt.items()):
            print("[警告] 待出牌与屏幕定位坐标数量不匹配，跳过本次自动点击以防误操作。")
            return False

        expected = _remove_cards([c.rank for c in detected_cards], move.cards)
        play_cx, play_cy = self._pick_play_button_center(cur_img, is_lead)

        # 第一遍：若有当前帧图像，先做差量状态计算（重试时绝不把已抬起的牌重复点下去）
        if cur_img is not None:
            pts = self._calc_diff_tap_points(cur_img, detected_cards, move.cards)
        else:
            used_indices = set()
            tap_targets: List[float] = []
            for target_rank in move.cards:
                for idx, card in enumerate(detected_cards):
                    if idx not in used_indices and card.rank == target_rank:
                        used_indices.add(idx)
                        tap_targets.append(card.cx_norm)
                        break
            tap_targets.sort()
            pts = [(cx, LAYOUT.hand_tap_y) for cx in tap_targets]

        if pts:
            if not self.adb.tap_sequence_norm(pts, delay=0.16, jitter=2):
                return False
            time.sleep(0.28)
        if not self.adb.tap_norm(play_cx, play_cy, jitter=3):
            return False

        # 画面延迟时，下一回合只允许原手牌或减去目标后的精确余牌。
        self.tracker.expected_hand = tuple(c.rank for c in detected_cards)
        self.tracker.pending_remainder = tuple(expected)
        # 闭环选牌校验（最多补救 1 次）：若 0.48s 后仍在出牌回合，仅补点差量牌后再次出牌
        if move.cards:
            time.sleep(0.48)
            try:
                chk_img = self._capture_after_tap()
                still_turn, _ = self.recognizer.is_my_turn(chk_img)
                if self.recognizer.is_pass_only_turn(chk_img):
                    return False
                if still_turn:
                    play_cx, play_cy = self._pick_play_button_center(chk_img, is_lead)
                    self.recognizer.clear_yolo_cache()
                    chk_cards = self.recognizer.recognize_hand(chk_img)
                    chk_have = collections.Counter(c.rank for c in chk_cards)
                    # 手牌已发生变化时不能沿用上一手的目标再次点击。
                    if chk_have != have_cnt:
                        return False
                    use_cards = chk_cards
                    fix_pts = self._calc_diff_tap_points(chk_img, use_cards, move.cards)
                    if fix_pts:
                        print(f"  >>> [选牌闭环校验] 按点数差量检测到 {len(fix_pts)} 张牌需修正，精准补点后重新出牌...")
                        if not self.adb.tap_sequence_norm(fix_pts, delay=0.16, jitter=2):
                            return False
                        time.sleep(0.30)
                    else:
                        print("  >>> [选牌闭环校验] 牌面已全部选对，重新补点「出牌」...")
                    if not self.adb.tap_norm(play_cx, play_cy, jitter=3):
                        return False
                    time.sleep(0.42)
                    rechk = self._capture_after_tap()
                    if self.recognizer.is_pass_only_turn(rechk):
                        return False
                    if self.recognizer.is_my_turn(rechk)[0]:
                        self.recognizer.clear_yolo_cache()
                        rechk_cards = self.recognizer.recognize_hand(rechk)
                        if collections.Counter(c.rank for c in rechk_cards) != have_cnt:
                            return False
                        drop_pts = self._calc_diff_tap_points(rechk, rechk_cards, ())
                        if drop_pts:
                            print(f"  >>> [选牌闭环校验] 补点后仍停留在出牌回合，逐张点落已抬起的 {len(drop_pts)} 张牌复位后交由主循环重检...")
                            self.adb.tap_sequence_norm(drop_pts, delay=0.14, jitter=2)
                            time.sleep(0.20)
                        else:
                            print("  >>> [选牌闭环校验] 补点后仍停留在出牌回合（未检出抬起牌），交由主循环重检...")
                        return False
                    chk_img = rechk
                if not self._verify_remaining(chk_img, expected):
                    return False
                self.tracker.expected_hand = tuple(expected)
                self.tracker.pending_remainder = None
                return True
            except Exception as exc:
                print(f"[出牌未确认] {exc}")
                return False
        return True

    def _calc_rem_landlord_bottom(
        self,
        role: str,
        outside_counts: Dict[str, int],
        ll_left_n: Optional[int] = None,
    ) -> List[str]:
        if role == "landlord" or not self.last_bottom_cards:
            return []
        ll_played = self.tracker.left_played_all if role == "landlord_down" else self.tracker.right_played_all
        # 零漏录校验：若地主历史录牌张数与 (20 - 地主余牌) 不符，说明存在遮挡漏录，禁用残余底牌推断，一次性堵死 L3953/L4273 假明牌污染
        if ll_left_n is not None and ll_left_n > 0 and len(ll_played) != (20 - ll_left_n):
            return []
        rem = _remove_cards(self.last_bottom_cards, ll_played)
        avail = dict(outside_counts)
        out: List[str] = []
        for c in rem:
            if avail.get(c, 0) > 0:
                out.append(c)
                avail[c] -= 1
        return out

    @staticmethod
    def _clamp_monotonic_opp_counts(
        cur_l: int,
        cur_r: int,
        prev_counts: Tuple[int, int],
        total_out: Optional[int],
    ) -> Tuple[int, int]:
        """局内对手剩牌数物理单调校验：同一局中对手剩牌数绝不可能突然暴涨（防 OCR 漏读十位导致 [10,3]->[1,11] 误导残局求解）。"""
        prev_l, prev_r = prev_counts
        if prev_l <= 0 or prev_r <= 0:
            return cur_l, cur_r
        # 若上一帧记录的两家之和已小于当前顶部记牌器总余牌，说明上一帧本身漏读偏小，绝不能把本帧正确数字往小锁死！
        if total_out is not None and (prev_l + prev_r) < total_out:
            return cur_l, cur_r
        if cur_l <= prev_l and cur_r <= prev_r:
            return cur_l, cur_r
        # 仅当某一边出现物理不可能的暴涨时进行纠偏
        nl, nr = cur_l, cur_r
        if nr > prev_r and nl <= prev_l:
            nr = prev_r
            if total_out is not None and total_out > nr:
                nl = min(prev_l, max(1, total_out - nr))
        elif nl > prev_l and nr <= prev_r:
            nl = prev_l
            if total_out is not None and total_out > nl:
                nr = min(prev_r, max(1, total_out - nl))
        else:
            nl, nr = min(nl, prev_l), min(nr, prev_r)
        return max(1, nl), max(1, nr)

    @staticmethod
    def _validate_hand_physics(hand_ranks: Tuple[str, ...], top_counter: Optional[Dict[str, int]], prev_size: int) -> Optional[str]:
        """全局物理硬校验：拦截单点数超上限、与官方记牌器冲突、局内张数异常暴涨等不可能手牌。"""
        # 牌库上限定义在 GameStateTracker 类中，统一引用该类常量。
        full_deck = GameStateTracker.FULL_DECK
        clean = [r for r in hand_ranks if r in full_deck]
        if not clean:
            return "未识别到有效手牌"
        if len(clean) != len(hand_ranks):
            return "手牌含未识别点数"
        if len(clean) > 20:
            return f"手牌超过20张({len(clean)})"
        cnt = collections.Counter(clean)
        for r, c in cnt.items():
            max_c = full_deck[r]
            if c > max_c:
                return f"{DISPLAY_NAME.get(r, r)}超上限({c}张)"
            outside = top_counter.get(r, 0) if top_counter is not None else 0
            if c + outside > max_c:
                return f"记牌器冲突 {DISPLAY_NAME.get(r, r)}(手牌{c}+在外{outside}>{max_c})"

        if 1 <= prev_size <= 15 and prev_size < len(clean) < 17:
            return f"张数异常({prev_size}->{len(clean)})"
        for idx in range(len(clean) - 1):
            if RANK_TO_VAL[clean[idx]] < RANK_TO_VAL[clean[idx + 1]]:
                return f"手牌牌序异常({DISPLAY_NAME.get(clean[idx], clean[idx])}<{DISPLAY_NAME.get(clean[idx + 1], clean[idx + 1])})"
        return None

    def _check_current_hand(self, ranks: Tuple[str, ...], top: Optional[Dict[str, int]]) -> Optional[str]:
        err = self._validate_hand_physics(ranks, top, self.tracker._last_hand_size)
        if err:
            return err
        expected = self.tracker.expected_hand
        if self.auto_click and expected is not None and collections.Counter(ranks) != collections.Counter(expected):
            pending = self.tracker.pending_remainder
            if pending is not None and collections.Counter(ranks) == collections.Counter(pending):
                return None
            return (f"余牌不符 应有{len(expected)}张[{' '.join(expected)}] "
                    f"识别{len(ranks)}张[{' '.join(ranks)}]")
        return None

    def _sync_live_config(self, cfg_path: Path, last_mtime: float) -> float:
        try:
            if not cfg_path.is_file():
                return last_mtime
            mtime = cfg_path.stat().st_mtime
            if mtime == last_mtime:
                return last_mtime
            import json as _json
            cfg = _json.loads(cfg_path.read_text(encoding="utf-8"))
            new_ac = bool(cfg.get("auto_continue", self.auto_continue))
            new_bid = bool(cfg.get("allow_bid", self.allow_bid))
            new_dbl = not bool(cfg.get("no_double", not self.allow_double))
            new_click = (cfg.get("mode", "auto" if self.auto_click else "dry-run") == "auto")
            try:
                new_freeze = max(0.0, float(cfg.get("freeze_watchdog_sec", self.freeze_watchdog_sec)))
            except Exception:
                new_freeze = self.freeze_watchdog_sec
            try:
                new_re = max(0.0, float(cfg.get("rest_every_min", self.rest_every_min)))
            except Exception:
                new_re = self.rest_every_min
            try:
                new_rd = max(1.0, float(cfg.get("rest_duration_min", self.rest_duration_min)))
            except Exception:
                new_rd = self.rest_duration_min
            try:
                new_hw = int(cfg.get("health_warn_extra_games", self.health_warn_extra_games))
            except Exception:
                new_hw = self.health_warn_extra_games
            new_bct = self.bid_call_th
            new_bgt = self.bid_grab_th
            try:
                raw_ct = str(cfg.get("bid_call_th", "")).strip()
                if raw_ct != "":
                    new_bct = float(raw_ct)
            except Exception:
                pass
            try:
                raw_gt = str(cfg.get("bid_grab_th", "")).strip()
                if raw_gt != "":
                    new_bgt = float(raw_gt)
            except Exception:
                pass
            new_rw = self.resnet_weight
            try:
                raw_rw = str(cfg.get("resnet_weight", "")).strip()
                if raw_rw != "":
                    new_rw = max(0.0, min(1.0, float(raw_rw)))
            except Exception:
                pass
            changed = []
            if new_ac != self.auto_continue:
                self.auto_continue = new_ac
                changed.append(f"局末自动继续={'开' if new_ac else '关'}")
            if new_bid != self.allow_bid:
                self.allow_bid = new_bid
                changed.append(f"自动叫抢={'开' if new_bid else '关'}")
            if new_dbl != self.allow_double:
                self.allow_double = new_dbl
                changed.append(f"允许加倍={'开' if new_dbl else '关'}")
            if new_click != self.auto_click:
                self.auto_click = new_click
                changed.append(f"运行模式={'全自动' if new_click else '试跑'}")
            if abs(new_freeze - self.freeze_watchdog_sec) >= 0.5:
                self.freeze_watchdog_sec = new_freeze
                fz_s = f"{int(new_freeze)}秒" if new_freeze > 0 else "关闭"
                changed.append(f"冻结告警={fz_s}")
            if abs(new_re - self.rest_every_min) >= 0.5 or abs(new_rd - self.rest_duration_min) >= 0.5:
                self.rest_every_min = new_re
                self.rest_duration_min = new_rd
                rs_s = f"每{int(new_re)}分休{int(new_rd)}分" if new_re > 0 else "关闭"
                changed.append(f"定时休息={rs_s}")
            if new_hw != self.health_warn_extra_games:
                self.health_warn_extra_games = new_hw
                hw_s = "关闭" if new_hw < 0 else (f"本局后等强退" if new_hw == 0 else f"再打{new_hw}把后等强退")
                changed.append(f"健康预警={hw_s}")
            if new_bct != self.bid_call_th or new_bgt != self.bid_grab_th:
                self.bid_call_th = new_bct
                self.bid_grab_th = new_bgt
                ct_s = f"{new_bct:+.2f}" if new_bct is not None else "默认"
                gt_s = f"{new_bgt:+.2f}" if new_bgt is not None else "默认"
                changed.append(f"叫抢阈值={ct_s}/{gt_s}")
            if abs(new_rw - self.resnet_weight) >= 1e-4:
                self.resnet_weight = new_rw
                if self.douzero_engine is not None:
                    self.douzero_engine.resnet_weight = new_rw
                _rp = int(round(new_rw * 100))
                changed.append(f"ResNet权重={_rp}% ({100-_rp}:{_rp})")
            if changed:
                print(f"[{time.strftime('%H:%M:%S')}] [配置热更新] " + " | ".join(changed))
            return mtime
        except Exception:
            return last_mtime

    def _record_match_result(
        self,
        result: str,
        role: str,
        bid_score: Optional[float],
        settle_label: str,
        bombs: int = 0,
        endgame: bool = False,
        my_bombs: int = 0,
    ) -> str:
        """将本局胜负、全场/我方炸弹数、残局触发与版本号持久化写入 logs/match_stats.csv（自动无损兼容旧 6/9 列 CSV）。"""
        import csv as _csv
        root_dir = Path(__file__).resolve().parent
        if root_dir.name.lower() == "core":
            root_dir = root_dir.parent
        stats_path = root_dir / "logs" / "match_stats.csv"
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        mode_s = "ADP" if (self.douzero_engine is not None and getattr(self.douzero_engine, "adp_mode", False)) else "WP"
        role_norm = "landlord" if role == "landlord" else ("farmer" if role in ("landlord_up", "landlord_down", "farmer") else "unknown")
        bid_s = f"{bid_score:+.3f}" if bid_score is not None else ""
        cols_v3 = ["timestamp", "mode", "role", "result", "bid_score", "settle_type", "bombs", "endgame", "version", "my_bombs"]
        is_new = not stats_path.is_file() or stats_path.stat().st_size == 0
        try:
            if not is_new:
                raw_lines = stats_path.read_text(encoding="utf-8-sig").splitlines()
                if raw_lines and "my_bombs" not in raw_lines[0]:
                    pad = ",,,," if "bombs" not in raw_lines[0] else ","
                    upgraded = [",".join(cols_v3)]
                    for ln in raw_lines[1:]:
                        if ln.strip():
                            upgraded.append(ln + pad)
                    tmp_st = stats_path.with_suffix(".csv.tmp")
                    tmp_st.write_text("\n".join(upgraded) + "\n", encoding="utf-8-sig")
                    _atomic_replace(tmp_st, stats_path)
            for _wr_try in range(3):
                try:
                    with stats_path.open("a", encoding="utf-8-sig", newline="") as f:
                        w = _csv.writer(f)
                        if is_new:
                            w.writerow(cols_v3)
                        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), mode_s, role_norm, result, bid_s, settle_label, str(int(bombs)), "1" if endgame else "0", APP_VERSION, str(int(my_bombs))])
                    break
                except PermissionError:
                    if _wr_try == 2:
                        raise
                    time.sleep(0.08 * (_wr_try + 1))
        except Exception as exc:
            return f"[战绩统计] 写入失败: {exc}"

        tot = win = ll_t = ll_w = fm_t = fm_w = 0
        try:
            with stats_path.open("r", encoding="utf-8-sig", newline="") as f:
                for row in _csv.DictReader(f):
                    res_r = row.get("result", "")
                    if res_r not in ("win", "lose"):
                        continue
                    tot += 1
                    is_w = (res_r == "win")
                    if is_w:
                        win += 1
                    rk = row.get("role", "")
                    if rk == "landlord":
                        ll_t += 1
                        if is_w:
                            ll_w += 1
                    elif rk == "farmer":
                        fm_t += 1
                        if is_w:
                            fm_w += 1
        except Exception:
            pass
        res_cn = "胜利" if result == "win" else "失败"
        role_cn = "地主" if role_norm == "landlord" else ("农民" if role_norm == "farmer" else "未知")
        tot_pct = f"{win / tot * 100:.1f}%" if tot else "--"
        ll_pct = f"{ll_w / ll_t * 100:.1f}%({ll_w}/{ll_t})" if ll_t else "--"
        fm_pct = f"{fm_w / fm_t * 100:.1f}%({fm_w}/{fm_t})" if fm_t else "--"
        return f"[战绩统计] 本局: {res_cn} ({role_cn} | {mode_s}) -> 累计 {tot} 局 | 总胜率 {tot_pct} ({win}胜{tot - win}负) | 地主 {ll_pct} | 农民 {fm_pct}"

    def _record_upset_loss(
        self,
        role: str,
        bid_score: Optional[float],
        bombs: int,
        my_bombs: int,
        endgame: bool,
        trace: List[Dict],
    ) -> Optional[str]:
        """仅在「最高预测胜率 >= 72% 却输局」或「我方出过炸弹却输局」时记录轻量纯文本牌谱到 logs/upset_losses.jsonl。"""
        if not trace:
            return None
        max_wp = max((float(s.get("wp", 0.0)) for s in trace), default=0.0)
        tags: List[str] = []
        if max_wp >= 0.72:
            tags.append(f"高胜率翻车({max_wp*100:.0f}%)")
        if my_bombs >= 1:
            tags.append(f"我方交炸输({my_bombs}炸)")
        if not tags:
            return None
        root_dir = Path(__file__).resolve().parent
        if root_dir.name.lower() == "core":
            root_dir = root_dir.parent
        out_path = root_dir / "logs" / "upset_losses.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mode_s = "ADP" if (self.douzero_engine is not None and getattr(self.douzero_engine, "adp_mode", False)) else "WP"
        role_norm = "landlord" if role == "landlord" else ("farmer" if role in ("landlord_up", "landlord_down", "farmer") else "unknown")
        rec = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "version": APP_VERSION,
            "mode": mode_s,
            "role": role_norm,
            "bid_score": round(float(bid_score), 3) if bid_score is not None else None,
            "bombs": int(bombs),
            "my_bombs": int(my_bombs),
            "endgame": bool(endgame),
            "max_wp": round(max_wp, 4),
            "tags": tags,
            "turns": trace[-25:],
        }
        try:
            if out_path.is_file() and out_path.stat().st_size > 20 * 1024 * 1024:
                bak = out_path.with_suffix(".jsonl.bak")
                _atomic_replace(out_path, bak)
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            return f"[错题本] 已归档 ({' / '.join(tags)}, {len(rec['turns'])}手) -> logs/upset_losses.jsonl"
        except Exception as exc:
            print(f"[错题本写入失败] {exc}", file=sys.stderr)
            return None

    @staticmethod
    def _cleanup_gpu_cache() -> Optional[str]:
        """每局结算后轻量回收 Python 临时对象并释放 PyTorch CUDA 显存碎片。"""
        try:
            import gc as _gc
            _gc.collect()
        except Exception:
            pass
        _torch = sys.modules.get("torch")
        if _torch is None:
            return None
        try:
            if not _torch.cuda.is_available():
                return None
            _torch.cuda.empty_cache()
            if hasattr(_torch.cuda, "ipc_collect"):
                _torch.cuda.ipc_collect()
            alloc_mb = _torch.cuda.memory_allocated() / (1024.0 * 1024.0)
            res_mb = _torch.cuda.memory_reserved() / (1024.0 * 1024.0)
            return f"[显存维护] 已清理 CUDA 缓存 (已分配 {alloc_mb:.0f}MB / 预留 {res_mb:.0f}MB)"
        except Exception:
            return None

    @staticmethod
    def _frame_thumbnail(img: np.ndarray) -> np.ndarray:
        """生成 64x36 灰度缩略图，供画面冻结看门狗做微秒级像素差检测。"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        return cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA)

    def _check_freeze_watchdog(
        self,
        thumb: np.ndarray,
        now_t: float,
        state: Dict[str, Any],
        cap_source: str = "",
    ) -> Optional[str]:
        """
        画面冻结看门狗：连续 `freeze_watchdog_sec` 秒像素平均绝对差 < 1.2 则输出告警；
        告警后按至少 300s 冷却间隔复报避免刷屏，画面恢复变化时自动解除并通知。
        """
        ref = state.get("ref_thumb")
        if ref is None or ref.shape != thumb.shape:
            state["ref_thumb"] = thumb
            state["last_change_t"] = now_t
            state["alerted"] = False
            state["last_alert_t"] = 0.0
            state["alert_count"] = 0
            state["last_recover_count"] = 0
            return None

        mad = float(np.mean(np.abs(thumb.astype(np.int16) - ref.astype(np.int16))))
        if mad >= 1.2:
            was_alerted = bool(state.get("alerted", False))
            stagnant_sec = max(0.0, now_t - float(state.get("last_change_t", now_t)))
            state["ref_thumb"] = thumb
            state["last_change_t"] = now_t
            state["alerted"] = False
            state["last_alert_t"] = 0.0
            state["alert_count"] = 0
            state["last_recover_count"] = 0
            if was_alerted:
                return f"[看门狗恢复] 检测到画面已恢复动态变化（此前静止约 {int(stagnant_sec)} 秒），已解除冻结告警。"
            return None

        thr = float(self.freeze_watchdog_sec)
        if thr <= 0.0:
            return None

        stagnant_sec = now_t - float(state.get("last_change_t", now_t))
        if stagnant_sec < thr:
            return None

        cooldown = max(300.0, thr)
        if (not state.get("alerted", False)) or ((now_t - float(state.get("last_alert_t", 0.0))) >= cooldown):
            state["alerted"] = True
            state["last_alert_t"] = now_t
            state["alert_count"] = int(state.get("alert_count", 0)) + 1
            src_tag = f" | 取图={cap_source}" if cap_source else ""
            cnt_tag = f" (第{state['alert_count']}次)" if state["alert_count"] > 1 else ""
            return (
                f"[画面冻结告警]{cnt_tag} 连续 {int(stagnant_sec)} 秒画面完全静止 (MAE={mad:.2f}{src_tag})，"
                f"MuMu 模拟器或游戏可能已卡死，请检查！"
            )
        return None

    def _should_take_rest(self, session_start_t: float, now_t: float) -> bool:
        """判断是否已连续挂机达到定时休息阈值（仅在局间安全边界调用，绝不中途挂机）。"""
        if self.rest_every_min <= 0.0:
            return False
        return (now_t - session_start_t) >= (self.rest_every_min * 60.0)

    def _do_scheduled_rest(
        self,
        session_start_t: float,
        cfg_path: Path,
        cfg_mtime: float,
        freeze_wd_state: Dict[str, Any],
    ) -> Tuple[float, float]:
        """在局间或大厅安全边界暂停挂机指定分钟数，期间支持配置热关闭且不触发冻结误告警。"""
        worked_min = max(1.0, (time.perf_counter() - session_start_t) / 60.0)
        rest_min = max(1.0, float(self.rest_duration_min))
        resume_ts = time.time() + rest_min * 60.0
        resume_clock = time.strftime("%H:%M:%S", time.localtime(resume_ts))
        print(
            f"[{time.strftime('%H:%M:%S')}] [定时休息] 已连续挂机 {worked_min:.0f} 分钟，"
            f"当前处于局间安全边界，自动暂停 {rest_min:.0f} 分钟，预计 {resume_clock} 恢复..."
        )
        t_end = time.perf_counter() + rest_min * 60.0
        while time.perf_counter() < t_end:
            cfg_mtime = self._sync_live_config(cfg_path, cfg_mtime)
            if self.rest_every_min <= 0.0:
                print(f"[{time.strftime('%H:%M:%S')}] [定时休息结束] 检测到定时休息已关闭，立即恢复挂机！")
                freeze_wd_state.clear()
                return time.perf_counter(), cfg_mtime
            time.sleep(min(2.0, max(0.2, t_end - time.perf_counter())))
        freeze_wd_state.clear()
        print(f"[{time.strftime('%H:%M:%S')}] [定时休息结束] 已休息 {rest_min:.0f} 分钟，自动恢复挂机！")
        return time.perf_counter(), cfg_mtime

    def run_loop(self, interval: float = 0.2) -> None:
        """实时监听手机画面：每个己方回合只触发一次识别与出牌，绝不重复刷屏或重复点击。"""
        assert self.adb is not None
        device = self.adb.check_connection()
        if self.window_capturer is not None:
            try:
                _cal = self.adb.capture_screen(fast_raw=True)
                self.window_capturer.set_target_aspect(_cal.shape[1], _cal.shape[0])
                _test = self.window_capturer.capture()
                if _test is not None:
                    cap_str = f"原生极速抓图({self.window_capturer.last_info})"
                else:
                    cap_str = f"原生抓图待命中({self.window_capturer.title_keyword}, 自动回退ADB)"
            except Exception:
                cap_str = f"原生抓图({self.window_capturer.title_keyword}, 自动回退ADB)"
        else:
            cap_str = "ADB截屏"
        mode_str = "全自动出牌 (AUTO)" if self.auto_click else "仅推荐不点击 (DRY-RUN)"
        wd_str = f"{int(self.freeze_watchdog_sec)}秒" if self.freeze_watchdog_sec > 0 else "关闭"
        rs_str = f"每{int(self.rest_every_min)}分休{int(self.rest_duration_min)}分" if self.rest_every_min > 0 else "关闭"
        print(f"已连接设备：{device} | 取图方式：{cap_str} | 模式：{mode_str} | 冻结看门狗：{wd_str} | 定时休息：{rs_str} | 版本：{APP_VERSION}")
        print("按 Ctrl+C 停止运行。\n")

        last_phase = "idle"
        opening_failures = 0
        bad_opening = None

        def opening_ok(stage: str, ranks: Sequence[str], expected: int, raw: np.ndarray) -> bool:
            nonlocal bad_opening
            err = self._validate_hand_physics(tuple(ranks), None, 0)
            if not err and len(ranks) != expected:
                err = f"应有{expected}张，识别{len(ranks)}张"
            if not err:
                bad_opening = None
                return True
            if bad_opening != stage:
                reason = f"{stage}手牌异常，{err}"
                print(f"[校验拦截] {reason}，不点击，等待复检")
                if self.yolo_labeler is not None:
                    self.yolo_labeler.dump_hard(raw, reason)
                bad_opening = stage
            return False

        def tap_opening(roi: Tuple[float, float, float, float], action: str) -> bool:
            # 返回是否结束该阶段的尝试。每次失败后必须重新取图、识别阶段及手牌。
            nonlocal opening_failures
            if self.adb.tap_roi_center(roi):
                print(f"  >>> 自动点击：{action}\n")
                return True
            opening_failures += 1
            stop = opening_failures >= 3
            hint = "停止本阶段点击" if stop else "等待下一帧复检"
            print(f"[警告] {action}点击失败 ({opening_failures}/3)，{hint}")
            return stop

        turn_handled = False
        occlusion_retries = 0
        turn_settled = False
        last_turn_signature: Optional[Tuple[Tuple[str, ...], str]] = None
        pending_settle_label: Optional[str] = None
        last_settle_tap_t: float = 0.0
        stat_logged_for_game: bool = True  # 启动时若停在结算页不误记，进入新局自动解锁
        cur_game_role: str = "unknown"
        cur_bid_score: Optional[float] = None
        in_bidding_window: bool = False
        bidding_window_ts: float = 0.0
        cur_game_bombs: int = 0
        cur_game_my_bombs: int = 0
        cur_game_endgame: bool = False
        cur_game_trace: List[Dict] = []
        recog_fail_streak: int = 0
        cap_fail_streak: int = 0
        freeze_wd_state: Dict[str, Any] = {}
        work_session_start_t: float = time.perf_counter()
        last_nav_tap_t: float = 0.0
        pending_nav_id: Optional[str] = None
        last_qr_alert_t: float = -180.0
        last_preview_save_t: float = 0.0
        loop_err_streak: int = 0
        idle_prev_thumb: Optional[np.ndarray] = None
        swap_streak: int = 0
        swap_breaker_until_t: float = 0.0
        lobby_match_streak: int = 0
        lobby_breaker_until_t: float = 0.0
        lobby_breaker_count: int = 0
        health_guard = HealthKickGuard(extra_games=self.health_warn_extra_games, max_wait_sec=1800.0)
        last_game_activity_t: float = time.perf_counter()
        last_qr_seen_t: float = 0.0
        idle_restart_count: int = 0
        _root_dir = Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name == "core" else Path(__file__).resolve().parent
        pending_final = None

        navigation = NavigationLog(_root_dir, self.adb)

        def write_review(name: str, entry: Dict) -> None:
            try:
                target = _root_dir / "logs" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("a", encoding="utf-8") as fp:
                    fp.write(json.dumps(dict(entry, version=APP_VERSION, timestamp=time.strftime("%Y-%m-%d %H:%M:%S")),
                                        ensure_ascii=False) + "\n")
                print(f"[复盘] 已记录到 {name}")
            except (OSError, ValueError, TypeError) as exc:
                print(f"[警告] 复盘写入失败 {name} {exc}", file=sys.stderr)

        def archive_unsettled(reason: str) -> None:
            nonlocal pending_final, cur_game_role, cur_bid_score, cur_game_bombs, cur_game_my_bombs, cur_game_endgame
            if not stat_logged_for_game and (cur_game_trace or pending_final or self.tracker.had_played_in_game):
                write_review("unsettled_games.jsonl", dict(
                    result=None, reason=reason, role=cur_game_role, bid_score=cur_bid_score,
                    turns=cur_game_trace, pending_final=pending_final,
                    actions=self.tracker.action_seq_32, bombs=max(cur_game_bombs, self.tracker.bomb_num),
                    my_bombs=cur_game_my_bombs, endgame=cur_game_endgame))
                print(f"[未结算] {reason}，已确认 {len(cur_game_trace)} 手，未计入胜负")
            pending_final = None
            cur_game_trace.clear()
            cur_game_role, cur_bid_score = "unknown", None
            cur_game_bombs = cur_game_my_bombs = 0
            cur_game_endgame = False

        _preview_path = _root_dir / "logs" / "latest_frame.jpg"
        _cfg_path = (Path(__file__).resolve().parent / "gui_config.json") if (Path(__file__).resolve().parent / "gui_config.json").is_file() else (Path(__file__).resolve().parent.parent / "gui_config.json")
        _cfg_mtime = _cfg_path.stat().st_mtime if _cfg_path.is_file() else 0.0

        _stop_requested = False
        def _on_term_sig(_sig: int, _frm: Any) -> None:
            nonlocal _stop_requested
            _stop_requested = True
        for _sig_name in ("SIGTERM", "SIGBREAK"):
            _sig_obj = getattr(signal, _sig_name, None)
            if _sig_obj is not None:
                try:
                    signal.signal(_sig_obj, _on_term_sig)
                except Exception:
                    pass

        last_vram_clean_t: float = time.perf_counter()

        # 挂机期间阻止 Windows 自动息屏/休眠（防止 MuMu 12 后台渲染挂起导致 ADB screencap 超时）
        if os.name == "nt":
            try:
                import ctypes as _ct
                _ct.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000002)  # type: ignore[attr-defined]
            except Exception:
                pass
        try:
            while not _stop_requested:
                _cfg_mtime = self._sync_live_config(_cfg_path, _cfg_mtime)
                t0 = time.perf_counter()
                try:
                    img = None
                    cap_source = "ADB"
                    if self.window_capturer is not None:
                        try:
                            img = self.window_capturer.capture()
                            if img is not None:
                                cap_source = "原生抓图"
                        except Exception:
                            img = None
                    if img is None:
                        img = self.adb.capture_screen(fast_raw=True)
                        cap_source = "ADB"
                    cap_fail_streak = 0
                except Exception as exc:
                    cap_fail_streak += 1
                    print(f"[{time.strftime('%H:%M:%S')}] [警告] 取图中断({cap_fail_streak}/10): {exc}，尝试自动重连...")
                    if self.window_capturer is not None:
                        self.window_capturer._cached_hwnd = 0
                    if self.adb is not None:
                        ok_rc = self.adb.reconnect()
                        if ok_rc:
                            print(f"[{time.strftime('%H:%M:%S')}] [ADB重连] 已重新连接 {self.adb.device_id}")
                    if cap_fail_streak >= 10:
                        wait_s = min(30.0, 5.0 * (cap_fail_streak - 8))
                        print(f"[{time.strftime('%H:%M:%S')}] [取图退避] 连续失败 {cap_fail_streak} 次，{wait_s:.0f}s 后继续探测恢复（保持 7x24 存活）...")
                        time.sleep(wait_s)
                    else:
                        time.sleep(2.0)
                    continue
                t1 = time.perf_counter()
                _frame_ok = True
                try:
                    # 先做轻量回合检测：没轮到自己时，仅记录对手新出的牌，不做冗余决策
                    small = img
                    if img.shape[1] > 1080:
                        scale = 1024.0 / img.shape[1]
                        small = cv2.resize(img, (1024, int(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
                    navigation.follow_up(img, cap_source)
                    self.recognizer.clear_yolo_cache()
                    if (t1 - last_vram_clean_t) >= 600.0:
                        last_vram_clean_t = t1
                        _periodic_vram = self._cleanup_gpu_cache()
                        if _periodic_vram:
                            print(f"[{time.strftime('%H:%M:%S')}] {_periodic_vram}")

                    _hg_cfg_msg = health_guard.update_config(self.health_warn_extra_games)
                    if _hg_cfg_msg:
                        print(f"[{time.strftime('%H:%M:%S')}] {_hg_cfg_msg}")
                    _hg_to_msg = health_guard.check_timeout(t1)
                    if _hg_to_msg:
                        print(f"[{time.strftime('%H:%M:%S')}] {_hg_to_msg}")
                    if health_guard.is_parked() or (last_qr_seen_t > 0 and t1 - last_qr_seen_t < 3.0):
                        freeze_wd_state["last_change_t"] = t1
                        freeze_wd_state["alerted"] = False
                        freeze_wd_state["alert_count"] = 0
                        freeze_wd_state["last_recover_count"] = 0
                        last_game_activity_t = t1
                        idle_restart_count = 0
                        lobby_breaker_count = 0
                    elif (
                        self.auto_click
                        and self.auto_continue
                        and (not _stop_requested)
                        and ((t1 - last_qr_seen_t) > 15.0)
                        and ((t1 - last_game_activity_t) >= 25.0 * 60.0)
                    ):
                        last_game_activity_t = t1
                        idle_restart_count += 1
                        navigation.incident("idle", img, cap_source)
                        print(
                            f"[{time.strftime('%H:%M:%S')}] [非对局空转自愈] 已连续 25 分钟未进入任何对局"
                            f"（疑似卡在动态公告/异常界面），正在重连 ADB 并重启王者荣耀恢复挂机 (第{idle_restart_count}次)..."
                        )
                        archive_unsettled("重启或健康保护")
                        self.tracker.reset()
                        in_bidding_window = False
                        pending_settle_label = None
                        pending_nav_id = None
                        lobby_match_streak = 0
                        self.adb.reconnect()
                        self.adb.force_stop_package("com.tencent.tmgp.sgame")
                        time.sleep(2.5)
                        if self.adb.launch_package("com.tencent.tmgp.sgame"):
                            print(f"[{time.strftime('%H:%M:%S')}] [非对局空转自愈] 已重新拉起王者荣耀，等待自动导航回房开打...")
                        else:
                            print(f"[{time.strftime('%H:%M:%S')}] [看门狗自愈-失败] 非对局空转重拉王者荣耀失败，请检查模拟器状态")
                        if idle_restart_count >= 2:
                            print(f"[{time.strftime('%H:%M:%S')}] [看门狗自愈-失败] 连续 {idle_restart_count} 次非对局空转重启王者仍未进局，请求升级重启模拟器")
                            idle_restart_count = 0
                        time.sleep(5.0)
                        freeze_wd_state.clear()
                        continue

                    try:
                        _wd_msg = self._check_freeze_watchdog(
                            self._frame_thumbnail(small),
                            t1,
                            freeze_wd_state,
                            cap_source=cap_source,
                        )
                        if _wd_msg:
                            print(f"[{time.strftime('%H:%M:%S')}] {_wd_msg}")
                            _wd_cnt = int(freeze_wd_state.get("alert_count", 0))
                            _last_rec = int(freeze_wd_state.get("last_recover_count", 0))
                            if _wd_cnt > 0:
                                navigation.incident(f"freeze{_wd_cnt}", img, cap_source)
                            if self.auto_click and self.auto_continue and (not _stop_requested) and _wd_cnt > 0 and _wd_cnt != _last_rec:
                                freeze_wd_state["last_recover_count"] = _wd_cnt
                                if _wd_cnt == 1:
                                    print(f"[{time.strftime('%H:%M:%S')}] [看门狗自愈-轻度] 尝试轻点顶部安全区并发送返回键唤醒画面...")
                                    navigation.tap("wake", .50, .04, "轻触顶部唤醒画面", jitter=4)
                                    time.sleep(0.4)
                                    self.adb.send_keyevent(4)
                                    time.sleep(1.5)
                                    continue
                                elif _wd_cnt % 2 == 0:
                                    print(f"[{time.strftime('%H:%M:%S')}] [看门狗自愈-重度] 持续静止已达第 {_wd_cnt} 次告警，正在重连 ADB 并重启王者荣耀恢复挂机...")
                                    archive_unsettled("重启或健康保护")
                                    self.tracker.reset()
                                    in_bidding_window = False
                                    pending_settle_label = None
                                    pending_nav_id = None
                                    lobby_match_streak = 0
                                    self.adb.reconnect()
                                    self.adb.force_stop_package("com.tencent.tmgp.sgame")
                                    time.sleep(2.5)
                                    if self.adb.launch_package("com.tencent.tmgp.sgame"):
                                        print(f"[{time.strftime('%H:%M:%S')}] [看门狗自愈-重度] 已重新拉起王者荣耀，等待自动导航回房开打...")
                                    else:
                                        print(f"[{time.strftime('%H:%M:%S')}] [看门狗自愈-失败] 重拉王者荣耀失败，请检查模拟器状态")
                                    time.sleep(5.0)
                                    continue
                        if (t1 - last_preview_save_t) >= 0.6 or (_wd_msg is not None):
                            last_preview_save_t = t1
                            _preview_path.parent.mkdir(parents=True, exist_ok=True)
                            _ok_pv, _enc_pv = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 64])
                            if _ok_pv:
                                _tmp_pv = _preview_path.with_suffix(".tmp.jpg")
                                _tmp_pv.write_bytes(_enc_pv.tobytes())
                                _atomic_replace(_tmp_pv, _preview_path)
                    except Exception:
                        pass

                    # 先检测是否处于「叫地主 / 抢地主」阶段（新开一局，强制清空上一局的历史记牌与炸弹计数！）
                    if self.recognizer.is_bidding_turn(small):
                        is_grab = (self.recognizer.detect_bid_type(small) == "grab")
                        cur_bp = "bid_grab" if is_grab else "bid_call"
                        if last_phase != cur_bp or not turn_handled:
                            detected_cards = self.recognizer.recognize_hand(small)
                            hand_ranks = [c.rank for c in detected_cards]
                            if not opening_ok("抢地主" if is_grab else "叫地主", hand_ranks, 17, img):
                                time.sleep(max(0.25, interval))
                                continue
                        last_game_activity_t = time.perf_counter()
                        idle_restart_count = 0
                        lobby_breaker_count = lobby_match_streak = swap_streak = 0
                        pending_nav_id = None
                        was_in_bidding = in_bidding_window
                        in_bidding_window = True
                        bidding_window_ts = time.perf_counter()
                        stat_logged_for_game = False
                        if last_phase != cur_bp:
                            opening_failures = 0
                            last_phase, turn_handled, occlusion_retries, turn_settled = cur_bp, False, 0, False
                        if not turn_handled:
                            is_new_bid = (not was_in_bidding) or self.tracker.had_played_in_game
                            if is_new_bid:
                                _hg_st = health_guard.on_game_started()
                                if _hg_st:
                                    print(f"[{time.strftime('%H:%M:%S')}] {_hg_st}")
                                archive_unsettled("已验证新一局叫抢手牌")
                                recog_fail_streak = 0
                            self.tracker.reset(keep_bids=(not is_new_bid))
                            self.tracker.bid_hand = tuple(hand_ranks)
                            lb, rb = self.recognizer.detect_opponent_bids(small)
                            if self.tracker.record_opponent_bids(lb, rb):
                                print(f"[{time.strftime('%H:%M:%S')}] [叫牌推断] 记录对手表态: 左={self.tracker.opp_bid_strength['left']} 右={self.tracker.opp_bid_strength['right']}")
                            dz_bid = (
                                self.douzero_engine.evaluate_bid_mc(hand_ranks, num_samples=50, call_thresh=self.bid_call_th, grab_thresh=self.bid_grab_th, is_grab=is_grab)
                                if (self.douzero_engine is not None and self.douzero_engine.available)
                                else None
                            )
                            bid_action, bid_wp, bid_reason = dz_bid if dz_bid is not None else evaluate_bid_landlord(hand_ranks)
                            try:
                                import re as _re
                                _m = _re.search(r"评分\s*([+-]?\d+\.\d+)", bid_reason)
                                if _m:
                                    cur_bid_score = float(_m.group(1))
                            except Exception:
                                pass
                            if dz_bid is None:
                                if is_grab:
                                    bid_action = "抢地主" if bid_action == "抢地主" else "不抢"
                                else:
                                    bid_action = "叫地主" if bid_action in ("叫地主", "抢地主") else "不叫"
                            bp_cn = "抢地主" if is_grab else "叫地主"
                            print(
                                f"[{time.strftime('%H:%M:%S')}] {bp_cn}阶段 "
                                f"| 手牌({len(detected_cards)}张): {' '.join(c.rank for c in detected_cards)}"
                            )
                            print(f"  >>> 建议：{bid_action}（估计地主胜率 {bid_wp*100:4.1f}% | {bid_reason}）")
                            if self.auto_click and self.allow_bid:
                                target_roi = LAYOUT.btn_bid_roi if bid_action in ("叫地主", "抢地主") else LAYOUT.btn_no_bid_roi
                                if not tap_opening(target_roi, bid_action):
                                    time.sleep(max(0.45, interval))
                                    continue
                            elif not self.allow_bid:
                                print("  >>> [已关闭自动叫地主] 请手动选择\n")
                            else:
                                print("  >>> [试跑模式] 仅推荐，未自动点击\n")
                            turn_handled = True
                        time.sleep(interval)
                        continue

                    # 若刚经历叫牌阶段且地主尚未敲定（如自己先手点了「不叫」），继续在等待间隙扫描左右对手的叫/抢地主气泡
                    if in_bidding_window:
                        if self.recognizer.has_landlord_decided(small) or self.tracker.had_played_in_game or (time.perf_counter() - bidding_window_ts) >= 45.0:
                            in_bidding_window = False
                        elif self.recognizer.detect_settlement_action(small) is None:
                            lb_w, rb_w = self.recognizer.detect_opponent_bids(small)
                            if self.tracker.record_opponent_bids(lb_w, rb_w):
                                _bmap = {-1: "不叫/不抢", 0: "待定", 1: "叫地主", 2: "抢地主"}
                                ls = _bmap.get(self.tracker.opp_bid_strength["left"], str(self.tracker.opp_bid_strength["left"]))
                                rs = _bmap.get(self.tracker.opp_bid_strength["right"], str(self.tracker.opp_bid_strength["right"]))
                                print(f"[{time.strftime('%H:%M:%S')}] [叫牌推断] 左家={ls} | 右家={rs}")

                    # 检测「加倍 / 不加倍」阶段（确保本局历史记牌干净，且已出过牌的局中绝不误触发）
                    if (not self.tracker.had_played_in_game) and self.recognizer.is_double_turn(small):
                        if last_phase != "double" or not turn_handled:
                            detected_cards = self.recognizer.recognize_hand(small)
                            hand_ranks = [c.rank for c in detected_cards]
                            role = self.recognizer.detect_role(small)
                            if not opening_ok("加倍", hand_ranks, 20 if role == "landlord" else 17, img):
                                time.sleep(max(0.25, interval))
                                continue
                        last_game_activity_t = time.perf_counter()
                        idle_restart_count = 0
                        lobby_breaker_count = lobby_match_streak = swap_streak = 0
                        pending_nav_id = None
                        _hg_st = health_guard.on_game_started()
                        if _hg_st:
                            print(f"[{time.strftime('%H:%M:%S')}] {_hg_st}")
                        in_bidding_window = False
                        stat_logged_for_game = False
                        if last_phase != "double":
                            opening_failures = 0
                            last_phase, turn_handled, occlusion_retries, turn_settled = "double", False, 0, False
                        if not turn_handled:
                            self.tracker.reset(keep_bids=True)
                            if role in ("landlord", "landlord_up", "landlord_down"):
                                cur_game_role = role
                            btm = self.tracker.resolve_bottom(role, hand_ranks, self.recognizer.recognize_landlord_bottom_cards(small))
                            top_c = self.recognizer.recognize_top_counter(small)
                            out_c = top_c if top_c is not None else self.tracker.remaining_outside(hand_ranks)
                            dz_dbl = (
                                self.douzero_engine.evaluate_double_nn(hand_ranks, role=role, outside_cards=out_c, landlord_bottom_cards=btm)
                                if (self.douzero_engine is not None and self.douzero_engine.available)
                                else None
                            )
                            dbl_action, dbl_wp, dbl_reason = dz_dbl if dz_dbl is not None else evaluate_double(hand_ranks, role=role, landlord_bottom_cards=btm)
                            if (not self.allow_double) or self.recognizer.is_double_card_empty(small):
                                dbl_action = "不加倍"
                                dbl_reason = "已开启不消耗加倍卡模式"
                            print(f"[{time.strftime('%H:%M:%S')}] 加倍阶段 ({role}) | 手牌({len(detected_cards)}张): {' '.join(c.rank for c in detected_cards)}")
                            print(f"  >>> 建议：{dbl_action}（估计胜率 {dbl_wp*100:4.1f}% | {dbl_reason}）")
                            if self.auto_click:
                                target_roi = LAYOUT.btn_bid_roi if dbl_action == "加倍" else LAYOUT.btn_no_bid_roi
                                if not tap_opening(target_roi, dbl_action):
                                    time.sleep(max(0.45, interval))
                                    continue
                            else:
                                print("  >>> [试跑模式] 仅推荐，未自动点击\n")
                            turn_handled = True
                        time.sleep(interval)
                        continue

                    bad_opening = None
                    # 检测「要不起」单按钮界面：先等动画落定并确认完整录完对手牌型/炸弹，再点击要不起
                    if self.recognizer.is_pass_only_turn(small):
                        last_game_activity_t = time.perf_counter()
                        idle_restart_count = 0
                        lobby_breaker_count = lobby_match_streak = swap_streak = 0
                        pending_nav_id = None
                        if last_phase != "pass_only":
                            last_phase, turn_handled, occlusion_retries, turn_settled = "pass_only", False, 0, False
                        if not turn_handled:
                            if not turn_settled:
                                turn_settled = True
                                time.sleep(0.28)
                                continue
                            r_c = self.recognizer.recognize_played_area(small, LAYOUT.right_play_rank_roi)
                            l_c = self.recognizer.recognize_played_area(small, LAYOUT.left_play_rank_roi)
                            # 若 YOLO 漏检稀有大小王导致为空，临时关闭 yolo_model 回退传统切块+竖排JOKER检测一次
                            if not l_c and not r_c and self.recognizer.yolo_model is not None:
                                r_c = self.recognizer.recognize_played_area(small, LAYOUT.right_play_rank_roi, use_yolo=False)
                                l_c = self.recognizer.recognize_played_area(small, LAYOUT.left_play_rank_roi, use_yolo=False)
                            rival_raw = l_c if any(c != "?" for c in l_c) else (r_c if any(c != "?" for c in r_c) else (l_c or r_c))
                            rival_mv = classify_move(rival_raw) if (rival_raw and "?" not in rival_raw) else None
                            # 要不起阶段有 6 秒倒计时：最多等 10 次 × 0.45s（约 4.5 秒）让聊天气泡/特效彻底散去
                            if rival_mv is None and occlusion_retries < 10:
                                if occlusion_retries == 0 and self.yolo_labeler is not None:
                                    self.yolo_labeler.dump_hard(img, f"要不起未录全(左={l_c} 右={r_c})")
                                occlusion_retries += 1
                                print(f"[{time.strftime('%H:%M:%S')}] 要不起·等待气泡/特效散去录牌 ({occlusion_retries}/10)...")
                                time.sleep(0.45)
                                continue
                            self.tracker.resolve_bottom(cur_game_role, (), self.recognizer.recognize_landlord_bottom_cards(small))
                            self.tracker.update([], l_c, r_c, new_turn=True)
                            _po_role = cur_game_role if cur_game_role in ("landlord", "landlord_up", "landlord_down") else self.recognizer.detect_role(small)
                            if cur_game_role == "unknown" and _po_role in ("landlord", "landlord_up", "landlord_down"):
                                cur_game_role = _po_role
                            if rival_mv is not None and self.yolo_labeler is not None and not self.yolo_labeler.reached_limit():
                                po_cards = self.recognizer.recognize_hand(small)
                                po_ranks = tuple(c.rank for c in po_cards)
                                if po_ranks and "?" not in po_ranks and self._validate_hand_physics(po_ranks, None, 0) is None:
                                    self.yolo_labeler.dump_clean(small, po_cards, self.recognizer, ("pass_only", po_ranks, rival_mv.display()))
                            rec_label = rival_mv.display() if rival_mv is not None else "已同步"
                            print(f"[{time.strftime('%H:%M:%S')}] 检测到「要不起」界面（已确认录入: {rec_label}）")
                            if self.auto_click:
                                if not self._confirm_pass(forced=True):
                                    time.sleep(interval)
                                    continue
                                print("  >>> 自动点击：要不起\n")
                            else:
                                print("  >>> [试跑模式] 建议点击：要不起\n")
                            self.tracker._turn_hand = None
                            self.tracker.commit_round(r_c, l_c, role=_po_role)
                            self.tracker.record_my_play(())
                            turn_handled = True
                        time.sleep(interval)
                        continue

                    can_play, _ = self.recognizer.is_my_turn(small)
                    if not can_play:
                        # 离开己方回合，复位触发锁
                        last_phase = "idle"
                        turn_handled = False
                        occlusion_retries = 0
                        turn_settled = False
                        last_turn_signature = None

                        # 优先检测「呵护双眼 请您休息一下」健康提醒弹窗（常直接盖在结算页上）
                        hl_pop = self.recognizer.detect_health_popup(small)
                        if hl_pop is not None:
                            _, hcx, hcy = hl_pop
                            now_t = time.perf_counter()
                            if self.auto_click and (now_t - last_nav_tap_t) >= 2.0:
                                last_nav_tap_t = now_t
                                if not navigation.tap("health", hcx, hcy, "检测到「呵护双眼」休息提醒弹窗 -> 点击「确定」", jitter=4):
                                    time.sleep(1.0)
                                    continue
                                if self.auto_continue:
                                    for _ in range(7):
                                        if _stop_requested:
                                            break
                                        time.sleep(0.5)
                                    _fg_after = self.adb.is_package_foreground("com.tencent.tmgp.sgame") if (not _stop_requested) else None
                                    if (not _stop_requested) and (_fg_after is False):
                                        health_guard.reset()
                                        archive_unsettled("重启或健康保护")
                                        self.tracker.reset()
                                        in_bidding_window = False
                                        pending_settle_label = None
                                        pending_nav_id = None
                                        lobby_match_streak = 0
                                        cooldown_sec = 16.0 * 60.0
                                        resume_clock = time.strftime("%H:%M:%S", time.localtime(time.time() + cooldown_sec))
                                        print(
                                            f"[{time.strftime('%H:%M:%S')}] [强制下线冷却] 点「确定」后王者荣耀已退出"
                                            f"（触发健康系统 15 分钟强制下线），自动静默等待 16 分钟至 {resume_clock} 后重拉游戏..."
                                        )
                                        t_cool_end = time.perf_counter() + cooldown_sec
                                        while (not _stop_requested) and time.perf_counter() < t_cool_end:
                                            _cfg_mtime = self._sync_live_config(_cfg_path, _cfg_mtime)
                                            time.sleep(min(2.0, max(0.2, t_cool_end - time.perf_counter())))
                                        freeze_wd_state.clear()
                                        work_session_start_t = time.perf_counter()
                                        last_game_activity_t = work_session_start_t
                                        idle_restart_count = 0
                                        if not _stop_requested:
                                            self.adb.reconnect()
                                            ok_re = self.adb.launch_package("com.tencent.tmgp.sgame")
                                            if ok_re:
                                                print(f"[{time.strftime('%H:%M:%S')}] [强制下线恢复] 16 分钟冷却结束，已重新拉起王者荣耀，等待自动导航回房开打！")
                                            else:
                                                print(f"[{time.strftime('%H:%M:%S')}] [警告] 强制下线冷却结束后拉起王者荣耀失败，请检查模拟器状态")
                                            time.sleep(5.0)
                                    elif not _stop_requested:
                                        _in_g_now = bool(in_bidding_window or self.recognizer.has_landlord_decided(small))
                                        _hg_msg = health_guard.on_warning_not_kicked(in_game=_in_g_now)
                                        if _hg_msg:
                                            print(f"[{time.strftime('%H:%M:%S')}] {_hg_msg}")
                                else:
                                    time.sleep(1.0)
                            else:
                                time.sleep(interval)
                            continue

                        # 局末战绩统计与自动继续（连续2帧稳定确认防动画误触；未开自动继续时也会自动记录胜负）
                        settle = self.recognizer.detect_settlement_action(small)
                        if settle is not None:
                            last_game_activity_t = time.perf_counter()
                            idle_restart_count = 0
                            in_bidding_window = False
                            s_label, s_roi = settle
                            now_t = time.perf_counter()
                            if (now_t - last_settle_tap_t) >= 3.0:
                                if pending_settle_label == s_label:
                                    if not stat_logged_for_game and not ((now_t - last_settle_tap_t) < 25.0 and cur_game_role == "unknown" and not cur_game_trace):
                                        if cur_game_role == "unknown":
                                            # 仅从本局已确认的出牌恢复身份，不用输赢或叫牌分数猜角色。
                                            observed_roles = {turn.get("role") for turn in cur_game_trace} & {"landlord", "landlord_up", "landlord_down"}
                                            if len(observed_roles) == 1:
                                                cur_game_role = observed_roles.pop()
                                                print(f"[结算身份] 从本局已确认出牌恢复 {cur_game_role}")
                                        res_wl = self.recognizer.detect_settlement_result(small, s_label)
                                        if pending_final:
                                            write_review("pending_final.jsonl", dict(
                                                role=cur_game_role, pending_final=pending_final,
                                                result=res_wl, confirmed=False))
                                            print("[尾手待核] 已识别结算，动作仍未确认，单独留档")
                                            pending_final = None
                                        cur_game_bombs = max(cur_game_bombs, getattr(self.tracker, "bomb_num", 0))
                                        stat_line = self._record_match_result(res_wl, cur_game_role, cur_bid_score, s_label, bombs=cur_game_bombs, endgame=cur_game_endgame, my_bombs=cur_game_my_bombs)
                                        if res_wl == "lose":
                                            _up_msg = self._record_upset_loss(cur_game_role, cur_bid_score, cur_game_bombs, cur_game_my_bombs, cur_game_endgame, cur_game_trace)
                                            if _up_msg:
                                                print(f"[{time.strftime('%H:%M:%S')}] {_up_msg}")
                                        print(f"[{time.strftime('%H:%M:%S')}] {stat_line}")
                                        stat_logged_for_game = True
                                        cur_game_role = "unknown"
                                        cur_bid_score = None
                                        cur_game_bombs = 0
                                        cur_game_my_bombs = 0
                                        cur_game_endgame = False
                                        cur_game_trace.clear()
                                        recog_fail_streak = 0
                                        _vram_msg = self._cleanup_gpu_cache()
                                        if _vram_msg:
                                            print(f"[{time.strftime('%H:%M:%S')}] {_vram_msg}")
                                    health_guard.on_game_ended()
                                    if self.auto_continue and self.auto_click:
                                        _hg_blk, _hg_bmsg = health_guard.should_block_new_game(time.perf_counter())
                                        if _hg_bmsg:
                                            print(f"[{time.strftime('%H:%M:%S')}] {_hg_bmsg}")
                                        if _hg_blk:
                                            self.tracker.reset()
                                            pending_settle_label = None
                                            time.sleep(1.0)
                                            continue
                                        if self._should_take_rest(work_session_start_t, time.perf_counter()):
                                            self.tracker.reset()
                                            work_session_start_t, _cfg_mtime = self._do_scheduled_rest(
                                                work_session_start_t, _cfg_path, _cfg_mtime, freeze_wd_state
                                            )
                                            last_game_activity_t = time.perf_counter()
                                            idle_restart_count = 0
                                            pending_settle_label = None
                                            continue
                                        if self.yolo_labeler is not None and self.yolo_labeler.reached_limit():
                                            print(f"[{time.strftime('%H:%M:%S')}] [YOLO采集] 已达上限 ({self.yolo_labeler.total_clean}/{self.yolo_labeler.max_images} 张)，本局已结束，自动停止续局并退出挂机！")
                                            return
                                        self.tracker.reset()
                                        if navigation.tap("settlement", (s_roi[0]+s_roi[2])/2, (s_roi[1]+s_roi[3])/2,
                                                          f"检测到{s_label} -> 继续下一局", roi=s_roi):
                                            print(f"[{time.strftime('%H:%M:%S')}] 检测到{s_label} -> 自动点击继续下一局")
                                        last_settle_tap_t = now_t
                                        pending_settle_label = None
                                        time.sleep(1.0)
                                        continue
                                    else:
                                        self.tracker.reset()
                                        last_settle_tap_t = now_t
                                        pending_settle_label = None
                                else:
                                    # 首帧命中后先等 0.6s 再复核一帧，确保连胜页左侧「再来一局」按钮已完全淡入，绝不误点「分享」
                                    pending_settle_label = s_label
                                    time.sleep(0.6)
                                    continue
                        else:
                            pending_settle_label = None

                        if self.auto_click and self.auto_continue:
                            _in_tbl = bool(in_bidding_window or self.recognizer.has_landlord_decided(small))
                            nav = self.recognizer.detect_non_game_nav(small, in_table=_in_tbl)
                            if nav is not None:
                                nav_id, ncx, ncy, nav_desc = nav
                                now_t = time.perf_counter()
                                if nav_id in ("qq_qr_login", "login_choose"):
                                    in_bidding_window = False
                                if nav_id == "qq_qr_login":
                                    consecutive_qr = last_qr_seen_t > 0 and now_t - last_qr_seen_t <= 3.0
                                    last_qr_seen_t = now_t
                                    if consecutive_qr and (now_t - last_qr_alert_t) >= 180.0:
                                        last_qr_alert_t = now_t
                                        print(f"[{time.strftime('%H:%M:%S')}] [登录过期告警] 检测到 QQ 扫码授权页，请打开手机网页看板「实时画面」扫码登录！")
                                    pending_nav_id = None
                                    time.sleep(max(interval, 1.0))
                                    continue
                                if nav_id == "login_choose" and last_qr_seen_t > 0.0 and (now_t - last_qr_seen_t) < 25.0:
                                    # 刚扫码退出二维码页，留 25 秒给 QQ 授权回调自动进入选区，绝不抢点「与安卓好友玩」把二维码又拉出来！
                                    pending_nav_id = None
                                    time.sleep(max(interval, 1.0))
                                    continue
                                if nav_id == "ddz_lobby" and self._should_take_rest(work_session_start_t, now_t):
                                    work_session_start_t, _cfg_mtime = self._do_scheduled_rest(
                                        work_session_start_t, _cfg_path, _cfg_mtime, freeze_wd_state
                                    )
                                    last_game_activity_t = time.perf_counter()
                                    idle_restart_count = 0
                                    pending_nav_id = None
                                    continue
                                nav_cd = 6.0 if nav_id in ("start_game", "login_choose", "main_lobby_ddz", "ddz_lobby") else 2.5
                                if nav_id == "main_lobby_swap":
                                    if now_t < swap_breaker_until_t:
                                        pending_nav_id = None
                                        time.sleep(interval)
                                        continue
                                else:
                                    swap_streak = 0
                                if nav_id == "ddz_lobby":
                                    # 胜利动画可能短暂匹配到大厅。身份保留到结算写入或新局开始。
                                    health_guard.on_game_ended()
                                    _hg_blk, _hg_bmsg = health_guard.should_block_new_game(now_t)
                                    if _hg_bmsg:
                                        print(f"[{time.strftime('%H:%M:%S')}] {_hg_bmsg}")
                                    if _hg_blk:
                                        pending_nav_id = None
                                        lobby_match_streak = 0
                                        time.sleep(1.0)
                                        continue
                                    if now_t < lobby_breaker_until_t:
                                        pending_nav_id = None
                                        time.sleep(interval)
                                        continue
                                else:
                                    lobby_match_streak = 0
                                if (now_t - last_nav_tap_t) >= nav_cd:
                                    if pending_nav_id == nav_id:
                                        # 只有此前成功发送且等待冷却、复核两帧仍停在同一页面，才触发熔断。
                                        if nav_id == "main_lobby_swap":
                                            if swap_streak >= 4:
                                                navigation.incident("swap", img, cap_source)
                                                swap_breaker_until_t = now_t + 60.0
                                                swap_streak = 0
                                                print(f"[{time.strftime('%H:%M:%S')}] [自动导航熔断] 主大厅切换已连续触发 4 次，暂停切换 60 秒防止活锁")
                                                pending_nav_id = None
                                                time.sleep(interval)
                                                continue
                                        elif nav_id == "ddz_lobby":
                                            if lobby_match_streak >= 6:
                                                navigation.incident("match", img, cap_source)
                                                lobby_match_streak = 0
                                                lobby_breaker_count += 1
                                                pending_nav_id = None
                                                last_nav_tap_t = now_t
                                                if lobby_breaker_count >= 2:
                                                    lobby_breaker_count = 0
                                                    lobby_breaker_until_t = 0.0
                                                    print(f"[{time.strftime('%H:%M:%S')}] [自动导航熔断] 斗地主大厅「开始匹配」已连续触发 2 轮熔断，强退并重启王者荣耀恢复挂机...")
                                                    archive_unsettled("重启或健康保护")
                                                    self.tracker.reset()
                                                    in_bidding_window = False
                                                    pending_settle_label = None
                                                    self.adb.reconnect()
                                                    self.adb.force_stop_package("com.tencent.tmgp.sgame")
                                                    time.sleep(2.5)
                                                    if self.adb.launch_package("com.tencent.tmgp.sgame"):
                                                        print(f"[{time.strftime('%H:%M:%S')}] [自动导航熔断] 已重新拉起王者荣耀，等待自动导航回房开打...")
                                                    else:
                                                        print(f"[{time.strftime('%H:%M:%S')}] [看门狗自愈-失败] 大厅熔断重拉王者荣耀失败，请检查模拟器状态")
                                                    time.sleep(5.0)
                                                    continue
                                                lobby_breaker_until_t = now_t + 90.0
                                                print(f"[{time.strftime('%H:%M:%S')}] [自动导航熔断] 斗地主大厅「开始匹配」已连续点击 6 次仍未进局（第 {lobby_breaker_count}/2 轮），发送返回键并暂停匹配 90 秒防止空点死循环")
                                                self.adb.send_keyevent(4)
                                                time.sleep(2.0)
                                                continue
                                        sent = navigation.tap(nav_id, ncx, ncy, nav_desc)
                                        last_nav_tap_t = time.perf_counter()
                                        pending_nav_id = None
                                        if not sent:
                                            if navigation.failures == 3:
                                                navigation.incident("adb", img, cap_source)
                                            time.sleep(min(10.0, 1.5 * navigation.failures))
                                            continue
                                        if nav_id == "ddz_lobby":
                                            lobby_match_streak += 1
                                        elif nav_id == "main_lobby_swap":
                                            swap_streak += 1
                                        time.sleep(1.5)
                                        continue
                                    else:
                                        pending_nav_id = nav_id
                                        time.sleep(0.6)
                                        continue
                            else:
                                pending_nav_id = None
                        if self.recognizer.has_landlord_decided(small):
                            _cur_th = self._frame_thumbnail(small)
                            _mad_ok = (
                                idle_prev_thumb is None
                                or idle_prev_thumb.shape != _cur_th.shape
                                or float(np.mean(np.abs(_cur_th.astype(np.int16) - idle_prev_thumb.astype(np.int16)))) >= 1.2
                            )
                            if _mad_ok:
                                idle_prev_thumb = _cur_th
                                left_c = self.recognizer.recognize_played_area(small, LAYOUT.left_play_rank_roi)
                                right_c = self.recognizer.recognize_played_area(small, LAYOUT.right_play_rank_roi)
                                self.tracker.update([], left_c, right_c)
                        time.sleep(interval)
                        continue
                    pending_settle_label = None

                    stat_logged_for_game = False
                    if last_phase != "play":
                        last_phase, turn_handled, occlusion_retries, turn_settled = "play", False, 0, False
                    # 已在本回合处理过：只要按钮还没消失就不再重复识别/请求
                    if turn_handled:
                        time.sleep(interval)
                        continue

                    if not turn_settled:
                        # 刚轮到自己时先等 250ms 让发牌/理牌/出牌动画完全落定，避免急着点偏
                        turn_settled = True
                        time.sleep(0.25)
                        continue

                    # 刚轮到自己出牌：精确识别一次并给出/执行最高胜率决策
                    last_game_activity_t = time.perf_counter()
                    idle_restart_count = 0
                    lobby_breaker_count = lobby_match_streak = swap_streak = 0
                    pending_nav_id = None
                    _hg_st = health_guard.on_game_started()
                    if _hg_st:
                        print(f"[{time.strftime('%H:%M:%S')}] {_hg_st}")
                    _locked = cur_game_role if cur_game_role in ("landlord", "landlord_up", "landlord_down") else None
                    can_play, detected_cards, rival_move, ranked = self.decide_from_image(small, locked_role=_locked)
                    t2 = time.perf_counter()
                    phases = self.last_decision_ms
                    vision_ms = phases.get("vision", 0.0)
                    model_ms = phases.get("primary", 0.0) + phases.get("resnet", 0.0)
                    search_ms = phases.get("chain", 0.0) + phases.get("pimc", 0.0)
                    ahead_ms = phases.get("lookahead", 0.0)
                    other_ms = max(0.0, (t2 - t1) * 1000.0 - sum(phases.values()))
                    hand_ranks = tuple(c.rank for c in detected_cards)
                    rival_str = rival_move.display() if rival_move else "自由领出"
                    phys_err = self.last_hand_error or self._check_current_hand(
                        hand_ranks, self.last_outside if self.last_counter_source == "顶部记牌器" else None
                    )

                    # 出牌阶段有 15 秒倒计时：若本帧有 '?'、物理冲突或聊天气泡/特效遮挡，最多等 22 次 × 0.5s（约 11 秒）让遮挡完全消失（留足末尾选牌点击余量）
                    has_occlusion = ("?" in hand_ranks) or (phys_err is not None) or (rival_move is not None and rival_move.move_type == "unknown")
                    if has_occlusion and occlusion_retries < 22:
                        if occlusion_retries == 0 and self.yolo_labeler is not None:
                            self.yolo_labeler.dump_hard(img, phys_err or "对手牌型未认全")
                        occlusion_retries += 1
                        hint = phys_err or "疑似气泡/特效遮挡"
                        print(f"[{time.strftime('%H:%M:%S')}] {hint}，0.5s 后自动重抓复检 ({occlusion_retries}/22)...")
                        time.sleep(0.5)
                        continue

                    sig = (hand_ranks, rival_str)

                    if self.yolo_labeler is not None and not has_occlusion:
                        self.yolo_labeler.dump_clean(small, detected_cards, self.recognizer, sig)

                    if phys_err or not ranked or not can_play:
                        # 超过重试次数也不能放行，等待下一回合或人工处理。
                        if self.auto_click:
                            recog_fail_streak += 1
                        print(f"[校验拦截] {phys_err or '无有效决策'}，本回合不点击")
                        if recog_fail_streak >= 6:
                            print("[故障熔断] 连续6次校验失败，停止挂机")
                            sys.exit(2)
                        turn_handled = True
                        time.sleep(interval)
                        continue
                    if sig == last_turn_signature:
                        time.sleep(interval)
                        continue

                    hand_str = " ".join(hand_ranks)
                    best_move, best_wp, best_reason = ranked[0]
                    key_ranks = list(reversed(RANK_ORDER)) if sum(self.last_outside.values()) <= 8 else ["BJ", "SJ", "2", "A", "K", "Q", "J"]
                    key_str = " ".join(
                        f"{DISPLAY_NAME.get(r, r)}:{self.last_outside.get(r, 0)}"
                        for r in key_ranks
                        if self.last_outside.get(r, 0) > 0
                    )
                    bombs = [r for r in RANK_ORDER[:13] if self.last_outside.get(r, 0) == 4]
                    bomb_str = (" | 潜在炸弹:" + ",".join(bombs)) if bombs else ""
                    btm_str = (" | 地主底牌:" + " ".join(self.last_bottom_cards)) if self.last_bottom_cards else ""
                    is_unresolved = rival_move is not None and rival_move.move_type == "unknown"
                    display_counts = self._unresolved_counts if is_unresolved else self.last_opp_counts
                    dl, dr = ("?" if n is None else str(n) for n in display_counts)
                    counter_text = "记牌器未读" if self.last_counter_source == "本帧未读" else f"{self.last_counter_source}[{key_str or '无'}]"
                    outside_summary = f"对手剩牌(左{dl}/右{dr}) | {counter_text}{btm_str}{bomb_str}"

                    if cur_game_role in ("landlord", "landlord_up", "landlord_down"):
                        _play_role = cur_game_role
                    else:
                        _play_role = self.recognizer.detect_role(small)
                        if _play_role in ("landlord", "landlord_up", "landlord_down"):
                            cur_game_role = _play_role
                    role_cn = {"landlord": "地主", "landlord_up": "农民(地主上家)", "landlord_down": "农民(地主下家)"}.get(_play_role, "未知")
                    print(
                        f"[{time.strftime('%H:%M:%S')}] 轮到出牌 [{role_cn}] "
                        f"(截屏 {(t1-t0)*1000:.0f}ms + 视觉 {vision_ms:.1f}ms + 模型 {model_ms:.1f}ms + "
                        f"残局 {search_ms:.1f}ms + 前瞻 {ahead_ms:.1f}ms + 其他 {other_ms:.1f}ms) | "
                        f"手牌({len(detected_cards)}张): {hand_str}"
                    )
                    src_tag = f" (回 {self.last_rival_source})" if self.last_rival_source else ""
                    print(f"  对手牌型: {rival_str}{src_tag} | {outside_summary}")
                    print("  胜率 Top 3 候选:")
                    for i, (mv, wp, rsn) in enumerate(ranked[:3], 1):
                        print(f"    {i}. {mv.display():<16} 估计胜率 {wp*100:5.1f}%  ({rsn})")

                    cur_game_bombs = max(cur_game_bombs, getattr(self.tracker, "bomb_num", 0))
                    if self.auto_click:
                        if rival_move is not None and rival_move.move_type == "unknown":
                            recog_fail_streak += 1
                            print(f"  >>> [安全保护 {recog_fail_streak}/6] 对手牌型未完整识别，跳过本次自动点击，请检查模板或手动出牌\n")
                            if recog_fail_streak >= 6:
                                print(f"[{time.strftime('%H:%M:%S')}] [故障熔断] 连续 {recog_fail_streak} 次对手牌型未完整识别，已自动暂停挂机防止误出牌！")
                                sys.exit(2)
                        else:
                            recog_fail_streak = 0
                            print(f"  >>> 准备出牌: {best_move.display()}\n")
                            self._final_deferred = False
                            _exec_ok = self.execute_move(best_move, detected_cards, is_lead=(rival_move is None), cur_img=small)
                            if _exec_ok:
                                pending_final = None
                                print(f"  >>> 自动执行出牌: {best_move.display()}")
                                print(f"  >>> [余牌确认] 剩余 {len(hand_ranks) - len(best_move.cards)} 张")
                                cur_game_trace.append({
                                    "t": time.strftime("%H:%M:%S"),
                                    "hand": list(hand_ranks),
                                    "rival": rival_str,
                                    "opp_n": [int(self.last_opp_counts[0]), int(self.last_opp_counts[1])],
                                    "outside_n": int(sum(self.last_outside.values())),
                                    "chosen": best_move.display(),
                                    "role": _play_role,
                                    "timing_ms": {k: round(v, 2) for k, v in dict(phases, capture=(t1-t0)*1000, other=other_ms).items()},
                                    "wp": round(float(best_wp), 4),
                                    "top3": [{"mv": mv.display(), "wp": round(float(wp), 4), "rsn": rsn[:64]} for mv, wp, rsn in ranked[:3]],
                                })
                                if any(k in best_reason for k in ("残局精算", "残局明牌精算", "残局明牌必胜", "残局数学必胜")):
                                    cur_game_endgame = True
                                if best_move.move_type in ("bomb", "rocket"):
                                    cur_game_bombs += 1
                                    cur_game_my_bombs += 1
                                self.tracker.commit_round(
                                    self.recognizer.recognize_played_area(small, LAYOUT.right_play_rank_roi),
                                    self.recognizer.recognize_played_area(small, LAYOUT.left_play_rank_roi),
                                    role=_play_role,
                                )
                                self.tracker.record_my_play(best_move.cards if best_move.move_type != "pass" else ())
                                if best_move.move_type in ("bomb", "rocket"):
                                    time.sleep(2.0)
                            else:
                                self.tracker._turn_hand = None
                                if self._final_deferred:
                                    pending_final = dict(t=time.strftime("%H:%M:%S"), hand=list(hand_ranks),
                                                         chosen=best_move.display(), rival=rival_str)
                                    print("[尾手待核] 牌桌已消失，等待结算，不补点")
                                    turn_handled = True
                                    time.sleep(interval)
                                    continue
                                print(f"[{time.strftime('%H:%M:%S')}] [出牌跳过] 未确认执行结果，等待下一帧重检")
                                time.sleep(0.4)
                                continue
                    else:
                        print(f"  >>> [试跑模式] 推荐出牌: {best_move.display()}（本回合仅提示一次，等你出完下一轮再触发）\n")

                    turn_handled = True
                    last_turn_signature = sig
                    time.sleep(interval)
                except Exception as _loop_exc:
                    _frame_ok = False
                    loop_err_streak += 1
                    import traceback as _tb
                    print(f"[{time.strftime('%H:%M:%S')}] [主循环异常 {loop_err_streak}/10] {_loop_exc}", file=sys.stderr)
                    _tb.print_exc(limit=4, file=sys.stderr)
                    self._cleanup_gpu_cache()
                    if loop_err_streak >= 10:
                        print(f"[{time.strftime('%H:%M:%S')}] [故障熔断] 主循环连续异常 10 次无法自愈，安全退出！", file=sys.stderr)
                        raise
                    time.sleep(max(interval, 1.0))
                finally:
                    if _frame_ok:
                        loop_err_streak = 0
        except KeyboardInterrupt:
            print("\n已手动停止自动出牌程序。")
        finally:
            archive_unsettled("助手退出")
            if os.name == "nt":
                try:
                    import ctypes as _ct
                    _ct.windll.kernel32.SetThreadExecutionState(0x80000000)  # type: ignore[attr-defined]
                except Exception:
                    pass


# =============================================================================
# 8. 命令行入口
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="王者荣耀斗地主 ADB 实时识别与最高胜率自动出牌程序")
    parser.add_argument("--device", type=str, default=None, help="指定 ADB 设备序列号（单设备可省略）")
    parser.add_argument("--adb-path", type=str, default="adb", help="指定 adb.exe 完整路径")
    parser.add_argument("--no-bid", action="store_true", help="关闭自动叫/抢地主")
    parser.add_argument("--no-double", action="store_true", help="加倍阶段一律选不加倍（不消耗加倍卡）")
    parser.add_argument("--templates", type=str, default="./templates", help="牌面数字模板目录路径")
    parser.add_argument("--douzero-dir", type=str, default=None, help="可选：DouZero 预训练权重目录（支持 wp/ 与 adp/ 子目录）")
    parser.add_argument("--model-mode", type=str, choices=["wp", "adp"], default="wp", help="出牌模式：wp=稳赢上星，adp=高倍率冲分")
    parser.add_argument("--use-ocr", action="store_true", help="启用 rapidocr-onnxruntime 作为识别兜底")
    parser.add_argument("--yolo-model", type=str, default=None, help="YOLO11n 牌面检测模型路径（如 ./models/ddz_yolo.pt，存在时自动启用）")
    parser.add_argument("--interval", type=float, default=0.2, help="ADB 截屏轮询间隔（秒）")
    parser.add_argument("--freeze-watchdog", type=float, default=180.0, help="画面冻结看门狗阈值（秒），连续静止超此时长则触发告警，0=关闭（默认 180）")
    parser.add_argument("--rest-every-min", type=float, default=0.0, help="定时休息间隔（分钟），连续挂机满该时长后在局间自动暂停，0=关闭（默认 0）")
    parser.add_argument("--rest-duration-min", type=float, default=15.0, help="每次定时休息时长（分钟，默认 15）")
    parser.add_argument("--health-warn-extra-games", type=int, default=0, help="收到未强退健康预警后最多再新开几把再停在局间等强退（-1=关闭，0=打完本把即停，默认 0）")
    parser.add_argument("--bid-call-th", type=float, default=None, help="自定义叫地主阈值（留空按 WP 0.00 / ADP +0.16 默认）")
    parser.add_argument("--bid-grab-th", type=float, default=None, help="自定义抢地主阈值（留空按 WP 0.00 / ADP +0.26 默认）")
    parser.add_argument("--resnet-weight", type=float, default=0.90, help="双模型集成中 ResNet 权重（0.0~1.0，默认 0.90 即 10:90）")
    parser.add_argument("--grab-templates", action="store_true", help="直接从当前连接的手机实时截屏并交互式补录新牌面模板")
    parser.add_argument("--window", type=str, default=None, help="高速模式：直接截取电脑投屏窗口（如 --window scrcpy，延迟 <30ms）")
    parser.add_argument("--auto", action="store_true", help="启用自动点击出牌（默认仅打印推荐不点击）")
    parser.add_argument("--auto-continue", action="store_true", help="局末自动继续下一局（连胜页点「再来一局」，结算页点「继续游戏」，防误触分享/退出）")
    parser.add_argument("--dump-yolo", type=str, default=None, help="自动伪标注采集目录（如 --dump-yolo ./yolo_dataset），打牌时自动保存干净图与YOLO标签")
    parser.add_argument("--yolo-max", type=int, default=0, help="YOLO 干净样本采集上限（0 表示不限，达标后打完本局自动停止续局）")
    parser.add_argument("--hard-only", action="store_true", help="仅保存异常疑难帧到 hard_cases/，不再攒普通训练集")
    parser.add_argument("--dry-run", action="store_true", help="试跑模式：实时识别并打印最高胜率方案，不点击")
    parser.add_argument("--test-image", type=str, default=None, help="离线测试单张本地游戏截图")
    parser.add_argument("--hand", type=str, default=None, help="离线测试时可手动指定手牌，如 '2,2,A,K,Q'")
    parser.add_argument("--rival", type=str, default=None, help="离线测试时可手动指定对手上轮出牌，如 '4,5,6,7,8'")
    parser.add_argument("--extract-templates", type=str, default=None, help="从指定截图提取数字模板")
    parser.add_argument("--labels", type=str, default=None, help="配合 --extract-templates 使用的牌面标签（逗号分隔）")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    yolo_path = args.yolo_model
    if not yolo_path and args.douzero_dir:
        m_root = Path(args.douzero_dir)
        for cand_p in (
            m_root / "yolo" / "ddz_yolo.pt",
            m_root / "yolo" / "best.pt",
            m_root / "yolo" / "ddz_yolo.onnx",
            m_root / "ddz_yolo.pt",
            m_root / "best.pt",
            m_root / "ddz_yolo.onnx",
        ):
            if cand_p.is_file():
                yolo_path = str(cand_p)
                break
    recognizer = ScreenRecognizer(templates_dir=args.templates, use_ocr=args.use_ocr, yolo_model_path=yolo_path)

    # 模式 A：从截图提取模板
    if args.extract_templates:
        if not args.labels:
            print("错误：使用 --extract-templates 时必须同时提供 --labels。", file=sys.stderr)
            sys.exit(1)
        labels = [x.strip() for x in args.labels.split(",") if x.strip()]
        n = recognizer.extract_templates_from_image(args.extract_templates, labels, args.templates)
        print(f"成功提取并保存 {n} 张牌面模板到目录：{args.templates}")
        return

    # 模式 B：离线单图测试
    if args.test_image:
        img = cv2.imread(args.test_image)
        if img is None:
            print(f"错误：无法读取测试截图 {args.test_image}", file=sys.stderr)
            sys.exit(1)
        small = img
        if img.shape[1] > 1080:
            scale = 1024.0 / img.shape[1]
            small = cv2.resize(img, (1024, int(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        if recognizer.is_bidding_turn(small) and not args.hand:
            detected = recognizer.recognize_hand(small)
            ranks = [c.rank for c in detected if c.rank != "?"]
            dz = DouZeroWPEngine(args.douzero_dir) if args.douzero_dir else None
            dz_res = dz.evaluate_bid_mc(ranks, num_samples=30) if (dz and dz.available) else None
            act, wp, rsn = dz_res if dz_res is not None else evaluate_bid_landlord(ranks)
            print(f"测试图片: {args.test_image} ({img.shape[1]}x{img.shape[0]})")
            print(f"当前阶段检测: 叫/抢地主阶段")
            print(f"切分手牌数量: {len(detected)} 张 -> {[c.rank for c in detected]}")
            print(f"推荐决策: {act}（估计地主胜率 {wp*100:4.1f}% | {rsn}）")
            return
        if recognizer.is_double_turn(small) and not args.hand:
            detected = recognizer.recognize_hand(small)
            ranks = [c.rank for c in detected if c.rank != "?"]
            role = recognizer.detect_role(small)
            btm = recognizer.recognize_landlord_bottom_cards(small)
            dz = DouZeroWPEngine(args.douzero_dir) if args.douzero_dir else None
            top_c = recognizer.recognize_top_counter(small)
            out_c = top_c if top_c is not None else GameStateTracker().remaining_outside(ranks)
            dz_res = dz.evaluate_double_nn(ranks, role=role, outside_cards=out_c, landlord_bottom_cards=btm) if (dz and dz.available) else None
            act, wp, rsn = dz_res if dz_res is not None else evaluate_double(ranks, role=role, landlord_bottom_cards=btm)
            print(f"测试图片: {args.test_image} ({img.shape[1]}x{img.shape[0]})")
            print(f"当前阶段检测: 加倍阶段 | 身份: {role} | 地主底牌: {btm}")
            print(f"切分手牌数量: {len(detected)} 张 -> {[c.rank for c in detected]}")
            print(f"推荐决策: {act}（估计胜率 {wp*100:4.1f}% | {rsn}）")
            return
        if recognizer.is_pass_only_turn(small) and not args.hand:
            print(f"测试图片: {args.test_image} ({img.shape[1]}x{img.shape[0]})")
            print("当前阶段检测: 要不起界面 -> 自动点击「要不起」")
            return
        bot = AutoPlayBot(adb=None, recognizer=recognizer, douzero_dir=args.douzero_dir, auto_click=False)
        manual_hand = [x.strip().upper() for x in args.hand.split(",")] if args.hand else None
        manual_rival = [x.strip().upper() for x in args.rival.split(",")] if args.rival else None
        can_play, detected, rival_move, ranked = bot.decide_from_image(img, manual_hand, manual_rival)
        role = recognizer.detect_role(img)

        print(f"测试图片: {args.test_image} ({img.shape[1]}x{img.shape[0]})")
        print(f"当前回合检测: {'轮到自己出牌' if can_play else '等待中'} | 识别身份: {role}")
        print(f"切分手牌数量: {len(detected)} 张 -> {[c.rank for c in detected]}")
        key_ranks = ["BJ", "SJ", "2", "A", "K", "Q", "J"]
        key_str = " ".join(f"{DISPLAY_NAME.get(r, r)}:{bot.last_outside.get(r, 0)}" for r in key_ranks if bot.last_outside.get(r, 0) > 0)
        bombs = [r for r in RANK_ORDER[:13] if bot.last_outside.get(r, 0) == 4]
        bomb_str = (" | 潜在炸弹:" + ",".join(bombs)) if bombs else ""
        btm_str = (" | 地主底牌:" + " ".join(bot.last_bottom_cards)) if bot.last_bottom_cards else ""
        src_tag = f" (回 {bot.last_rival_source})" if bot.last_rival_source else ""
        print(f"对手上轮牌型: {rival_move.display() if rival_move else '自由领出'}{src_tag}")
        print(f"对手剩牌: 左{bot.last_opp_counts[0]} / 右{bot.last_opp_counts[1]} | {bot.last_counter_source}: [{key_str or '无'}]{btm_str}{bomb_str}")
        if bot.last_hand_error:
            print(f"[校验拦截] {bot.last_hand_error}")
            return
        print("最高胜率出牌推荐 (Top 5):")
        for idx, (mv, wp, reason) in enumerate(ranked[:5], 1):
            print(f"  {idx}. {mv.display():<16} 估计胜率 {wp*100:5.1f}%  | {reason}")
        return

    # 模式 B2：实时从手机抓图补录新牌面模板
    if args.grab_templates:
        adb = ADBController(device_id=args.device, adb_path=args.adb_path)
        adb.check_connection()
        img = adb.capture_screen(fast_raw=True)
        if img.shape[1] > 1080:
            scale = 1024.0 / img.shape[1]
            img = cv2.resize(img, (1024, int(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        n = recognizer.grab_missing_templates(img, args.templates)
        print(f"已补录保存 {n} 张新模板到目录：{args.templates}")
        return

    # 模式 C：ADB 实时运行
    adb = ADBController(device_id=args.device, adb_path=args.adb_path)
    win_cap = WindowCapturer(args.window) if args.window else None
    auto_mode = bool(args.auto) and not bool(args.dry_run)
    bot = AutoPlayBot(
        adb=adb,
        recognizer=recognizer,
        douzero_dir=args.douzero_dir,
        adp_mode=(args.model_mode == "adp"),
        dump_yolo_dir=args.dump_yolo,
        yolo_max=args.yolo_max,
        hard_only=args.hard_only,
        auto_click=auto_mode,
        window_capturer=win_cap,
        allow_bid=not args.no_bid,
        allow_double=not args.no_double,
        auto_continue=bool(args.auto_continue),
        freeze_watchdog_sec=args.freeze_watchdog,
        rest_every_min=args.rest_every_min,
        rest_duration_min=args.rest_duration_min,
        health_warn_extra_games=args.health_warn_extra_games,
        bid_call_th=args.bid_call_th,
        bid_grab_th=args.bid_grab_th,
        resnet_weight=args.resnet_weight,
    )
    bot.run_loop(interval=args.interval)


if __name__ == "__main__":
    main()
