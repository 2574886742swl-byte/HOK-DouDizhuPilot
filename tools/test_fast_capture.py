#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Windows 原生高速抓图 vs ADB 截屏 延迟与像素级对齐自检脚本 (test_fast_capture.py)
==============================================================================
用法（PowerShell）：
  cd <项目目录>
  python tools\test_fast_capture.py --window MuMu --device 127.0.0.1:16384
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent if _HERE.name.lower() == "tools" else _HERE
for _p in (_HERE, _ROOT, _ROOT / "core"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import hok_ddz_auto as ha  # type: ignore


def _resolve_adb(cli_adb: str | None) -> str:
    if cli_adb:
        return cli_adb
    for cfg in (_ROOT / "core" / "gui_config.json", _ROOT / "gui_config.json"):
        if cfg.is_file():
            try:
                p = json.loads(cfg.read_text(encoding="utf-8")).get("adb_path", "").strip()
                if p and Path(p).is_file():
                    return p
            except Exception:
                pass
    for cand in (_ROOT / "adb" / "adb.exe",):
        if cand.is_file():
            return str(cand)
    return shutil.which("adb") or "adb"


def main() -> None:
    ap = argparse.ArgumentParser(description="MuMu 原生高速抓图延迟与像素对齐自检")
    ap.add_argument("--window", type=str, default="MuMu", help="窗口标题关键词（默认 MuMu）")
    ap.add_argument("--device", type=str, default="127.0.0.1:16384", help="ADB 设备地址")
    ap.add_argument("--adb", type=str, default=None, help="adb.exe 路径（留空自动查找）")
    ap.add_argument("--runs", type=int, default=5, help="原生抓图连测帧数（默认 5）")
    args = ap.parse_args()

    adb_path = _resolve_adb(args.adb)
    adb = ha.ADBController(device_id=args.device, adb_path=adb_path)
    dev = adb.check_connection()
    print(f"已连接 ADB 设备：{dev} ({adb_path})")

    t0 = time.perf_counter()
    img_adb = adb.capture_screen(fast_raw=True)
    adb_ms = (time.perf_counter() - t0) * 1000.0
    ah, aw = img_adb.shape[:2]
    print(f"[ADB 截屏]  尺寸={aw}x{ah} (宽高比 {aw/ah:.3f}) | 耗时={adb_ms:.1f} ms")

    wc = ha.WindowCapturer(args.window)
    wc.set_target_aspect(aw, ah)

    win_times = []
    img_win = None
    for _ in range(args.runs):
        ts = time.perf_counter()
        frame = wc.capture()
        dt = (time.perf_counter() - ts) * 1000.0
        if frame is not None:
            win_times.append(dt)
            img_win = frame

    if img_win is None:
        print(f"[失败] 未能从包含 '{args.window}' 的窗口抓取到匹配视口（请确认模拟器未最小化）。")
        sys.exit(1)

    wh, ww = img_win.shape[:2]
    avg_win_ms = sum(win_times) / len(win_times)
    speedup = adb_ms / max(avg_win_ms, 0.1)
    print(f"[原生抓图]  命中={wc.last_info} | 尺寸={ww}x{wh} (宽高比 {ww/wh:.3f}) | 均耗={avg_win_ms:.1f} ms ({speedup:.1f}x 提速)")

    # 像素级对齐校验（缩放到统一尺寸后计算相关性与平均绝对误差）
    w_cmp, h_cmp = 640, int(round(640 * ah / aw))
    a_s = cv2.resize(img_adb, (w_cmp, h_cmp), interpolation=cv2.INTER_AREA).astype(np.float32)
    b_s = cv2.resize(img_win, (w_cmp, h_cmp), interpolation=cv2.INTER_AREA).astype(np.float32)
    mae = float(np.mean(np.abs(a_s - b_s)))
    a_z = a_s.ravel() - float(a_s.mean())
    b_z = b_s.ravel() - float(b_s.mean())
    corr = float(np.dot(a_z, b_z) / max(np.linalg.norm(a_z) * np.linalg.norm(b_z), 1e-6))

    print(f"[对齐校验]  相关系数 corr={corr:.4f} | 像素均差 MAE={mae:.2f}")
    if corr >= 0.94:
        print("✅ 像素级对齐验证通过！可以在控制台「极速抓图」输入框填入 MuMu 开启极速模式。")
    else:
        print("⚠️ 画面相关性偏低（可能刚好遇到游戏动画切换，或窗口含多余边框）。建议静止界面再跑一次确认，若仍偏低请留空继续走 ADB。")


if __name__ == "__main__":
    main()