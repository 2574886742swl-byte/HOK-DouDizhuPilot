#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
YOLO11n 疑难集实测对比脚本 (test_hard_cases.py)
==============================================
用途：
  扫描 yolo_dataset\hard_cases\ 下所有疑难帧，同时用：
    1. 旧版传统 OpenCV 模板引擎
    2. 新训练的 YOLO11n 视觉引擎 (models\yolo\ddz_yolo.pt)
  逐帧识别「手牌 + 左侧出牌 + 右侧出牌」，统计 '?' 消除率与差异帧，
  并自动把 YOLO 画框效果图输出到 yolo_dataset\hard_cases_vis\ 方便肉眼抽检。

用法（PowerShell）：
  cd <项目目录>
  python test_hard_cases.py
"""

from __future__ import annotations

import argparse
import collections
import sys
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE / "core", _HERE.parent / "core", _HERE.parent):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import hok_ddz_auto as ha


def _check_physical(hand: List[str], left_c: List[str], right_c: List[str]) -> List[str]:
    issues: List[str] = []
    if "?" in hand or "?" in left_c or "?" in right_c:
        issues.append("含未知?")
    if len(hand) > 20:
        issues.append(f"手牌超20({len(hand)})")
    cnt = collections.Counter(hand + left_c + right_c)
    for r, n in cnt.items():
        if r == "?":
            continue
        lim = 1 if r in ("SJ", "BJ") else 4
        if n > lim:
            issues.append(f"{r}超限({n}>{lim})")
    return issues


def _fmt(cards: List[str]) -> str:
    return " ".join(cards) if cards else "-"


def _draw_vis(img: np.ndarray, rec_yolo: ha.ScreenRecognizer, hand_y: List[str], l_y: List[str], r_y: List[str]) -> np.ndarray:
    vis = img.copy()
    boxes = rec_yolo._yolo_detect_all(img, conf=0.28)
    for rk, _cx, _cy, (x1, y1, x2, y2), sc in boxes:
        color = (0, 210, 0) if sc >= 0.60 else (0, 180, 255)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            vis,
            f"{rk} {sc:.2f}",
            (x1, max(14, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
            cv2.LINE_AA,
        )
    banner = f"Hand({len(hand_y)}): {_fmt(hand_y)}  |  L: {_fmt(l_y)}  |  R: {_fmt(r_y)}"
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 28), (20, 20, 20), -1)
    cv2.putText(vis, banner, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def main() -> None:
    ap = argparse.ArgumentParser(description="用 hard_cases 疑难集对比旧模板 vs 新 YOLO11n")
    ap.add_argument("--dir", type=str, default=r".\yolo_dataset\hard_cases", help="疑难集目录")
    ap.add_argument("--yolo", type=str, default=r".\models\yolo\ddz_yolo.pt", help="YOLO11n 权重路径")
    ap.add_argument("--templates", type=str, default=r".\templates", help="模板目录（旧引擎基线）")
    ap.add_argument("--vis-dir", type=str, default=r".\yolo_dataset\hard_cases_vis", help="画框效果图保存目录")
    ap.add_argument("--max-vis", type=int, default=50, help="最多保存多少张画框效果图（默认 50）")
    args = ap.parse_args()

    hard_dir = Path(args.dir).resolve()
    if not hard_dir.is_dir():
        print(f"[错误] 找不到疑难集目录：{hard_dir}")
        sys.exit(1)

    imgs = sorted([p for p in hard_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    if not imgs:
        print(f"[提示] 疑难集目录为空：{hard_dir}")
        sys.exit(0)

    yolo_path = Path(args.yolo).resolve()
    if not yolo_path.is_file():
        print(f"[错误] 找不到 YOLO 权重：{yolo_path}")
        sys.exit(1)

    rec_cv = ha.ScreenRecognizer(templates_dir=args.templates, yolo_model_path=None)
    rec_yolo = ha.ScreenRecognizer(templates_dir=args.templates, yolo_model_path=str(yolo_path))
    if rec_yolo.yolo_model is None:
        print("[错误] YOLO 模型加载失败！")
        sys.exit(1)

    vis_dir = Path(args.vis_dir).resolve()
    vis_dir.mkdir(parents=True, exist_ok=True)

    cv_q_frames = 0
    cv_q_total = 0
    yolo_q_frames = 0
    yolo_q_total = 0
    yolo_phys_bad = 0
    diff_rows: List[Tuple[str, str, str, List[str]]] = []

    t0 = time.perf_counter()
    saved_vis = 0
    for idx, p in enumerate(imgs, 1):
        data = np.fromfile(str(p), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            continue

        # 旧版 OpenCV
        h_cv = [c.rank for c in rec_cv.recognize_hand(img)]
        l_cv = rec_cv.recognize_played_area(img, ha.LAYOUT.left_play_rank_roi)
        r_cv = rec_cv.recognize_played_area(img, ha.LAYOUT.right_play_rank_roi)

        # 新版 YOLO11n
        h_yo = [c.rank for c in rec_yolo.recognize_hand(img)]
        l_yo = rec_yolo.recognize_played_area(img, ha.LAYOUT.left_play_rank_roi)
        r_yo = rec_yolo.recognize_played_area(img, ha.LAYOUT.right_play_rank_roi)

        q_cv = (h_cv + l_cv + r_cv).count("?")
        q_yo = (h_yo + l_yo + r_yo).count("?")
        if q_cv > 0:
            cv_q_frames += 1
            cv_q_total += q_cv
        if q_yo > 0:
            yolo_q_frames += 1
            yolo_q_total += q_yo

        issues = _check_physical(h_yo, l_yo, r_yo)
        if issues:
            yolo_phys_bad += 1

        changed = (h_cv != h_yo) or (l_cv != l_yo) or (r_cv != r_yo)
        if changed or issues:
            cv_s = f"手({len(h_cv)}):{_fmt(h_cv)} | 左:{_fmt(l_cv)} | 右:{_fmt(r_cv)}"
            yo_s = f"手({len(h_yo)}):{_fmt(h_yo)} | 左:{_fmt(l_yo)} | 右:{_fmt(r_yo)}"
            diff_rows.append((p.name, cv_s, yo_s, issues))

        # 优先把有差异或异常的图保存画框图，方便肉眼抽检
        if saved_vis < args.max_vis and (changed or issues or saved_vis < 15):
            vis = _draw_vis(img, rec_yolo, h_yo, l_yo, r_yo)
            ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if ok:
                (vis_dir / p.name).write_bytes(buf.tobytes())
                saved_vis += 1

    dt = time.perf_counter() - t0
    n = len(imgs)
    print(f"\n{'=' * 80}")
    print(f"[疑难集实测报告] 共测 {n} 张 | 耗时 {dt:.1f}s ({dt / max(1, n) * 1000:.1f} ms/张)")
    print(f"{'-' * 80}")
    print(f"  旧版 OpenCV 模板：含 '?' 帧 = {cv_q_frames}/{n} ({cv_q_frames / n * 100:.1f}%) | 总 '?' 数 = {cv_q_total}")
    print(f"  新版 YOLO11n    ：含 '?' 帧 = {yolo_q_frames}/{n} ({yolo_q_frames / n * 100:.1f}%) | 总 '?' 数 = {yolo_q_total}")
    print(f"  新版 YOLO11n 物理异常帧（含 '?' / 手牌>20 / 同点数超4张）：{yolo_phys_bad}/{n}")
    print(f"  画框效果图已保存 {saved_vis} 张至：{vis_dir}")
    print(f"{'=' * 80}")

    if diff_rows:
        show_n = min(25, len(diff_rows))
        print(f"\n[差异 / 异常明细] 共 {len(diff_rows)} 张，展示前 {show_n} 张：")
        for name, cv_s, yo_s, issues in diff_rows[:show_n]:
            tag = f"  <-- [异常: {', '.join(issues)}]" if issues else ""
            print(f"\n* {name}{tag}")
            print(f"    旧模板: {cv_s}")
            print(f"    新YOLO: {yo_s}")
    else:
        print("\n所有帧的新旧识别结果完全一致且无任何物理异常！")


if __name__ == "__main__":
    main()
