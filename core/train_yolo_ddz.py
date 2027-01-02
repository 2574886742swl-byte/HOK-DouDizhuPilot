#!/usr/bin/env python3
r"""
王者荣耀斗地主 YOLO11n 一键补标清洗、可视化抽检、训练与 ONNX 导出脚本
配合 hok_ddz_auto.py --dump-yolo ./yolo_dataset 使用。
"""

from __future__ import annotations

import argparse
import os
import collections
import random
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

CLASS_NAMES = ["3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2", "SJ", "BJ"]
CLASS_TO_ID = {r: i for i, r in enumerate(CLASS_NAMES)}


def _box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    ua = max(1e-6, (a[2] - a[0]) * (a[3] - a[1])) + max(1e-6, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / ua


def fix_missing_opponent_labels(dataset_dir: Path) -> None:
    """
    自动补标并修复 435 张已有数据集里漏框的对手出牌区（特别是小号 4 与第 2 行折行牌）：
      1. 直接从已有 100% 精准的手牌标注框里自采 15 类干净数字模板（彻底摆脱旧模板损坏问题）；
      2. 扫描 train + val 全部图像的左右对手出牌区（含第 1 行与第 2 行折行）；
      3. 将遗漏的高可信度牌面框（IoU < 0.30）自动补写入对应 .txt 标签文件。
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import hok_ddz_auto as ha

    tpl_size = ha.ScreenRecognizer.TEMPLATE_SIZE
    harvested: Dict[str, List[np.ndarray]] = collections.defaultdict(list)

    splits = [("train", dataset_dir / "images" / "train", dataset_dir / "labels" / "train"),
              ("val", dataset_dir / "images" / "val", dataset_dir / "labels" / "val")]

    # 第一步：从手牌区 (cy > 0.65) 自采每类最多 6 张干净二值模板
    for _, img_dir, lbl_dir in splits:
        if not img_dir.is_dir():
            continue
        for ip in sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))):
            if all(len(harvested[r]) >= 6 for r in CLASS_NAMES):
                break
            lp = lbl_dir / (ip.stem + ".txt")
            if not lp.is_file():
                continue
            img = cv2.imdecode(np.fromfile(str(ip), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            for line in lp.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cid = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:])
                if cy < 0.65 or not (0 <= cid < len(CLASS_NAMES)):
                    continue
                rk = CLASS_NAMES[cid]
                if len(harvested[rk]) >= 6:
                    continue
                x1 = max(0, int((cx - bw / 2) * w))
                y1 = max(0, int((cy - bh / 2) * h))
                x2 = min(w, int((cx + bw / 2) * w))
                y2 = min(h, int((cy + bh / 2) * h))
                if (x2 - x1) < 5 or (y2 - y1) < 10:
                    continue
                ink = ha._binarize_rank_ink(img[y1:y2, x1:x2])
                if int(np.count_nonzero(ink)) < 12:
                    continue
                harvested[rk].append(cv2.resize(ink, tpl_size, interpolation=cv2.INTER_AREA))

    rec = ha.ScreenRecognizer()
    rec.templates = harvested
    got_cnt = {r: len(harvested[r]) for r in CLASS_NAMES}
    print(f"[补标] 已从干净手牌框自采 15 类模板：{got_cnt}")

    opp_rois = [
        ("L1", ha.LAYOUT.left_play_rank_roi, False),
        ("L2", (0.138, 0.268, 0.405, 0.326), True),
        ("R1", ha.LAYOUT.right_play_rank_roi, False),
        ("R2", (0.500, 0.294, 0.820, 0.356), True),
    ]

    total_imgs = 0
    added_total = 0
    added_four = 0
    added_row2 = 0

    for _, img_dir, lbl_dir in splits:
        if not img_dir.is_dir():
            continue
        for ip in sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))):
            lp = lbl_dir / (ip.stem + ".txt")
            if not lp.is_file():
                continue
            img = cv2.imdecode(np.fromfile(str(ip), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            total_imgs += 1
            h, w = img.shape[:2]
            raw_lines = [ln.strip() for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            existing_boxes: List[Tuple[float, float, float, float]] = []
            for ln in raw_lines:
                ps = ln.split()
                if len(ps) == 5:
                    cx, cy, bw, bh = map(float, ps[1:])
                    existing_boxes.append((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))

            new_lines: List[str] = []
            for tag, roi, is_r2 in opp_rois:
                blobs = rec.segment_rank_blobs(img, roi, merge_gap_ratio=0.0044, min_blob_width_ratio=0.005, max_merge_width_ratio=0.027)
                if not blobs:
                    continue
                # 纯白牌底过滤，防止把背景/人物误标进去
                valid_blobs = []
                for b_it in blobs:
                    bx1, by1, bx2, by2, _ = b_it
                    min_h = max(12, int(h * 0.037)) if is_r2 else 12
                    if (by2 - by1) < min_h:
                        continue
                    body = img[min(h - 1, by2):min(h, by2 + max(14, int(h * 0.105))), bx1:bx2]
                    if body.size > 0:
                        bb, bg, br = body[:, :, 0].astype(np.int16), body[:, :, 1].astype(np.int16), body[:, :, 2].astype(np.int16)
                        pw = float(((br > 192) & (bg > 192) & (bb > 192) & ((np.maximum(np.maximum(br, bg), bb) - np.minimum(np.minimum(br, bg), bb)) < 25)).mean())
                        if pw < 0.20:
                            continue
                    valid_blobs.append(b_it)

                for x1, y1, x2, y2, patch in valid_blobs:
                    nb = (x1 / w, y1 / h, x2 / w, y2 / h)
                    if any(_box_iou(nb, eb) > 0.25 for eb in existing_boxes):
                        continue
                    bgr_p = img[y1:y2, x1:x2]
                    rk, sc = rec._match_patch(patch, bgr_p, min_score=0.36)
                    if rk not in CLASS_TO_ID or sc < 0.36:
                        continue
                    cid = CLASS_TO_ID[rk]
                    cx = ((x1 + x2) / 2.0) / w
                    cy = ((y1 + y2) / 2.0) / h
                    bw = max(1, x2 - x1) / float(w)
                    bh = max(1, y2 - y1) / float(h)
                    new_lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                    existing_boxes.append(nb)
                    added_total += 1
                    if rk == "4":
                        added_four += 1
                    if is_r2:
                        added_row2 += 1

            if new_lines:
                lp.write_text("\n".join(raw_lines + new_lines) + "\n", encoding="utf-8")

    # 清除旧 cache 让 YOLO 下次重训时重新扫描补标后的标签
    for cf in (dataset_dir / "labels").glob("*.cache"):
        cf.unlink(missing_ok=True)
    print(f"[补标完成] 共扫描 {total_imgs} 张图：补齐 {added_total} 个遗漏对手牌框（含小号 '4' 共 {added_four} 个，第2行折行牌 {added_row2} 个）！")


def split_train_val(dataset_dir: Path, val_ratio: float = 0.15, seed: int = 42) -> None:
    img_tr = dataset_dir / "images" / "train"
    lbl_tr = dataset_dir / "labels" / "train"
    img_va = dataset_dir / "images" / "val"
    lbl_va = dataset_dir / "labels" / "val"
    img_va.mkdir(parents=True, exist_ok=True)
    lbl_va.mkdir(parents=True, exist_ok=True)

    existing_val = list(img_va.glob("*.jpg")) + list(img_va.glob("*.png"))
    all_imgs = sorted(list(img_tr.glob("*.jpg")) + list(img_tr.glob("*.png")))
    total = len(all_imgs) + len(existing_val)
    if total < 10:
        print(f"[警告] 当前仅采集到 {total} 张图，建议至少打几把攒够 200+ 张再正式训练。")
        return

    target_val = max(2, int(total * val_ratio))
    need_val = target_val - len(existing_val)
    if need_val <= max(5, int(total * 0.02)):
        print(f"[切分] 当前 train={len(all_imgs)} 张 / val={len(existing_val)} 张（比例已达标），跳过补充切分。")
        return

    rng = random.Random(seed)
    rng.shuffle(all_imgs)
    n_val = min(need_val, len(all_imgs) // 3)
    for ip in all_imgs[:n_val]:
        lp = lbl_tr / (ip.stem + ".txt")
        shutil.move(str(ip), str(img_va / ip.name))
        if lp.is_file():
            shutil.move(str(lp), str(lbl_va / lp.name))
    print(f"[切分] 已划出 {n_val} 张验证集（剩余 {len(all_imgs) - n_val} 张训练集）。")


def preview_labels(dataset_dir: Path, count: int = 10) -> None:
    img_dir = dataset_dir / "images" / "train"
    lbl_dir = dataset_dir / "labels" / "train"
    out_dir = dataset_dir / "preview"
    out_dir.mkdir(parents=True, exist_ok=True)

    imgs = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))[:count]
    if not imgs:
        print(f"[提示] {img_dir} 里还没有采集到的图片。")
        return

    for ip in imgs:
        img = cv2.imdecode(np.fromfile(str(ip), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        lp = lbl_dir / (ip.stem + ".txt")
        if lp.is_file():
            for line in lp.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cid = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:])
                x1 = int((cx - bw / 2) * w)
                y1 = int((cy - bh / 2) * h)
                x2 = int((cx + bw / 2) * w)
                y2 = int((cy + bh / 2) * h)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 0), 2)
                name = CLASS_NAMES[cid] if 0 <= cid < len(CLASS_NAMES) else str(cid)
                cv2.putText(img, name, (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        ok, enc = cv2.imencode(".jpg", img)
        if ok:
            (out_dir / ip.name).write_bytes(enc.tobytes())
    print(f"[抽检] 已生成 {len(imgs)} 张带框预览图到：{out_dir}")


def train_and_export(dataset_dir: Path, model_name: str, epochs: int, imgsz: int, batch: int, do_export: bool) -> None:
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError:
        print("[错误] 请先安装 ultralytics：pip install ultralytics")
        return

    data_yaml = dataset_dir / "data.yaml"
    if not data_yaml.is_file():
        print(f"[错误] 找不到 {data_yaml}，请先运行 hok_ddz_auto.py --dump-yolo 采集数据。")
        return

    split_train_val(dataset_dir)
    model = YOLO(model_name)
    mode = os.environ.get("HOK_COMPUTE_MODE", "auto")
    device_args = {"device": "cpu"} if mode == "cpu" else ({"device": 0} if mode == "gpu" else {})
    results = model.train(
        **device_args,
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        mosaic=0.2,
        erasing=0.0,
        hsv_v=0.30,
        fliplr=0.0,
        flipud=0.0,
        workers=0,
        amp=False,
        cache=False,
        plots=False,
        deterministic=False,
        exist_ok=True,
        project=str(dataset_dir / "runs"),
        name="ddz_yolo11n",
    )
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    print(f"[训练完成] 最佳权重：{best_pt}")

    if do_export and best_pt.is_file():
        best_model = YOLO(str(best_pt))
        onnx_path = best_model.export(format="onnx", imgsz=imgsz, opset=17, simplify=False)
        print(f"[导出完成] 安卓/PC 通用 ONNX 模型：{onnx_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="斗地主 YOLO11n 自动补标、抽检、训练与 ONNX 导出工具")
    ap.add_argument("--dataset", type=str, default="./yolo_dataset", help="由 hok_ddz_auto.py --dump-yolo 生成的数据集目录")
    ap.add_argument("--fix-labels", action="store_true", help="从干净手牌自采模板，自动补齐遗漏的对手出牌区小号4与折行牌框")
    ap.add_argument("--preview", type=int, default=0, help="生成 N 张带框预览图用于肉眼抽检自动标注精度")
    ap.add_argument("--train", action="store_true", help="启动 YOLO11n 训练")
    ap.add_argument("--export", action="store_true", help="训练后自动导出单文件 ONNX 模型")
    ap.add_argument("--model", type=str, default="yolo11n.pt", help="基础模型（默认 yolo11n.pt，也可传 best.pt 做快速微调）")
    ap.add_argument("--epochs", type=int, default=80, help="训练轮数（默认 80）")
    ap.add_argument("--imgsz", type=int, default=640, help="输入尺寸（默认 640）")
    ap.add_argument("--batch", type=int, default=16, help="批大小（默认 8）")
    args = ap.parse_args()

    ds = Path(args.dataset).resolve()
    if args.fix_labels:
        fix_missing_opponent_labels(ds)
    if args.preview > 0:
        preview_labels(ds, args.preview)
    if args.train:
        train_and_export(ds, args.model, args.epochs, args.imgsz, args.batch, args.export)


if __name__ == "__main__":
    main()
