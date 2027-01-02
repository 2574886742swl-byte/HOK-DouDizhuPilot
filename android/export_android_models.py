#!/usr/bin/env python3
r"""
HokDDZHelper Pro v2.0 — PC 一键模型导出脚本 (Windows / Python 3.10+)

直接读取电脑端 .. 下的模型与模板，自动导出并拷贝到本工程的
app/src/main/assets/ 目录：
  1. models/yolo/ddz_yolo.pt   -> assets/yolo/ddz_yolo.onnx   (YOLO11n 640x640, opset=12)
  2. models/wp/*.ckpt          -> assets/wp/*.onnx            (DouZero-WP 3角色, 动态 batch)
  3. models/resnet/*.ckpt      -> assets/resnet/*.onnx        (DouZero-ResNet 3角色, 动态 batch)
  4. models/adp/*.ckpt         -> assets/adp/*.onnx           (DouZero-ADP 3角色, 可选)
  5. models/bid/bid_sl.onnx    -> assets/bid_sl.onnx          (直接拷贝)
  6. templates/*.png           -> assets/templates/*.png      (直接拷贝, 记牌器/底牌/兜底用)

用法：
  python export_android_models.py --pc-root ..
"""

import argparse
import shutil
import sys
from pathlib import Path


def build_douzero_net(x_dim: int):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _DouZeroNet(nn.Module):
        def __init__(self):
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
            h = torch.cat([lstm_out[:, -1, :], x], dim=-1)
            h = F.relu(self.dense1(h))
            h = F.relu(self.dense2(h))
            h = F.relu(self.dense3(h))
            h = F.relu(self.dense4(h))
            h = F.relu(self.dense5(h))
            return self.dense6(h)

    return _DouZeroNet()


def build_douzero_resnet():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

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

        def _make_layer(self, block, planes: int, num_blocks: int, stride: int):
            strides = [stride] + [1] * (num_blocks - 1)
            layers = []
            for s in strides:
                layers.append(block(self.in_planes, planes, s))
                self.in_planes = planes * block.expansion
            return nn.Sequential(*layers)

        def forward(self, z, x):
            out = F.relu(self.bn1(self.conv1(z)))
            out = self.layer1(out)
            out = self.layer2(out)
            out = self.layer3(out)
            out = out.flatten(1)
            x_rep = x.repeat(1, 4)
            out = torch.cat([out, x_rep], dim=-1)
            out = F.leaky_relu(self.linear1(out), negative_slope=0.01)
            out = F.leaky_relu(self.linear2(out), negative_slope=0.01)
            out = F.leaky_relu(self.linear3(out), negative_slope=0.01)
            return self.linear4(out)

    return _DouZeroResNet()


def export_douzero_group(src_dir: Path, dst_dir: Path, label: str) -> int:
    import torch

    if not src_dir.is_dir():
        print(f"[跳过] 未找到 {label} 目录：{src_dir}")
        return 0
    dst_dir.mkdir(parents=True, exist_ok=True)
    specs = {
        "landlord": (373, ["landlord.ckpt", "landlord_weights.ckpt"]),
        "landlord_up": (484, ["landlord_up.ckpt", "landlord_up_weights.ckpt"]),
        "landlord_down": (484, ["landlord_down.ckpt", "landlord_down_weights.ckpt"]),
    }
    ok = 0
    for role, (x_dim, cands) in specs.items():
        ckpt = next((src_dir / n for n in cands if (src_dir / n).is_file()), None)
        if ckpt is None:
            print(f"[跳过] {label}/{role} 未找到权重")
            continue
        net = build_douzero_net(x_dim)
        state = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        net.load_state_dict(state, strict=True)
        net.eval()
        out_onnx = dst_dir / f"{role}.onnx"
        z_dummy = torch.zeros((2, 5, 162), dtype=torch.float32)
        x_dummy = torch.zeros((2, x_dim), dtype=torch.float32)
        torch.onnx.export(
            net,
            (z_dummy, x_dummy),
            str(out_onnx),
            input_names=["z", "x"],
            output_names=["q"],
            dynamic_axes={"z": {0: "batch"}, "x": {0: "batch"}, "q": {0: "batch"}},
            opset_version=12,
            dynamo=False,
        )
        print(f"[成功] {label}/{role}.onnx ({out_onnx.stat().st_size / 1024 / 1024:.2f} MB)")
        ok += 1
    return ok


def export_resnet_group(src_dir: Path, dst_dir: Path) -> int:
    import torch

    if not src_dir.is_dir():
        print(f"[跳过] 未找到 ResNet 目录：{src_dir}")
        return 0
    dst_dir.mkdir(parents=True, exist_ok=True)
    ok = 0
    for role in ("landlord", "landlord_up", "landlord_down"):
        cands = [
            f"{role}_weights.ckpt", f"{role}.ckpt", f"{role}.pth", f"{role}.pt",
            f"resnet_{role}.ckpt", f"resnet_{role}.pth",
        ]
        ckpt = next((src_dir / n for n in cands if (src_dir / n).is_file()), None)
        if ckpt is None:
            print(f"[跳过] resnet/{role} 未找到权重")
            continue
        net = build_douzero_resnet()
        state = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        if isinstance(state, dict):
            for key in ("model_state_dict", "state_dict", "model"):
                if key in state and isinstance(state[key], dict):
                    state = state[key]
                    break
            state = {k.replace("module.", ""): v for k, v in state.items()}
        net.load_state_dict(state, strict=True)
        net.eval()
        out_onnx = dst_dir / f"{role}.onnx"
        z_dummy = torch.zeros((2, 40, 54), dtype=torch.float32)
        x_dummy = torch.zeros((2, 15), dtype=torch.float32)
        torch.onnx.export(
            net,
            (z_dummy, x_dummy),
            str(out_onnx),
            input_names=["z", "x"],
            output_names=["q"],
            dynamic_axes={"z": {0: "batch"}, "x": {0: "batch"}, "q": {0: "batch"}},
            opset_version=12,
            dynamo=False,
        )
        print(f"[成功] resnet/{role}.onnx ({out_onnx.stat().st_size / 1024 / 1024:.2f} MB)")
        ok += 1
    return ok


def export_yolo(models_dir: Path, dst_dir: Path) -> bool:
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_onnx = dst_dir / "ddz_yolo.onnx"
    # 若已有现成 onnx 直接拷贝
    for cand in (models_dir / "yolo" / "ddz_yolo.onnx", models_dir / "ddz_yolo.onnx"):
        if cand.is_file():
            shutil.copy2(cand, dst_onnx)
            print(f"[成功] 直接拷贝 {cand} -> {dst_onnx}")
            return True
    pt = next(
        (p for p in (models_dir / "yolo" / "ddz_yolo.pt", models_dir / "yolo" / "best.pt", models_dir / "ddz_yolo.pt") if p.is_file()),
        None,
    )
    if pt is None:
        print("[跳过] 未找到 ddz_yolo.pt，手机端将自动回退传统模板识别")
        return False
    from ultralytics import YOLO

    model = YOLO(str(pt))
    exported = Path(model.export(format="onnx", imgsz=640, opset=12, simplify=False, dynamic=False))
    shutil.copy2(exported, dst_onnx)
    print(f"[成功] yolo/ddz_yolo.onnx ({dst_onnx.stat().st_size / 1024 / 1024:.2f} MB)")
    return True


def main():
    parser = argparse.ArgumentParser(description="一键导出 PC 模型到 HokDDZHelper Pro Android assets/")
    parser.add_argument("--pc-root", type=str, default=str(Path(__file__).resolve().parent.parent), help="电脑端 geminiddiz 根目录")
    args = parser.parse_args()

    pc_root = Path(args.pc_root)
    models_dir = pc_root / "models"
    tpl_dir = pc_root / "templates"
    assets_dir = Path(__file__).resolve().parent / "app" / "src" / "main" / "assets"

    print(f"PC 模型源目录：{models_dir}")
    print(f"Android 资源目标目录：{assets_dir}\n")

    export_yolo(models_dir, assets_dir / "yolo")
    export_douzero_group(models_dir / "wp", assets_dir / "wp", "wp")
    export_resnet_group(models_dir / "resnet", assets_dir / "resnet")
    export_douzero_group(models_dir / "adp", assets_dir / "adp", "adp")

    bid_onnx = next((p for p in (models_dir / "bid" / "bid_sl.onnx", models_dir / "bid_sl.onnx") if p.is_file()), None)
    if bid_onnx:
        shutil.copy2(bid_onnx, assets_dir / "bid_sl.onnx")
        print(f"[成功] 拷贝 bid_sl.onnx")
    else:
        print("[跳过] 未找到 bid_sl.onnx（将回退 MC 叫地主）")

    if tpl_dir.is_dir():
        dst_tpl = assets_dir / "templates"
        dst_tpl.mkdir(parents=True, exist_ok=True)
        n_tpl = 0
        for png in tpl_dir.glob("*.png"):
            shutil.copy2(png, dst_tpl / png.name)
            n_tpl += 1
        print(f"[成功] 拷贝 {n_tpl} 张牌面模板到 assets/templates/")
    print("\n全部导出完成！现在用 Android Studio 打开本文件夹，直接点击 Build -> Build APK(s) 即可。")


if __name__ == "__main__":
    main()
