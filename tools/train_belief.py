#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
斗地主暗牌信念网络 (BeliefNet v2 — 轻量化防过拟合版) 训练与评测脚本
========================================================================
改进点（针对 v1 在 ~5k 局数据上 Epoch 1 即过拟合的问题）：
  1. 轻量化容量：2层 GRU(19 -> 128) + 2层 ResBlock(192)，参数量从 1.1M 压至 ~260K；
  2. 强正则与稳健学习率：Dropout=0.25、weight_decay=1e-3、默认 lr=6e-4 + CosineAnnealing；
  3. 早停机制 (Early Stopping)：连续 patience 轮 Val NLL 不刷新最优自动停止，避免白烧显卡；
  4. 权重元数据自描述：保存 hidden / gru_hidden / num_blocks / dropout，完全向后兼容旧版 v1 权重。

用法（PowerShell）：
  cd <项目目录>
  python tools\train_belief.py --data data\belief_5k.npz --out models\belief\belief_net_v2.pt --epochs 25
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

STATIC_DIM = 102
HIST_STEP_DIM = 19


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class BeliefNet(nn.Module):
    """预测外面 15 种牌落在左家的精确概率 p_left[0..14]。"""

    def __init__(
        self,
        static_dim: int = STATIC_DIM,
        hist_dim: int = HIST_STEP_DIM,
        hidden: int = 192,
        gru_hidden: int = 128,
        num_blocks: int = 2,
        dropout: float = 0.25,
        static_hidden: Optional[int] = None,
    ):
        super().__init__()
        self.static_dim = static_dim
        self.hist_dim = hist_dim
        self.hidden = hidden
        self.gru_hidden = gru_hidden
        self.num_blocks = num_blocks
        self.dropout = dropout
        s_hid = static_hidden if static_hidden is not None else hidden
        self.static_hidden = s_hid

        self.gru = nn.GRU(
            hist_dim,
            gru_hidden,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.static_enc = nn.Sequential(
            nn.Linear(static_dim, s_hid),
            nn.LayerNorm(s_hid),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.proj = nn.Linear(gru_hidden * 2 + s_hid, hidden)
        self.blocks = nn.Sequential(*[ResBlock(hidden, dropout=dropout) for _ in range(num_blocks)])
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, 15),
        )

    def forward(self, static: torch.Tensor, hist: torch.Tensor) -> torch.Tensor:
        gru_out, h_n = self.gru(hist)
        h_last = h_n[-1]                         # (B, gru_hidden)
        h_max = gru_out.max(dim=1).values        # (B, gru_hidden)
        s_feat = self.static_enc(static)         # (B, s_hid)
        x = self.proj(torch.cat([h_last, h_max, s_feat], dim=-1))
        x = self.blocks(x)
        delta_logits = self.head(x)              # (B, 15)

        # 均匀先验基准残差：static[:, 98] = left_n / (left_n + right_n)
        prior_p = static[:, 98:99].clamp(0.02, 0.98)
        prior_logit = torch.log(prior_p / (1.0 - prior_p))
        return delta_logits + prior_logit


def build_belief_net_from_ckpt(ckpt: Dict, device: torch.device) -> BeliefNet:
    """自动兼容 v1 (hidden=384, gru=192, blocks=3, static_enc无Dropout) 与 v2 权重加载。"""
    sd = ckpt["state_dict"]
    if "hidden" in ckpt:
        net = BeliefNet(
            static_dim=int(ckpt.get("static_dim", STATIC_DIM)),
            hist_dim=int(ckpt.get("hist_step_dim", HIST_STEP_DIM)),
            hidden=int(ckpt["hidden"]),
            gru_hidden=int(ckpt.get("gru_hidden", 128)),
            num_blocks=int(ckpt.get("num_blocks", 2)),
            dropout=float(ckpt.get("dropout", 0.25)),
            static_hidden=int(ckpt.get("static_hidden", ckpt["hidden"])),
        ).to(device)
        net.load_state_dict(sd, strict=True)
        return net

    # 兼容旧版 v1 权重（static_enc 只有 3 层、ResBlock 只有 7 层、hidden=384, gru=192, blocks=3）
    gru_h = int(sd["gru.weight_hh_l0"].shape[1])
    s_h = int(sd["static_enc.0.weight"].shape[0])
    hid = int(sd["proj.weight"].shape[0])
    n_blk = len({int(k.split(".")[1]) for k in sd if k.startswith("blocks.")})
    net = BeliefNet(
        static_dim=int(ckpt.get("static_dim", STATIC_DIM)),
        hist_dim=int(ckpt.get("hist_step_dim", HIST_STEP_DIM)),
        hidden=hid,
        gru_hidden=gru_h,
        num_blocks=n_blk,
        dropout=0.10,
        static_hidden=s_h,
    ).to(device)
    net.load_state_dict(sd, strict=True)
    return net


def masked_binomial_nll(logits: torch.Tensor, y_left: torch.Tensor, out_cnt: torch.Tensor) -> torch.Tensor:
    """精确二项负对数似然（按外面实际余牌数加权，余牌为 0 的点数自动掩码）。"""
    y_right = (out_cnt - y_left).clamp(min=0.0)
    log_p = F.logsigmoid(logits)
    log_1mp = F.logsigmoid(-logits)
    nll = -(y_left * log_p + y_right * log_1mp)
    denom = out_cnt.sum().clamp(min=1.0)
    return nll.sum() / denom


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float, float, float, float]:
    model.eval()
    tot_nll = 0.0
    tot_unif_nll = 0.0
    tot_cards = 0.0
    key_correct = 0.0
    key_total = 0.0
    unif_key_correct = 0.0

    for st, hi, yl, oc in loader:
        st = st.to(device, non_blocking=True)
        hi = hi.to(device, non_blocking=True)
        yl = yl.to(device, non_blocking=True)
        oc = oc.to(device, non_blocking=True)
        yr = (oc - yl).clamp(min=0.0)

        logits = model(st, hi)
        nll = -(yl * F.logsigmoid(logits) + yr * F.logsigmoid(-logits))
        tot_nll += float(nll.sum().item())

        prior_p = st[:, 98:99].clamp(0.02, 0.98)
        unif_nll = -(yl * torch.log(prior_p) + yr * torch.log(1.0 - prior_p))
        tot_unif_nll += float(unif_nll.sum().item())
        tot_cards += float(oc.sum().item())

        p_pred = torch.sigmoid(logits)[:, 12:15]
        yl_k = yl[:, 12:15]
        yr_k = yr[:, 12:15]
        pred_left = (p_pred >= 0.5).float()
        key_correct += float((pred_left * yl_k + (1.0 - pred_left) * yr_k).sum().item())
        unif_left = (prior_p >= 0.5).float()
        unif_key_correct += float((unif_left * yl_k + (1.0 - unif_left) * yr_k).sum().item())
        key_total += float(oc[:, 12:15].sum().item())

    avg_nll = tot_nll / max(1.0, tot_cards)
    unif_avg = tot_unif_nll / max(1.0, tot_cards)
    kl_gain = (unif_avg - avg_nll) / max(1e-6, unif_avg) * 100.0
    key_acc = key_correct / max(1.0, key_total) * 100.0
    unif_key_acc = unif_key_correct / max(1.0, key_total) * 100.0
    return avg_nll, unif_avg, kl_gain, key_acc, unif_key_acc


def main() -> None:
    ap = argparse.ArgumentParser(description="训练斗地主暗牌信念网络 (BeliefNet v2 轻量化防过拟合)")
    ap.add_argument("--data", type=str, required=True, help="gen_belief_data.py 生成的 .npz 数据集路径")
    ap.add_argument("--out", type=str, default=r".\models\belief\belief_net_v2.pt", help="模型权重保存路径")
    ap.add_argument("--epochs", type=int, default=25, help="最大训练轮数（默认 25，带早停）")
    ap.add_argument("--patience", type=int, default=4, help="连续 N 轮 Val NLL 不刷新则早停（默认 4）")
    ap.add_argument("--batch-size", type=int, default=512, help="批大小（默认 512）")
    ap.add_argument("--lr", type=float, default=6e-4, help="初始学习率（默认 6e-4）")
    ap.add_argument("--wd", type=float, default=1e-3, help="AdamW 权重衰减（默认 1e-3）")
    ap.add_argument("--hidden", type=int, default=192, help="ResBlock 隐层维度（默认 192）")
    ap.add_argument("--gru-hidden", type=int, default=128, help="GRU 隐层维度（默认 128）")
    ap.add_argument("--blocks", type=int, default=2, help="ResBlock 层数（默认 2）")
    ap.add_argument("--dropout", type=float, default=0.25, help="Dropout 比例（默认 0.25）")
    ap.add_argument("--cpu", action="store_true", help="强制使用 CPU")
    args = ap.parse_args()

    device = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda")
    print(f"[Belief训练 v2] 设备={device} | 加载数据={args.data}")

    arr = np.load(args.data)
    static = torch.from_numpy(arr["static"].astype(np.float32))
    hist = torch.from_numpy(arr["hist"].astype(np.float32))
    y_left = torch.from_numpy(arr["y_left"].astype(np.float32))
    out_cnt = torch.from_numpy(arr["out_cnt"].astype(np.float32))

    n = static.shape[0]
    val_n = max(1, int(n * 0.10))
    train_n = n - val_n
    train_ds = TensorDataset(static[:train_n], hist[:train_n], y_left[:train_n], out_cnt[:train_n])
    val_ds = TensorDataset(static[train_n:], hist[train_n:], y_left[train_n:], out_cnt[train_n:])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, pin_memory=(device.type == "cuda"))

    model = BeliefNet(
        hidden=args.hidden,
        gru_hidden=args.gru_hidden,
        num_blocks=args.blocks,
        dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[Belief训练 v2] 样本总数={n:,} (训练 {train_n:,} / 验证 {val_n:,}) | "
        f"参数量={n_params/1e6:.2f}M (hid={args.hidden}, gru={args.gru_hidden}, blk={args.blocks}, drop={args.dropout})"
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    no_improve = 0

    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tr_loss_sum = 0.0
        tr_steps = 0
        for st, hi, yl, oc in train_loader:
            st = st.to(device, non_blocking=True)
            hi = hi.to(device, non_blocking=True)
            yl = yl.to(device, non_blocking=True)
            oc = oc.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(st, hi)
            loss = masked_binomial_nll(logits, yl, oc)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            tr_steps += 1
        sched.step()

        val_nll, unif_nll, gain_pct, key_acc, unif_key_acc = evaluate(model, val_loader, device)
        el = time.perf_counter() - t0
        mark = ""
        if val_nll < best_val - 1e-5:
            best_val = val_nll
            no_improve = 0
            torch.save({
                "state_dict": model.state_dict(),
                "static_dim": STATIC_DIM,
                "hist_step_dim": HIST_STEP_DIM,
                "hidden": args.hidden,
                "gru_hidden": args.gru_hidden,
                "num_blocks": args.blocks,
                "dropout": args.dropout,
                "static_hidden": args.hidden,
                "val_nll": val_nll,
                "unif_nll": unif_nll,
                "key_acc": key_acc,
            }, out_path)
            mark = "  ★ NEW BEST"
        else:
            no_improve += 1
        print(
            f"Epoch {ep:2d}/{args.epochs} ({el:4.1f}s) | "
            f"Train NLL {tr_loss_sum/max(1,tr_steps):.4f} | "
            f"Val NLL {val_nll:.4f} (盲猜基线 {unif_nll:.4f}, 降损 +{gain_pct:.1f}%) | "
            f"2/王归属准确率 {key_acc:.1f}% (盲猜 {unif_key_acc:.1f}%){mark}"
        )
        if args.patience > 0 and no_improve >= args.patience:
            print(f"[早停] 连续 {no_improve} 轮未刷新最优 Val NLL，自动结束训练。")
            break

    print(f"\n[训练完成] 最优模型已保存至: {out_path} (Best Val NLL = {best_val:.4f})")


if __name__ == "__main__":
    main()
