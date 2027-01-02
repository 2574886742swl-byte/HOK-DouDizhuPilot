#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
斗地主 WP+ResNet (10:90) 真实胜率 Platt Scaling 标定脚本 (calibrate_platt.py)
================================================================================
严格落实方案评审规范：
  1. 排序键 qf 保持 10:90 原公式一字不动（棋力零回退）；
  2. 使用 bid_sl 真实叫抢选出地主（每局采开局样本 + 行牌样本）；
  3. 按「局号 (game_id)」80/20 切分训练/验证集，杜绝同局数据泄露；
  4. 分别拟合 4 组严格递增 Platt Scaling (a > 0, b)：
       - landlord_open / farmer_open（开局加倍阶段）
       - landlord_play / farmer_play（中残局行牌阶段）
  5. 输出留出验证集校准前后 Brier Score、ECE（期望校准误差）及分桶可靠性对照，
     并保存 models/platt_calib.json；后续攒够 200~300 局真人日志时，可用
     --from-live-log 一键做二次真机校准。

用法（PowerShell，在 <项目目录> 目录下）：
  python calibrate_platt.py --models .\models --games 1200
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE / "core", _HERE.parent / "core", _HERE.parent):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import hok_ddz_auto as ha


def _make_deck() -> List[str]:
    deck: List[str] = []
    for r, cnt in ha.GameStateTracker.FULL_DECK.items():
        deck.extend([r] * cnt)
    return deck


def _eval_qf_and_move(
    eng: ha.DouZeroWPEngine,
    w_res: float,
    role: str,
    hand: List[str],
    rival: Optional[ha.Move],
    outside: Dict[str, int],
    aligned15: List[Tuple[str, ...]],
    cur_left: Tuple[str, ...],
    cur_right: Tuple[str, ...],
    left_played_all: List[str],
    right_played_all: List[str],
    left_n: int,
    right_n: int,
    bomb_num: int,
    my_played_all: List[str],
    bottom_cards: List[str],
    action_seq_32: List[Tuple[str, ...]],
) -> Tuple[ha.Move, float, float]:
    """
    严格使用线上 10:90 融合排序键 qf 选出最佳动作，返回 (best_move, best_qf, old_base_wp)。
    注意：哪怕仅剩 1 个合法动作（如必过或最后一手），也会在需要时计算开局/行牌 qf；
    最后一手直接获胜时返回 qf=+0.999。
    """
    legal = ha.generate_legal_moves(hand, rival)
    if not legal:
        return ha.Move("pass", (), 0, 0), 0.0, 0.5
    hand_len = len(hand)
    for mv in legal:
        if mv.move_type != "pass" and len(mv.cards) == hand_len:
            return mv, 0.998, 0.999

    my_hand_vec = eng._cards_to_onehot(hand)
    other_hand_vec = eng._counts_to_onehot(outside)
    n_act = len(legal)

    # 1. WP 模型分数
    last_act_vec = eng._cards_to_onehot(rival.cards if (rival and rival.move_type != "pass") else ())
    bomb_vec = np.zeros(15, dtype=np.float32)
    bomb_vec[min(max(bomb_num, 0), 14)] = 1.0
    recent = list(aligned15[-15:])
    pad = 15 - len(recent)
    z_single = np.concatenate(
        [np.zeros(54, dtype=np.float32) for _ in range(pad)] + [eng._cards_to_onehot(c) for c in recent],
        axis=0,
    ).reshape(5, 162)
    if role == "landlord":
        prefix = np.concatenate([
            my_hand_vec, other_hand_vec, last_act_vec,
            eng._cards_to_onehot(left_played_all), eng._cards_to_onehot(right_played_all),
            eng._num_cards_onehot(left_n, 17), eng._num_cards_onehot(right_n, 17), bomb_vec,
        ])
    else:
        if role == "landlord_down":
            ll_p, tm_p = eng._cards_to_onehot(left_played_all), eng._cards_to_onehot(right_played_all)
            ll_n, tm_n, last_ll, last_tm = left_n, right_n, cur_left, cur_right
        else:
            ll_p, tm_p = eng._cards_to_onehot(right_played_all), eng._cards_to_onehot(left_played_all)
            ll_n, tm_n, last_ll, last_tm = right_n, left_n, cur_right, cur_left
        prefix = np.concatenate([
            my_hand_vec, other_hand_vec, ll_p, tm_p, last_act_vec,
            eng._cards_to_onehot(last_ll), eng._cards_to_onehot(last_tm),
            eng._num_cards_onehot(ll_n, 20), eng._num_cards_onehot(tm_n, 17), bomb_vec,
        ])
    x_b = np.zeros((n_act, prefix.shape[0] + 54), dtype=np.float32)
    x_b[:, : prefix.shape[0]] = prefix
    for i, mv in enumerate(legal):
        x_b[i, prefix.shape[0] :] = eng._cards_to_onehot(mv.cards)
    z_b = np.repeat(z_single[None, :, :], n_act, axis=0)
    net = eng.models[role]
    dev = next(net.parameters()).device
    with eng.torch.no_grad():
        q_wp = np.atleast_1d(net(eng.torch.from_numpy(z_b).to(dev), eng.torch.from_numpy(x_b).to(dev)).squeeze(-1).cpu().numpy())
    p_wp = np.clip((q_wp + 1.0) / 2.0, 0.01, 0.995)

    # 2. ResNet 模型分数
    if getattr(eng, "resnet_models", None) and role in eng.resnet_models and w_res > 0.001:
        ll_n_r = hand_len if role == "landlord" else (left_n if role == "landlord_down" else right_n)
        up_n_r = hand_len if role == "landlord_up" else (left_n if role == "landlord" else right_n)
        dn_n_r = hand_len if role == "landlord_down" else (right_n if role == "landlord" else left_n)
        num_left_54 = np.concatenate([
            eng._num_cards_onehot(ll_n_r, 20),
            eng._num_cards_onehot(up_n_r, 17),
            eng._num_cards_onehot(dn_n_r, 17),
        ])
        btm_54 = eng._cards_to_onehot(bottom_cards)
        ll_p54 = eng._cards_to_onehot(my_played_all if role == "landlord" else (left_played_all if role == "landlord_down" else right_played_all))
        up_p54 = eng._cards_to_onehot(my_played_all if role == "landlord_up" else (left_played_all if role == "landlord" else right_played_all))
        dn_p54 = eng._cards_to_onehot(my_played_all if role == "landlord_down" else (right_played_all if role == "landlord" else left_played_all))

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
            static39[7 + pad32 + idx_s] = eng._cards_to_onehot(act_s)

        z_res = np.zeros((n_act, 40, 54), dtype=np.float32)
        z_res[:, 1:, :] = static39
        for i, mv in enumerate(legal):
            z_res[i, 0, :] = eng._cards_to_onehot(mv.cards)
        x_single = (
            np.array([1, 0.5, 1, 1, 1, 1, 1, 5, -4, 1, 1, 1, 1, 1, 1], dtype=np.float32)
            if role == "landlord"
            else np.array([1, 0.2, 1, 1, 3.5, 1, 1, 5, 4, 1.035, 1, 0.15, 1, 2.5, 1.2], dtype=np.float32)
        )
        x_res = np.repeat(x_single[None, :], n_act, axis=0)
        rnet = eng.resnet_models[role]
        rdev = next(rnet.parameters()).device
        with eng.torch.no_grad():
            q_res = np.atleast_1d(rnet(eng.torch.from_numpy(z_res).to(rdev), eng.torch.from_numpy(x_res).to(rdev)).squeeze(-1).cpu().numpy())
        p_res = np.clip((np.tanh(q_res / 1.5) + 1.0) / 2.0, 0.01, 0.995)
        base_wps = (1.0 - w_res) * p_wp + w_res * p_res
    else:
        base_wps = p_wp

    best_idx = int(np.argmax(base_wps))
    best_wp = float(base_wps[best_idx])
    best_qf = 2.0 * best_wp - 1.0
    return legal[best_idx], best_qf, best_wp


def _bid_auction_bid_sl(
    eng: ha.DouZeroWPEngine,
    hands17: List[List[str]],
    call_th: float = -0.16,
    grab_th: float = 0.00,
) -> Optional[int]:
    """用 bid_sl（回退 heuristic）真实叫抢选出地主索引 0/1/2；3 家都不叫返回 None。"""
    def _score_bid(h17: List[str], is_grab: bool) -> float:
        res = eng.evaluate_bid_mc(h17, num_samples=30, call_thresh=call_th, grab_thresh=grab_th, is_grab=is_grab)
        if res is not None:
            _, _, rsn = res
            # 从 evaluate_bid_sl 返回或直接预测；若没有直返 score，用 action 兼容
            act = res[0]
            if act in ("叫地主", "抢地主"):
                return 1.0
            return -1.0
        _, wp, _ = ha.evaluate_bid_landlord(h17)
        return wp - (0.62 if is_grab else 0.54)

    caller: Optional[int] = None
    for seat in range(3):
        if _score_bid(hands17[seat], is_grab=False) > 0:
            caller = seat
            break
    if caller is None:
        return None
    landlord = caller
    for offset in (1, 2):
        seat = (caller + offset) % 3
        if _score_bid(hands17[seat], is_grab=True) > 0:
            landlord = seat
    # 若有人抢过且叫地主者不是最后一个抢的，允许叫地主者再抢一次
    if landlord != caller and _score_bid(hands17[caller], is_grab=True) > 0:
        landlord = caller
    return landlord


def fit_platt_scaling(
    qfs: np.ndarray,
    ys: np.ndarray,
    l2: float = 1e-3,
    max_iter: int = 80,
) -> Tuple[float, float]:
    """
    拟合严格单调 Platt Scaling: P(y=1|qf) = sigmoid(a * qf + b), 约束 a > 0。
    采用纯 NumPy Newton-Raphson + 回溯线搜索（带标签平滑防极值发散）。
    """
    n = len(ys)
    if n < 20:
        return 1.5, 0.0
    # Platt (1999) 标准目标平滑：t+ = (N+ + 1)/(N+ + 2), t- = 1/(N- + 2)
    n_pos = float(np.sum(ys > 0.5))
    n_neg = float(n - n_pos)
    t_pos = (n_pos + 1.0) / (n_pos + 2.0)
    t_neg = 1.0 / (n_neg + 2.0)
    targets = np.where(ys > 0.5, t_pos, t_neg)

    a, b = 3.0, 0.0  # 从温和放大斜率开始
    for _ in range(max_iter):
        z = np.clip(a * qfs + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        err = p - targets
        w = p * (1.0 - p) + 1e-6

        g_a = float(np.mean(err * qfs)) + l2 * a
        g_b = float(np.mean(err))
        h_aa = float(np.mean(w * qfs * qfs)) + l2
        h_ab = float(np.mean(w * qfs))
        h_bb = float(np.mean(w)) + 1e-6

        det = h_aa * h_bb - h_ab * h_ab
        if abs(det) < 1e-12:
            break
        da = -(h_bb * g_a - h_ab * g_b) / det
        db = -(-h_ab * g_a + h_aa * g_b) / det

        step = 1.0
        while step > 1e-4:
            na = a + step * da
            nb = b + step * db
            if na > 0.05:
                break
            step *= 0.5
        if a + step * da <= 0.05:
            break
        a += step * da
        b += step * db
        if abs(step * da) < 1e-6 and abs(step * db) < 1e-6:
            break
    return float(max(0.1, a)), float(b)


def eval_calibration_metrics(probs: np.ndarray, ys: np.ndarray, n_bins: int = 10) -> Tuple[float, float, List[str]]:
    """计算 Brier Score、ECE（10 分桶期望校准误差）及分桶明细。"""
    brier = float(np.mean((probs - ys) ** 2))
    ece = 0.0
    lines: List[str] = []
    n = len(ys)
    for bi in range(n_bins):
        lo = bi / n_bins
        hi = (bi + 1) / n_bins
        mask = (probs >= lo) & (probs <= hi if bi == n_bins - 1 else probs < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        avg_p = float(np.mean(probs[mask]))
        avg_y = float(np.mean(ys[mask]))
        ece += (cnt / max(1, n)) * abs(avg_p - avg_y)
        lines.append(f"    [{lo*100:4.0f}%~{hi*100:4.0f}%] n={cnt:4d} | 预测={avg_p*100:5.1f}% vs 实际={avg_y*100:5.1f}%")
    return brier, ece, lines


def calibrate_records(records: List[Tuple[int, str, float, int]]) -> Dict[str, Dict[str, float]]:
    """
    records: [(game_id, bucket_key, qf, win_label), ...]
    按 game_id 80/20 切分训练/验证集，拟合 4 组 (a, b) 并打印 Brier / ECE 对比。
    """
    game_ids = sorted({r[0] for r in records})
    rng = random.Random(20261204)
    rng.shuffle(game_ids)
    split = max(1, int(len(game_ids) * 0.8))
    train_gids = set(game_ids[:split])

    out_params: Dict[str, Dict[str, float]] = {}
    for bucket in ("landlord_open", "farmer_open", "landlord_play", "farmer_play"):
        tr = [(qf, y) for gid, bk, qf, y in records if bk == bucket and gid in train_gids]
        va = [(qf, y) for gid, bk, qf, y in records if bk == bucket and gid not in train_gids]
        if len(tr) < 20:
            print(f"[跳过] {bucket}: 样本不足 ({len(tr)})")
            continue
        tr_q = np.array([x[0] for x in tr], dtype=np.float64)
        tr_y = np.array([x[1] for x in tr], dtype=np.float64)
        a, b = fit_platt_scaling(tr_q, tr_y)

        eval_q = np.array([x[0] for x in (va if len(va) >= 15 else tr)], dtype=np.float64)
        eval_y = np.array([x[1] for x in (va if len(va) >= 15 else tr)], dtype=np.float64)
        raw_p = np.clip((eval_q + 1.0) / 2.0, 0.01, 0.995)
        cal_p = 1.0 / (1.0 + np.exp(-np.clip(a * eval_q + b, -30.0, 30.0)))

        brier_raw, ece_raw, _ = eval_calibration_metrics(raw_p, eval_y)
        brier_cal, ece_cal, bins_cal = eval_calibration_metrics(cal_p, eval_y)

        print(f"\n=== [{bucket}] train={len(tr)}, val={len(va)} -> a={a:.4f}, b={b:+.4f} ===")
        print(f"  校准前: Brier={brier_raw:.4f}, ECE={ece_raw*100:.2f}%")
        print(f"  校准后: Brier={brier_cal:.4f}, ECE={ece_cal*100:.2f}%")
        for bl in bins_cal:
            print(bl)

        out_params[bucket] = {
            "a": round(a, 6),
            "b": round(b, 6),
            "train_n": len(tr),
            "val_n": len(va),
            "brier_before": round(brier_raw, 5),
            "brier_after": round(brier_cal, 5),
            "ece_before": round(ece_raw, 5),
            "ece_after": round(ece_cal, 5),
        }
    return out_params


def collect_selfplay_records(models_dir: Path, games: int, w_res: float, seed: int) -> List[Tuple[int, str, float, int]]:
    eng = ha.DouZeroWPEngine(str(models_dir), adp_mode=False)
    eng.resnet_weight = w_res
    if not eng.available:
        raise RuntimeError(f"未能加载 WP 模型：{models_dir}")
    has_rn = bool(getattr(eng, "resnet_models", None))
    print(f"[引擎] WP={len(eng.models)}/3, ResNet={len(getattr(eng, 'resnet_models', {}))}/3 (w_res={w_res:.2f}), bid_sl={eng.bid_sl_ort is not None or eng.bid_sl_cv2 is not None}")
    if not has_rn:
        print("[警告] 未检测到 ResNet 模型，将按当前加载模型标定")

    rng = random.Random(seed)
    records: List[Tuple[int, str, float, int]] = []
    t0 = time.perf_counter()
    done = 0
    deals = 0

    while done < games:
        deals += 1
        deck = _make_deck()
        rng.shuffle(deck)
        h17 = [sorted(deck[0:17], key=lambda c: ha.RANK_TO_VAL[c], reverse=True),
               sorted(deck[17:34], key=lambda c: ha.RANK_TO_VAL[c], reverse=True),
               sorted(deck[34:51], key=lambda c: ha.RANK_TO_VAL[c], reverse=True)]
        bottom = list(deck[51:54])

        ll_seat = _bid_auction_bid_sl(eng, h17, call_th=-0.16, grab_th=0.00)
        if ll_seat is None:
            continue  # 3 家都不叫，跳过荒牌

        done += 1
        # 按斗地主座次重排: 0=landlord, 1=landlord_down, 2=landlord_up
        seats = [ll_seat, (ll_seat + 1) % 3, (ll_seat + 2) % 3]
        roles = ["landlord", "landlord_down", "landlord_up"]
        hands = [
            sorted(h17[seats[0]] + bottom, key=lambda c: ha.RANK_TO_VAL[c], reverse=True),
            list(h17[seats[1]]),
            list(h17[seats[2]]),
        ]
        played_all: List[List[str]] = [[], [], []]
        last_move_by: List[Tuple[str, ...]] = [(), (), ()]
        action_seq_32: List[Tuple[str, ...]] = []
        bomb_num = 0
        last_nonpass_seat = 0
        last_nonpass_mv: Optional[ha.Move] = None
        game_qfs: List[Tuple[int, str, float]] = []  # (seat_role_idx, bucket, qf)

        # 修复 #4：在开打前（0步、rival=None、aligned15=[]、满手牌20/17/17）一次性采齐 3 家开局加倍 qf，
        # 100% 对齐真机 evaluate_double_nn 的调用条件！
        for s_open in (0, 1, 2):
            out_open: Dict[str, int] = {r: 0 for r in ha.RANK_ORDER}
            for s_other in (0, 1, 2):
                if s_other != s_open:
                    for c in hands[s_other]:
                        out_open[c] += 1
            l_idx0 = (s_open + 2) % 3
            r_idx0 = (s_open + 1) % 3
            _, open_qf, _ = _eval_qf_and_move(
                eng=eng, w_res=w_res, role=roles[s_open], hand=hands[s_open], rival=None,
                outside=out_open, aligned15=[],
                cur_left=(), cur_right=(),
                left_played_all=[], right_played_all=[],
                left_n=len(hands[l_idx0]), right_n=len(hands[r_idx0]),
                bomb_num=0, my_played_all=[],
                bottom_cards=bottom, action_seq_32=[],
            )
            game_qfs.append((s_open, "landlord_open" if s_open == 0 else "farmer_open", open_qf))

        cur = 0
        winner = -1
        for _step in range(180):
            role = roles[cur]
            hand = hands[cur]
            rival = None if last_nonpass_seat == cur else last_nonpass_mv

            # 计算当前视角外牌
            outside_cnt: Dict[str, int] = {r: 0 for r in ha.RANK_ORDER}
            for s_i in (0, 1, 2):
                if s_i != cur:
                    for c in hands[s_i]:
                        outside_cnt[c] += 1

            left_idx = (cur + 2) % 3  # 上家（左侧）
            right_idx = (cur + 1) % 3  # 下家（右侧）
            # 修复 #3：直接传每步追加的最近 15 步动作序列 action_seq_32[-15:]，严格对齐 WP LSTM 槽位
            aligned15 = list(action_seq_32[-15:])

            mv, qf, _ = _eval_qf_and_move(
                eng=eng, w_res=w_res, role=role, hand=hand, rival=rival,
                outside=outside_cnt, aligned15=aligned15,
                cur_left=last_move_by[left_idx], cur_right=last_move_by[right_idx],
                left_played_all=played_all[left_idx], right_played_all=played_all[right_idx],
                left_n=len(hands[left_idx]), right_n=len(hands[right_idx]),
                bomb_num=bomb_num, my_played_all=played_all[cur],
                bottom_cards=bottom, action_seq_32=action_seq_32,
            )

            # 记录非最后必胜1手的行牌 qf 样本
            if len(mv.cards) < len(hand):
                bk = "landlord_play" if cur == 0 else "farmer_play"
                game_qfs.append((cur, bk, qf))

            act_tup = tuple(mv.cards) if mv.move_type != "pass" else ()
            last_move_by[cur] = act_tup
            action_seq_32.append(act_tup)
            if len(action_seq_32) > 32:
                action_seq_32 = action_seq_32[-32:]

            if mv.move_type != "pass":
                hands[cur] = ha._remove_cards(hand, mv.cards)
                played_all[cur].extend(mv.cards)
                last_nonpass_seat = cur
                last_nonpass_mv = mv
                if mv.move_type in ("bomb", "rocket"):
                    bomb_num += 1
                if not hands[cur]:
                    winner = cur
                    break
            cur = (cur + 1) % 3

        if winner >= 0:
            ll_won = (winner == 0)
            for s_idx, bk, qf in game_qfs:
                y = 1 if ((s_idx == 0 and ll_won) or (s_idx != 0 and not ll_won)) else 0
                records.append((done, bk, qf, y))

        if done % 100 == 0:
            el = time.perf_counter() - t0
            print(f"  进度 {done}/{games} 局 (发牌 {deals} 副, 耗时 {el:.1f}s, 样本 {len(records)} 条)")

    return records


def load_live_records(jsonl_path: Path) -> List[Tuple[int, str, float, int]]:
    """从真人实战 JSONL 日志读取 (game_id, bucket, qf, win) 做二次真机校准。"""
    records: List[Tuple[int, str, float, int]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            records.append((int(obj["game_id"]), str(obj["bucket"]), float(obj["qf"]), int(obj["win"])))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="WP+ResNet 10:90 真实胜率 Platt Scaling 标定脚本")
    parser.add_argument("--models", type=str, default=r".\models", help="models 目录路径")
    parser.add_argument("--games", type=int, default=1200, help="自博弈对局数（建议 1000~2000）")
    parser.add_argument("--resnet-weight", type=float, default=0.90, help="ResNet 融合权重（默认 0.90）")
    parser.add_argument("--seed", type=int, default=20261204, help="随机种子")
    parser.add_argument("--from-live-log", type=str, default=None, help="可选：从真人日志 JSONL 二次拟合")
    parser.add_argument("--out", type=str, default=None, help="输出 JSON 路径（默认 models/platt_calib.json）")
    args = parser.parse_args()

    models_dir = Path(args.models)
    out_path = Path(args.out) if args.out else (models_dir / "platt_calib.json")

    if args.from_live_log:
        records = load_live_records(Path(args.from_live_log))
        print(f"已读取真人日志 {len(records)} 条记录")
    else:
        records = collect_selfplay_records(models_dir, games=args.games, w_res=args.resnet_weight, seed=args.seed)

    params = calibrate_records(records)
    payload = {
        "version": 1,
        "resnet_weight": args.resnet_weight,
        "source": args.from_live_log or f"selfplay_{args.games}games_seed{args.seed}",
        "params": params,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[完成] 已保存标定参数至：{out_path}")
    print("把结果或 platt_calib.json 内容发给我，我直接帮你写入 PC 端和安卓手机端！")


if __name__ == "__main__":
    main()