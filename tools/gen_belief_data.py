#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
斗地主暗牌信念网络 (Belief Network) 离线自博弈数据生成脚本 (gen_belief_data.py)
================================================================================
用途：
  调用本地已有的 bid_sl.onnx + DouZero WP/ResNet(20:80) 引擎在 GPU 上高速离线自博弈，
  自动采集每一步“仅己方可见的局势特征 + 最近 24 步出牌历史 -> 左/右家真实暗牌分布”，
  保存为紧凑的 .npz 数据集供 train_belief.py 训练暗牌读心网络。

用法（PowerShell）：
  cd <项目目录>
  # 先跑 300 副快速验证（约 1 分钟）
  python tools\gen_belief_data.py --deals 300 --out data\belief_test.npz
  # 正式造数据（5000 副 ≈ 12万~16万样本，3060 约 18~25 分钟）
  python tools\gen_belief_data.py --deals 5000 --out data\belief_5k.npz
"""

from __future__ import annotations

import argparse
import collections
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

RANK_TO_IDX: Dict[str, int] = {r: i for i, r in enumerate(ha.RANK_ORDER)}
HIST_LEN: int = 24
STATIC_DIM: int = 102
HIST_STEP_DIM: int = 19


def _make_deck() -> List[str]:
    deck: List[str] = []
    for r, cnt in ha.GameStateTracker.FULL_DECK.items():
        deck.extend([r] * cnt)
    return deck


def _cards_to_15(cards: Sequence[str]) -> np.ndarray:
    v = np.zeros(15, dtype=np.float32)
    for r in cards:
        idx = RANK_TO_IDX.get(r)
        if idx is not None:
            v[idx] += 1.0
    return v


def _counts_to_15(counts: Dict[str, int]) -> np.ndarray:
    v = np.zeros(15, dtype=np.float32)
    for r, c in counts.items():
        idx = RANK_TO_IDX.get(r)
        if idx is not None and c > 0:
            v[idx] = float(c)
    return v


def _score_bid_sl(eng: ha.DouZeroWPEngine, hand_17: Sequence[str]) -> float:
    cnt = collections.Counter(hand_17)
    x60 = np.zeros((1, 60), dtype=np.float32)
    for col, r in enumerate(ha.RANK_ORDER):
        c = min(4, cnt.get(r, 0))
        for row in range(c):
            x60[0, row * 15 + col] = 1.0
    if eng.bid_sl_ort is not None:
        return float(eng.bid_sl_ort.run(None, {"x": x60})[0][0][0])
    if eng.bid_sl_cv2 is not None:
        eng.bid_sl_cv2.setInput(x60)
        return float(eng.bid_sl_cv2.forward().reshape(-1)[0])
    return 0.0


def _simulate_bidding(
    scores3: Tuple[float, float, float],
    first_sp: int,
    rng: random.Random,
) -> Tuple[int, List[int]]:
    """模拟三人叫/抢地主，返回 (地主座位, 三人叫牌强弱[-1/0/1/2])。"""
    # 混入不同风格的叫牌阈值（模拟真实排位里既有保守玩家也有激进玩家）
    call_ths = [rng.uniform(-0.45, 0.05) for _ in range(3)]
    grab_ths = [c + rng.uniform(0.12, 0.22) for c in call_ths]
    bid_str = [0, 0, 0]

    caller = -1
    order = [(first_sp + k) % 3 for k in range(3)]
    for p in order:
        if scores3[p] > call_ths[p]:
            caller = p
            bid_str[p] = 1
            break
        bid_str[p] = -1

    if caller < 0:
        ll = int(max(range(3), key=lambda i: scores3[i]))
        return ll, bid_str

    ll = caller
    someone_grabbed = False
    for k in (1, 2):
        p = (caller + k) % 3
        if scores3[p] > grab_ths[p]:
            ll = p
            bid_str[p] = 2
            someone_grabbed = True
        else:
            bid_str[p] = -1

    if someone_grabbed and scores3[caller] > grab_ths[caller]:
        ll = caller
        bid_str[caller] = 2

    return ll, bid_str


def _eval_fast_move(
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
    rng: random.Random,
    eps_explore: float = 0.04,
) -> ha.Move:
    legal = ha.generate_legal_moves(hand, rival)
    if not legal:
        return ha.Move("pass", (), 0, 0)
    hand_len = len(hand)
    for mv in legal:
        if mv.move_type != "pass" and len(mv.cards) == hand_len:
            return mv
    if len(legal) == 1:
        return legal[0]

    my_hand_vec = eng._cards_to_onehot(hand)
    other_hand_vec = eng._counts_to_onehot(outside)
    n_act = len(legal)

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

    if w_res > 0.001 and role in eng.resnet_models:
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
        z_res[:, 1:, :] = static39[None, :, :]
        for i, mv in enumerate(legal):
            z_res[i, 0, :] = eng._cards_to_onehot(mv.cards)
        x_s = np.array(
            [1.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 5.0, -4.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
            if role == "landlord"
            else [1.0, 0.2, 1.0, 1.0, 3.5, 1.0, 1.0, 5.0, 4.0, 1.035, 1.0, 0.15, 1.0, 2.5, 1.2],
            dtype=np.float32,
        )
        x_res = np.repeat(x_s[None, :], n_act, axis=0)
        rnet = eng.resnet_models[role]
        rdev = next(rnet.parameters()).device
        with eng.torch.no_grad():
            q_res = np.atleast_1d(rnet(eng.torch.from_numpy(z_res).to(rdev), eng.torch.from_numpy(x_res).to(rdev)).squeeze(-1).cpu().numpy())
        p_res = np.clip((np.tanh(q_res / 1.5) + 1.0) / 2.0, 0.01, 0.995)
        scores = (1.0 - w_res) * p_wp + w_res * p_res
    else:
        scores = p_wp

    # 轻微 epsilon-top2 探索，丰富路人出牌分布、防止猜牌模型过拟合单一路径
    if eps_explore > 0.0 and n_act >= 2 and rng.random() < eps_explore:
        top2 = np.argsort(scores)[-2:]
        return legal[int(top2[0])]
    return legal[int(np.argmax(scores))]


def build_belief_features(
    role: str,
    my_hand: Sequence[str],
    outside: Dict[str, int],
    left_played_all: Sequence[str],
    right_played_all: Sequence[str],
    my_played_all: Sequence[str],
    bottom_cards: Sequence[str],
    left_n: int,
    right_n: int,
    left_bid: int,
    right_bid: int,
    bomb_num: int,
    turn_idx: int,
    raw_history: Sequence[Tuple[int, Tuple[str, ...]]],
    my_seat: int,
    left_seat: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    构造 100% 与实战对齐的暗牌信念特征：
      - static (102,) float32
      - hist   (24, 19) float32
    """
    my_v = _cards_to_15(my_hand) / 4.0
    out_v = _counts_to_15(outside) / 4.0
    lp_v = _cards_to_15(left_played_all) / 4.0
    rp_v = _cards_to_15(right_played_all) / 4.0
    mp_v = _cards_to_15(my_played_all) / 4.0

    # 仅农民可见「地主尚未打出的底牌」（明牌约束！）
    btm_rem = np.zeros(15, dtype=np.float32)
    if role != "landlord" and bottom_cards:
        ll_played = left_played_all if role == "landlord_down" else right_played_all
        rem = collections.Counter(bottom_cards) - collections.Counter(ll_played)
        for r, c in rem.items():
            idx = RANK_TO_IDX.get(r)
            if idx is not None and c > 0 and outside.get(r, 0) > 0:
                btm_rem[idx] = min(c, outside.get(r, 0)) / 4.0

    role_oh = np.zeros(3, dtype=np.float32)
    role_oh[{"landlord": 0, "landlord_up": 1, "landlord_down": 2}[role]] = 1.0

    tot_lr = max(1, left_n + right_n)
    scalars = np.array([
        len(my_hand) / 20.0,
        left_n / 20.0,
        right_n / 20.0,
        left_bid / 2.0,
        right_bid / 2.0,
        left_n / float(tot_lr),
        right_n / float(tot_lr),
        min(bomb_num, 6) / 4.0,
        min(turn_idx, 40) / 40.0,
    ], dtype=np.float32)

    static = np.concatenate([my_v, out_v, lp_v, rp_v, mp_v, btm_rem, role_oh, scalars], axis=0)
    assert static.shape == (STATIC_DIM,)

    hist = np.zeros((HIST_LEN, HIST_STEP_DIM), dtype=np.float32)
    recent = raw_history[-HIST_LEN:]
    offset = HIST_LEN - len(recent)
    for k, (actor_seat, cards) in enumerate(recent):
        row = offset + k
        if actor_seat == my_seat:
            hist[row, 0] = 1.0
        elif actor_seat == left_seat:
            hist[row, 1] = 1.0
        else:
            hist[row, 2] = 1.0
        if not cards:
            hist[row, 3] = 1.0  # pass
        else:
            hist[row, 4:] = _cards_to_15(cards) / 4.0

    return static, hist


def main() -> None:
    ap = argparse.ArgumentParser(description="离线自博弈生成暗牌信念网络 (BeliefNet) 训练数据集")
    ap.add_argument("--models", type=str, default=r".\models", help="models 根目录（含 bid/ wp/ resnet/）")
    ap.add_argument("--deals", type=int, default=5000, help="离线自博弈局数（默认 5000 局 ≈ 12万~16万样本）")
    ap.add_argument("--out", type=str, default=r".\data\belief_5k.npz", help="输出 .npz 文件路径")
    ap.add_argument("--seed", type=int, default=2026, help="随机种子")
    ap.add_argument("--eps", type=float, default=0.05, help="探索率（0.05 模拟部分人类次优出牌，增强泛化）")
    ap.add_argument("--cpu", action="store_true", help="强制使用 CPU")
    args = ap.parse_args()

    eng = ha.DouZeroWPEngine(args.models, adp_mode=False)
    if not eng.available:
        raise RuntimeError(f"DouZero 模型加载失败：{args.models}")
    w_res = 0.80 if len(eng.resnet_models) == 3 else 0.0

    rng = random.Random(args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    statics: List[np.ndarray] = []
    hists: List[np.ndarray] = []
    y_lefts: List[np.ndarray] = []
    out_cnts: List[np.ndarray] = []

    t0 = time.perf_counter()
    print(f"[Belief造数] 模型=WP+ResNet({int((1-w_res)*100)}:{int(w_res*100)}) | 目标局数={args.deals} | 输出={out_path}")

    for deal_i in range(1, args.deals + 1):
        deck = _make_deck()
        rng.shuffle(deck)
        hands_init = [deck[0:17], deck[17:34], deck[34:51]]
        bottom = list(deck[51:54])
        scores3 = (_score_bid_sl(eng, hands_init[0]), _score_bid_sl(eng, hands_init[1]), _score_bid_sl(eng, hands_init[2]))
        ll_seat, bid_str = _simulate_bidding(scores3, deal_i % 3, rng)

        hands: List[List[str]] = [list(h) for h in hands_init]
        hands[ll_seat].extend(bottom)
        roles = [""] * 3
        roles[ll_seat] = "landlord"
        roles[(ll_seat + 1) % 3] = "landlord_down"
        roles[(ll_seat + 2) % 3] = "landlord_up"

        played_all: List[List[str]] = [[], [], []]
        last_move_by: List[Tuple[str, ...]] = [(), (), ()]
        raw_history: List[Tuple[int, Tuple[str, ...]]] = []
        aligned15: List[Tuple[str, ...]] = []
        action_seq_32: List[Tuple[str, ...]] = []

        cur = ll_seat
        rival_mv: Optional[ha.Move] = None
        rival_seat: int = -1
        bomb_num = 0
        turn_idx = 0

        while turn_idx < 120:
            if rival_seat == cur:
                rival_mv = None
                rival_seat = -1

            left_seat = (cur - 1) % 3
            right_seat = (cur + 1) % 3
            left_h = hands[left_seat]
            right_h = hands[right_seat]
            outside_cnt = collections.Counter(left_h) + collections.Counter(right_h)

            # 仅在双方均还有牌且外面仍有暗牌时记录样本（步数 >= 1 让模型学到叫牌与出牌信号）
            if len(left_h) > 0 and len(right_h) > 0 and sum(outside_cnt.values()) > 0:
                s_vec, h_mat = build_belief_features(
                    role=roles[cur],
                    my_hand=hands[cur],
                    outside=outside_cnt,
                    left_played_all=played_all[left_seat],
                    right_played_all=played_all[right_seat],
                    my_played_all=played_all[cur],
                    bottom_cards=bottom,
                    left_n=len(left_h),
                    right_n=len(right_h),
                    left_bid=bid_str[left_seat],
                    right_bid=bid_str[right_seat],
                    bomb_num=bomb_num,
                    turn_idx=turn_idx,
                    raw_history=raw_history,
                    my_seat=cur,
                    left_seat=left_seat,
                )
                statics.append(s_vec.astype(np.float16))
                hists.append(h_mat.astype(np.float16))
                y_lefts.append(_cards_to_15(left_h).astype(np.uint8))
                out_cnts.append(_counts_to_15(outside_cnt).astype(np.uint8))

            mv = _eval_fast_move(
                eng=eng,
                w_res=w_res,
                role=roles[cur],
                hand=hands[cur],
                rival=rival_mv,
                outside=outside_cnt,
                aligned15=aligned15,
                cur_left=last_move_by[left_seat],
                cur_right=last_move_by[right_seat],
                left_played_all=played_all[left_seat],
                right_played_all=played_all[right_seat],
                left_n=len(left_h),
                right_n=len(right_h),
                bomb_num=bomb_num,
                my_played_all=played_all[cur],
                bottom_cards=bottom,
                action_seq_32=action_seq_32,
                rng=rng,
                eps_explore=args.eps,
            )

            cards_t = mv.cards if mv.move_type != "pass" else ()
            raw_history.append((cur, cards_t))
            aligned15.append(cards_t)
            action_seq_32.append(cards_t)
            last_move_by[cur] = cards_t

            if cards_t:
                for c in cards_t:
                    hands[cur].remove(c)
                played_all[cur].extend(cards_t)
                rival_mv = mv
                rival_seat = cur
                if mv.move_type in ("bomb", "rocket"):
                    bomb_num += 1
                if not hands[cur]:
                    break

            cur = (cur + 1) % 3
            turn_idx += 1

        if deal_i % 100 == 0 or deal_i == args.deals:
            el = time.perf_counter() - t0
            eta = el / deal_i * (args.deals - deal_i)
            print(f"  进度: {deal_i}/{args.deals} 局 | 样本数: {len(statics):,} | 已用 {el:.1f}s | 预计剩余 {eta:.1f}s")

    np.savez_compressed(
        out_path,
        static=np.stack(statics, axis=0),
        hist=np.stack(hists, axis=0),
        y_left=np.stack(y_lefts, axis=0),
        out_cnt=np.stack(out_cnts, axis=0),
    )
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"\n[完成] 已保存 {len(statics):,} 条暗牌信念样本 -> {out_path} ({mb:.1f} MB)")


if __name__ == "__main__":
    main()
