#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
斗地主双模型集成离线对称复式评测脚本 v2 (bench_ensemble.py)
===========================================================
用途：
  使用完全相同的随机牌局，采用 DouZero / AlphaDou 论文标准的「对称复式对打」
  （同一副牌互换地主/农民角色各打 1 局，彻底消除牌运方差）：
    第一轮（对阵纯 WP 基线）：对比 35:65 / 20:80 / 10:90 / 纯 ResNet 0:100
    第二轮（直接内战纯 ResNet）：对比 20:80 / 10:90 直接单挑 纯 ResNet 0:100

用法（PowerShell）：
  cd <项目目录>
  python bench_ensemble.py --models .\models --pairs 500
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


def _make_deck() -> List[str]:
    deck: List[str] = []
    for r, cnt in ha.GameStateTracker.FULL_DECK.items():
        deck.extend([r] * cnt)
    return deck


def _eval_with_weight(
    eng: ha.DouZeroWPEngine,
    w_res: float,
    res_cal: bool,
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

    p_wp = None
    if w_res < 0.999:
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

    p_res = None
    if w_res > 0.001:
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
        dev = next(rnet.parameters()).device
        with eng.torch.no_grad():
            q_res = np.atleast_1d(rnet(eng.torch.from_numpy(z_res).to(dev), eng.torch.from_numpy(x_res).to(dev)).squeeze(-1).cpu().numpy())
        if res_cal:
            scale = np.where(q_res >= 0.0, 0.25, 0.12)
            p_res = np.clip((np.tanh(q_res / scale) + 1.0) / 2.0, 0.01, 0.995)
        else:
            p_res = np.clip((np.tanh(q_res / 1.5) + 1.0) / 2.0, 0.01, 0.995)

    if p_wp is None:
        scores = p_res
    elif p_res is None:
        scores = p_wp
    else:
        scores = (1.0 - w_res) * p_wp + w_res * p_res
    return legal[int(np.argmax(scores))]


def play_one_game(
    eng: ha.DouZeroWPEngine,
    hands_init: Tuple[List[str], List[str], List[str]],
    bottom_3: List[str],
    w_landlord: float,
    w_farmers: float,
    cal_landlord: bool = True,
    cal_farmers: bool = True,
) -> Tuple[int, int]:
    """
    模拟一局完整斗地主：
      返回 (landlord_won: 1 or 0, landlord_points: +mult or -mult，含炸弹/春天翻倍)。
    """
    roles = ["landlord", "landlord_down", "landlord_up"]
    hands = [list(hands_init[0]), list(hands_init[1]), list(hands_init[2])]
    played_all: List[List[str]] = [[], [], []]
    last_act: List[Tuple[str, ...]] = [(), (), ()]
    action_seq: List[Tuple[str, ...]] = []
    bomb_num = 0
    cur = 0
    last_p = 0
    last_mv: Optional[ha.Move] = None
    plays_cnt = [0, 0, 0]

    for _ in range(300):
        right_idx = (cur + 1) % 3
        left_idx = (cur + 2) % 3
        rival = None if (cur == last_p or last_mv is None) else last_mv
        outside = dict(collections.Counter(hands[right_idx] + hands[left_idx]))
        w_cur = w_landlord if cur == 0 else w_farmers
        cal_cur = cal_landlord if cur == 0 else cal_farmers

        mv = _eval_with_weight(
            eng=eng,
            w_res=w_cur,
            res_cal=cal_cur,
            role=roles[cur],
            hand=hands[cur],
            rival=rival,
            outside=outside,
            aligned15=action_seq[-15:],
            cur_left=last_act[left_idx],
            cur_right=last_act[right_idx],
            left_played_all=played_all[left_idx],
            right_played_all=played_all[right_idx],
            left_n=len(hands[left_idx]),
            right_n=len(hands[right_idx]),
            bomb_num=bomb_num,
            my_played_all=played_all[cur],
            bottom_cards=bottom_3,
            action_seq_32=action_seq,
        )

        act_tup = tuple(mv.cards) if mv.move_type != "pass" else ()
        last_act[cur] = act_tup
        action_seq.append(act_tup)

        if mv.move_type != "pass":
            hands[cur] = ha._remove_cards(hands[cur], mv.cards)
            played_all[cur].extend(mv.cards)
            plays_cnt[cur] += 1
            last_p = cur
            last_mv = mv
            if mv.move_type in ("bomb", "rocket"):
                bomb_num += 1
            if not hands[cur]:
                spring = (cur == 0 and plays_cnt[1] == 0 and plays_cnt[2] == 0) or (cur != 0 and plays_cnt[0] <= 1)
                mult = 2 ** (bomb_num + (1 if spring else 0))
                return (1, mult) if cur == 0 else (0, -mult)

        cur = (cur + 1) % 3
    return 0, 0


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
    raise RuntimeError("未加载 bid_sl.onnx，无法进行真实叫地主模拟！")


def _simulate_auction(
    scores3: Tuple[float, float, float],
    first_sp: int,
    call_th: float = -0.20,
    grab_th: float = 0.00,
) -> Tuple[int, int]:
    """模拟完整三人叫/抢/反抢地主，返回 (地主座位, 叫抢倍率 1/2/4)。"""
    caller = -1
    for k in range(3):
        p = (first_sp + k) % 3
        if scores3[p] > call_th:
            caller = p
            break
    if caller < 0:
        return int(max(range(3), key=lambda i: scores3[i])), 1
    ll = caller
    mult = 1
    someone_grabbed = False
    for k in (1, 2):
        p = (caller + k) % 3
        if scores3[p] > grab_th:
            ll = p
            someone_grabbed = True
            mult *= 2
    if someone_grabbed and scores3[caller] > grab_th:
        ll = caller
        mult *= 2
    return ll, min(mult, 4)


def _binom_one_sided_p(wins_20: int, losses_02: int) -> float:
    n = wins_20 + losses_02
    if n <= 0:
        return 1.0
    # 利用二项分布对称性累加较短的尾部，只在最后一步以整数相除。
    complement = wins_20 <= losses_02
    last = wins_20 - 1 if complement else losses_02
    term, tail = 1, 0
    for k in range(last + 1):
        tail += term
        term = term * (n - k) // (k + 1)
    scale = 1 << n
    return (scale - tail if complement else tail) / scale


def run_suite(
    eng: ha.DouZeroWPEngine,
    deals: List[Tuple[Tuple[List[str], List[str], List[str]], List[str], int]],
    title: str,
    base_w: float,
    base_cal: bool,
    candidates: List[Tuple[str, float, bool]],
) -> None:
    n_pairs = len(deals)
    total_g = n_pairs * 2
    print(f"\n{'=' * 102}")
    print(f"{title}（每组 {n_pairs} 副真叫牌对称复式 = {total_g} 局）")
    print(f"{'-' * 102}")
    print(f"{'方案名称':<18} | {'总胜率':<8} | {'地主胜率':<8} | {'农民胜率':<8} | {'配对(2-0/1-1/0-2)':<18} | {'单边p值':<8} | {'严格零和':<8} | 耗时")
    print("-" * 102)
    for name, w_res, c_cal in candidates:
        t0 = time.perf_counter()
        cand_wins = 0
        ll_wins = 0
        fm_wins = 0
        pair_20 = pair_11 = pair_02 = 0
        cand_pts = 0.0
        for idx, ((h_ll, h_dn, h_up), btm, bid_mult) in enumerate(deals, 1):
            w_a, p_a = play_one_game(eng, (h_ll, h_dn, h_up), btm, w_landlord=w_res, w_farmers=base_w, cal_landlord=c_cal, cal_farmers=base_cal)
            cand_wins += w_a
            ll_wins += w_a
            cand_pts += 2.0 * bid_mult * p_a
            w_b, p_b = play_one_game(eng, (h_ll, h_dn, h_up), btm, w_landlord=base_w, w_farmers=w_res, cal_landlord=base_cal, cal_farmers=c_cal)
            fm_won = 1 - w_b
            cand_wins += fm_won
            fm_wins += fm_won
            cand_pts += 2.0 * bid_mult * (-p_b)

            pw = w_a + fm_won
            if pw == 2:
                pair_20 += 1
            elif pw == 1:
                pair_11 += 1
            else:
                pair_02 += 1

            if idx % 50 == 0 or idx == n_pairs:
                el = time.perf_counter() - t0
                cur_wp = cand_wins / (idx * 2) * 100.0
                sys.stdout.write(f"\r  -> {name} 进度: {idx}/{n_pairs} 副 ({cur_wp:5.2f}%, {pair_20}-{pair_11}-{pair_02}, {el:4.1f}s)   ")
                sys.stdout.flush()

        wp = cand_wins / total_g * 100.0
        ll_wp = ll_wins / n_pairs * 100.0
        fm_wp = fm_wins / n_pairs * 100.0
        pval = _binom_one_sided_p(pair_20, pair_02)
        adp = cand_pts / total_g
        dt = time.perf_counter() - t0
        pair_s = f"{pair_20}-{pair_11}-{pair_02}"
        sys.stdout.write("\r" + " " * 96 + "\r")
        print(f"{name:<18} | {wp:6.2f}%  | {ll_wp:6.2f}%  | {fm_wp:6.2f}%  | {pair_s:<18} | {pval:7.4f}  | {adp:+7.3f}  | {dt:5.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser(description="WP vs ResNet 配比严格真叫牌对称复式评测 v3")
    ap.add_argument("--models", type=str, default=r".\models", help="models 根目录（需含 bid/ wp/ resnet/）")
    ap.add_argument("--pairs", type=int, default=300, help="每种配比跑多少副真叫牌对称复式（默认 300 副 = 600 局）")
    ap.add_argument("--seed", type=int, default=202699, help="随机种子")
    ap.add_argument("--cpu", action="store_true", help="强制使用 CPU（默认有 CUDA 自动用 GPU）")
    args = ap.parse_args()

    eng = ha.DouZeroWPEngine(args.models, adp_mode=False)
    if len(eng.models) < 3 or len(eng.resnet_models) < 3:
        print(f"[错误] 需要 wp/ (当前 {len(eng.models)}/3) 与 resnet/ (当前 {len(eng.resnet_models)}/3) 全部 3 个角色权重齐全！")
        sys.exit(1)

    device = eng.torch.device("cuda" if (not args.cpu and eng.torch.cuda.is_available()) else "cpu")
    for m in list(eng.models.values()) + list(eng.resnet_models.values()):
        m.to(device)
    print(f"\n[严格配比评测 v3] 设备={device} | 真叫牌复式副数={args.pairs} 副（每组 {args.pairs * 2} 局）")

    rng = random.Random(args.seed)
    base_deck = _make_deck()
    deals = []
    for i in range(args.pairs):
        d = list(base_deck)
        rng.shuffle(d)
        raw_h = [d[0:17], d[17:34], d[34:51]]
        btm = d[51:54]
        scores3 = (_score_bid_sl(eng, raw_h[0]), _score_bid_sl(eng, raw_h[1]), _score_bid_sl(eng, raw_h[2]))
        ll_seat, bid_mult = _simulate_auction(scores3, i % 3)
        rot_h = (raw_h[ll_seat] + btm, raw_h[(ll_seat + 1) % 3], raw_h[(ll_seat + 2) % 3])
        deals.append((rot_h, btm, bid_mult))

    run_suite(
        eng,
        deals,
        title="各配比直接单挑当前线上 20:80（>50% 且 p<0.05 才值得替换！）",
        base_w=0.80,
        base_cal=False,
        candidates=[
            ("纯 ResNet (0:100)", 1.00, False),
            ("WP:Res (10:90)",    0.90, False),
            ("WP:Res (30:70)",    0.70, False),
            ("WP:Res (40:60)",    0.60, False),
            ("纯 WP (100:0)",     0.00, False),
            ("校准 20:80",        0.80, True),
        ],
    )


if __name__ == "__main__":
    main()
