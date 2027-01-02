#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
斗地主叫/抢地主阈值离线反事实模拟评测脚本 (bench_bid.py)
=======================================================
用途：
  使用 bid_sl.onnx + WP/ResNet(20:80) 完整出牌大脑，在固定随机牌局上：
    1. 按起手 bid_sl 评分区间统计真实「当地主胜率」与「地主均分」，一眼看出盈亏临界点；
    2. 模拟完整三人「叫地主 -> 抢地主(×2) -> 首叫反抢(×2)」流程（Hero 轮坐 3 个座位，
       对手使用默认阈值 0.00/0.10），利用记忆化缓存 (deal, ll_seat) 在完全同一批牌局上
       零方差对比 9 组 (call_thresh, grab_thresh) 的综合胜率、叫地主占比与零和净得分。

用法（PowerShell）：
  cd <项目目录>
  python bench_bid.py --models .\models --deals 500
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
    raise RuntimeError("未加载 bid_sl.onnx，无法进行叫地主离线模拟！")


def _eval_20_80(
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

    # WP 前向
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

    # ResNet 前向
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
    return legal[int(np.argmax(scores))]


def play_game_for_ll(
    eng: ha.DouZeroWPEngine,
    hands3: Tuple[List[str], List[str], List[str]],
    bottom_3: List[str],
    ll_seat: int,
    w_res: float = 0.80,
) -> Tuple[int, int]:
    """
    指定 ll_seat 为地主打完一局：
      返回 (landlord_won: 1/0, bomb_spring_mult: 1, 2, 4, ...)
    """
    order = [ll_seat, (ll_seat + 1) % 3, (ll_seat + 2) % 3]
    roles = ["landlord", "landlord_down", "landlord_up"]
    hands = [list(hands3[order[0]]) + list(bottom_3), list(hands3[order[1]]), list(hands3[order[2]])]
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

        mv = _eval_20_80(
            eng=eng,
            w_res=w_res,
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
                return (1 if cur == 0 else 0), mult

        cur = (cur + 1) % 3
    return 0, 1


def simulate_auction(
    scores3: Tuple[float, float, float],
    thresholds3: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
    first_speaker: int,
) -> Optional[Tuple[int, int]]:
    """
    模拟王者荣耀标准叫/抢地主流程：
      返回 (ll_seat, bid_mult) 或 None（三家都不叫，流局重发）。
    """
    caller = None
    for step in range(3):
        p = (first_speaker + step) % 3
        if scores3[p] > thresholds3[p][0]:
            caller = p
            break
    if caller is None:
        return None

    cur_ll = caller
    bid_mult = 1
    someone_grabbed = False
    for step in (1, 2):
        p = (caller + step) % 3
        if scores3[p] > thresholds3[p][1]:
            cur_ll = p
            bid_mult *= 2
            someone_grabbed = True

    if someone_grabbed and scores3[caller] > thresholds3[caller][1]:
        cur_ll = caller
        bid_mult *= 2

    return cur_ll, bid_mult


def main() -> None:
    ap = argparse.ArgumentParser(description="叫/抢地主阈值离线反事实模拟评测")
    ap.add_argument("--models", type=str, default=r".\models", help="models 根目录（需含 bid/ wp/ resnet/）")
    ap.add_argument("--deals", type=int, default=500, help="随机发牌副数（每副轮坐3位 = 3×deals 局/组，默认 500 副 = 1500 局）")
    ap.add_argument("--seed", type=int, default=2026, help="随机种子")
    ap.add_argument("--opp-call", type=float, default=0.00, help="模拟对手的叫地主阈值（默认 0.00）")
    ap.add_argument("--opp-grab", type=float, default=0.10, help="模拟对手的抢地主阈值（默认 0.10）")
    ap.add_argument("--cpu", action="store_true", help="强制使用 CPU")
    args = ap.parse_args()

    eng = ha.DouZeroWPEngine(args.models, adp_mode=False)
    if eng.bid_sl_ort is None and eng.bid_sl_cv2 is None:
        print("[错误] 未找到 models\\bid\\bid_sl.onnx！")
        sys.exit(1)
    if len(eng.models) < 3:
        print("[错误] 未找到 models\\wp\\ 全部 3 个权重！")
        sys.exit(1)

    w_res = 0.80 if len(eng.resnet_models) == 3 else 0.0
    device = eng.torch.device("cuda" if (not args.cpu and eng.torch.cuda.is_available()) else "cpu")
    for m in list(eng.models.values()) + list(eng.resnet_models.values()):
        m.to(device)

    brain_tag = "WP+ResNet(20:80)" if w_res > 0 else "纯WP"
    print(f"\n[叫牌阈值模拟引擎] 设备={device} | 出牌大脑={brain_tag} | 牌局={args.deals} 副（每组 {args.deals * 3} 局）")
    print(f"                  对手基线阈值=({args.opp_call:+.2f} / {args.opp_grab:+.2f})")

    rng = random.Random(args.seed)
    base_deck = _make_deck()
    deals: List[Tuple[Tuple[List[str], List[str], List[str]], List[str], Tuple[float, float, float], int]] = []
    all_scores: List[float] = []
    for i in range(args.deals):
        d = list(base_deck)
        rng.shuffle(d)
        h0, h1, h2, btm = d[0:17], d[17:34], d[34:51], d[51:54]
        s0 = _score_bid_sl(eng, h0)
        s1 = _score_bid_sl(eng, h1)
        s2 = _score_bid_sl(eng, h2)
        deals.append(((h0, h1, h2), btm, (s0, s1, s2), i % 3))
        all_scores.extend([s0, s1, s2])

    arr_s = np.array(all_scores)
    p25, p50, p75, p90 = np.percentile(arr_s, [25, 50, 75, 90])
    print(f"[起手分分布] P25={p25:+.3f} | 中位数={p50:+.3f} | P75={p75:+.3f} | P90={p90:+.3f}")

    configs = [
        ("激进   (-0.08 / +0.02)", -0.08, 0.02),
        ("偏激进 (-0.04 / +0.06)", -0.04, 0.06),
        ("当前WP基线( 0.00 / +0.16)",  0.00,  0.16),
        ("微放宽   (-0.04 / +0.12)", -0.04,  0.12),
        ("适度放宽 (-0.08 / +0.08)", -0.08,  0.08),
        ("积极抢主 (-0.12 / +0.04)", -0.12,  0.04),
        ("偏激进   (-0.16 /  0.00)", -0.16,  0.00),
        ("激进主攻 (-0.20 / -0.04)", -0.20, -0.04),
        ("高抢地主 (-0.25 / -0.08)", -0.25, -0.08),
        ("稳叫快抢 (-0.08 / +0.12)", -0.08,  0.12),
    ]

    # 预先统计需要模拟哪些 (deal_idx, ll_seat)（避免重复打同一副牌同一地主）
    needed: set = set()
    opp_th = (args.opp_call, args.opp_grab)
    for _name, ct, gt in configs:
        hero_th = (ct, gt)
        for d_idx, (_hands3, _btm, scores3, first_sp) in enumerate(deals):
            for hero_seat in range(3):
                ths = (
                    hero_th if hero_seat == 0 else opp_th,
                    hero_th if hero_seat == 1 else opp_th,
                    hero_th if hero_seat == 2 else opp_th,
                )
                res = simulate_auction(scores3, ths, first_sp)
                if res is not None:
                    needed.add((d_idx, res[0]))

    needed_list = sorted(needed)
    print(f"[反事实缓存] 共需实打 {len(needed_list)} 局独立对局（覆盖全部 {len(configs)} 组阈值 × {args.deals * 3} 局）...")

    play_cache: Dict[Tuple[int, int], Tuple[int, int]] = {}
    t0 = time.perf_counter()
    for idx, (d_idx, ll_seat) in enumerate(needed_list, 1):
        hands3, btm, _scores3, _fs = deals[d_idx]
        play_cache[(d_idx, ll_seat)] = play_game_for_ll(eng, hands3, btm, ll_seat, w_res=w_res)
        if idx % 25 == 0 or idx == len(needed_list):
            el = time.perf_counter() - t0
            eta = el / idx * (len(needed_list) - idx)
            sys.stdout.write(f"\r  -> 模拟进度: {idx}/{len(needed_list)} 局 | 已用 {el:5.1f}s | 预计剩余 {eta:4.1f}s   ")
            sys.stdout.flush()
    print(f"\n[模拟完成] 总耗时 {time.perf_counter() - t0:.1f}s")

    # 表 1：按 bid_sl 分数分桶统计真实「当地主胜率」
    bins = [(-9.0, -0.08), (-0.08, -0.04), (-0.04, 0.00), (0.00, 0.04), (0.04, 0.08), (0.08, 0.14), (0.14, 0.22), (0.22, 9.0)]
    print(f"\n{'=' * 78}")
    print("表 1：不同起手 bid_sl 评分区间，实际拿地主后的真实胜率与均分")
    print(f"{'-' * 78}")
    print(f"{'bid_sl 评分区间':<18} | {'样本局数':<8} | {'地主胜率':<10} | {'地主净均分 (零和)'}")
    print("-" * 78)
    for lo, hi in bins:
        cnt_b = 0
        win_b = 0
        pts_b = 0
        for (d_idx, ll_seat), (ll_won, mult) in play_cache.items():
            sc = deals[d_idx][2][ll_seat]
            if lo <= sc < hi:
                cnt_b += 1
                win_b += ll_won
                pts_b += (2 * mult) if ll_won else (-2 * mult)
        if cnt_b > 0:
            lab = f"[{lo:+.2f}, {hi:+.2f})" if (lo > -5 and hi < 5) else (f"< {hi:+.2f}" if lo <= -5 else f">= {lo:+.2f}")
            print(f"{lab:<18} | {cnt_b:<8d} | {win_b / cnt_b * 100:6.2f}%    | {pts_b / cnt_b:+8.3f}")

    # 表 2：9 组阈值完整叫/抢地主综合收益对比
    print(f"\n{'=' * 92}")
    print(f"表 2：9 组 (call / grab) 阈值综合收益对比（对手固定 {args.opp_call:+.2f}/{args.opp_grab:+.2f}，含抢地主×2倍率）")
    print(f"{'-' * 92}")
    print(f"{'候选阈值 (叫/抢)':<24} | {'综合胜率':<9} | {'当地主率':<8} | {'地主胜率':<8} | {'农民胜率':<8} | {'零和净均分'}")
    print("-" * 92)
    best_ev = -1e9
    best_name = ""
    for name, ct, gt in configs:
        hero_th = (ct, gt)
        total_g = 0
        total_w = 0
        ll_g = 0
        ll_w = 0
        fm_g = 0
        fm_w = 0
        net_pts = 0
        for d_idx, (_hands3, _btm, scores3, first_sp) in enumerate(deals):
            for hero_seat in range(3):
                ths = (
                    hero_th if hero_seat == 0 else opp_th,
                    hero_th if hero_seat == 1 else opp_th,
                    hero_th if hero_seat == 2 else opp_th,
                )
                res = simulate_auction(scores3, ths, first_sp)
                if res is None:
                    continue
                ll_seat, bid_mult = res
                ll_won, mult = play_cache[(d_idx, ll_seat)]
                stake = bid_mult * mult
                total_g += 1
                if hero_seat == ll_seat:
                    ll_g += 1
                    if ll_won:
                        ll_w += 1
                        total_w += 1
                        net_pts += 2 * stake
                    else:
                        net_pts -= 2 * stake
                else:
                    fm_g += 1
                    if not ll_won:
                        fm_w += 1
                        total_w += 1
                        net_pts += stake
                    else:
                        net_pts -= stake
        ev = net_pts / max(1, total_g)
        if ev > best_ev:
            best_ev = ev
            best_name = name
        ll_rate = ll_g / max(1, total_g) * 100.0
        ll_wp = ll_w / max(1, ll_g) * 100.0
        fm_wp = fm_w / max(1, fm_g) * 100.0
        tot_wp = total_w / max(1, total_g) * 100.0
        print(f"{name:<24} | {tot_wp:6.2f}%   | {ll_rate:5.1f}%   | {ll_wp:5.1f}%   | {fm_wp:5.1f}%   | {ev:+8.3f}")

    print("-" * 92)
    print(f"[推荐甜点] 离线零和净均分最高：{best_name} (净均分 {best_ev:+.3f})")


if __name__ == "__main__":
    main()