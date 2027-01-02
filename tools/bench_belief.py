#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
暗牌信念网络 (BeliefNet) 精确对称复式 A/B 实战评测脚本 (bench_belief.py v2)
==============================================================================
相对 v1 的 4 项核心修正：
  1. 精确 Wallenius 加权采样：在 logit 空间做温度平滑后用 w = -log(1 - p_t) 替代 p/(1-p)，
     彻底消除 v1 把 0.80 概率过度锐化到 0.94 的采样畸变；
  2. 恢复 65% / 35% 防御混合：严格遵守主程序传入的 use_role_prior（后 35% 样本走纯均匀采样防暗炸弹反杀）；
  3. 公平叫牌 + 过牌约束：复用 bid_sl 模拟真实叫/抢地主选出地主，并把真实 bid 与过牌约束同时公平喂给 Hero 与 Opp；
  4. 严格零和计分 + 复式配对检验：地主与两家农民均按 ±2*mult 计分，输出 2-0 / 1-1 / 0-2 副数与单边二项 p 值。

用法（PowerShell）：
  cd <项目目录>
  python tools\bench_belief.py --models .\models --belief models\belief\belief_net_v2.pt --pairs 100
"""

from __future__ import annotations

import argparse
import collections
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE / "core", _HERE.parent / "core", _HERE.parent):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import hok_ddz_auto as ha  # type: ignore
from gen_belief_data import (  # type: ignore
    RANK_TO_IDX,
    _score_bid_sl,
    _simulate_bidding,
    build_belief_features,
)
from train_belief import BeliefNet, build_belief_net_from_ckpt  # type: ignore


def _make_deck() -> List[str]:
    deck: List[str] = []
    for r, cnt in ha.GameStateTracker.FULL_DECK.items():
        deck.extend([r] * cnt)
    return deck


def _binom_one_sided_p(wins: int, total: int) -> float:
    """计算 P(X >= wins | X ~ Binomial(total, 0.5)) 精确单边 p 值。"""
    if total <= 0:
        return 1.0
    if wins <= 0:
        return 1.0
    num = sum(math.comb(total, k) for k in range(wins, total + 1))
    return num / float(1 << total)


def _sample_three_hands_with_belief(
    my_hand: Sequence[str],
    role: str,
    outside_cards: Dict[str, int],
    left_n: int,
    right_n: int,
    rem_landlord_bottom: Sequence[str],
    rng: random.Random,
    pass_constraints: Optional[Dict[str, List[int]]] = None,
    use_role_prior: bool = True,
    belief_p_left: Optional[np.ndarray] = None,
    belief_temp: float = 1.0,
) -> Optional[List[List[str]]]:
    """
    精确 Wallenius 无放回加权采样 + 严格保留 65%/35% 防御性均匀混合：
      - 当 use_role_prior=False（后 35% 防御样本）时，直接走纯均匀随机采样，防暗炸弹反杀；
      - 当 use_role_prior=True（前 65% 样本）时，用 logit 空间温度平滑 + w = -log(1 - p_t) 精确采样。
    """
    if belief_p_left is None or not use_role_prior:
        return _ORIG_SAMPLE(
            my_hand, role, outside_cards, left_n, right_n,
            rem_landlord_bottom, rng, pass_constraints=pass_constraints, use_role_prior=use_role_prior,
        )

    role_idx = {"landlord": 0, "landlord_down": 1, "landlord_up": 2}[role]
    right_idx = (role_idx + 1) % 3
    left_idx = (role_idx + 2) % 3
    if sum(outside_cards.values()) != left_n + right_n or left_n <= 0 or right_n <= 0:
        return None

    base_hands: List[List[str]] = [[], [], []]
    base_hands[role_idx] = list(my_hand)
    pool: List[str] = []
    for r in ha.RANK_ORDER:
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
    if need[left_idx] == 0 or need[right_idx] == 0:
        hands = [list(h) for h in base_hands]
        if need[left_idx] > 0:
            hands[left_idx].extend(pool)
        else:
            hands[right_idx].extend(pool)
        return hands

    # 精确 Wallenius 边际权重：先在 logit 空间平滑温度，再取 w = -log(1 - p_t)
    weights: List[float] = []
    for r in pool:
        p = min(0.96, max(0.04, float(belief_p_left[RANK_TO_IDX[r]])))
        logit_t = math.log(p / (1.0 - p)) * belief_temp
        p_t = 1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, logit_t))))
        p_t = min(0.97, max(0.03, p_t))
        weights.append(max(1e-4, -math.log(1.0 - p_t)))

    has_pc = False
    if pass_constraints:
        for k_pc, v_pc in pass_constraints.items():
            if k_pc == "bid":
                continue
            if k_pc == "high_single":
                if any(len(sub) > 0 for sub in v_pc):
                    has_pc = True
                    break
            elif any(x != 0 for x in v_pc):
                has_pc = True
                break
    tries = 4 if has_pc else 1
    best_hands, best_pen = None, 1e9
    n_left_need = need[left_idx]
    for _ in range(tries):
        scored = [
            (math.log(max(1e-12, rng.random())) / w, idx)
            for idx, w in enumerate(weights)
        ]
        scored.sort(reverse=True)
        hands = [list(h) for h in base_hands]
        for k, (_, idx) in enumerate(scored):
            if k < n_left_need:
                hands[left_idx].append(pool[idx])
            else:
                hands[right_idx].append(pool[idx])
        pen = (
            ha.DouZeroWPEngine._pass_penalty(hands, role_idx, pass_constraints, use_role_prior=False)
            if has_pc
            else 0.0
        )
        if pen < best_pen:
            best_pen, best_hands = pen, hands
            if pen <= 0.01:
                break
    return best_hands


_ORIG_SAMPLE = ha.DouZeroWPEngine._sample_three_hands


def play_one_game(
    eng: ha.DouZeroWPEngine,
    belief_net: BeliefNet,
    belief_dev: torch.device,
    hands3_init: Tuple[List[str], List[str], List[str]],
    bottom: List[str],
    bids3: List[int],
    hero_is_landlord: bool,
    belief_temp: float,
    min_turn: int,
    stats: Dict[str, float],
) -> Tuple[bool, int]:
    """
    打完一局完整对局（含 GPU 2/4步深瞻 + 45-bit 残局求解 + 公平叫牌/过牌约束）：
      - 座位 0 恒为地主，座位 1 为地主下家，座位 2 为地主上家；
      - hero_is_landlord=True : 座位 0 (地主) 用 BeliefNet，座位 1/2 (农民) 用现行基线；
      - hero_is_landlord=False: 座位 1/2 (农民) 用 BeliefNet，座位 0 (地主) 用现行基线；
      - 严格零和计分：地主方与农民方(两家合计)均按 ±2*mult 计分。
    """
    hands = [list(hands3_init[0]) + list(bottom), list(hands3_init[1]), list(hands3_init[2])]
    roles = ["landlord", "landlord_down", "landlord_up"]
    played_all: List[List[str]] = [[], [], []]
    last_move_by: List[Tuple[str, ...]] = [(), (), ()]
    raw_history: List[Tuple[int, Tuple[str, ...]]] = []
    aligned15: List[Tuple[str, ...]] = []
    action_seq_32: List[Tuple[str, ...]] = []

    # 与 GameStateTracker 同构的过牌/出牌习惯约束（公平喂给 Hero 与 Opp）
    max_passed_single = [0, 0, 0]
    max_passed_pair = [0, 0, 0]
    max_passed_triple = [0, 0, 0]
    max_passed_bomb = [0, 0, 0]
    no_low_single_cap = [0, 0, 0]
    played_high_single: List[List[str]] = [[], [], []]

    cur = 0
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

        rem_btm: List[str] = []
        if cur != 0:
            rem_c = collections.Counter(bottom) - collections.Counter(played_all[0])
            for r, c in rem_c.items():
                if c > 0:
                    rem_btm.extend([r] * c)

        bid_view = [0, 0, 0]
        bid_view[right_seat] = bids3[right_seat]
        bid_view[left_seat] = bids3[left_seat]
        pc_now = {
            "single": list(max_passed_single),
            "pair": list(max_passed_pair),
            "triple": list(max_passed_triple),
            "bomb": list(max_passed_bomb),
            "bid": bid_view,
            "no_low_cap": list(no_low_single_cap),
            "high_single": [list(x) for x in played_high_single],
        }

        use_belief = ((cur == 0) if hero_is_landlord else (cur != 0)) and (turn_idx >= min_turn)
        p_left_vec: Optional[np.ndarray] = None
        if use_belief and len(left_h) > 0 and len(right_h) > 0 and sum(outside_cnt.values()) > 0:
            tb0 = time.perf_counter()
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
                left_bid=bids3[left_seat],
                right_bid=bids3[right_seat],
                bomb_num=bomb_num,
                turn_idx=turn_idx,
                raw_history=raw_history,
                my_seat=cur,
                left_seat=left_seat,
            )
            with torch.no_grad():
                st_t = torch.from_numpy(s_vec[None, :]).to(belief_dev)
                hi_t = torch.from_numpy(h_mat[None, :, :]).to(belief_dev)
                p_left_vec = torch.sigmoid(belief_net(st_t, hi_t)).squeeze(0).cpu().numpy()
            stats["belief_ms"] += (time.perf_counter() - tb0) * 1000.0
            stats["belief_calls"] += 1.0

        if use_belief and p_left_vec is not None:
            ha.DouZeroWPEngine._sample_three_hands = staticmethod(
                lambda mh, rl, oc, ln, rn, rb, rg, pass_constraints=None, use_role_prior=True, _pl=p_left_vec:
                    _sample_three_hands_with_belief(
                        mh, rl, oc, ln, rn, rb, rg,
                        pass_constraints=pass_constraints, use_role_prior=use_role_prior,
                        belief_p_left=_pl, belief_temp=belief_temp,
                    )
            )
        else:
            ha.DouZeroWPEngine._sample_three_hands = staticmethod(_ORIG_SAMPLE)

        t0 = time.perf_counter()
        try:
            ranked = eng.evaluate_moves(
                hand=hands[cur],
                rival=rival_mv,
                role=roles[cur],
                outside_cards=outside_cnt,
                aligned_15_actions=aligned15,
                cur_left_cards=last_move_by[left_seat],
                cur_right_cards=last_move_by[right_seat],
                left_played_all=played_all[left_seat],
                right_played_all=played_all[right_seat],
                left_left_n=len(left_h),
                right_left_n=len(right_h),
                bomb_num=bomb_num,
                rem_landlord_bottom=rem_btm,
                enable_search=True,
                pass_constraints=pc_now,
                my_played_all=played_all[cur],
                bottom_cards=bottom,
                action_seq_32=action_seq_32,
            )
        finally:
            ha.DouZeroWPEngine._sample_three_hands = staticmethod(_ORIG_SAMPLE)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        is_hero_turn = (cur == 0) if hero_is_landlord else (cur != 0)
        if is_hero_turn:
            stats["hero_ms"] += dt_ms
            stats["hero_turns"] += 1.0
        else:
            stats["opp_ms"] += dt_ms
            stats["opp_turns"] += 1.0

        mv = ranked[0][0] if ranked else ha.Move("pass", (), 0, 0)
        cards_t = mv.cards if mv.move_type != "pass" else ()
        raw_history.append((cur, cards_t))
        aligned15.append(cards_t)
        action_seq_32.append(cards_t)
        last_move_by[cur] = cards_t

        # 同步过牌与出牌约束
        if not cards_t and rival_mv is not None and rival_seat >= 0 and (cur == 0) != (rival_seat == 0):
            if rival_mv.move_type == "single" and rival_mv.main_val >= 14:
                max_passed_single[cur] = max(max_passed_single[cur], rival_mv.main_val)
            elif rival_mv.move_type == "pair" and rival_mv.main_val >= 11:
                max_passed_pair[cur] = max(max_passed_pair[cur], rival_mv.main_val)
            elif rival_mv.move_type in ("triple", "triple_1", "triple_2") and rival_mv.main_val >= 11:
                max_passed_triple[cur] = max(max_passed_triple[cur], rival_mv.main_val)
            elif rival_mv.move_type == "bomb":
                max_passed_bomb[cur] = max(max_passed_bomb[cur], rival_mv.main_val)
        elif cards_t:
            if mv.move_type == "single" and mv.cards[0] in ("A", "2") and mv.cards[0] not in played_high_single[cur]:
                played_high_single[cur].append(mv.cards[0])
            elif mv.move_type in ("triple_1", "plane_1"):
                c_cnt = collections.Counter(mv.cards)
                ks = [ha.RANK_TO_VAL[r] for r, n in c_cnt.items() if n == 1]
                if ks and min(ks) >= 10:
                    no_low_single_cap[cur] = max(no_low_single_cap[cur], min(min(ks), 11))

            for c in cards_t:
                hands[cur].remove(c)
            played_all[cur].extend(cards_t)
            rival_mv = mv
            rival_seat = cur
            if mv.move_type in ("bomb", "rocket"):
                bomb_num += 1
            if not hands[cur]:
                ll_won = (cur == 0)
                mult = 2 ** min(bomb_num, 5)
                hero_won = ll_won if hero_is_landlord else (not ll_won)
                # 严格零和：地主(1人±2*mult) vs 农民队(2人合计±2*mult)
                score = (2 * mult) if hero_won else (-2 * mult)
                return hero_won, score

        cur = (cur + 1) % 3
        turn_idx += 1

    return False, 0


def main() -> None:
    ap = argparse.ArgumentParser(description="BeliefNet 精确对称复式 A/B 评测 (v2)")
    ap.add_argument("--models", type=str, default=r".\models", help="models 根目录")
    ap.add_argument("--belief", type=str, default=r".\models\belief\belief_net_v2.pt", help="BeliefNet 权重路径")
    ap.add_argument("--pairs", type=int, default=100, help="对称牌局副数（每副打 2 局，默认 100 副 = 200 局）")
    ap.add_argument("--temp", type=float, default=1.0, help="logit 温度平滑系数（默认 1.0，可试 0.7）")
    ap.add_argument("--min-turn", type=int, default=0, help="从第几步开始启用 BeliefNet（默认 0，可试 6 仅中后期启用）")
    ap.add_argument("--seed", type=int, default=202612, help="随机种子")
    args = ap.parse_args()

    eng = ha.DouZeroWPEngine(args.models, adp_mode=False)
    if not eng.available:
        raise RuntimeError(f"DouZero 模型加载失败：{args.models}")

    b_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.belief, map_location=b_dev, weights_only=False)
    bnet = build_belief_net_from_ckpt(ckpt, b_dev)
    bnet.eval()
    print(f"[Belief评测 v2] 已加载 {args.belief} (Val NLL={ckpt.get('val_nll', 0):.4f} | 2/王准确率={ckpt.get('key_acc', 0):.1f}%)")
    print(f"[Belief评测 v2] 对称牌局={args.pairs} 副 (= {args.pairs*2} 局) | logit温度={args.temp} | min_turn={args.min_turn} | 65/35防御混合=开 | 模拟叫牌=开 | 设备={b_dev}")

    rng = random.Random(args.seed)
    stats = {"hero_ms": 0.0, "hero_turns": 0.0, "opp_ms": 0.0, "opp_turns": 0.0, "belief_ms": 0.0, "belief_calls": 0.0}

    ll_wins = 0
    fm_wins = 0
    p_20 = 0
    p_11 = 0
    p_02 = 0
    tot_score = 0
    t_start = time.perf_counter()

    for pi in range(1, args.pairs + 1):
        deck = _make_deck()
        rng.shuffle(deck)
        raw3 = [deck[0:17], deck[17:34], deck[34:51]]
        btm = deck[51:54]

        # 与训练分布完全一致：用 bid_sl 模拟三人叫/抢地主选出真地主并旋转到座位 0
        scores3 = (_score_bid_sl(eng, raw3[0]), _score_bid_sl(eng, raw3[1]), _score_bid_sl(eng, raw3[2]))
        ll_seat, bid_raw = _simulate_bidding(scores3, pi % 3, rng)
        h3 = (raw3[ll_seat], raw3[(ll_seat + 1) % 3], raw3[(ll_seat + 2) % 3])
        bids3 = [bid_raw[ll_seat], bid_raw[(ll_seat + 1) % 3], bid_raw[(ll_seat + 2) % 3]]

        w_ll, sc_ll = play_one_game(eng, bnet, b_dev, h3, btm, bids3, True, args.temp, args.min_turn, stats)
        w_fm, sc_fm = play_one_game(eng, bnet, b_dev, h3, btm, bids3, False, args.temp, args.min_turn, stats)

        if w_ll:
            ll_wins += 1
        if w_fm:
            fm_wins += 1
        if w_ll and w_fm:
            p_20 += 1
        elif (not w_ll) and (not w_fm):
            p_02 += 1
        else:
            p_11 += 1
        tot_score += (sc_ll + sc_fm)

        if pi % 10 == 0 or pi == args.pairs:
            games = pi * 2
            tot_w = ll_wins + fm_wins
            el = time.perf_counter() - t_start
            eta = el / pi * (args.pairs - pi)
            print(
                f"  进度 {pi:3d}/{args.pairs} 副 ({games:3d}局) | "
                f"总胜率 {tot_w/games*100:5.2f}% (地主 {ll_wins/pi*100:5.1f}% / 农民 {fm_wins/pi*100:5.1f}%) | "
                f"2-0:{p_20} 1-1:{p_11} 0-2:{p_02} | 零和净均分 {tot_score/games:+.3f} | 剩余 {eta:.0f}s"
            )

    games = args.pairs * 2
    tot_w = ll_wins + fm_wins
    n_dec = p_20 + p_02
    pval = _binom_one_sided_p(p_20, n_dec)
    print("\n" + "=" * 82)
    print(f"对称复式 A/B 结论（{games} 局，Hero = BeliefNet 65/35 精确采样 vs Opp = 现行基线）")
    print("-" * 82)
    print(f"  Belief 总胜率     : {tot_w}/{games} ({tot_w/games*100:.2f}%)  [>50.00% 即净胜]")
    print(f"  Belief 地主胜率   : {ll_wins}/{args.pairs} ({ll_wins/args.pairs*100:.2f}%)")
    print(f"  Belief 农民胜率   : {fm_wins}/{args.pairs} ({fm_wins/args.pairs*100:.2f}%)")
    print(f"  复式净胜副数      : 2-0={p_20} 副 | 1-1={p_11} 副 | 0-2={p_02} 副 (净胜 {p_20 - p_02:+d} 副, 单边 p={pval:.4f})")
    print(f"  严格零和净均分/局 : {tot_score/games:+.3f}")
    print(f"  平均决策耗时      : Hero {stats['hero_ms']/max(1,stats['hero_turns']):.1f}ms vs Opp {stats['opp_ms']/max(1,stats['opp_turns']):.1f}ms (Belief {stats['belief_ms']/max(1,stats['belief_calls']):.2f}ms/手)")
    print("=" * 82)


if __name__ == "__main__":
    main()
