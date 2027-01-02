#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
中局双模深瞻（GPU 2/4 步前瞻）严格对称复式 A/B 评测脚本 (bench_lookahead.py v2)
=============================================================================
严格对齐真实实战分布与零和数学标准：
  1. 真实叫/抢地主：使用 bid_sl.onnx 跑完整三人叫/抢/反抢拍卖选出真地主（并记录叫牌强弱）；
  2. 公平特征：双方共享完全一致的 WP+ResNet(20:80)、45-bit Alpha-Beta 残局精确求解、
     剩余地主底牌约束与动态 pass_constraints（过牌推断），仅隔离“中局双模深瞻”开关；
  3. 严格零和计分：地主胜负计 ±2×stake，农民两家合计同计 ±2×stake（完全对称无偏）；
  4. 统计学检验：输出 2-0 / 1-1 / 0-2 复式配对与精确单边二项 p 值，杜绝把随机波动当提升。

用法（PowerShell）：
  cd <项目目录>
  # 严格测「关闭中局深瞻 (0ply) vs 现行完整版 (full)」，默认 100 副 = 200 局
  python tools\bench_lookahead.py --models .\models --hero 0ply --opp full --pairs 100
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
import hok_ddz_auto as ha  # type: ignore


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
    raise RuntimeError("未加载 bid_sl.onnx，无法进行真实叫地主模拟！")


def _simulate_auction(
    scores3: Tuple[float, float, float],
    first_sp: int,
    call_th: float = -0.20,
    grab_th: float = 0.00,
) -> Tuple[int, int, List[int]]:
    """模拟完整三人叫/抢地主，返回 (地主座位, 叫抢倍率 1/2/4, 三家叫牌表态[-1/0/1/2])。"""
    bid_str = [0, 0, 0]
    caller = -1
    for k in range(3):
        p = (first_sp + k) % 3
        if scores3[p] > call_th:
            caller = p
            bid_str[p] = 1
            break
        bid_str[p] = -1

    if caller < 0:
        ll = int(max(range(3), key=lambda i: scores3[i]))
        return ll, 1, bid_str

    ll = caller
    mult = 1
    someone_grabbed = False
    for k in (1, 2):
        p = (caller + k) % 3
        if scores3[p] > grab_th:
            ll = p
            bid_str[p] = 2
            someone_grabbed = True
            mult *= 2
        else:
            bid_str[p] = -1

    if someone_grabbed and scores3[caller] > grab_th:
        ll = caller
        bid_str[caller] = 2
        mult *= 2

    return ll, min(mult, 4), bid_str


def _binom_one_sided_p(wins_20: int, losses_02: int) -> float:
    """精确单边二项检验 p 值（原假设：2-0 与 0-2 概率各 0.5）。"""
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


def _choose_move(
    eng: ha.DouZeroWPEngine,
    mode: str,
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
    rem_bottom: List[str],
    pass_constraints: Dict[str, List[int]],
    my_played_all: List[str],
    bottom_cards: List[str],
    action_seq_32: List[Tuple[str, ...]],
    stats: Dict[str, float],
) -> ha.Move:
    t0 = time.perf_counter()
    ranked = eng.evaluate_moves(
        hand=hand,
        rival=rival,
        role=role,
        outside_cards=outside,
        aligned_15_actions=aligned15,
        cur_left_cards=cur_left,
        cur_right_cards=cur_right,
        left_played_all=left_played_all,
        right_played_all=right_played_all,
        left_left_n=left_n,
        right_left_n=right_n,
        bomb_num=bomb_num,
        rem_landlord_bottom=rem_bottom,
        enable_search=False,
        pass_constraints=pass_constraints,
        my_played_all=my_played_all,
        bottom_cards=bottom_cards,
        action_seq_32=action_seq_32,
    )
    if not ranked:
        return ha.Move("pass", (), 0, 0)

    # 1. 双方公平共享 45-bit Alpha-Beta 残局精确求解（与主程序完全一致）
    if len(ranked) >= 2 and ranked[0][1] < 0.998:
        solved = eng._solve_endgame_pimc(
            ranked=ranked,
            hand=hand,
            rival=rival,
            role=role,
            outside_cards=outside,
            cur_left_cards=cur_left,
            cur_right_cards=cur_right,
            left_n=left_n,
            right_n=right_n,
            rem_landlord_bottom=rem_bottom,
            budget_ms=900.0,
            pass_constraints=pass_constraints,
        )
        if solved is not None:
            ranked = solved
            stats["eg_triggers"] += 1.0
        else:
            # 2. 仅在中局未触发残局时，按 mode 决定是否启用 GPU 2/4 步双模深瞻
            max_hand_for_la = {"0ply": 0, "tight10": 10, "tight12": 12, "tight14": 14, "full": 17, "v48": 17}[mode]
            if len(hand) <= max_hand_for_la and len(eng.models) == 3:
                la = eng._enhance_with_2ply_lookahead(
                    ranked=ranked,
                    hand=hand,
                    rival=rival,
                    role=role,
                    outside_cards=outside,
                    aligned_15_actions=aligned15,
                    cur_left_cards=cur_left,
                    cur_right_cards=cur_right,
                    left_played_all=left_played_all,
                    right_played_all=right_played_all,
                    left_n=left_n,
                    right_n=right_n,
                    bomb_num=bomb_num,
                    rem_landlord_bottom=rem_bottom,
                    budget_ms=750.0,
                    pass_constraints=pass_constraints,
                    my_played_all=my_played_all,
                    bottom_cards=bottom_cards,
                    action_seq_32=action_seq_32,
                )
                if la is not None:
                    ranked = la
                    stats["la_triggers"] += 1.0

    stats["moves"] += 1.0
    stats["ms"] += (time.perf_counter() - t0) * 1000.0
    return ranked[0][0]


def play_one_game(
    eng: ha.DouZeroWPEngine,
    hands_init: Tuple[List[str], List[str], List[str]],
    bottom_cards: List[str],
    bid_str_rotated: List[int],
    ll_mode: str,
    fm_mode: str,
    stats_ll: Dict[str, float],
    stats_fm: Dict[str, float],
) -> Tuple[bool, int]:
    """座位 0 固定为拍卖胜出的真地主（已含 3 张底牌），1=地主下家，2=地主上家。"""
    hands = [list(hands_init[0]), list(hands_init[1]), list(hands_init[2])]
    rem_bottom = list(bottom_cards)
    played_all: List[List[str]] = [[], [], []]
    last_act: List[Tuple[str, ...]] = [(), (), ()]
    aligned15: List[Tuple[str, ...]] = []
    seq32: List[Tuple[str, ...]] = []
    roles = ("landlord", "landlord_down", "landlord_up")

    pc: Dict[str, List[int]] = {
        "single": [0, 0, 0],
        "pair": [0, 0, 0],
        "triple": [0, 0, 0],
        "bomb": [0, 0, 0],
        "bid": list(bid_str_rotated),
    }

    cur = 0
    last_p = 0
    last_mv: Optional[ha.Move] = None
    bomb_num = 0

    for _ in range(200):
        rival = None if cur == last_p else last_mv
        left_i = (cur + 2) % 3
        right_i = (cur + 1) % 3
        outside = dict(collections.Counter(hands[left_i] + hands[right_i]))
        mode = ll_mode if cur == 0 else fm_mode
        st = stats_ll if cur == 0 else stats_fm

        mv = _choose_move(
            eng, mode, roles[cur], hands[cur], rival, outside,
            aligned15, last_act[left_i], last_act[right_i],
            played_all[left_i], played_all[right_i],
            len(hands[left_i]), len(hands[right_i]),
            bomb_num, rem_bottom, pc, played_all[cur], bottom_cards, seq32, st,
        )
        if mv.move_type != "pass":
            hands[cur] = ha._remove_cards(hands[cur], mv.cards)
            played_all[cur].extend(mv.cards)
            if cur == 0:
                for c in mv.cards:
                    if c in rem_bottom:
                        rem_bottom.remove(c)
            last_p = cur
            last_mv = mv
            if mv.move_type in ("bomb", "rocket"):
                bomb_num += 1
        elif rival is not None and (cur == 0) != (last_p == 0):
            if rival.move_type == "single" and rival.main_val >= 14:
                pc["single"][cur] = max(pc["single"][cur], int(rival.main_val))
            elif rival.move_type == "pair" and rival.main_val >= 11:
                pc["pair"][cur] = max(pc["pair"][cur], int(rival.main_val))
            elif rival.move_type in ("triple", "triple_1", "triple_2") and rival.main_val >= 11:
                pc["triple"][cur] = max(pc["triple"][cur], int(rival.main_val))
            elif rival.move_type == "bomb":
                pc["bomb"][cur] = max(pc["bomb"][cur], int(rival.main_val))

        last_act[cur] = tuple(mv.cards)
        aligned15.append(tuple(mv.cards))
        seq32.append(tuple(mv.cards))
        if not hands[cur]:
            return (cur == 0), bomb_num
        cur = (cur + 1) % 3
    return False, bomb_num


def main() -> None:
    ap = argparse.ArgumentParser(description="中局双模深瞻严格对称复式 A/B 评测 (v2)")
    ap.add_argument("--models", type=str, default=r".\models", help="models 根目录（需含 bid/ wp/ resnet/）")
    ap.add_argument("--hero", type=str, default="0ply", choices=["0ply", "tight10", "tight12", "tight14", "full", "v48"], help="待测方案（默认 0ply=关闭中局深瞻但保留残局精算）")
    ap.add_argument("--opp", type=str, default="full", choices=["0ply", "tight10", "tight12", "tight14", "full", "v48"], help="基线对手（默认 full=现行完整版）")
    ap.add_argument("--pairs", type=int, default=100, help="对称牌副数（默认 100 副 = 200 局）")
    ap.add_argument("--print-every", type=int, default=10, help="每多少副打印一次进度（默认 10 副）")
    ap.add_argument("--seed", type=int, default=202699, help="随机种子")
    args = ap.parse_args()

    eng = ha.DouZeroWPEngine(args.models, adp_mode=False)
    if not eng.available or len(eng.resnet_models) != 3:
        print("[错误] 需要同时加载 models/wp 与 models/resnet 权重。", file=sys.stderr)
        sys.exit(1)

    print(f"[严格复式评测 v2] 设备={eng.device} | Hero={args.hero} vs Opp={args.opp} | 对称牌数={args.pairs} 副 ({args.pairs*2} 局)")
    rng = random.Random(args.seed)
    base_deck = _make_deck()
    deals = []
    for i in range(args.pairs):
        d = list(base_deck)
        rng.shuffle(d)
        raw_h = [d[0:17], d[17:34], d[34:51]]
        btm = d[51:54]
        scores3 = (_score_bid_sl(eng, raw_h[0]), _score_bid_sl(eng, raw_h[1]), _score_bid_sl(eng, raw_h[2]))
        ll_seat, bid_mult, bid_str = _simulate_auction(scores3, i % 3)
        # 旋转座位使 0 号位永远是真实拍卖胜出的地主
        rot_h = (raw_h[ll_seat] + btm, raw_h[(ll_seat + 1) % 3], raw_h[(ll_seat + 2) % 3])
        rot_bid = [bid_str[ll_seat], bid_str[(ll_seat + 1) % 3], bid_str[(ll_seat + 2) % 3]]
        deals.append((rot_h, btm, bid_mult, rot_bid))

    t0 = time.perf_counter()
    ll_w = fm_w = 0
    pair_20 = pair_11 = pair_02 = 0
    net_score = 0.0
    st_hero = {"moves": 0.0, "la_triggers": 0.0, "eg_triggers": 0.0, "ms": 0.0}
    st_opp = {"moves": 0.0, "la_triggers": 0.0, "eg_triggers": 0.0, "ms": 0.0}

    for idx, (rot_h, btm, bid_mult, rot_bid) in enumerate(deals, 1):
        # 局 1：Hero 当真地主 vs Opp 当双农民
        w1, b1 = play_one_game(eng, rot_h, btm, rot_bid, args.hero, args.opp, st_hero, st_opp)
        stake1 = bid_mult * (2 ** min(b1, 5))
        net_score += (2.0 * stake1) if w1 else (-2.0 * stake1)
        if w1:
            ll_w += 1

        # 局 2：Hero 当双农民 vs Opp 当真地主（严格零和：农民队合计同计 ±2*stake）
        w2, b2 = play_one_game(eng, rot_h, btm, rot_bid, args.opp, args.hero, st_opp, st_hero)
        hero_fm_won = not w2
        stake2 = bid_mult * (2 ** min(b2, 5))
        net_score += (2.0 * stake2) if hero_fm_won else (-2.0 * stake2)
        if hero_fm_won:
            fm_w += 1

        pw = (1 if w1 else 0) + (1 if hero_fm_won else 0)
        if pw == 2:
            pair_20 += 1
        elif pw == 1:
            pair_11 += 1
        else:
            pair_02 += 1

        if idx % max(1, args.print_every) == 0 or idx == len(deals):
            tot = idx * 2
            wp = (ll_w + fm_w) / tot * 100.0
            pval = _binom_one_sided_p(pair_20, pair_02)
            el = time.perf_counter() - t0
            eta = el / idx * (len(deals) - idx)
            print(
                f"  进度 {idx:3d}/{len(deals)} 副 ({tot:3d}局) | "
                f"Hero WP={wp:5.2f}% (地主 {ll_w/idx*100:5.1f}% / 农民 {fm_w/idx*100:5.1f}%) | "
                f"配对 {pair_20}-{pair_11}-{pair_02} (p={pval:.4f}) | "
                f"严格零和 {net_score/tot:+.3f} | 已用 {el:.0f}s 剩余 {eta:.0f}s",
                flush=True,
            )

    tot = len(deals) * 2
    wp = (ll_w + fm_w) / tot * 100.0
    pval = _binom_one_sided_p(pair_20, pair_02)
    h_ms = st_hero["ms"] / max(1.0, st_hero["moves"])
    o_ms = st_opp["ms"] / max(1.0, st_opp["moves"])
    print("\n" + "=" * 82)
    print(f"严格对称复式结论（{tot} 局，Hero={args.hero} vs Opp={args.opp}，双方均开 45-bit 残局精算）")
    print("-" * 82)
    print(f"  Hero 总胜率   : {ll_w + fm_w}/{tot} ({wp:.2f}%)  [>50% 表示 Hero 更强]")
    print(f"  Hero 地主胜率 : {ll_w}/{len(deals)} ({ll_w/len(deals)*100:.2f}%) | Hero 农民胜率 : {fm_w}/{len(deals)} ({fm_w/len(deals)*100:.2f}%)")
    print(f"  复式配对统计  : 2-0={pair_20} 副 | 1-1={pair_11} 副 | 0-2={pair_02} 副 (净胜 {pair_20-pair_02:+d} 副, 单边 p={pval:.4f})")
    print(f"  严格零和均分  : {net_score/tot:+.3f} / 局")
    print(f"  平均决策耗时  : Hero {h_ms:.1f}ms (深瞻触发 {st_hero['la_triggers']/max(1,st_hero['moves'])*100:.1f}%) vs Opp {o_ms:.1f}ms (深瞻触发 {st_opp['la_triggers']/max(1,st_opp['moves'])*100:.1f}%)")
    print("=" * 82)


if __name__ == "__main__":
    main()
