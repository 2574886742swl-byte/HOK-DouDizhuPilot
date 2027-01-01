# -*- coding: utf-8 -*-
r"""
残局 45-bit Alpha-Beta 求解器自检与性能评测脚本（无需模型与模拟器，5秒跑完）
用法：
  python tools\bench_endgame.py --cases 30 --budget 350
"""

from __future__ import annotations

import argparse
import collections
import random
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _cand in (_HERE, _HERE.parent, _HERE.parent / "core"):
    if (_cand / "hok_ddz_auto.py").exists():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break

import hok_ddz_auto as ddz  # type: ignore


def main() -> None:
    ap = argparse.ArgumentParser(description="v48 位压缩 Alpha-Beta 残局求解器性能与缓存命中自检")
    ap.add_argument("--cases", type=int, default=30, help="随机测试残局数（15~26张，默认30）")
    ap.add_argument("--budget", type=float, default=350.0, help="单局 PIMC 预算毫秒数（默认350ms）")
    ap.add_argument("--seed", type=int, default=2026, help="随机种子")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    deck = [r for r in ddz.RANK_ORDER[:13] for _ in range(4)] + ["SJ", "BJ"]
    eng = ddz.DouZeroWPEngine.__new__(ddz.DouZeroWPEngine)
    eng._endgame_solver = ddz.BitpackedEndgameSolver(max_tt_size=350000)

    solved = 0
    total_ms = 0.0
    tested = 0
    roles = ["landlord", "landlord_down", "landlord_up"]

    print(f"=== v48 Bitpacked Alpha-Beta 残局压测 ({args.cases} 局 | 预算 {args.budget:.0f}ms/局) ===")
    for i in range(args.cases):
        d = list(deck)
        rng.shuffle(d)
        n0 = rng.randint(5, 9)
        n1 = rng.randint(5, 8)
        n2 = rng.randint(5, 8)
        role = roles[i % 3]
        h_self = d[:n0]
        outside = dict(collections.Counter(d[n0:n0 + n1 + n2]))
        moves = ddz.generate_legal_moves(h_self, None)
        if len(moves) < 2:
            continue
        tested += 1
        ranked = [(m, 0.5, "base") for m in moves[:6]]
        t0 = time.perf_counter()
        res = eng._solve_endgame_pimc(
            ranked=ranked,
            hand=h_self,
            rival=None,
            role=role,
            outside_cards=outside,
            cur_left_cards=[],
            cur_right_cards=[],
            left_n=n1,
            right_n=n2,
            rem_landlord_bottom=[],
            budget_ms=args.budget,
        )
        dt = (time.perf_counter() - t0) * 1000.0
        total_ms += dt
        if res is not None:
            solved += 1

    sv = eng._endgame_solver
    hit_rate = sv.hits / float(max(1, sv.hits + sv.misses)) * 100.0
    print(f"完成压测：{tested} 局 | 成功精算：{solved}/{tested} ({solved / max(1, tested) * 100:.1f}%)")
    print(f"平均耗时：{total_ms / max(1, tested):.1f} ms/局 | 置换表条目：{len(sv.tt):,} | TT 命中率：{hit_rate:.1f}% ({sv.hits:,} 命中)")


if __name__ == "__main__":
    main()
