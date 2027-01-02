#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
翻车错题本一键复盘工具 (review_upsets.py)
==========================================
用途：
  读取 logs/upset_losses.jsonl，自动统计高胜率翻车局 & 我方交炸输局，
  并标出每局“胜率断崖暴跌”的关键转折手，方便精准定位 AI 短板。

用法（PowerShell）：
  cd <项目目录>
  python tools\review_upsets.py --last 10
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent if _HERE.name.lower() == "tools" else _HERE


def main() -> None:
    ap = argparse.ArgumentParser(description="翻车错题本复盘工具")
    ap.add_argument("--file", type=str, default=str(_ROOT / "logs" / "upset_losses.jsonl"), help="错题本 JSONL 路径")
    ap.add_argument("--last", type=int, default=10, help="展示最近多少局翻车详单（默认 10）")
    args = ap.parse_args()

    p = Path(args.file)
    if not p.is_file():
        print(f"暂无错题本记录：{p}（挂机出现高胜率 >=72% 翻车或我方交炸输局时会自动生成）")
        return

    recs = []
    for ln in p.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            try:
                recs.append(json.loads(ln))
            except Exception:
                pass

    if not recs:
        print("错题本为空。")
        return

    role_cnt = collections.Counter(r.get("role", "unknown") for r in recs)
    bomb_losses = sum(1 for r in recs if int(r.get("my_bombs", 0)) >= 1)
    hi_wp_losses = sum(1 for r in recs if float(r.get("max_wp", 0.0)) >= 0.72)
    eg_losses = sum(1 for r in recs if r.get("endgame"))

    print(f"=== 翻车错题本总览（共 {len(recs)} 局）===")
    print(f"角色分布：地主 {role_cnt.get('landlord', 0)} 局 | 农民 {role_cnt.get('farmer', 0)} 局")
    print(f"类型分布：高胜率翻车(>=72%) {hi_wp_losses} 局 | 我方交炸输 {bomb_losses} 局 | 触发残局 {eg_losses} 局\n")

    show = recs[-max(1, args.last):]
    for idx, r in enumerate(show, len(recs) - len(show) + 1):
        role_cn = "地主" if r.get("role") == "landlord" else ("农民" if r.get("role") == "farmer" else "未知")
        tags = " / ".join(r.get("tags", []))
        turns = r.get("turns", [])
        print(f"#{idx:02d} [{r.get('timestamp')}] {role_cn} ({r.get('version','')}) | {tags} | 叫牌分={r.get('bid_score')} | 全场炸={r.get('bombs')} 我方炸={r.get('my_bombs')}")

        # 找出胜率跌幅最大的转折手
        worst_drop = 0.0
        drop_i = -1
        for i in range(1, len(turns)):
            d = float(turns[i - 1].get("wp", 0.0)) - float(turns[i].get("wp", 0.0))
            if d > worst_drop:
                worst_drop = d
                drop_i = i

        for i, st in enumerate(turns):
            mark = " <-- 胜率暴跌转折点!" if i == drop_i and worst_drop >= 0.18 else ""
            hand_s = " ".join(st.get("hand", []))
            opp_n = st.get("opp_n", [0, 0])
            top_s = " | ".join(f"{c['mv']}({c['wp']*100:.0f}%)" for c in st.get("top3", [])[:2])
            print(f"    T{i+1:02d} [{st.get('t')}] 剩({len(st.get('hand',[]))}/左{opp_n[0]}/右{opp_n[1]}) 对手:{st.get('rival')} -> 出:{st.get('chosen')} ({st.get('wp',0)*100:.1f}%) [{top_s}]{mark}")
        print()


if __name__ == "__main__":
    main()
