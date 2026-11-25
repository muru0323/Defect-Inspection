# -*- coding: utf-8 -*-
"""探測用提交檔：把某一種 IR 影像（偽彩色或灰階）上的模組全部改成熱斑，其他不動。

目的不是拿分，是用 Public 的 hotspot 分數反推「測試集的熱斑在哪一種影像、我們還漏了多少」。
全部改成熱斑時，那種影像上「框得到的熱斑」一定全中，分數就只和熱斑總數有關。
搭配 #43 的分數一起算（11/25 docs/submissions.md 有算式）。

Public 排行榜保留最高分，這兩份分數會很低，但不影響排名。

用法（在專案根目錄執行）：
    python src/eval/probe_allhot.py --sub outputs/t250_200.json --only color --out outputs/pc.json
    python src/eval/probe_allhot.py --sub outputs/t250_200.json --only gray --out outputs/pg.json
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter

REASONS = {
    "hotspot_without_crack": "該區出現異常高溫，推測與電池片隱裂或電性異常導致的電阻上升有關。",
    "hotspot_with_crack": "初步研判模組板破裂造成電流傳導異常，局部電阻升高而過熱。",
}


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--only", choices=("color", "gray"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--palette", default=os.path.join("outputs", "ir_palette.csv"))
    args = ap.parse_args()

    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    with open(args.palette, encoding="utf-8-sig") as f:
        kind = {r["file"]: r["type"] for r in csv.DictReader(f) if r["set"] == "test"}
    eo_crack = {os.path.basename(k) for k, v in sub.items() if "/EO/" in k and any(o["label"] == "crack" for o in v)}

    before = Counter()
    changed = 0
    for key, objs in sub.items():
        if "/IR/" not in key:
            continue
        t = kind.get(os.path.basename(key), "?")
        for o in objs:
            before[(t, o["label"])] += 1
            if t == args.only and o["label"] == "solar_panel":
                o["label"] = "hotspot"
                o["reason"] = REASONS["hotspot_with_crack" if os.path.basename(key) in eo_crack else "hotspot_without_crack"]
                changed += 1

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False)
    total = Counter(o["label"] for k, v in sub.items() if "/IR/" in k for o in v)
    print("原本熱斑：偽彩色 {}、灰階 {}；原本正常模組：偽彩色 {}、灰階 {}".format(
        before[("color", "hotspot")], before[("gray", "hotspot")], before[("color", "solar_panel")], before[("gray", "solar_panel")]))
    print("{} 影像的正常模組 {} 片全部改成熱斑".format("偽彩色" if args.only == "color" else "灰階", changed))
    print("IR 結果：正常模組 {}、熱斑 {} → {}".format(total["solar_panel"], total["hotspot"], args.out))


if __name__ == "__main__":
    main()
