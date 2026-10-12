# -*- coding: utf-8 -*-
"""列出所有根因文字與出現次數，並比較 IR 熱斑「同場景 EO 有無裂痕」時的根因差異。

需要先跑過 src/data/build_annotation_table.py（會產生 outputs/annotations.csv）。

用法（在專案根目錄執行）：
    python src/text/list_reasons.py

輸出：
    outputs/reasons.csv   每種不重複根因一列：模態、類別、同場景 EO 是否有裂痕、根因、次數
    終端機印出完整清單     請整段複製給 Claude 看
"""
import argparse
import csv
import os
import sys
from collections import Counter, defaultdict

ANOMALY = ("hotspot", "crack")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=os.path.join("outputs", "annotations.csv"))
    ap.add_argument("--out", default=os.path.join("outputs", "reasons.csv"))
    args = ap.parse_args()

    if not os.path.exists(args.table):
        sys.exit("找不到 {}，請先執行 python src/data/build_annotation_table.py".format(args.table))

    with open(args.table, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["label"] in ANOMALY]

    eo_crack_scenes = {r["scene"] for r in rows if r["modality"] == "EO" and r["label"] == "crack"}
    ir_hot_scenes = {r["scene"] for r in rows if r["modality"] == "IR" and r["label"] == "hotspot"}

    def group_of(r):
        if r["modality"] == "IR":
            return "同場景EO有裂痕" if r["scene"] in eo_crack_scenes else "同場景EO無裂痕"
        return "同場景IR有熱斑" if r["scene"] in ir_hot_scenes else "同場景IR無熱斑"

    counts = defaultdict(Counter)
    for r in rows:
        counts[(r["modality"], r["label"], group_of(r))][r["reason"].strip()] += 1

    out_rows = []
    for key in sorted(counts):
        mod, lab, grp = key
        c = counts[key]
        print("\n=== {} {}｜{}：{} 筆，不重複 {} 種 ===".format(mod, lab, grp, sum(c.values()), len(c)))
        for txt, n in c.most_common():
            print("{:>4}  {}".format(n, txt))
            out_rows.append({"modality": mod, "label": lab, "group": grp, "reason": txt, "count": n})

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["modality", "label", "group", "reason", "count"])
        w.writeheader()
        w.writerows(out_rows)
    print("\n已寫入 {}（{} 列）".format(args.out, len(out_rows)))


if __name__ == "__main__":
    main()
