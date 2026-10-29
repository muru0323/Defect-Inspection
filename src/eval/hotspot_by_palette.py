# -*- coding: utf-8 -*-
"""比較測試集 IR 灰階影像與偽彩色影像的預測量，找出熱斑漏掉的地方。

需要先跑過 src/data/check_ir_palette.py（產生 outputs/ir_palette.csv）。

用法（在專案根目錄執行）：
    python src/eval/hotspot_by_palette.py --pred outputs/1025_f37ddc3_pred_test_irgray.json

訓練集的熱斑約佔每張影像 0.42 個；測試集影像比較密，預期每張應該更多。
如果偽彩色影像的熱斑明顯少於灰階影像，代表轉灰階的方式可能讓熱斑變得不明顯。
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="含 score 的預測檔")
    ap.add_argument("--palette", default=os.path.join("outputs", "ir_palette.csv"))
    ap.add_argument("--thr", type=float, nargs="*", default=[0.15, 0.25])
    args = ap.parse_args()

    if not os.path.exists(args.palette):
        sys.exit("找不到 {}，請先執行 python src/data/check_ir_palette.py".format(args.palette))
    with open(args.palette, encoding="utf-8-sig") as f:
        kind = {r["file"]: r["type"] for r in csv.DictReader(f) if r["set"] == "test"}
    with open(args.pred, encoding="utf-8") as f:
        pred = json.load(f)

    groups = defaultdict(list)  # type -> list of objs per image
    for key, objs in pred.items():
        if "/IR/" not in key:
            continue
        t = kind.get(os.path.basename(key))
        if t:
            groups[t].append(objs)

    names = {"gray": "灰階", "color": "偽彩色"}
    print("=" * 64)
    print("測試集 IR：灰階 vs 偽彩色")
    print("=" * 64)
    for t in ("gray", "color"):
        imgs = groups.get(t, [])
        n = len(imgs) or 1
        print("\n[{}] {} 張".format(names[t], len(imgs)))
        for thr in args.thr:
            panels = sum(1 for objs in imgs for o in objs if o["label"] == "solar_panel" and o["score"] >= thr)
            hots = sum(1 for objs in imgs for o in objs if o["label"] == "hotspot" and o["score"] >= thr)
            with_hot = sum(1 for objs in imgs if any(o["label"] == "hotspot" and o["score"] >= thr for o in objs))
            print("  信心 ≥ {:.2f}：每張模組 {:.1f} 片、熱斑 {:.2f} 個（共 {} 個）、有熱斑的影像 {} 張（{:.0%}）".format(
                thr, panels / n, hots / n, hots, with_hot, with_hot / n))
        scores = sorted(o["score"] for objs in imgs for o in objs if o["label"] == "hotspot")
        if scores:
            q = lambda p: scores[min(len(scores) - 1, int(p * len(scores)))]
            print("  熱斑信心分數（10% / 中位數 / 90%）：{:.2f} / {:.2f} / {:.2f}".format(q(0.1), q(0.5), q(0.9)))
    print("\n參考：訓練集每張影像平均 0.42 個熱斑，約 41% 的影像有熱斑。")


if __name__ == "__main__":
    main()
