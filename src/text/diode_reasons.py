# -*- coding: utf-8 -*-
"""把「看起來像旁路二極體造成」的熱斑換上二極體的根因句子，其他熱斑不動。

依據（11/19 hot_types.py 在訓練集上的結果）：旁路二極體造成的熱斑，模組裡會有一整條
（約 1/3 模組寬）變熱的亮帶，stripe 分數中位數 50（內部隱裂只有 10.5，兩者四分位數不重疊）。

做法：
1. 從訓練集找出二極體類（同場景 EO 沒裂痕、根因提到二極體／串列）最常出現的句子。
   原本的四句根因也是各類最常見的句子，和官方參考描述很接近，所以照同樣的方式挑。
2. 對提交檔裡「同場景 EO 沒有裂痕」的熱斑算 stripe 分數，≥ --thr 的換成二極體句子。

用法（在專案根目錄執行）：
    先看分布、不寫檔：
    python src/text/diode_reasons.py --sub outputs/submission_spot70_d40_plus09hot_dd.json --dry
    套用：
    python src/text/diode_reasons.py --sub outputs/submission_spot70_d40_plus09hot_dd.json --thr-gray 35 --thr-color 999 --out outputs/submission_xxx_diode.json
"""
import argparse
import csv
import glob
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "hotcls"))
from hot_types import DIODE_WORDS, stripe_score  # noqa: E402
from spot_rule import read_gray  # noqa: E402


def train_diode_sentences(root):
    eo_crack = set()
    for path in glob.glob(os.path.join(root, "train", "EO", "label", "*.json")):
        with open(path, encoding="utf-8") as f:
            if any(s.get("label") == "crack" for s in json.load(f).get("shapes", [])):
                eo_crack.add(os.path.splitext(os.path.basename(path))[0])
    cnt = Counter()
    for path in glob.glob(os.path.join(root, "train", "IR", "label", "*.json")):
        stem = os.path.splitext(os.path.basename(path))[0]
        if stem in eo_crack:
            continue
        with open(path, encoding="utf-8") as f:
            for s in json.load(f).get("shapes", []):
                r = (s.get("reason") or "").strip()
                if s.get("label") == "hotspot" and any(w in r for w in DIODE_WORDS):
                    cnt[r] += 1
    return cnt


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--thr", type=float, default=35, help="兩種影像共用的門檻")
    ap.add_argument("--thr-gray", type=float, help="灰階影像的門檻（不給就用 --thr）")
    ap.add_argument("--thr-color", type=float, help="偽彩色影像的門檻（不給就用 --thr；給很大的數字等於不套用）")
    ap.add_argument("--sentence", help="指定二極體句子（不給就用訓練集最常見的那句）")
    ap.add_argument("--dry", action="store_true", help="只印分布，不寫檔")
    ap.add_argument("--out")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--palette", default=os.path.join("outputs", "ir_palette.csv"))
    args = ap.parse_args()

    cnt = train_diode_sentences(args.data_root)
    print("訓練集二極體類最常見的句子：")
    for r, c in cnt.most_common(3):
        print("  {:3d} 次  {}".format(c, r))
    sentence = args.sentence or (cnt.most_common(1)[0][0] if cnt else None)
    if not sentence:
        sys.exit("訓練集找不到二極體類的句子")

    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    kind = {}
    if os.path.exists(args.palette):
        with open(args.palette, encoding="utf-8-sig") as f:
            kind = {r["file"]: r["type"] for r in csv.DictReader(f) if r["set"] == "test"}
    eo_crack = {os.path.basename(k) for k, v in sub.items() if "/EO/" in k and any(o["label"] == "crack" for o in v)}

    items = []  # (key, index, palette, stripe)
    for key, objs in sub.items():
        name = os.path.basename(key)
        if "/IR/" not in key or name in eo_crack:
            continue
        hots = [i for i, o in enumerate(objs) if o["label"] == "hotspot"]
        if not hots:
            continue
        gray = read_gray(os.path.join(args.data_root, key))
        for i in hots:
            items.append((key, i, kind.get(name, "?"), stripe_score(gray, objs[i]["points"])))

    names = {"gray": "灰階", "color": "偽彩色", "?": "未知"}
    print("\n同場景沒有裂痕的熱斑 {} 個，stripe 分數分布：".format(len(items)))
    for t in sorted({it[2] for it in items}):
        v = np.array([it[3] for it in items if it[2] == t])
        print("  {}（{} 個）：中位數 {:.1f}，第 75／90 百分位 {:.1f}／{:.1f}".format(
            names.get(t, t), len(v), np.median(v), np.percentile(v, 75), np.percentile(v, 90)))
        print("    " + "、".join("≥{} 有 {} 個".format(th, int((v >= th).sum())) for th in (20, 25, 30, 35, 40, 50)))
    print("  參考：訓練集熱斑中二極體類約佔 9%（444 個中 38 個）")

    if args.dry:
        return
    if not args.out:
        sys.exit("套用時需要 --out")
    thr = {"gray": args.thr if args.thr_gray is None else args.thr_gray,
           "color": args.thr if args.thr_color is None else args.thr_color}
    changed = Counter()
    for key, i, t, s in items:
        if s >= thr.get(t, args.thr):
            sub[key][i]["reason"] = sentence
            changed[t] += 1
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False)
    print("\n門檻 灰階 {}、偽彩色 {}，換成二極體句子：{}".format(thr["gray"], thr["color"], "、".join("{} {} 個".format(names.get(t, t), c) for t, c in changed.items()) or "0 個"))
    print("使用的句子：{}".format(sentence))
    print("→ {}".format(args.out))


if __name__ == "__main__":
    main()
