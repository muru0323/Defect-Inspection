# -*- coding: utf-8 -*-
"""統計 IR 影像是灰階還是偽彩色（訓練集 vs 測試集）。

判斷方式：R、G、B 三個通道幾乎一樣 → 灰階；差很多 → 偽彩色。
訓練集另外統計：灰階／彩色各有多少熱斑。

用法（在專案根目錄執行）：
    python src/data/check_ir_palette.py

輸出：
    終端機印出統計
    outputs/ir_palette.csv   每張 IR 影像一列：集合、檔名、類型、通道差異
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter

import numpy as np
from PIL import Image


def channel_diff(path, size=128):
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB").resize((size, size)), dtype=np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return float((np.abs(r - g) + np.abs(g - b) + np.abs(r - b)).mean() / 3)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--thr", type=float, default=3.0, help="通道平均差異小於這個值視為灰階")
    ap.add_argument("--out", default=os.path.join("outputs", "ir_palette.csv"))
    args = ap.parse_args()

    rows = []
    for sub in ("train", "test"):
        folder = os.path.join(args.data_root, sub, "IR", "image")
        names = sorted(f for f in os.listdir(folder) if f.lower().endswith(".jpg"))
        for i, n in enumerate(names, 1):
            d = channel_diff(os.path.join(folder, n))
            rows.append({"set": sub, "file": n, "type": "gray" if d < args.thr else "color", "diff": round(d, 2)})
            if i % 200 == 0:
                print("  {} {}/{}".format(sub, i, len(names)))

    # 訓練集：熱斑數
    hot = Counter()
    label_dir = os.path.join(args.data_root, "train", "IR", "label")
    for r in rows:
        if r["set"] != "train":
            continue
        p = os.path.join(label_dir, os.path.splitext(r["file"])[0] + ".json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                shapes = json.load(f).get("shapes") or []
            n = sum(1 for s in shapes if s.get("label") == "hotspot")
            hot[(r["type"], "hotspots")] += n
            hot[(r["type"], "images_with_hotspot")] += 1 if n else 0

    print("\n[IR 影像色彩]")
    for sub in ("train", "test"):
        c = Counter(r["type"] for r in rows if r["set"] == sub)
        total = sum(c.values())
        print("  {:<5}：灰階 {}（{:.0%}）、彩色 {}（{:.0%}）".format(
            "訓練" if sub == "train" else "測試", c["gray"], c["gray"] / total, c["color"], c["color"] / total))
    print("\n[訓練集的熱斑分布]")
    for t in ("gray", "color"):
        print("  {}：熱斑 {} 個，分布在 {} 張影像".format(
            "灰階" if t == "gray" else "彩色", hot[(t, "hotspots")], hot[(t, "images_with_hotspot")]))
    for sub in ("train", "test"):
        for t in ("gray", "color"):
            ex = [r["file"] for r in rows if r["set"] == sub and r["type"] == t][:3]
            if ex:
                print("  例：{} {} → {}".format("訓練" if sub == "train" else "測試", "灰階" if t == "gray" else "彩色", ex))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["set", "file", "type", "diff"])
        w.writeheader()
        w.writerows(rows)
    print("\n已寫入 {}".format(args.out))


if __name__ == "__main__":
    main()
