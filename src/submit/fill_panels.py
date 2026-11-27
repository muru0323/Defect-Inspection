# -*- coding: utf-8 -*-
"""用另一份提交檔（例如官方 baseline）補上我們漏框的模組。

11/27 看灰階測試圖發現：不少模組我們完全沒有框（例如 test_236 三片都沒框、test_360 左邊兩欄），
官方 baseline 在灰階多框了約 1,370 片模組。漏框的模組一定拿不到 solar_panel 的分數，
如果它是熱斑也不可能被標到。

做法：donor 的每個 solar_panel 框，如果和我們所有的框（任何類別）重疊的部分不到 --max-cover，
就當成漏框的模組加進來（標成 solar_panel，框用 donor 的）。和我們的框有明顯重疊的一律不加，
避免同一片模組出現兩個框。

用法（在專案根目錄執行）：
    python src/submit/fill_panels.py --base outputs/blg45.json --donor outputs/baseline_sub.json --only gray --out outputs/fill_g.json
    --only 可以是 gray、color、eo；不給就三種都補。
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter

import cv2
import numpy as np


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--donor", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", choices=("gray", "color", "eo"))
    ap.add_argument("--max-cover", type=float, default=0.2, help="donor 框被我們的框蓋住的比例低於這個才加")
    ap.add_argument("--min-area-ratio", type=float, default=0.3, help="donor 框面積至少要是同張影像我們模組面積中位數的這個倍數（太小的不加）")
    ap.add_argument("--palette", default=os.path.join("outputs", "ir_palette.csv"))
    args = ap.parse_args()

    with open(args.base, encoding="utf-8") as f:
        base = json.load(f)
    with open(args.donor, encoding="utf-8") as f:
        donor = json.load(f)
    if set(base) != set(donor):
        sys.exit("兩份提交檔的影像清單不同，請確認檔案")
    with open(args.palette, encoding="utf-8-sig") as f:
        kind = {r["file"]: r["type"] for r in csv.DictReader(f) if r["set"] == "test"}

    def img_type(key):
        return "eo" if "/EO/" in key else kind.get(os.path.basename(key), "?")

    stats = Counter()
    for key, dobjs in donor.items():
        t = img_type(key)
        if args.only and t != args.only:
            continue
        cands = [o for o in dobjs if o["label"] == "solar_panel"]
        if not cands:
            continue
        objs = base[key]
        allpts = [np.asarray(o["points"], np.float32) for o in objs] + [np.asarray(o["points"], np.float32) for o in cands]
        W = int(np.ceil(max(p[:, 0].max() for p in allpts))) + 2
        H = int(np.ceil(max(p[:, 1].max() for p in allpts))) + 2
        mask = np.zeros((H, W), np.uint8)
        areas = []
        for o in objs:
            pts = np.round(np.asarray(o["points"], np.float32)).astype(np.int32)
            cv2.fillPoly(mask, [pts], 1)
            if o["label"] in ("solar_panel", "hotspot"):
                areas.append(cv2.contourArea(pts.astype(np.float32)))
        med = np.median(areas) if areas else 0
        for o in cands:
            pts = np.round(np.asarray(o["points"], np.float32)).astype(np.int32)
            m = np.zeros_like(mask)
            cv2.fillPoly(m, [pts], 1)
            a = int(m.sum())
            if a == 0:
                continue
            cover = float((mask[m > 0]).mean())
            if cover >= args.max_cover:
                stats[(t, "重疊不加")] += 1
                continue
            if med and a < args.min_area_ratio * med:
                stats[(t, "太小不加")] += 1
                continue
            objs.append({"label": "solar_panel", "points": o["points"]})
            cv2.fillPoly(mask, [pts], 1)  # 避免 donor 自己重複的框都被加進來
            stats[(t, "補上")] += 1

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(base, f, ensure_ascii=False)
    names = {"gray": "灰階", "color": "偽彩色", "eo": "EO"}
    for t in ("gray", "color", "eo"):
        if any(k[0] == t for k in stats):
            print("{}：補上 {}、和我們的框重疊不加 {}、太小不加 {}".format(
                names[t], stats[(t, "補上")], stats[(t, "重疊不加")], stats[(t, "太小不加")]))
    total = Counter(o["label"] for v in base.values() for o in v)
    print("結果：solar_panel {}、hotspot {}、crack {} → {}".format(total["solar_panel"], total["hotspot"], total["crack"], args.out))


if __name__ == "__main__":
    main()
