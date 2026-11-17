# -*- coding: utf-8 -*-
"""把提交檔的框畫在測試集 IR 影像上，用肉眼檢查熱斑抓得對不對。

顏色：綠＝正常模組、紅＝熱斑、黃＝裂痕。影像放大 2 倍，左邊是原圖、右邊是畫上框的圖。

用法（在專案根目錄執行）：
    畫 12 張偽彩色影像（平均挑）：
    python src/eval/draw_preds.py --sub outputs/submission_hotcls_color_plus09hot.json --palette-type color --n 12
    指定影像：
    python src/eval/draw_preds.py --sub outputs/submission_hotcls_color_plus09hot.json --images test_011 test_052
"""
import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

COLORS = {"solar_panel": (0, 255, 0), "hotspot": (0, 0, 255), "crack": (0, 255, 255)}


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--images", nargs="*", help="影像編號，例如 test_011")
    ap.add_argument("--palette-type", choices=("color", "gray"), help="沒指定 --images 時，從這一批平均挑")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--palette", default=os.path.join("outputs", "ir_palette.csv"))
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out", default=os.path.join("outputs", "draw"))
    args = ap.parse_args()

    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    if args.images:
        names = [n if n.endswith(".jpg") else n + ".jpg" for n in args.images]
    else:
        with open(args.palette, encoding="utf-8-sig") as f:
            rows = [r["file"] for r in csv.DictReader(f) if r["set"] == "test" and (not args.palette_type or r["type"] == args.palette_type)]
        rows.sort()
        step = max(1, len(rows) // args.n)
        names = rows[::step][:args.n]

    os.makedirs(args.out, exist_ok=True)
    for name in names:
        key = "test/IR/image/" + name
        img = cv2.imdecode(np.fromfile(os.path.join(args.data_root, key), dtype=np.uint8), cv2.IMREAD_COLOR)
        big = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        ov = big.copy()
        cnt = {}
        for o in sub.get(key, []):
            p = (np.asarray(o["points"]) * 2).astype(np.int32)
            cv2.polylines(ov, [p], True, COLORS.get(o["label"], (255, 255, 255)), 2)
            cnt[o["label"]] = cnt.get(o["label"], 0) + 1
        out = os.path.join(args.out, os.path.splitext(name)[0] + ".jpg")
        ok, buf = cv2.imencode(".jpg", np.hstack([big, ov]), [cv2.IMWRITE_JPEG_QUALITY, 90])
        buf.tofile(out)
        print("{}：{} → {}".format(name, cnt, out))


if __name__ == "__main__":
    main()
