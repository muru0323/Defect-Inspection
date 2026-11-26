# -*- coding: utf-8 -*-
"""把另一份提交檔（donor）的熱斑加進這份提交檔（base）。

用途：帶上 #9 的熱斑，讓每個成因類別都有配對，F1_TEXT 才不會是 0。
加進來的熱斑保留 donor 原本的 reason。

兩種模式：
- 預設：全部直接加入，同一片模組可能出現兩個熱斑框（重複框會拉低熱斑的精確率）。
- --dedupe：逐一比對 base 裡同一張影像的物件（IoU ≥ --iou 算同一片）：
    和 base 的熱斑重疊 → 不加（base 已經有了）
    和 base 的正常模組重疊 → 拿掉那片正常模組，換成 donor 的熱斑
    都沒重疊 → 直接加入
- --dedupe --relabel：和正常模組重疊時，不換成 donor 的框，而是把我們自己那片模組改標成熱斑
  （框維持我們的多邊形，根因用我們的四句之一，依同場景 EO 有沒有裂痕決定）；
  都沒重疊的 donor 熱斑不加。適合 donor 的框比較粗（例如官方 baseline 的矩形框）。
  定位分數依重疊程度給部分分數（官方 baseline README 第 9 節），框越貼越好。

用法（在專案根目錄執行）：
    python src/submit/add_hotspots.py --base outputs/submission_spot70_d40.json --donor outputs/submission_hot015.json --dedupe --out outputs/submission_spot70_d40_plus09hot_dd.json
    只加偽彩色影像上的熱斑（需要 outputs/ir_palette.csv）：加上 --only color
"""
import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

REASONS = {
    "hotspot_without_crack": "該區出現異常高溫，推測與電池片隱裂或電性異常導致的電阻上升有關。",
    "hotspot_with_crack": "初步研判模組板破裂造成電流傳導異常，局部電阻升高而過熱。",
}


def poly_iou(a, b):
    """兩個多邊形的 IoU（在兩者外框範圍內畫成遮罩計算）。"""
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    x0 = int(np.floor(min(a[:, 0].min(), b[:, 0].min())))
    y0 = int(np.floor(min(a[:, 1].min(), b[:, 1].min())))
    x1 = int(np.ceil(max(a[:, 0].max(), b[:, 0].max())))
    y1 = int(np.ceil(max(a[:, 1].max(), b[:, 1].max())))
    if (min(a[:, 0].max(), b[:, 0].max()) <= max(a[:, 0].min(), b[:, 0].min()) or
            min(a[:, 1].max(), b[:, 1].max()) <= max(a[:, 1].min(), b[:, 1].min())):
        return 0.0
    w, h = x1 - x0 + 1, y1 - y0 + 1
    ma = np.zeros((h, w), np.uint8)
    mb = np.zeros((h, w), np.uint8)
    off = np.array([x0, y0], np.float32)
    cv2.fillPoly(ma, [np.round(a - off).astype(np.int32)], 1)
    cv2.fillPoly(mb, [np.round(b - off).astype(np.int32)], 1)
    inter = int(np.logical_and(ma, mb).sum())
    union = int(np.logical_or(ma, mb).sum())
    return inter / union if union else 0.0


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="要加熱斑的提交檔")
    ap.add_argument("--donor", required=True, help="熱斑從這份拿")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dedupe", action="store_true", help="不加重複的熱斑；和正常模組重疊時取代它")
    ap.add_argument("--iou", type=float, default=0.5, help="--dedupe 判斷同一片模組的 IoU 門檻")
    ap.add_argument("--only", choices=("gray", "color"), help="只加入灰階或偽彩色 IR 影像上的熱斑（不設就全部加入）")
    ap.add_argument("--palette", default=os.path.join("outputs", "ir_palette.csv"))
    ap.add_argument("--relabel", action="store_true", help="搭配 --dedupe：把我們重疊的那片模組改標熱斑，不用 donor 的框")
    args = ap.parse_args()
    if args.relabel and not args.dedupe:
        sys.exit("--relabel 要搭配 --dedupe")

    with open(args.base, encoding="utf-8") as f:
        base = json.load(f)
    with open(args.donor, encoding="utf-8") as f:
        donor = json.load(f)

    eo_crack = {os.path.basename(k) for k, v in base.items() if "/EO/" in k and any(o["label"] == "crack" for o in v)}
    if set(base) != set(donor):
        sys.exit("兩份提交檔的影像清單不同，請確認檔案")

    kind = {}
    if args.only:
        with open(args.palette, encoding="utf-8-sig") as f:
            kind = {r["file"]: r["type"] for r in csv.DictReader(f) if r["set"] == "test"}

    before = sum(1 for v in base.values() for o in v if o["label"] == "hotspot")
    added = replaced = skipped = dropped = 0
    for key, objs in donor.items():
        if args.only and kind.get(os.path.basename(key)) != args.only:
            continue
        hots = [o for o in objs if o["label"] == "hotspot"]
        if not args.dedupe:
            base[key].extend(hots)
            added += len(hots)
            continue
        for h in hots:
            best_i, best_iou = None, 0.0
            for i, o in enumerate(base[key]):
                if o["label"] not in ("hotspot", "solar_panel"):
                    continue
                v = poly_iou(h["points"], o["points"])
                if v > best_iou:
                    best_i, best_iou = i, v
            if best_i is not None and best_iou >= args.iou:
                if base[key][best_i]["label"] == "hotspot":
                    skipped += 1
                    continue
                if args.relabel:
                    o = base[key][best_i]
                    o["label"] = "hotspot"
                    o["reason"] = REASONS["hotspot_with_crack" if os.path.basename(key) in eo_crack else "hotspot_without_crack"]
                else:
                    base[key][best_i] = h
                replaced += 1
            elif args.relabel:
                dropped += 1
            else:
                base[key].append(h)
                added += 1

    after = sum(1 for v in base.values() for o in v if o["label"] == "hotspot")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(base, f, ensure_ascii=False)
    if args.dedupe:
        if args.relabel:
            print("donor 熱斑：已重複不加 {}、我們的正常模組改標熱斑 {}、沒對到模組不加 {}".format(skipped, replaced, dropped))
        else:
            print("donor 熱斑：已重複不加 {}、取代正常模組 {}、直接加入 {}".format(skipped, replaced, added))
    print("熱斑：原本 {} 個 → {} 個 → {}".format(before, after, args.out))


if __name__ == "__main__":
    main()
