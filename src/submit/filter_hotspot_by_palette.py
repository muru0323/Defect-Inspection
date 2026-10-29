# -*- coding: utf-8 -*-
"""診斷用：從提交檔中，只保留灰階或偽彩色 IR 影像上的熱斑，另一批的熱斑全部拿掉。

搭配兩次上傳的 Public 分數，可以推算熱斑答對的部分來自哪一批影像。
其他類別（solar_panel、crack）完全不動。

需要先跑過 src/data/check_ir_palette.py（產生 outputs/ir_palette.csv）。

用法（在專案根目錄執行）：
    python src/submit/filter_hotspot_by_palette.py --sub outputs/submission_hot015.json --keep color --out outputs/submission_hot_coloronly.json
    python src/submit/filter_hotspot_by_palette.py --sub outputs/submission_hot015.json --keep gray --out outputs/submission_hot_grayonly.json
"""
import argparse
import csv
import json
import os
import sys


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True, help="提交檔（不含 score 的版本）")
    ap.add_argument("--keep", choices=("gray", "color"), required=True, help="保留哪一批影像的熱斑")
    ap.add_argument("--palette", default=os.path.join("outputs", "ir_palette.csv"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.palette, encoding="utf-8-sig") as f:
        kind = {r["file"]: r["type"] for r in csv.DictReader(f) if r["set"] == "test"}
    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)

    kept = removed = 0
    for key, objs in sub.items():
        if "/IR/" not in key:
            continue
        t = kind.get(os.path.basename(key))
        new = []
        for o in objs:
            if o["label"] == "hotspot":
                if t == args.keep:
                    kept += 1
                else:
                    removed += 1
                    continue
            new.append(o)
        sub[key] = new

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False)
    name = "偽彩色" if args.keep == "color" else "灰階"
    print("只保留{}影像的熱斑：保留 {} 個、拿掉 {} 個 → {}".format(name, kept, removed, args.out))


if __name__ == "__main__":
    main()
