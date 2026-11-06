# -*- coding: utf-8 -*-
"""診斷用：把另一份提交檔（donor）的熱斑加進這份提交檔（base），其他物件都不動。

用途：測試 F1_TEXT 會不會因為帶上 #9 的熱斑而回到 1.0。
加進來的熱斑保留 donor 原本的 reason；不做去重，所以同一片模組可能有兩個熱斑框。

用法（在專案根目錄執行）：
    python src/submit/add_hotspots.py --base outputs/submission_ir1280.json --donor outputs/submission_hot015.json --out outputs/submission_ir1280_plus09hot.json
    只加偽彩色影像上的熱斑（需要 outputs/ir_palette.csv）：
    python src/submit/add_hotspots.py --base outputs/submission_ir1280.json --donor outputs/submission_hot015.json --only color --out outputs/submission_ir1280_plus09hot_color.json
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
    ap.add_argument("--base", required=True, help="要加熱斑的提交檔")
    ap.add_argument("--donor", required=True, help="熱斑從這份拿")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", choices=("gray", "color"), help="只加入灰階或偽彩色 IR 影像上的熱斑（不設就全部加入）")
    ap.add_argument("--palette", default=os.path.join("outputs", "ir_palette.csv"))
    args = ap.parse_args()

    with open(args.base, encoding="utf-8") as f:
        base = json.load(f)
    with open(args.donor, encoding="utf-8") as f:
        donor = json.load(f)

    if set(base) != set(donor):
        sys.exit("兩份提交檔的影像清單不同，請確認檔案")

    kind = {}
    if args.only:
        with open(args.palette, encoding="utf-8-sig") as f:
            kind = {r["file"]: r["type"] for r in csv.DictReader(f) if r["set"] == "test"}

    added = 0
    for key, objs in donor.items():
        if args.only and kind.get(os.path.basename(key)) != args.only:
            continue
        hots = [o for o in objs if o["label"] == "hotspot"]
        base[key].extend(hots)
        added += len(hots)

    before = sum(1 for v in base.values() for o in v if o["label"] == "hotspot") - added
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(base, f, ensure_ascii=False)
    print("熱斑：原本 {} 個 + 加入 {} 個 = {} 個 → {}".format(before, added, before + added, args.out))


if __name__ == "__main__":
    main()