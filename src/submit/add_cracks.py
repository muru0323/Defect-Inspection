# -*- coding: utf-8 -*-
"""把另一份提交檔（例如官方 baseline）的 EO 裂痕加進來：對到我們的哪片模組，就把那片改標成 crack。

為什麼值得試：crack 這一類 Public 裡的標準答案很少（我們只送了 55～56 個），
F1_crack 佔定位分數的三分之一，所以每多對一個裂痕，總分大約 +0.002；每多錯一個也會扣分。
EO 測試影像和訓練集長得比較像（IR 測試集有偽彩色、遠拍，和訓練集差很多），
所以 baseline 在 EO 上的偵測可能比它在 IR 上可靠。

規則（每個 donor 的 crack）：
- 和我們的 crack 重疊（IoU ≥ 0.5）→ 已經有了，不加
- 和我們的 solar_panel 重疊（IoU ≥ 0.5）→ 把那片改標 crack，框維持我們的多邊形
- 都沒對到 → 不加
根因：沿用我們提交檔裡 crack 已經在用的句子（依同場景 IR 有沒有熱斑分兩種，取最常見的一句），
和目前 F1_TEXT 1.0 的版本一致。

另外會列出「我們有、donor 沒有」的 crack 數量，給之後參考（不會刪）。

用法（在專案根目錄執行）：
    python src/submit/add_cracks.py --base outputs/mc.json --donor outputs/baseline_sub.json --out outputs/ck.json
"""
import argparse
import json
import os
import sys
from collections import Counter

import cv2
import numpy as np


def poly_iou(a, b):
    a = np.round(np.asarray(a, np.float32)).astype(np.int32)
    b = np.round(np.asarray(b, np.float32)).astype(np.int32)
    x0, y0 = np.minimum(a.min(0), b.min(0))
    x1, y1 = np.maximum(a.max(0), b.max(0))
    if min(a[:, 0].max(), b[:, 0].max()) <= max(a[:, 0].min(), b[:, 0].min()):
        return 0.0
    if min(a[:, 1].max(), b[:, 1].max()) <= max(a[:, 1].min(), b[:, 1].min()):
        return 0.0
    shape = (int(y1 - y0) + 2, int(x1 - x0) + 2)
    ma = np.zeros(shape, np.uint8)
    mb = np.zeros(shape, np.uint8)
    cv2.fillPoly(ma, [a - [x0, y0]], 1)
    cv2.fillPoly(mb, [b - [x0, y0]], 1)
    inter = int((ma & mb).sum())
    union = int((ma | mb).sum())
    return inter / union if union else 0.0


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--donor", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-iou", type=float, default=0.5)
    args = ap.parse_args()

    with open(args.base, encoding="utf-8") as f:
        base = json.load(f)
    with open(args.donor, encoding="utf-8") as f:
        donor = json.load(f)
    if set(base) != set(donor):
        sys.exit("兩份提交檔的影像清單不同，請確認檔案")

    ir_hot = {os.path.basename(k) for k, v in base.items() if "/IR/" in k and any(o["label"] == "hotspot" for o in v)}
    used = {True: Counter(), False: Counter()}
    for k, v in base.items():
        if "/EO/" in k:
            for o in v:
                if o["label"] == "crack" and o.get("reason"):
                    used[os.path.basename(k) in ir_hot][o["reason"]] += 1
    reason = {h: (c.most_common(1)[0][0] if c else None) for h, c in used.items()}
    if reason[True] is None or reason[False] is None:
        other = reason[True] or reason[False]
        reason = {True: reason[True] or other, False: reason[False] or other}
    print("使用的根因：同場景 IR 有熱斑「{}」；沒有熱斑「{}」".format(reason[True], reason[False]))

    st = Counter()
    for key, dobjs in donor.items():
        if "/EO/" not in key:
            continue
        dcr = [o for o in dobjs if o["label"] == "crack"]
        ours = base[key]
        our_cr = [o for o in ours if o["label"] == "crack"]
        for d in dcr:
            if any(poly_iou(d["points"], o["points"]) >= args.min_iou for o in our_cr):
                st["已經有了"] += 1
                continue
            best, best_iou = None, 0.0
            for o in ours:
                if o["label"] != "solar_panel":
                    continue
                v = poly_iou(d["points"], o["points"])
                if v > best_iou:
                    best, best_iou = o, v
            if best is not None and best_iou >= args.min_iou:
                best["label"] = "crack"
                best["reason"] = reason[os.path.basename(key) in ir_hot]
                st["改標 crack"] += 1
            else:
                st["沒對到模組，不加"] += 1
        for o in our_cr:
            if not any(poly_iou(o["points"], d["points"]) >= args.min_iou for d in dcr):
                st["我們有、donor 沒有"] += 1

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(base, f, ensure_ascii=False)
    print("donor 的 crack：已經有了 {}、改標 crack {}、沒對到模組 {}".format(st["已經有了"], st["改標 crack"], st["沒對到模組，不加"]))
    print("我們的 crack 裡 donor 沒有的：{}（只是參考，沒有刪）".format(st["我們有、donor 沒有"]))
    total = Counter(o["label"] for v in base.values() for o in v)
    print("結果：solar_panel {}、hotspot {}、crack {} → {}".format(total["solar_panel"], total["hotspot"], total["crack"], args.out))


if __name__ == "__main__":
    main()
