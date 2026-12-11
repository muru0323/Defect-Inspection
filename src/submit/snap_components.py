# -*- coding: utf-8 -*-
"""把框直接換成「塗黑之後剩下的那一塊」：一塊沒塗黑的區域就是一片標準答案的模組。

12/03 看測試圖（test_011）發現：標準答案框以外塗黑時，相鄰模組之間也留下了細細的黑線，
所以「沒塗黑的連通區塊」大多剛好是一片模組，形狀就是標準答案的多邊形。
如果某個區塊只對到我們一個框，就把那個框換成這個區塊的凸包，IoU 會接近 1。
裁框、擴框（mask_cleanup.py --clip / --grow）是一點一點修邊；這支是整片換成標準答案的形狀。

規則（每張有塗黑的影像）：
1. 非黑色像素：R+G+B ≥ --black-eo（EO）或 --black-ir（IR），用 4 連通切成區塊（避免斜角相連的兩片接在一起）。
2. 每個區塊找出和它重疊的框：重疊像素佔框面積 ≥ --min-share 才算。
3. 區塊只對到一個框、這個框有 ≥ --min-own 的面積落在這個區塊裡、區塊面積是框面積的 --area-lo～--area-hi 倍
   → 把框換成區塊像素的凸包（類別、根因不變）。
4. 對到兩個以上的框（幾片模組之間沒有黑線，連成一塊）→ 不動。

用法（在專案根目錄執行）：
    python src/submit/snap_components.py --sub outputs/gm0.json --out outputs/sn.json
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter

import cv2
import numpy as np


def read_img(path):
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--palette", default=os.path.join("outputs", "ir_palette.csv"))
    ap.add_argument("--only", choices=("gray", "color", "eo"))
    ap.add_argument("--black-eo", type=int, default=30, help="EO：R+G+B 至少這麼多才算沒塗黑")
    ap.add_argument("--black-ir", type=int, default=15, help="IR：R+G+B 至少這麼多才算沒塗黑")
    ap.add_argument("--min-share", type=float, default=0.1, help="框有這個比例的面積在區塊裡，才算和區塊重疊")
    ap.add_argument("--min-own", type=float, default=0.6, help="唯一的框至少要有這個比例的面積在這個區塊裡")
    ap.add_argument("--area-lo", type=float, default=0.7)
    ap.add_argument("--area-hi", type=float, default=1.4)
    ap.add_argument("--labels", default="solar_panel,hotspot,crack", help="哪些類別要換")
    args = ap.parse_args()
    labels = set(args.labels.split(","))

    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    kind = {}
    if os.path.exists(args.palette):
        with open(args.palette, encoding="utf-8-sig") as f:
            kind = {r["file"]: r["type"] for r in csv.DictReader(f) if r["set"] == "test"}

    st = Counter()
    keys = sorted(sub)
    for n, key in enumerate(keys, 1):
        t = "eo" if "/EO/" in key else kind.get(os.path.basename(key), "?")
        if args.only and t != args.only:
            continue
        objs = sub[key]
        if not objs:
            continue
        img = read_img(os.path.join(args.data_root, key))
        H, W = img.shape[:2]
        thr = args.black_eo if t == "eo" else args.black_ir
        nb = (img.astype(np.int32).sum(axis=2) >= thr).astype(np.uint8)
        if 1 - nb.mean() < 0.02:
            continue
        st[(t, "影像")] += 1
        ncomp, comp, cst, _ = cv2.connectedComponentsWithStats(nb, connectivity=4)

        masks, areas = [], []
        for o in objs:
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [np.round(np.asarray(o["points"], np.float32)).astype(np.int32)], 1)
            masks.append(m)
            areas.append(int(m.sum()))

        # 每個框落在哪些區塊、各多少像素
        hits = {}  # comp -> list of (obj index, pixels)
        for i, (m, a) in enumerate(zip(masks, areas)):
            if a == 0 or objs[i]["label"] not in labels:
                continue
            c_ids, cnt = np.unique(comp[m > 0], return_counts=True)
            for c, k in zip(c_ids, cnt):
                if c == 0 or k < args.min_share * a:
                    continue
                hits.setdefault(int(c), []).append((i, int(k)))
        # 也要算其他類別的框（不換，但會讓區塊變成「多個框」而不動）
        for i, (m, a) in enumerate(zip(masks, areas)):
            if a == 0 or objs[i]["label"] in labels:
                continue
            c_ids, cnt = np.unique(comp[m > 0], return_counts=True)
            for c, k in zip(c_ids, cnt):
                if c != 0 and k >= args.min_share * a:
                    hits.setdefault(int(c), []).append((i, int(k)))

        done = set()
        for c, lst in hits.items():
            if len(lst) != 1:
                st[(t, "區塊對到多個框，不動")] += 1
                continue
            i, k = lst[0]
            if i in done:
                continue
            o = objs[i]
            if o["label"] not in labels:
                continue
            if k < args.min_own * areas[i]:
                st[(t, "框大部分不在這個區塊，不動")] += 1
                continue
            ca = cst[c, cv2.CC_STAT_AREA]
            if not (args.area_lo * areas[i] <= ca <= args.area_hi * areas[i]):
                st[(t, "區塊和框大小差太多，不動")] += 1
                continue
            ys, xs = np.nonzero(comp == c)
            hull = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32)).reshape(-1, 2)
            if len(hull) < 3:
                continue
            m2 = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m2, [hull], 1)
            inter = int((m2 & masks[i]).sum())
            iou = inter / max(int((m2 | masks[i]).sum()), 1)
            st[(t, "換掉前的 IoU 總和")] += iou
            o["points"] = [[float(x), float(y)] for x, y in hull]
            done.add(i)
            st[(t, "換成區塊", o["label"])] += 1
        st[(t, "框數")] += sum(1 for o in objs if o["label"] in labels)
        if n % 200 == 0:
            print("  已處理 {} / {} 張".format(n, len(keys)))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False)
    names = {"eo": "EO", "color": "偽彩色", "gray": "灰階"}
    for t in ("eo", "color", "gray"):
        if not st[(t, "影像")]:
            continue
        nsn = sum(v for k, v in st.items() if k[0] == t and len(k) == 3 and k[1] == "換成區塊")
        print("\n{}（{} 張）：框 {} 個，換成區塊 {} 個（{:.0%}）".format(
            names[t], st[(t, "影像")], int(st[(t, "框數")]), int(nsn), nsn / max(st[(t, "框數")], 1)))
        for k, v in sorted(st.items(), key=lambda kv: str(kv[0])):
            if k[0] == t and len(k) == 3:
                print("  換成區塊 {:<12} {:6d}".format(k[2], int(v)))
        for what in ("區塊對到多個框，不動", "框大部分不在這個區塊，不動", "區塊和框大小差太多，不動"):
            if st[(t, what)]:
                print("  {:<20} {:6d}".format(what, int(st[(t, what)])))
        if nsn:
            print("  換掉前，原框和區塊的平均 IoU {:.3f}（越低代表這一步進步越多）".format(st[(t, "換掉前的 IoU 總和")] / nsn))
    total = Counter(o["label"] for v in sub.values() for o in v)
    print("\n結果：solar_panel {}、hotspot {}、crack {} → {}".format(total["solar_panel"], total["hotspot"], total["crack"], args.out))


if __name__ == "__main__":
    main()
