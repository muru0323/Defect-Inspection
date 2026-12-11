# -*- coding: utf-8 -*-
"""用 EO 的裂痕找 IR 的熱斑：同一個場景，EO 上裂掉的那片模組，在 IR 上通常就是熱斑。

官方 baseline README 的訓練集統計：EO 有裂痕的 308 個裡，285 個同場景的 IR 有熱斑；
IR 熱斑裡有 215 個同場景 EO 有裂痕。我們的 EO 裂痕已經很準（crack 0.94），
可以拿來幫 IR 找熱斑，尤其是灰階（近拍），那裡我們的熱斑漏最多。

EO 和 IR 是不同相機、畫面範圍不同，所以用「在畫面中的相對位置」（中心座標 ÷ 影像寬高）對應：
每個 EO 裂痕，找 IR 上相對位置最近的模組。

12/03 第二版：EO 和 IR 的畫面範圍、方向不一定一樣，直接用相對座標，最近的模組只有 34% 是熱斑
（第 2 近的也常常是）。所以先用訓練集裡「只有一個裂痕、一個熱斑」的場景，擬合
IR 相對座標 = a × EO 相對座標 + b（x、y 各一組），再用換算後的位置找最近的模組。

1) 訓練集檢查（不用上傳）：python src/hotcls/crack_link.py --train-check
   看「裂痕最近的 IR 模組剛好是熱斑」的比例。這個比例要明顯高於約 24%，加進去 hotspot 才會進步。
2) 套用：python src/hotcls/crack_link.py --sub outputs/gm0.json --out outputs/ck_link.json
   最近的 IR 模組如果是 solar_panel，就改成 hotspot（根因用「同場景 EO 有裂痕」那一句）。
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter

import numpy as np

REASON_WITH_CRACK = "初步研判模組板破裂造成電流傳導異常，局部電阻升高而過熱。"


def center(points):
    p = np.asarray(points, float)
    return p.mean(axis=0)


def img_size_from_shapes(d):
    return d.get("imageWidth"), d.get("imageHeight")


def nearest(c, cands):
    """c：相對座標；cands：[(相對座標, 物件)]。回傳 (距離, 物件)。"""
    best = None
    for cc, o in cands:
        dd = float(np.hypot(*(cc - c)))
        if best is None or dd < best[0]:
            best = (dd, o)
    return best


def fit_affine(pairs):
    """pairs：[(EO 相對座標, IR 相對座標)]。x、y 各自做最小平方法，回傳 (ax, bx, ay, by)。"""
    P = np.array(pairs, float)
    out = []
    for k in (0, 1):
        x, y = P[:, 0, k], P[:, 1, k]
        A = np.stack([x, np.ones_like(x)], 1)
        (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
        r = y - (a * x + b)
        r2 = 1 - (r ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-9)
        out.append((a, b, r2))
    return out


def train_check(root, aff=None):
    eo_files = sorted(glob.glob(os.path.join(root, "train", "EO", "label", "*.json")))
    st = Counter()
    ranks = []
    pairs = []
    scenes = []
    for lp in eo_files:
        stem = os.path.splitext(os.path.basename(lp))[0]
        ir_lp = os.path.join(root, "train", "IR", "label", stem + ".json")
        if not os.path.exists(ir_lp):
            continue
        with open(lp, encoding="utf-8") as f:
            eo = json.load(f)
        cracks = [s for s in eo.get("shapes", []) if s.get("label") == "crack"]
        if not cracks:
            continue
        with open(ir_lp, encoding="utf-8") as f:
            ir = json.load(f)
        mods = [s for s in ir.get("shapes", []) if s.get("label") in ("solar_panel", "hotspot")]
        if not mods:
            continue
        EW, EH = img_size_from_shapes(eo)
        IW, IH = img_size_from_shapes(ir)
        if not (EW and EH and IW and IH):  # 標註檔沒寫影像大小時，讀影像
            import cv2
            e = cv2.imdecode(np.fromfile(os.path.join(root, "train", "EO", "image", stem + ".jpg"), np.uint8), cv2.IMREAD_GRAYSCALE)
            i_ = cv2.imdecode(np.fromfile(os.path.join(root, "train", "IR", "image", stem + ".jpg"), np.uint8), cv2.IMREAD_GRAYSCALE)
            if e is None or i_ is None:
                continue
            (EH, EW), (IH, IW) = e.shape[:2], i_.shape[:2]
        st["有裂痕的場景"] += 1
        n_hot = sum(m["label"] == "hotspot" for m in mods)
        st["這些場景的 IR 模組"] += len(mods)
        st["這些場景的 IR 熱斑"] += n_hot
        cands = [(center(m["points"]) / [IW, IH], m) for m in mods]
        hots = [m for m in mods if m["label"] == "hotspot"]
        if len(cracks) == 1 and len(hots) == 1:
            pairs.append((center(cracks[0]["points"]) / [EW, EH], center(hots[0]["points"]) / [IW, IH]))
        scenes.append(([center(c["points"]) / [EW, EH] for c in cracks], cands))
        picked = set()
        for c in cracks:
            cc = center(c["points"]) / [EW, EH]
            d = sorted(((float(np.hypot(*(x - cc))), id(m), m) for x, m in cands), key=lambda t: t[0])
            st["裂痕"] += 1
            if d[0][2]["label"] == "hotspot":
                st["最近的 IR 模組是熱斑"] += 1
            # 熱斑在距離排序中的名次
            for r, (_, _, m) in enumerate(d):
                if m["label"] == "hotspot":
                    ranks.append(r + 1)
                    break
            picked.add(d[0][1])
        st["挑出的 IR 模組（不重複）"] += len(picked)
        st["挑出的裡面是熱斑"] += sum(1 for x, m in cands if id(m) in picked and m["label"] == "hotspot")
    print("訓練集：EO 有裂痕的場景 {} 個、裂痕 {} 個".format(st["有裂痕的場景"], st["裂痕"]))
    if not st["裂痕"]:
        return
    print("  這些場景的 IR：模組 {}、熱斑 {}（隨便挑一片是熱斑的機率 {:.1%}）".format(
        st["這些場景的 IR 模組"], st["這些場景的 IR 熱斑"], st["這些場景的 IR 熱斑"] / max(st["這些場景的 IR 模組"], 1)))
    print("  每個裂痕最近的 IR 模組是熱斑：{} / {}（{:.1%}）".format(
        st["最近的 IR 模組是熱斑"], st["裂痕"], st["最近的 IR 模組是熱斑"] / st["裂痕"]))
    print("  挑出的 IR 模組（去掉重複）{} 片，其中熱斑 {} 片（準確率 {:.1%}）← 要明顯高於 24% 才值得用".format(
        st["挑出的 IR 模組（不重複）"], st["挑出的裡面是熱斑"], st["挑出的裡面是熱斑"] / max(st["挑出的 IR 模組（不重複）"], 1)))
    if ranks:
        r = np.array(ranks)
        print("  最近的熱斑在距離排序中的名次：第 1 名 {:.0%}、前 2 名 {:.0%}、前 3 名 {:.0%}".format(
            (r == 1).mean(), (r <= 2).mean(), (r <= 3).mean()))
    if len(pairs) < 10:
        return
    (ax, bx, r2x), (ay, by, r2y) = fit_affine(pairs)
    print("\n用 {} 個「一個裂痕對一個熱斑」的場景擬合：IR_x = {:.3f} × EO_x + {:.3f}（R² {:.2f}）、IR_y = {:.3f} × EO_y + {:.3f}（R² {:.2f}）".format(
        len(pairs), ax, bx, r2x, ay, by, r2y))
    for name, (axx, bxx, ayy, byy) in (("換算前", (1, 0, 1, 0)), ("換算後", (ax, bx, ay, by))):
        tot = hit = 0
        for cracks_c, cands in scenes:
            picked = {}
            for cc in cracks_c:
                q = np.array([axx * cc[0] + bxx, ayy * cc[1] + byy])
                if not (-0.03 <= q[0] <= 1.03 and -0.03 <= q[1] <= 1.03):
                    continue
                d, m = nearest(q, cands)
                picked[id(m)] = m
            tot += len(picked)
            hit += sum(m["label"] == "hotspot" for m in picked.values())
        print("  {}：挑出 {} 片，其中熱斑 {} 片（準確率 {:.1%}）".format(name, tot, hit, hit / max(tot, 1)))
    print("套用時加上：--affine {:.4f} {:.4f} {:.4f} {:.4f}".format(ax, bx, ay, by))


def apply(args):
    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    import cv2
    st = Counter()
    for key, objs in sub.items():
        if "/EO/" not in key:
            continue
        cracks = [o for o in objs if o["label"] == "crack"]
        if not cracks:
            continue
        ir_key = key.replace("/EO/", "/IR/")
        if ir_key not in sub:
            continue
        eo_img = cv2.imdecode(np.fromfile(os.path.join(args.data_root, key), np.uint8), cv2.IMREAD_GRAYSCALE)
        ir_img = cv2.imdecode(np.fromfile(os.path.join(args.data_root, ir_key), np.uint8), cv2.IMREAD_GRAYSCALE)
        EH, EW = eo_img.shape[:2]
        IH, IW = ir_img.shape[:2]
        mods = [o for o in sub[ir_key] if o["label"] in ("solar_panel", "hotspot")]
        if not mods:
            continue
        st["有裂痕的場景"] += 1
        if any(o["label"] == "hotspot" for o in mods):
            st["IR 已經有熱斑的場景"] += 1
        cands = [(center(m["points"]) / [IW, IH], m) for m in mods]
        for c in cracks:
            st["裂痕"] += 1
            cc = center(c["points"]) / [EW, EH]
            if args.affine:
                ax, bx, ay, by = args.affine
                cc = np.array([ax * cc[0] + bx, ay * cc[1] + by])
                if not (-args.margin <= cc[0] <= 1 + args.margin and -args.margin <= cc[1] <= 1 + args.margin):
                    st["換算後在 IR 畫面外，不改"] += 1
                    continue
            d, m = nearest(cc, cands)
            if m["label"] == "hotspot":
                st["最近的已經是熱斑"] += 1
                continue
            if args.max_dist and d > args.max_dist:
                st["距離太遠，不改"] += 1
                continue
            m["label"] = "hotspot"
            m["reason"] = REASON_WITH_CRACK
            st["改成熱斑"] += 1
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False)
    print("EO 有裂痕的場景 {}（IR 已經有熱斑的 {}）、裂痕 {}".format(st["有裂痕的場景"], st["IR 已經有熱斑的場景"], st["裂痕"]))
    print("  最近的 IR 模組已經是熱斑 {}、改成熱斑 {}、距離太遠不改 {}、換算後在 IR 畫面外不改 {}".format(
        st["最近的已經是熱斑"], st["改成熱斑"], st["距離太遠，不改"], st["換算後在 IR 畫面外，不改"]))
    total = Counter(o["label"] for k, v in sub.items() if "/IR/" in k for o in v)
    print("IR 結果：正常模組 {}、熱斑 {} → {}".format(total["solar_panel"], total["hotspot"], args.out))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-check", action="store_true")
    ap.add_argument("--sub")
    ap.add_argument("--out")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--max-dist", type=float, default=0.0, help="相對座標距離超過這個就不改（0 = 不限制）")
    ap.add_argument("--margin", type=float, default=0.03, help="換算後超出 IR 畫面這麼多（相對座標）就不改")
    ap.add_argument("--affine", type=float, nargs=4, metavar=("AX", "BX", "AY", "BY"), help="--train-check 印出的換算係數")
    args = ap.parse_args()
    if args.train_check:
        train_check(args.data_root)
        return
    if not (args.sub and args.out):
        sys.exit("套用時需要 --sub 和 --out")
    apply(args)


if __name__ == "__main__":
    main()
