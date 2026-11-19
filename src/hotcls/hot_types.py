# -*- coding: utf-8 -*-
"""分析訓練集：不同成因的熱斑，在熱影像上長得一不一樣？

目的：F1_TEXT 卡在 0.92，推測是「旁路二極體」那一類拿不到分數（我們從來沒給過那類的根因）。
如果旁路二極體造成的熱斑有可辨認的樣子，就能只對那些熱斑換上二極體的句子。

物理上的猜測：
- 內部隱裂／電性異常：模組裡一個小亮點 → 亮點分數高
- 旁路二極體導通：模組裡有 1/3 的電池串整條變熱 → 沿長邊的一條「亮帶」，亮點分數不一定高

每片模組算三個特徵：
    spot     亮點分數（同 spot_rule.py）
    stripe   把模組轉正（長邊水平）後沿短邊切三條，最亮那條比其他兩條亮多少
    rel      模組平均亮度比同張影像所有模組的中位數亮多少

用法（在專案根目錄執行）：
    python src/hotcls/hot_types.py
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spot_rule import auc, read_gray, spot_score  # noqa: E402

DIODE_WORDS = ("二極體", "串列", "串接", "不發電", "旁路")


def warp_module(gray, points):
    """把模組轉正成長邊水平的矩形。"""
    pts = np.asarray(points, np.float32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
    if w < 3 or h < 3:
        return None
    if w < h:
        w, h = h, w
        ang += 90
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    M[0, 2] += w / 2 - cx
    M[1, 2] += h / 2 - cy
    return cv2.warpAffine(gray, M, (int(round(w)), int(round(h))), flags=cv2.INTER_LINEAR)


def stripe_score(gray, points):
    m = warp_module(gray, points)
    if m is None or m.shape[0] < 6:
        return 0.0
    H, W = m.shape
    mx, my = int(W * 0.05), int(H * 0.08)
    m = m[my:H - my, mx:W - mx].astype(np.float32)
    bands = np.array_split(m, 3, axis=0)
    means = np.array([b.mean() for b in bands])
    k = int(means.argmax())
    return float(means[k] - np.mean(np.delete(means, k)))


def module_mean(gray, points):
    mask = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(mask, [np.asarray(points, np.int32)], 1)
    vals = gray[mask.astype(bool)]
    return float(vals.mean()) if vals.size else 0.0


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    args = ap.parse_args()

    eo_crack = set()
    for path in glob.glob(os.path.join(args.data_root, "train", "EO", "label", "*.json")):
        with open(path, encoding="utf-8") as f:
            if any(s.get("label") == "crack" for s in json.load(f).get("shapes", [])):
                eo_crack.add(os.path.splitext(os.path.basename(path))[0])

    feats = defaultdict(list)  # category -> list of (spot, stripe, rel)
    files = sorted(glob.glob(os.path.join(args.data_root, "train", "IR", "label", "*.json")))
    for n, path in enumerate(files, 1):
        stem = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8") as f:
            shapes = json.load(f).get("shapes", [])
        gray = read_gray(os.path.join(args.data_root, "train", "IR", "image", stem + ".jpg"))
        mods = [s for s in shapes if s.get("label") in ("hotspot", "solar_panel")]
        if not mods:
            continue
        means = [module_mean(gray, s["points"]) for s in mods]
        med = float(np.median(means))
        for s, mu in zip(mods, means):
            if s["label"] == "solar_panel":
                cat = "normal"
            elif stem in eo_crack:
                cat = "hot_with_crack"
            elif any(w in (s.get("reason") or "") for w in DIODE_WORDS):
                cat = "hot_diode"
            else:
                cat = "hot_internal"
            feats[cat].append((spot_score(gray, s["points"]), stripe_score(gray, s["points"]), mu - med))
        if n % 200 == 0:
            print("  已處理 {} / {} 張".format(n, len(files)))

    names = ["spot", "stripe", "rel"]
    print("\n各類模組的特徵中位數（括號內是第 25／75 百分位）：")
    print("  {:16s} {:>6s}   {:>22s} {:>22s} {:>22s}".format("類別", "片數", *names))
    for cat in ("hot_diode", "hot_internal", "hot_with_crack", "normal"):
        a = np.array(feats.get(cat, [])).reshape(-1, 3)
        if not len(a):
            continue
        cells = ["{:6.1f} ({:5.1f}/{:5.1f})".format(np.median(a[:, j]), np.percentile(a[:, j], 25), np.percentile(a[:, j], 75)) for j in range(3)]
        print("  {:16s} {:6d}   {}".format(cat, len(a), "  ".join(cells)))

    print("\n分不分得開（AUC，0.5 = 完全分不開，越接近 1 或 0 越好分）：")
    pairs = [("hot_diode", "hot_internal"), ("hot_diode", "normal"), ("hot_internal", "normal")]
    for p, q in pairs:
        A, B = np.array(feats.get(p, [])).reshape(-1, 3), np.array(feats.get(q, [])).reshape(-1, 3)
        if len(A) and len(B):
            print("  {} vs {}：".format(p, q) + "、".join("{} {:.3f}".format(names[j], auc(A[:, j], B[:, j])) for j in range(3)))


if __name__ == "__main__":
    main()
