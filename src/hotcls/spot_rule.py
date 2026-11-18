# -*- coding: utf-8 -*-
"""熱點規則：在每片模組裡找「比周圍亮很多的小點」，用亮點強度判斷熱斑。

偽彩色遠拍影像上看得到的熱斑，大多是模組裡一個白色亮點（常有光暈）或白色小方塊。
做法：模組內部（邊緣往內縮一點）減掉自己的中位數背景，取最亮的差值當作「亮點分數」。

兩種用法：
1) 訓練集檢查：用訓練集標註看亮點分數分不分得開熱斑和正常模組
    python src/hotcls/spot_rule.py --train-check
2) 套用到提交檔：分數 ≥ --promote 的正常模組改成熱斑；有給 --demote 的話，分數 < --demote 的熱斑改回正常
    python src/hotcls/spot_rule.py --sub outputs/submission_hotcls_color.json --promote 90 --out outputs/submission_spot.json
"""
import argparse
import csv
import glob
import json
import os
import sys
from collections import Counter

import cv2
import numpy as np

REASONS = {
    "hotspot_without_crack": "該區出現異常高溫，推測與電池片隱裂或電性異常導致的電阻上升有關。",
    "hotspot_with_crack": "初步研判模組板破裂造成電流傳導異常，局部電阻升高而過熱。",
}


def read_gray(path):
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def spot_score(gray, points, erode=0.06):
    """模組內最亮的小點比模組背景亮多少（0～255）。"""
    p = np.asarray(points, np.float32)
    x, y, w, h = cv2.boundingRect(p.astype(np.int32))
    x, y = max(x, 0), max(y, 0)
    m = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(m, [p.astype(np.int32)], 1)
    e = max(1, int(round(min(w, h) * erode)))  # 往內縮，避開模組邊框
    m = cv2.erode(m, np.ones((2 * e + 1, 2 * e + 1), np.uint8))
    sub = gray[y:y + h, x:x + w].astype(np.float32)
    mm = m[y:y + h, x:x + w].astype(bool)
    if mm.sum() < 20:
        return 0.0
    med = float(np.median(sub[mm]))
    sub[~mm] = med
    k = max(5, (int(min(w, h) * 0.5) // 2) * 2 + 1)
    bg = cv2.medianBlur(np.clip(sub, 0, 255).astype(np.uint8), min(k, 255)).astype(np.float32)
    r = cv2.GaussianBlur(sub - bg, (3, 3), 0)
    r[~mm] = 0
    return float(r.max())


def auc(pos, neg):
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1
    rp = ranks[:len(pos)].sum()
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def train_check(args):
    files = sorted(glob.glob(os.path.join(args.data_root, "train", "IR", "label", "*.json")))
    if not files:
        sys.exit("找不到訓練集標註")
    hot, norm = [], []
    for n, path in enumerate(files, 1):
        stem = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8") as f:
            ann = json.load(f)
        gray = read_gray(os.path.join(args.data_root, "train", "IR", "image", stem + ".jpg"))
        for s in ann.get("shapes", []):
            if s.get("label") == "hotspot":
                hot.append(spot_score(gray, s["points"], args.erode))
            elif s.get("label") == "solar_panel":
                norm.append(spot_score(gray, s["points"], args.erode))
        if n % 200 == 0:
            print("  已處理 {} / {} 張".format(n, len(files)))
    hot, norm = np.array(hot), np.array(norm)
    print("\n訓練集：熱斑 {} 片、正常 {} 片，AUC {:.3f}".format(len(hot), len(norm), auc(hot, norm)))
    print("亮點分數中位數：熱斑 {:.0f}、正常 {:.0f}".format(np.median(hot), np.median(norm)))
    print("  門檻   熱斑召回率   正常誤判率")
    for t in (30, 40, 50, 60, 70, 80, 90, 100, 120):
        print("  {:4d}   {:8.1%}   {:9.2%}".format(t, (hot >= t).mean(), (norm >= t).mean()))


def apply(args):
    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    with open(args.palette, encoding="utf-8-sig") as f:
        kind = {r["file"]: r["type"] for r in csv.DictReader(f) if r["set"] == "test"}
    eo_crack = {os.path.basename(k) for k, v in sub.items() if "/EO/" in k and any(o["label"] == "crack" for o in v)}

    rows, stats = [], Counter()
    keys = [k for k in sub if "/IR/" in k and kind.get(os.path.basename(k)) == args.only]
    for n, key in enumerate(keys, 1):
        gray = read_gray(os.path.join(args.data_root, key))
        name = os.path.basename(key)
        for i, o in enumerate(sub[key]):
            if o["label"] not in ("solar_panel", "hotspot"):
                continue
            s = spot_score(gray, o["points"], args.erode)
            rows.append((key, i, o["label"], s))
            if o["label"] == "solar_panel" and s >= args.promote:
                o["label"] = "hotspot"
                o["reason"] = REASONS["hotspot_with_crack" if name in eo_crack else "hotspot_without_crack"]
                stats["改成熱斑"] += 1
            elif o["label"] == "hotspot" and args.demote is not None and s < args.demote:
                o["label"] = "solar_panel"
                o.pop("reason", None)
                stats["改回正常"] += 1
        if n % 50 == 0:
            print("  已處理 {} / {} 張".format(n, len(keys)))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False)
    with open(args.dump, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "index", "label_before", "spot"])
        for r in rows:
            w.writerow([r[0], r[1], r[2], "{:.1f}".format(r[3])])

    sc = np.array([r[3] for r in rows])
    was_hot = np.array([r[2] == "hotspot" for r in rows])
    print("\n{} 影像 {} 張、模組 {} 片".format("偽彩色" if args.only == "color" else "灰階", len(keys), len(rows)))
    print("原本的熱斑：亮點分數中位數 {:.0f}；正常模組：{:.0f}".format(
        np.median(sc[was_hot]) if was_hot.any() else 0, np.median(sc[~was_hot])))
    for t in (60, 80, 90, 100, 120):
        print("  分數 ≥ {:3d} 的模組 {} 片（每張約 {:.1f}）".format(t, int((sc >= t).sum()), (sc >= t).sum() / max(len(keys), 1)))
    print("門檻：改成熱斑 ≥ {}、改回正常 < {} → {}".format(args.promote, args.demote, dict(stats)))
    total = Counter(o["label"] for k, v in sub.items() if "/IR/" in k for o in v)
    print("IR 結果：正常模組 {}、熱斑 {} → {}".format(total["solar_panel"], total["hotspot"], args.out))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-check", action="store_true")
    ap.add_argument("--sub")
    ap.add_argument("--out")
    ap.add_argument("--promote", type=float, default=90)
    ap.add_argument("--demote", type=float)
    ap.add_argument("--only", choices=("color", "gray"), default="color")
    ap.add_argument("--palette", default=os.path.join("outputs", "ir_palette.csv"))
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--erode", type=float, default=0.06, help="模組邊緣往內縮的比例（預設 0.06；調小可抓到更靠邊的亮點）")
    ap.add_argument("--dump", default=os.path.join("outputs", "spot_scores.csv"))
    args = ap.parse_args()
    if args.train_check:
        train_check(args)
    else:
        if not args.sub or not args.out:
            sys.exit("套用時需要 --sub 和 --out")
        apply(args)


if __name__ == "__main__":
    main()
