# -*- coding: utf-8 -*-
"""亮點規則第二版：和「同一張影像裡的典型模組」比，找出多出來的亮點。

第一版（spot_rule.py）的兩個盲點（11/22 看圖確認）：
1. 模組邊緣的亮點、白色小方塊會被漏掉：第一版往內縮 6% 避開邊框，
   因為每片模組上緣都有兩個固定的小亮點，不縮就會全部誤判。
2. 很亮（黃白色）模組上的亮點對比太低：偽彩色轉灰階後，黃和白的亮度只差一點。

第二版的做法（每張影像各自處理）：
1. 每片模組依外框切下、縮放成同一個尺寸（同一張影像的模組方向一致）。
2. 每片減掉自己的亮度平面（去掉左右漸層），再取「所有模組逐點的中位數」當典型模組。
   每片都有的東西（上緣兩個小亮點、邊框）會被典型模組抵掉，所以不用往內縮。
3. 亮點分數 = 這片模組比典型模組多亮的最大值（先做 3×3 平滑，避免單點雜訊）。
4. 偽彩色影像改用三通道總和（R+G+B）當亮度：黃→白在總和裡差很多，在灰階裡只差一點。

兩種用法：
1) 訓練集檢查（灰階）：python src/hotcls/spot2.py --train-check
2) 套用：python src/hotcls/spot2.py --sub outputs/submission_hotcls_color.json --promote 120 --demote 60 --out outputs/submission_s2.json
   只處理偽彩色影像（--only color，預設）。第一次先加 --dry 看分數分布，不寫檔。

11/28 灰階用的兩個選項（預設關閉，偽彩色的結果不變）：
- --jbox-mask K：典型模組本來就特別亮的位置（接線盒），比較時不看。
  典型模組減掉自己的平滑版本，超過最大值 K 倍的像素（再往外擴 2 像素，連上下、左右翻轉的位置一起）當遮罩。
  11/27 看圖：spot2 在灰階多標的熱斑，錯的大多是接線盒比旁邊模組亮一點。
- --min-template N：模組數到 N 片就用典型模組（預設 6）。灰階近拍常常只有 3～4 片，
  不到 6 片時會退回「和自己的平滑版本比」，接線盒、反光都會變成亮點。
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
CW, CH = 32, 48  # 典型模組的尺寸（寬、高）；橫放的模組會自動換成高、寬


def read_intensity(path, use_sum):
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    if use_sum:
        return img.astype(np.float32).sum(axis=2)          # 0～765
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) * 3  # 換成同樣尺度


def remove_plane(a):
    h, w = a.shape
    yy, xx = np.mgrid[0:h, 0:w]
    A = np.stack([np.ones(h * w), xx.ravel(), yy.ravel()], 1).astype(np.float32)
    coef, *_ = np.linalg.lstsq(A, a.ravel(), rcond=None)
    return a - (A @ coef).reshape(h, w)


def jbox_mask(template, k):
    tz = template - cv2.GaussianBlur(template, (0, 0), 3)
    if tz.max() <= 0:
        return np.zeros(template.shape, bool)
    m = (tz > k * tz.max()).astype(np.uint8)
    m = m | m[::-1, :] | m[:, ::-1] | m[::-1, ::-1]  # 模組上下、左右裝反時接線盒會在另一端
    return cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0


def image_scores(inten, polys, mask_k=0.0, min_template=6):
    """回傳每片模組的亮點分數（和 polys 同順序）。"""
    if not polys:
        return []
    rects = [cv2.boundingRect(np.round(np.asarray(p, np.float32)).astype(np.int32)) for p in polys]
    portrait = np.median([h >= w for _, _, w, h in rects]) >= 0.5
    cw, ch = (CW, CH) if portrait else (CH, CW)
    H, W = inten.shape
    crops = []
    for x, y, w, h in rects:
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
        if x1 - x0 < 3 or y1 - y0 < 3:
            crops.append(None)
            continue
        c = cv2.resize(inten[y0:y1, x0:x1], (cw, ch), interpolation=cv2.INTER_AREA)
        crops.append(remove_plane(c))
    valid = [c for c in crops if c is not None]
    if len(valid) >= min_template:
        template = np.median(np.stack(valid), axis=0)
    else:
        template = None
    mask = jbox_mask(template, mask_k) if (template is not None and mask_k > 0) else None
    out = []
    for c in crops:
        if c is None:
            out.append(0.0)
            continue
        if template is not None:
            r = c - template
        else:  # 模組太少，退回和自己的平滑背景比
            r = c - cv2.GaussianBlur(c, (0, 0), 4)
        r = cv2.GaussianBlur(r, (3, 3), 0)
        if mask is not None:
            r = np.where(mask, 0.0, r)
        r = r[1:-1, 1:-1]  # 只去掉最外圈 1 像素
        out.append(float(r.max()))
    return out


def auc(pos, neg):
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def train_check(args):
    files = sorted(glob.glob(os.path.join(args.data_root, "train", "IR", "label", "*.json")))
    if not files:
        sys.exit("找不到訓練集標註")
    hot, norm = [], []
    for n, path in enumerate(files, 1):
        stem = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8") as f:
            shapes = [s for s in json.load(f).get("shapes", []) if s.get("label") in ("hotspot", "solar_panel")]
        inten = read_intensity(os.path.join(args.data_root, "train", "IR", "image", stem + ".jpg"), False)
        for s, v in zip(shapes, image_scores(inten, [s["points"] for s in shapes])):
            (hot if s["label"] == "hotspot" else norm).append(v)
        if n % 200 == 0:
            print("  已處理 {} / {} 張".format(n, len(files)))
    hot, norm = np.array(hot), np.array(norm)
    print("\n訓練集：熱斑 {} 片、正常 {} 片，AUC {:.3f}（第一版 0.908）".format(len(hot), len(norm), auc(hot, norm)))
    print("分數中位數：熱斑 {:.0f}、正常 {:.0f}".format(np.median(hot), np.median(norm)))
    for q in (50, 60, 70, 80, 90, 95, 98):
        t = np.percentile(norm, q)
        print("  門檻 {:6.0f}（正常模組第 {} 百分位）：熱斑召回率 {:.1%}".format(t, q, (hot >= t).mean()))


def apply(args):
    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    with open(args.palette, encoding="utf-8-sig") as f:
        kind = {r["file"]: r["type"] for r in csv.DictReader(f) if r["set"] == "test"}
    eo_crack = {os.path.basename(k) for k, v in sub.items() if "/EO/" in k and any(o["label"] == "crack" for o in v)}

    keys = [k for k in sub if "/IR/" in k and kind.get(os.path.basename(k)) == args.only]
    rows, stats = [], Counter()
    for n, key in enumerate(keys, 1):
        idx = [i for i, o in enumerate(sub[key]) if o["label"] in ("solar_panel", "hotspot")]
        inten = read_intensity(os.path.join(args.data_root, key), args.only == "color")
        scores = image_scores(inten, [sub[key][i]["points"] for i in idx], args.jbox_mask, args.min_template)
        name = os.path.basename(key)
        for i, s in zip(idx, scores):
            o = sub[key][i]
            rows.append((key, i, o["label"], s))
            if args.dry:
                continue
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

    sc = np.array([r[3] for r in rows])
    was_hot = np.array([r[2] == "hotspot" for r in rows])
    print("\n{} 影像 {} 張、模組 {} 片".format("偽彩色" if args.only == "color" else "灰階", len(keys), len(rows)))
    print("分數中位數：原本的熱斑 {:.0f}、正常模組 {:.0f}".format(np.median(sc[was_hot]) if was_hot.any() else 0, np.median(sc[~was_hot])))
    for t in (40, 60, 80, 100, 120, 150, 200, 250):
        print("  分數 ≥ {:3d}：{:5d} 片（每張約 {:.1f}）".format(t, int((sc >= t).sum()), (sc >= t).sum() / max(len(keys), 1)))
    with open(args.dump, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "index", "label_before", "spot2"])
        for r in rows:
            w.writerow([r[0], r[1], r[2], "{:.1f}".format(r[3])])
    if args.dry:
        print("（--dry：只看分布，沒有寫提交檔）分數已存到 {}".format(args.dump))
        return
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False)
    total = Counter(o["label"] for k, v in sub.items() if "/IR/" in k for o in v)
    print("門檻：改成熱斑 ≥ {}、改回正常 < {} → {}".format(args.promote, args.demote, dict(stats)))
    print("IR 結果：正常模組 {}、熱斑 {} → {}".format(total["solar_panel"], total["hotspot"], args.out))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-check", action="store_true")
    ap.add_argument("--sub")
    ap.add_argument("--out")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--promote", type=float, default=120)
    ap.add_argument("--demote", type=float)
    ap.add_argument("--only", choices=("color", "gray"), default="color")
    ap.add_argument("--palette", default=os.path.join("outputs", "ir_palette.csv"))
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--dump", default=os.path.join("outputs", "spot2_scores.csv"))
    ap.add_argument("--jbox-mask", type=float, default=0.0, help="接線盒遮罩門檻，例如 0.4；0 = 不用（預設）")
    ap.add_argument("--min-template", type=int, default=6, help="模組數到幾片就用典型模組（預設 6）")
    args = ap.parse_args()
    if args.train_check:
        train_check(args)
    elif not args.sub or (not args.out and not args.dry):
        sys.exit("套用時需要 --sub，以及 --out 或 --dry")
    else:
        apply(args)


if __name__ == "__main__":
    main()
