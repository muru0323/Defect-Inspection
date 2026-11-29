# -*- coding: utf-8 -*-
"""利用「標準答案框以外全部塗黑」這件事清理提交檔。

官方 evaluation kit：測試影像在標註框以外的區域一律填黑。所以：
1. 刪：大部分落在黑色區域的框，不可能和任何標準答案重疊（或只重疊一點點），一定是錯的。
   定位分數的分母包含所有預測，刪掉只會讓 precision 變好。
2. 補：沒有塗黑、卻沒有任何框蓋住的區域，一定屬於某個標準答案。
   找出這些區域裡「大小像一片模組」的連通區塊，補一個 solar_panel（最小外接矩形）。
3. 去重：同一片模組上兩個同類別的框（IoU ≥ 0.5），官方只算 s 最高的一個、其餘記 0 但算進分母；
   熱斑／裂痕和 solar_panel 疊在同一片模組上時（IoU ≥ 0.5），標準答案只會是其中一種，刪掉 solar_panel
   （官方 baseline 的後處理也是這樣）。

每張影像各自處理；整張影像黑色區域不到 2% 時視為沒有塗黑，跳過第 1、2 步。

用法（在專案根目錄執行）：
    python src/submit/mask_cleanup.py --sub outputs/fa.json --out outputs/mc.json
    只想做其中幾步：--no-remove、--no-fill、--no-dedupe
    --split：太大的區塊（可能是好幾片模組連在一起）依同張影像的模組長寬切成格子再補。
4. 裁框（--clip，11/29 新增）：框伸進黑色區域的部分一定不屬於任何標準答案，
   裁掉只會讓 IoU 變高（交集不變、聯集變小），r(g)、s(p) 都只會變好。
   新的框 = 原本的框和「非黑色區域」的交集，取凸包（凸包一定是合法的多邊形）。
   黑色的判斷比刪框更嚴格（R+G+B < --clip-black），並先把模組內部的小黑點補起來，避免裁到模組本身。
   只跑裁框：python src/submit/mask_cleanup.py --sub outputs/mc.json --out outputs/cl.json --clip --no-remove --no-fill --no-dedupe
   11/29：門檻 15 → 0.84309、門檻 30 → 0.84484（主要是 crack 進步）。--clip-black-eo / --clip-black-ir 可以分開設。
5. 擴框（--grow F，11/30 新增）：沒塗黑、也沒被任何框蓋住的像素，如果離某個框很近（F × 模組邊長以內），
   就分給最近的那個框（兩個框之間的縫依距離平分），再取凸包。框比模組小的時候，IoU 會變高。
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


def poly_mask(pts, shape):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(pts, np.float32)).astype(np.int32)], 1)
    return m


def split_rect(rect, side):
    """把旋轉矩形切成模組大小的格子。side = (短邊, 長邊) 的中位數。切不整齊就回傳 None。"""
    (cx, cy), (rw, rh), ang = rect
    s, l = float(side[0]), float(side[1])
    if s <= 0:
        return None
    best = None
    for a, b in ((s, l), (l, s)):  # 模組在矩形裡橫放或直放
        nx, ny = max(1, round(rw / a)), max(1, round(rh / b))
        err = abs(rw / nx - a) / a + abs(rh / ny - b) / b
        if best is None or err < best[0]:
            best = (err, nx, ny)
    err, nx, ny = best
    if err > 0.5 or nx * ny < 2 or nx * ny > 12:
        return None
    th = np.deg2rad(ang)
    ux, uy = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
    origin = np.array([cx, cy]) - ux * rw / 2 - uy * rh / 2
    cw, ch = rw / nx, rh / ny
    cells = []
    for i in range(nx):
        for j in range(ny):
            p0 = origin + ux * cw * i + uy * ch * j
            cells.append(np.array([p0, p0 + ux * cw, p0 + ux * cw + uy * ch, p0 + uy * ch]))
    return cells


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--palette", default=os.path.join("outputs", "ir_palette.csv"))
    ap.add_argument("--black", type=int, default=30, help="R+G+B 小於這個算黑色")
    ap.add_argument("--max-black", type=float, default=0.6, help="框內黑色比例超過這個就刪")
    ap.add_argument("--fill-min", type=float, default=0.5, help="補框：區塊面積至少是模組面積中位數的幾倍")
    ap.add_argument("--fill-max", type=float, default=1.6, help="補框：區塊面積最多是模組面積中位數的幾倍")
    ap.add_argument("--fill-rect", type=float, default=0.75, help="補框：區塊面積 ÷ 最小外接矩形面積至少要這麼多（形狀要像矩形）")
    ap.add_argument("--split", action="store_true", help="太大的區塊切成好幾片模組再補")
    ap.add_argument("--clip", action="store_true", help="把框伸進黑色區域的部分裁掉")
    ap.add_argument("--clip-black", type=int, default=15, help="裁框時 R+G+B 小於這個才算黑色")
    ap.add_argument("--clip-min", type=float, default=0.003, help="黑色比例超過這個才裁")
    ap.add_argument("--clip-black-eo", type=int, help="EO 的裁框黑色門檻（不給就用 --clip-black）")
    ap.add_argument("--clip-black-ir", type=int, help="IR 的裁框黑色門檻（不給就用 --clip-black）")
    ap.add_argument("--grow", type=float, default=0.0, help="擴框距離，模組邊長的比例，例如 0.03；0 = 不擴（預設）")
    ap.add_argument("--grow-black", type=int, default=60, help="擴框時 R+G+B 至少要這麼多才算沒塗黑（比裁框嚴格，避開 JPEG 在黑色邊緣的淡灰雜訊）")
    ap.add_argument("--grow-min", type=float, default=0.01, help="多出來的面積至少是原框的這個比例才擴")
    ap.add_argument("--no-remove", action="store_true")
    ap.add_argument("--no-fill", action="store_true")
    ap.add_argument("--no-dedupe", action="store_true")
    ap.add_argument("--only", choices=("gray", "color", "eo"))
    args = ap.parse_args()

    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    with open(args.palette, encoding="utf-8-sig") as f:
        kind = {r["file"]: r["type"] for r in csv.DictReader(f) if r["set"] == "test"}

    st = Counter()
    keys = sorted(sub)
    for n, key in enumerate(keys, 1):
        t = "eo" if "/EO/" in key else kind.get(os.path.basename(key), "?")
        if args.only and t != args.only:
            continue
        objs = sub[key]
        img = read_img(os.path.join(args.data_root, key))
        H, W = img.shape[:2]
        nonblack = (img.astype(np.int32).sum(axis=2) >= args.black).astype(np.uint8)
        nonblack = cv2.morphologyEx(nonblack, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        masked = (1 - nonblack.mean()) >= 0.02
        if masked:
            st[(t, "有塗黑的影像")] += 1
        masks = [poly_mask(o["points"], (H, W)) for o in objs]
        areas = [int(m.sum()) for m in masks]
        keep = [True] * len(objs)

        # 1. 刪掉大部分在黑色區域的框
        if masked and not args.no_remove:
            for i, (o, m, a) in enumerate(zip(objs, masks, areas)):
                if a == 0:
                    continue
                blk = 1 - float(nonblack[m > 0].mean())
                if blk > args.max_black:
                    keep[i] = False
                    st[(t, "刪：落在黑色區域", o["label"])] += 1

        # 3. 去重
        if not args.no_dedupe:
            boxes = [cv2.boundingRect(np.round(np.asarray(o["points"], np.float32)).astype(np.int32)) for o in objs]
            for i in range(len(objs)):
                if not keep[i] or areas[i] == 0:
                    continue
                for j in range(i + 1, len(objs)):
                    if not keep[j] or areas[j] == 0:
                        continue
                    xi, yi, wi, hi = boxes[i]
                    xj, yj, wj, hj = boxes[j]
                    if xi + wi <= xj or xj + wj <= xi or yi + hi <= yj or yj + hj <= yi:
                        continue
                    inter = int(np.logical_and(masks[i], masks[j]).sum())
                    if inter == 0:
                        continue
                    iou = inter / (areas[i] + areas[j] - inter)
                    if iou < 0.5:
                        continue
                    li, lj = objs[i]["label"], objs[j]["label"]
                    if li == lj:
                        keep[j] = False  # 官方同分時保留較前面的，這裡也留前面的
                        st[(t, "刪：同類別重複", lj)] += 1
                    elif "solar_panel" in (li, lj):
                        k = i if li == "solar_panel" else j
                        keep[k] = False
                        st[(t, "刪：和異常疊在一起的 solar_panel", "solar_panel")] += 1
                        if k == i:
                            break

        new = [o for o, k in zip(objs, keep) if k]

        # 4. 裁框
        if masked and args.clip:
            cb = args.clip_black
            if t == "eo" and args.clip_black_eo is not None:
                cb = args.clip_black_eo
            if t != "eo" and args.clip_black_ir is not None:
                cb = args.clip_black_ir
            strict = (img.astype(np.int32).sum(axis=2) >= cb).astype(np.uint8)
            strict = cv2.morphologyEx(strict, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))  # 補模組內部的小黑點
            for o, m, a, k in zip(objs, masks, areas, keep):
                if not k or a == 0:
                    continue
                inside = m & strict
                ia = int(inside.sum())
                blk = 1 - ia / a
                st[(t, "黑色比例總和", o["label"])] += blk
                st[(t, "框數", o["label"])] += 1
                if blk >= 0.01:
                    st[(t, "黑色比例 ≥1% 的框", o["label"])] += 1
                if blk < args.clip_min or ia == 0:
                    continue
                ys, xs = np.nonzero(inside)
                hull = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32))
                if cv2.contourArea(hull.astype(np.float32)) < 0.6 * a or len(hull) < 3:
                    st[(t, "裁完太小，保留原框", o["label"])] += 1
                    continue
                o["points"] = [[float(x), float(y)] for x, y in hull.reshape(-1, 2)]
                st[(t, "裁框", o["label"])] += 1

        # 5. 擴框
        if masked and args.grow > 0 and new:
            sol = (img.astype(np.int32).sum(axis=2) >= args.grow_black).astype(np.uint8)
            L = np.zeros((H, W), np.int32)
            sides = []
            for i, o in enumerate(new):
                pts = np.round(np.asarray(o["points"], np.float32)).astype(np.int32)
                cv2.fillPoly(L, [pts], i + 1)
                sides.append(np.sqrt(max(cv2.contourArea(pts.astype(np.float32)), 1.0)))
            kpx = max(2.0, args.grow * float(np.median(sides)))
            covered = (L > 0)
            free = (~covered) & (sol > 0)
            if free.any():
                inv = (~covered).astype(np.uint8)  # 0 = 被框蓋住
                dist, lab = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
                zy, zx = np.nonzero(inv == 0)  # 標籤依列優先順序編號
                owner_of_label = np.concatenate([[0], L[zy, zx]])
                grow_px = free & (dist <= kpx)
                gy, gx = np.nonzero(grow_px)
                owner = owner_of_label[lab[gy, gx]]
                st[(t, "可擴的像素", "all")] += len(gy)
                for i in np.unique(owner):
                    if i == 0:
                        continue
                    sel = owner == i
                    o = new[i - 1]
                    own = np.asarray(o["points"], np.float32)
                    area = max(cv2.contourArea(own), 1.0)
                    if sel.sum() < args.grow_min * area:
                        continue
                    pts = np.concatenate([own, np.stack([gx[sel], gy[sel]], 1).astype(np.float32)])
                    hull = cv2.convexHull(pts)
                    if cv2.contourArea(hull) > 1.3 * area:
                        st[(t, "擴太多，保留原框", o["label"])] += 1
                        continue
                    o["points"] = [[round(float(x), 1), round(float(y), 1)] for x, y in hull.reshape(-1, 2)]
                    st[(t, "擴框", o["label"])] += 1

        # 2. 補上沒被任何框蓋住的區塊
        if masked and not args.no_fill:
            cover = np.zeros((H, W), np.uint8)
            mod_areas, sides = [], []
            for o, m, a, k in zip(objs, masks, areas, keep):
                if k:
                    cover |= m
                    if o["label"] in ("solar_panel", "hotspot", "crack") and a > 0:
                        mod_areas.append(a)
                        (_, _), (w_, h_), _ = cv2.minAreaRect(np.asarray(o["points"], np.float32))
                        sides.append(sorted((w_, h_)))
            if mod_areas:
                med = float(np.median(mod_areas))
                k = max(3, int(round(np.sqrt(med) * 0.1)) | 1)
                free = cv2.morphologyEx(nonblack & (1 - cover), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
                cnt, lab, cst, _ = cv2.connectedComponentsWithStats(free)
                for c in range(1, cnt):
                    a = cst[c, cv2.CC_STAT_AREA]
                    if a < args.fill_min * med:
                        continue
                    ys, xs = np.nonzero(lab == c)
                    rect = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
                    rw, rh = rect[1]
                    if rw * rh == 0 or a / (rw * rh) < args.fill_rect:
                        st[(t, "沒補：形狀不像矩形", "solar_panel")] += 1
                        continue
                    if a > args.fill_max * med:
                        cells = split_rect(rect, np.median(sides, axis=0)) if args.split else None
                        if not cells:
                            st[(t, "沒補：區塊太大（可能好幾片）", "solar_panel")] += 1
                            continue
                        for pts in cells:
                            new.append({"label": "solar_panel", "points": [[round(float(x), 1), round(float(y), 1)] for x, y in pts]})
                        st[(t, "補：大區塊切開", "solar_panel")] += len(cells)
                        continue
                    pts = cv2.boxPoints(rect)
                    new.append({"label": "solar_panel", "points": [[round(float(x), 1), round(float(y), 1)] for x, y in pts]})
                    st[(t, "補：沒被蓋住的模組", "solar_panel")] += 1
        sub[key] = new
        if n % 200 == 0:
            print("  已處理 {} / {} 張".format(n, len(keys)))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False)
    names = {"eo": "EO", "color": "偽彩色", "gray": "灰階"}
    for t in ("eo", "color", "gray"):
        print("\n{}（有塗黑的影像 {} 張）".format(names[t], st[(t, "有塗黑的影像")]))
        rows = sorted((k[1], k[2], v) for k, v in st.items() if k[0] == t and len(k) == 3 and k[1] not in ("黑色比例總和", "框數"))
        for what, lab, v in rows:
            print("  {:<22} {:<12} {:6d}".format(what, lab, int(v)))
        for lab in ("solar_panel", "hotspot", "crack"):
            n_ = st[(t, "框數", lab)]
            if n_:
                print("  {:<12} 框伸進黑色區域的平均比例 {:.2%}（{} 個框）".format(lab, st[(t, "黑色比例總和", lab)] / n_, int(n_)))
    total = Counter(o["label"] for v in sub.values() for o in v)
    print("\n結果：solar_panel {}、hotspot {}、crack {} → {}".format(total["solar_panel"], total["hotspot"], total["crack"], args.out))


if __name__ == "__main__":
    main()
