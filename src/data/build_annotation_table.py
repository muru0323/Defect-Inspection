# -*- coding: utf-8 -*-
"""讀取所有訓練標註，整理成一張表並印出資料統計。

用法（在專案根目錄執行）：
    python src/data/build_annotation_table.py
    python src/data/build_annotation_table.py --data-root data --out outputs/annotations.csv

輸出：
    outputs/annotations.csv   每個多邊形一列（用 Excel 開啟中文不會亂碼）
    終端機印出的統計摘要       請整段複製給隊友或 Claude 看

只用 Python 標準函式庫，不需要另外安裝套件。
"""
import argparse
import csv
import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict

MODALITIES = ("EO", "IR")
CLASSES = ("solar_panel", "hotspot", "crack")
ANOMALY = ("hotspot", "crack")
MAX_VERTICES = 100  # 提交格式的上限


def polygon_area(pts):
    """鞋帶公式，回傳多邊形面積（像素平方）。"""
    n = len(pts)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def bbox(pts):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def bbox_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def bbox_inside(inner, outer, tol=2.0):
    return (inner[0] >= outer[0] - tol and inner[1] >= outer[1] - tol
            and inner[2] <= outer[2] + tol and inner[3] <= outer[3] + tol)


def parse_auto_conf(desc):
    m = re.search(r"confidence=([0-9.]+)", desc or "")
    return float(m.group(1)) if m else None


def load_rows(data_root):
    rows = []
    images = []  # (scene, modality, width, height, n_shapes)
    problems = []
    for mod in MODALITIES:
        label_dir = os.path.join(data_root, "train", mod, "label")
        image_dir = os.path.join(data_root, "train", mod, "image")
        if not os.path.isdir(label_dir):
            sys.exit("找不到 {}，請確認 --data-root 指向含有 train/ 的資料夾".format(label_dir))
        for fn in sorted(os.listdir(label_dir)):
            if not fn.lower().endswith(".json"):
                continue
            scene = os.path.splitext(fn)[0]
            path = os.path.join(label_dir, fn)
            try:
                with open(path, encoding="utf-8") as f:
                    d = json.load(f)
            except Exception as e:  # noqa: BLE001
                problems.append("{} 讀取失敗：{}".format(path, e))
                continue
            img_name = scene + ".jpg"
            if not os.path.exists(os.path.join(image_dir, img_name)):
                problems.append("{} 找不到對應影像 {}".format(path, img_name))
            w, h = d.get("imageWidth"), d.get("imageHeight")
            shapes = d.get("shapes") or []
            images.append((scene, mod, w, h, len(shapes)))
            for i, s in enumerate(shapes):
                pts = s.get("points") or []
                bx = bbox(pts) if pts else (0, 0, 0, 0)
                flags = s.get("flags") or {}
                desc = s.get("description") or ""
                reason = s.get("reason")
                rows.append({
                    "scene": scene,
                    "modality": mod,
                    "image_key": "train/{}/image/{}".format(mod, img_name),
                    "image_w": w,
                    "image_h": h,
                    "shape_idx": i,
                    "label": s.get("label"),
                    "shape_type": s.get("shape_type"),
                    "n_points": len(pts),
                    "area": round(polygon_area(pts), 1),
                    "x1": round(bx[0], 1), "y1": round(bx[1], 1),
                    "x2": round(bx[2], 1), "y2": round(bx[3], 1),
                    "auto_label": bool(flags.get("auto_label")),
                    "auto_conf": parse_auto_conf(desc),
                    "group_id": s.get("group_id"),
                    "reason": reason if isinstance(reason, str) else "",
                    "description": desc,
                    "labelme_version": d.get("version"),
                })
    return rows, images, problems


def pct(a, b):
    return "{:.1f}%".format(100.0 * a / b) if b else "-"


def summarize(rows, images, problems):
    out = []
    p = out.append

    p("=" * 60)
    p("資料統計摘要")
    p("=" * 60)

    # ---- 影像與配對 ----
    scenes = {m: {s for s, mod, *_ in images if mod == m} for m in MODALITIES}
    p("\n[影像]")
    for m in MODALITIES:
        sizes = Counter((w, h) for s, mod, w, h, n in images if mod == m)
        p("  {}：{} 張；解析度 {}".format(m, len(scenes[m]), dict(sizes.most_common(5))))
    both = scenes["EO"] & scenes["IR"]
    p("  EO 與 IR 同名配對：{} 組；只有 EO：{}；只有 IR：{}".format(
        len(both), len(scenes["EO"] - scenes["IR"]), len(scenes["IR"] - scenes["EO"])))
    empty = Counter(mod for s, mod, w, h, n in images if n == 0)
    p("  沒有任何標註的影像：EO {}、IR {}".format(empty["EO"], empty["IR"]))

    # ---- 類別 ----
    p("\n[類別數量]（物件數 / 含該類別的影像數）")
    for m in MODALITIES:
        rs = [r for r in rows if r["modality"] == m]
        cnt = Counter(r["label"] for r in rs)
        img_has = defaultdict(set)
        for r in rs:
            img_has[r["label"]].add(r["scene"])
        parts = ["{} {} / {}張".format(k, v, len(img_has[k])) for k, v in cnt.most_common()]
        p("  {}：{}".format(m, "；".join(parts)))
    unknown = Counter(r["label"] for r in rows if r["label"] not in CLASSES)
    if unknown:
        p("  ⚠ 不在提交類別內的 label：{}".format(dict(unknown)))
    st = Counter(r["shape_type"] for r in rows)
    p("  shape_type：{}".format(dict(st)))

    # ---- 每張影像的異常 ----
    p("\n[每張影像的異常物件數]")
    for m in MODALITIES:
        per = Counter()
        for r in rows:
            if r["modality"] == m and r["label"] in ANOMALY:
                per[r["scene"]] += 1
        n_img = len(scenes[m])
        dist = Counter(per[s] for s in scenes[m])
        p("  {}：有異常的影像 {}（{}）；分布 {}".format(
            m, len([s for s in scenes[m] if per[s] > 0]), pct(len([s for s in scenes[m] if per[s] > 0]), n_img),
            dict(sorted(dist.items()))))
    eo_anom = {r["scene"] for r in rows if r["modality"] == "EO" and r["label"] in ANOMALY}
    ir_anom = {r["scene"] for r in rows if r["modality"] == "IR" and r["label"] in ANOMALY}
    p("  兩種模態都有異常的場景：{}；只有 EO 有：{}；只有 IR 有：{}".format(
        len(eo_anom & ir_anom), len(eo_anom - ir_anom), len(ir_anom - eo_anom)))

    # ---- 多邊形 ----
    p("\n[多邊形]")
    for m in MODALITIES:
        for lab in CLASSES:
            rs = [r for r in rows if r["modality"] == m and r["label"] == lab]
            if not rs:
                continue
            npts = [r["n_points"] for r in rs]
            area_ratio = [r["area"] / (r["image_w"] * r["image_h"]) for r in rs if r["image_w"] and r["image_h"]]
            p("  {} {:<11} 頂點數 min/中位/max = {}/{}/{}；面積佔影像 中位 {:.2%}（min {:.2%}，max {:.2%}）".format(
                m, lab, min(npts), statistics.median(npts), max(npts),
                statistics.median(area_ratio) if area_ratio else 0,
                min(area_ratio) if area_ratio else 0, max(area_ratio) if area_ratio else 0))
    over = sum(1 for r in rows if r["n_points"] > MAX_VERTICES)
    under = sum(1 for r in rows if r["n_points"] < 3)
    p("  頂點超過 {} 個的多邊形：{}；少於 3 個：{}".format(MAX_VERTICES, over, under))

    # ---- 異常與模組的關係（標註粒度） ----
    p("\n[標註粒度：異常區域和 solar_panel 的關係]")
    by_img = defaultdict(list)
    for r in rows:
        by_img[(r["modality"], r["scene"])].append(r)
    stats = Counter()
    for (m, s), rs in by_img.items():
        panels = [(r["x1"], r["y1"], r["x2"], r["y2"]) for r in rs if r["label"] == "solar_panel"]
        for r in rs:
            if r["label"] not in ANOMALY:
                continue
            b = (r["x1"], r["y1"], r["x2"], r["y2"])
            best = max((bbox_iou(b, pb) for pb in panels), default=0.0)
            inside = any(bbox_inside(b, pb) for pb in panels)
            if best >= 0.5:
                stats[(m, "和某片 solar_panel 幾乎重疊（重複標註？）")] += 1
            elif inside:
                stats[(m, "落在某片 solar_panel 裡面（模組內的小區域）")] += 1
            else:
                stats[(m, "獨立一片（整片模組直接標成異常）")] += 1
    for m in MODALITIES:
        tot = sum(v for (mm, k), v in stats.items() if mm == m)
        for (mm, k), v in sorted(stats.items()):
            if mm == m:
                p("  {} {}：{}（{}）".format(m, k, v, pct(v, tot)))
    p("  （以外框近似判斷，僅供參考）")

    # ---- 半自動標註 ----
    p("\n[半自動標註（flags.auto_label = true）]")
    for m in MODALITIES:
        rs = [r for r in rows if r["modality"] == m]
        auto = [r for r in rs if r["auto_label"]]
        by_lab = Counter(r["label"] for r in auto)
        imgs = {r["scene"] for r in auto}
        p("  {}：{} / {} 個物件（{}），分布在 {} 張影像；類別 {}".format(
            m, len(auto), len(rs), pct(len(auto), len(rs)), len(imgs), dict(by_lab)))

    # ---- 根因文字 ----
    p("\n[根因文字]")
    anom = [r for r in rows if r["label"] in ANOMALY]
    missing = [r for r in anom if not r["reason"].strip()]
    extra = [r for r in rows if r["label"] not in ANOMALY and r["reason"].strip()]
    p("  異常物件 {} 個，其中 reason 空白 {} 個；非異常卻有 reason：{} 個".format(len(anom), len(missing), len(extra)))
    if anom:
        lens = [len(r["reason"]) for r in anom if r["reason"].strip()]
        if lens:
            p("  長度（字）min/中位/max = {}/{}/{}".format(min(lens), statistics.median(lens), max(lens)))
    for m in MODALITIES:
        for lab in ANOMALY:
            rs = [r["reason"].strip() for r in anom if r["modality"] == m and r["label"] == lab and r["reason"].strip()]
            if not rs:
                continue
            c = Counter(rs)
            top1 = c.most_common(1)[0][1]
            p("  {} {}：{} 筆，不重複 {} 種；最常見的一句佔 {}".format(m, lab, len(rs), len(c), pct(top1, len(rs))))
    allc = Counter(r["reason"].strip() for r in anom if r["reason"].strip())
    p("  全部不重複根因：{} 種。最常見的 15 句：".format(len(allc)))
    for txt, n in allc.most_common(15):
        p("    {:>4}  {}".format(n, txt))

    # ---- 問題 ----
    if problems:
        p("\n[讀檔問題]（共 {} 項，列出前 10 項）".format(len(problems)))
        for x in problems[:10]:
            p("  " + x)

    p("\n" + "=" * 60)
    return "\n".join(out)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 終端機或導向檔案時避免中文亂碼
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out", default=os.path.join("outputs", "annotations.csv"))
    args = ap.parse_args()

    rows, images, problems = load_rows(args.data_root)
    if not rows:
        sys.exit("沒有讀到任何標註，請確認 --data-root")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    report = summarize(rows, images, problems)
    print(report)
    print("標註總表已寫入：{}（{} 列）".format(args.out, len(rows)))


if __name__ == "__main__":
    main()
