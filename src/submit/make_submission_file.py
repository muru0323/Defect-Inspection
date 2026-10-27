# -*- coding: utf-8 -*-
"""把預測檔（含 score）轉成可上傳的提交檔。

步驟：依類別門檻篩選 → 去除重複框 → 補上根因文字 → 拿掉 score → 補齊沒有預測的影像。

去除重複框（預設開啟，--no-dedupe 關閉；#2 提交是在沒有這一步的情況下產生的）：
    由信心分數高到低逐一保留，遇到和已保留的框重疊太多就丟掉：
    - 同類別：IoU ≥ --same-iou（預設 0.5）
    - 不同類別（同一片模組被標成兩個類別）：IoU ≥ --cross-iou（預設 0.5）
    - 任何類別：重疊面積佔較小框的比例 ≥ --contain（預設 0.8），處理大框裡疊小框的情況
    --priority hotspot：不同類別重疊時，優先保留指定的類別（可填多個，例如 --priority crack hotspot），
      而不是信心較高的那個。--anomaly-priority 等同 --priority crack hotspot。
驗證集和測試集都能用：驗證集的輸出可以直接丟進 src/eval/evaluate.py 算分數。

根因文字（第一版）：依「同場景另一個模態有沒有預測到異常」選組別，
再填入 configs/reason_templates.json 裡該組的代表句。

用法（在專案根目錄執行）：
    # 驗證集：產生後跑本地評測
    python src/submit/make_submission_file.py --pred outputs/pred_val_baseline.json --out outputs/sub_val_baseline.json
    python src/eval/evaluate.py --pred outputs/sub_val_baseline.json --split splits/split_v1.json

    # 測試集：產生後用官方工具檢查，再上傳
    python src/submit/make_submission_file.py --pred outputs/pred_test_baseline.json --test-images data/test_images_local.csv --out outputs/submission.json
    python data/make_submission.py --check outputs/submission.json --test-images test_images_local.csv

門檻用 --thr 調整，例如 --thr solar_panel=0.4 crack=0.25 hotspot=0.25
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict

try:
    from shapely.geometry import Polygon
except ImportError:
    Polygon = None

ANOMALY = ("crack", "hotspot")
DEFAULT_THR = {"solar_panel": 0.3, "crack": 0.25, "hotspot": 0.25}
MAX_OBJECTS_PER_IMAGE = 500


def scene_of(key):
    return os.path.splitext(os.path.basename(key))[0]


def modality_of(key):
    parts = key.replace("\\", "/").split("/")
    return "EO" if "EO" in parts else "IR" if "IR" in parts else "?"


def to_poly(points):
    if len(points) < 3:
        return None
    p = Polygon([(float(x), float(y)) for x, y in points])
    if not p.is_valid:
        p = p.buffer(0)
    return p if (not p.is_empty and p.area > 0) else None


def dedupe(objs, same_iou, cross_iou, contain, priority=()):
    """objs 需已依信心分數由高到低排序。回傳 (保留的物件, 丟掉原因的計數)。
    priority：這些類別先處理，所以和其他類別重疊時會被保留下來。"""
    if priority:
        objs = sorted(objs, key=lambda o: (o["label"] in priority, o.get("score", 0)), reverse=True)
    kept, kept_polys, removed = [], [], Counter()
    for o in objs:
        p = to_poly(o["points"])
        if p is None:
            removed["無效多邊形"] += 1
            continue
        reason = None
        bx = p.bounds
        for k, q in zip(kept, kept_polys):
            qb = q.bounds
            if bx[0] >= qb[2] or qb[0] >= bx[2] or bx[1] >= qb[3] or qb[1] >= bx[3]:
                continue
            inter = p.intersection(q).area
            if inter <= 0:
                continue
            iou = inter / (p.area + q.area - inter)
            if k["label"] == o["label"] and iou >= same_iou:
                reason = "同類別重疊"
            elif k["label"] != o["label"] and iou >= cross_iou:
                reason = "不同類別重疊"
            elif inter / min(p.area, q.area) >= contain:
                reason = "大框包小框"
            if reason:
                break
        if reason:
            removed[reason] += 1
        else:
            kept.append(o)
            kept_polys.append(p)
    return kept, removed


def parse_thr(items):
    thr = dict(DEFAULT_THR)
    for it in items or []:
        k, v = it.split("=")
        thr[k.strip()] = float(v)
    return thr


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", nargs="*", help="各類別門檻，例如 solar_panel=0.3 crack=0.25 hotspot=0.25")
    ap.add_argument("--templates", default=os.path.join("configs", "reason_templates.json"))
    ap.add_argument("--test-images", help="測試影像清單 CSV；給了就補齊沒有預測的影像（提交時建議給）")
    ap.add_argument("--no-dedupe", action="store_true", help="不去除重複框（重現 #2 時使用）")
    ap.add_argument("--same-iou", type=float, default=0.5)
    ap.add_argument("--cross-iou", type=float, default=0.5)
    ap.add_argument("--contain", type=float, default=0.8)
    ap.add_argument("--priority", nargs="*", default=[], help="不同類別重疊時優先保留的類別，例如 hotspot")
    ap.add_argument("--anomaly-priority", action="store_true", help="等同 --priority crack hotspot")
    args = ap.parse_args()
    if args.anomaly_priority:
        args.priority = sorted(set(args.priority) | set(ANOMALY))
    if not args.no_dedupe and Polygon is None:
        sys.exit("去除重複框需要 shapely：pip install shapely（或加 --no-dedupe 跳過）")

    thr = parse_thr(args.thr)
    with open(args.templates, encoding="utf-8") as f:
        tpl = json.load(f)
    with open(args.pred, encoding="utf-8") as f:
        pred = json.load(f)

    # 1) 依門檻篩選、去除重複框
    kept = {}
    removed_total = Counter()
    for key, objs in pred.items():
        objs = [o for o in objs if o.get("score", 1.0) >= thr.get(o.get("label"), 1.0)]
        objs.sort(key=lambda o: o.get("score", 0), reverse=True)
        if not args.no_dedupe:
            objs, removed = dedupe(objs, args.same_iou, args.cross_iou, args.contain, tuple(args.priority))
            removed_total.update(removed)
        kept[key] = objs[:MAX_OBJECTS_PER_IMAGE]

    # 2) 每個場景、每個模態有沒有異常（篩選後）
    has_anom = defaultdict(bool)
    for key, objs in kept.items():
        if any(o["label"] in ANOMALY for o in objs):
            has_anom[(scene_of(key), modality_of(key))] = True

    # 3) 補根因、拿掉 score
    out = {}
    group_count = defaultdict(int)
    for key, objs in kept.items():
        mod, scene = modality_of(key), scene_of(key)
        other = "IR" if mod == "EO" else "EO"
        res = []
        for o in objs:
            item = {"label": o["label"], "points": o["points"]}
            if o["label"] in ANOMALY:
                group = "{}_{}_{}".format(o["label"], "with" if has_anom[(scene, other)] else "without",
                                          "hotspot" if o["label"] == "crack" else "crack")
                item["reason"] = tpl[group]
                group_count[group] += 1
            res.append(item)
        out[key] = res

    # 4) 補齊沒有預測的影像
    if args.test_images:
        with open(args.test_images, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                out.setdefault(r["filename"], [])

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)

    n_in = sum(len(v) for v in pred.values())
    n_out = sum(len(v) for v in out.values())
    by_label = defaultdict(int)
    for v in out.values():
        for o in v:
            by_label[o["label"]] += 1
    print("門檻：{}".format(thr))
    if args.no_dedupe:
        print("去除重複框：關閉")
    else:
        print("去除重複框：same-iou {}、cross-iou {}、contain {}{}；丟掉 {}".format(
            args.same_iou, args.cross_iou, args.contain, ("、優先保留 " + "/".join(args.priority)) if args.priority else "",
            dict(removed_total) or 0))
    print("物件：{} → {}（{}）".format(n_in, n_out, dict(by_label)))
    print("根因組別：{}".format(dict(group_count)))
    print("已寫入 {}（{} 張影像）".format(args.out, len(out)))


if __name__ == "__main__":
    main()
