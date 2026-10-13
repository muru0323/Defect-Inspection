# -*- coding: utf-8 -*-
"""把預測檔（含 score）轉成可上傳的提交檔。

步驟：依類別門檻篩選 → 補上根因文字 → 拿掉 score → 補齊沒有預測的影像。
驗證集和測試集都能用：驗證集的輸出可以直接丟進 src/eval/evaluate.py 算分數。

根因文字（第一版）：依「同場景另一個模態有沒有預測到異常」選組別，
再填入 configs/reason_templates.json 裡該組的代表句。

用法（在專案根目錄執行）：
    # 驗證集：產生後跑本地評測
    python src/submit/make_submission_file.py --pred outputs/pred_val_baseline.json --out outputs/sub_val_baseline.json
    python src/eval/evaluate.py --pred outputs/sub_val_baseline.json --split splits/split_v1.json

    # 測試集：產生後用官方工具檢查，再上傳
    python src/submit/make_submission_file.py --pred outputs/pred_test_baseline.json ^
        --test-images data/test_images_local.csv --out outputs/submission.json
    python data/make_submission.py --check outputs/submission.json --test-images test_images_local.csv

門檻用 --thr 調整，例如 --thr solar_panel=0.4 crack=0.25 hotspot=0.25
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict

ANOMALY = ("crack", "hotspot")
DEFAULT_THR = {"solar_panel": 0.3, "crack": 0.25, "hotspot": 0.25}
MAX_OBJECTS_PER_IMAGE = 500


def scene_of(key):
    return os.path.splitext(os.path.basename(key))[0]


def modality_of(key):
    parts = key.replace("\\", "/").split("/")
    return "EO" if "EO" in parts else "IR" if "IR" in parts else "?"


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
    args = ap.parse_args()

    thr = parse_thr(args.thr)
    with open(args.templates, encoding="utf-8") as f:
        tpl = json.load(f)
    with open(args.pred, encoding="utf-8") as f:
        pred = json.load(f)

    # 1) 依門檻篩選
    kept = {}
    for key, objs in pred.items():
        objs = [o for o in objs if o.get("score", 1.0) >= thr.get(o.get("label"), 1.0)]
        objs.sort(key=lambda o: o.get("score", 0), reverse=True)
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
    print("物件：{} → {}（{}）".format(n_in, n_out, dict(by_label)))
    print("根因組別：{}".format(dict(group_count)))
    print("已寫入 {}（{} 張影像）".format(args.out, len(out)))


if __name__ == "__main__":
    main()
