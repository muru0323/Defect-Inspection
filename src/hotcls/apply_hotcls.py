# -*- coding: utf-8 -*-
"""步驟 4：把熱斑分類器套用到提交檔上。

對提交檔裡每一片 IR 模組（solar_panel 和 hotspot）切圖、判斷熱斑機率，然後：
- promote（預設）：機率 ≥ 門檻的正常模組改成熱斑；原本的熱斑不動。
- decide：全部交給分類器決定，機率 ≥ 門檻就是熱斑，否則是正常模組。

模組的框完全沿用提交檔，EO 不動。新熱斑的根因依同場景 EO 有沒有裂痕決定。

用法（在專案根目錄執行）：
    python src/hotcls/apply_hotcls.py --sub outputs/submission_ir1280.json --model runs/classify/hotcls_v1/weights/best.pt --thr 0.5 --out outputs/submission_hotcls.json
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crop_utils import gray_to_bgr, read_ir_gray, square_crop, to_model_size  # noqa: E402

REASONS = {
    "hotspot_without_crack": "該區出現異常高溫，推測與電池片隱裂或電性異常導致的電阻上升有關。",
    "hotspot_with_crack": "初步研判模組板破裂造成電流傳導異常，局部電阻升高而過熱。",
}


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True, help="提交檔（不含 score）")
    ap.add_argument("--model", required=True)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--mode", choices=("promote", "decide"), default="promote")
    ap.add_argument("--only", choices=("gray", "color"), help="只處理灰階或偽彩色 IR 影像")
    ap.add_argument("--palette", default=os.path.join("outputs", "ir_palette.csv"))
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--imgsz", type=int, default=128)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--dump", default=os.path.join("outputs", "hotcls_probs.csv"), help="每片模組的熱斑機率")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.model)
    hot_idx = [k for k, v in model.names.items() if v == "hot"][0]

    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    kind = {}
    if os.path.exists(args.palette):
        with open(args.palette, encoding="utf-8-sig") as f:
            kind = {r["file"]: r["type"] for r in csv.DictReader(f) if r["set"] == "test"}
    elif args.only:
        sys.exit("找不到 {}，--only 需要它".format(args.palette))

    probs = {}  # (key, idx) -> p_hot
    buf_ids, buf_imgs = [], []

    def flush():
        if not buf_imgs:
            return
        for (key, i), r in zip(buf_ids, model.predict(buf_imgs, imgsz=args.imgsz, verbose=False)):
            probs[(key, i)] = float(r.probs.data[hot_idx])
        buf_ids.clear()
        buf_imgs.clear()

    ir_keys = [k for k in sub if "/IR/" in k]
    if args.only:
        ir_keys = [k for k in ir_keys if kind.get(os.path.basename(k)) == args.only]
    for n, key in enumerate(ir_keys, 1):
        objs = sub[key]
        if not any(o["label"] in ("solar_panel", "hotspot") for o in objs):
            continue
        gray = read_ir_gray(os.path.join(args.data_root, key))
        for i, o in enumerate(objs):
            if o["label"] not in ("solar_panel", "hotspot"):
                continue
            crop, _ = square_crop(gray, o["points"])
            if crop is None:
                continue
            buf_ids.append((key, i))
            buf_imgs.append(gray_to_bgr(to_model_size(crop, args.imgsz)))
            if len(buf_imgs) >= args.batch:
                flush()
        if n % 100 == 0:
            print("  已處理 {} / {} 張 IR 影像".format(n, len(ir_keys)))
    flush()

    # 同場景 EO 有沒有裂痕，用來選根因
    eo_crack = {os.path.basename(k) for k, v in sub.items() if "/EO/" in k and any(o["label"] == "crack" for o in v)}

    rows = [(key, i, sub[key][i]["label"], kind.get(os.path.basename(key), ""), p) for (key, i), p in sorted(probs.items())]

    stats = Counter()
    for (key, i), p in probs.items():
        o = sub[key][i]
        t = kind.get(os.path.basename(key), "?")
        if o["label"] == "solar_panel" and p >= args.thr:
            o["label"] = "hotspot"
            grp = "hotspot_with_crack" if os.path.basename(key) in eo_crack else "hotspot_without_crack"
            o["reason"] = REASONS[grp]
            stats[("改成熱斑", t)] += 1
        elif o["label"] == "hotspot" and args.mode == "decide" and p < args.thr:
            o["label"] = "solar_panel"
            o.pop("reason", None)
            stats[("改回正常", t)] += 1

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False)
    if args.dump:
        with open(args.dump, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["key", "index", "label_before", "palette", "p_hot"])
            for key, i, lab, t, p in rows:
                w.writerow([key, i, lab, t, "{:.4f}".format(p)])

    names = {"gray": "灰階", "color": "偽彩色", "?": "未知"}
    print("判斷了 {} 片模組，門檻 {}、模式 {}".format(len(probs), args.thr, args.mode))
    for (act, t), c in sorted(stats.items()):
        print("  {}：{} {} 片".format(names.get(t, t), act, c))
    total = Counter(o["label"] for k, v in sub.items() if "/IR/" in k for o in v)
    print("IR 結果：正常模組 {}、熱斑 {}".format(total["solar_panel"], total["hotspot"]))
    print("→ {}".format(args.out))


if __name__ == "__main__":
    main()
