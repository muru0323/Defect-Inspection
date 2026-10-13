# -*- coding: utf-8 -*-
"""把訓練資料的標準答案轉成「假預測檔」，用來測試評測程式與後續流程。

用法（在專案根目錄執行）：
    # 完美預測：評測結果應該全部是 1
    python src/eval/gt_to_pred.py --out outputs/pred_perfect.json

    # 加入雜訊：刪掉 20% 物件、多邊形隨機平移最多 8 像素、多 10% 誤報、20% 根因留空
    python src/eval/gt_to_pred.py --drop 0.2 --jitter 8 --false-pos 0.1 --blank-reason 0.2 --out outputs/pred_noisy.json

    # 只產生驗證集
    python src/eval/gt_to_pred.py --split splits/split_v1.json --out outputs/pred_val_perfect.json

輸出格式與提交檔相同，另外每個物件多一個 score 欄位（評測時會被忽略）。
"""
import argparse
import json
import os
import random
import sys

MODALITIES = ("EO", "IR")
ANOMALY = ("crack", "hotspot")


def load_split(path):
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if isinstance(d, dict):
            for k in ("val", "valid", "validation"):
                if k in d:
                    return set(d[k])
        return set(d)
    with open(path, encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--split")
    ap.add_argument("--drop", type=float, default=0.0, help="隨機刪掉的物件比例（模擬漏檢）")
    ap.add_argument("--jitter", type=float, default=0.0, help="多邊形整體隨機平移的最大像素")
    ap.add_argument("--false-pos", type=float, default=0.0, help="額外加入的誤報比例")
    ap.add_argument("--blank-reason", type=float, default=0.0, help="異常物件 reason 留空的比例")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    scenes = load_split(args.split) if args.split else None
    out = {}
    n_in = n_out = 0
    for mod in MODALITIES:
        label_dir = os.path.join(args.data_root, "train", mod, "label")
        for fn in sorted(os.listdir(label_dir)):
            if not fn.endswith(".json"):
                continue
            scene = os.path.splitext(fn)[0]
            if scenes is not None and scene not in scenes:
                continue
            with open(os.path.join(label_dir, fn), encoding="utf-8") as f:
                d = json.load(f)
            W, H = d.get("imageWidth") or 1e9, d.get("imageHeight") or 1e9
            objs = []
            for s in d.get("shapes") or []:
                n_in += 1
                if rng.random() < args.drop:
                    continue
                dx = rng.uniform(-args.jitter, args.jitter)
                dy = rng.uniform(-args.jitter, args.jitter)
                if args.jitter > 0:
                    pts = [[round(min(max(x + dx, 0), W), 1), round(min(max(y + dy, 0), H), 1)]
                           for x, y in s["points"]]
                else:  # 不加雜訊時保留原始座標，評測結果才會剛好是 1
                    pts = [[float(x), float(y)] for x, y in s["points"]]
                o = {"label": s["label"], "points": pts, "score": round(rng.uniform(0.5, 1.0), 3)}
                if s["label"] in ANOMALY:
                    o["reason"] = "" if rng.random() < args.blank_reason else (s.get("reason") or "")
                objs.append(o)
                # 誤報：在影像中隨機放一個同大小的框
                if rng.random() < args.false_pos:
                    xs = [p[0] for p in s["points"]]
                    ys = [p[1] for p in s["points"]]
                    w, h = max(xs) - min(xs), max(ys) - min(ys)
                    x0 = rng.uniform(0, max(1, W - w))
                    y0 = rng.uniform(0, max(1, H - h))
                    objs.append({"label": s["label"],
                                 "points": [[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]],
                                 "score": round(rng.uniform(0.0, 0.5), 3),
                                 **({"reason": s.get("reason") or ""} if s["label"] in ANOMALY else {})})
            n_out += len(objs)
            out["train/{}/image/{}.jpg".format(mod, scene)] = objs

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print("已寫入 {}：{} 張影像，標準答案 {} 個物件 → 預測 {} 個".format(args.out, len(out), n_in, n_out))


if __name__ == "__main__":
    main()
