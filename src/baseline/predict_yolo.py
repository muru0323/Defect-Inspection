# -*- coding: utf-8 -*-
"""用訓練好的 YOLO 分割模型推論，輸出我們約定的預測檔格式（提交格式 + score）。

用法（在專案根目錄執行）：
    # 驗證集：拿來跑本地評測
    python src/baseline/predict_yolo.py --set val --split splits/split_v1.json ^
        --eo-weights runs/eo_baseline/weights/best.pt --ir-weights runs/ir_baseline/weights/best.pt ^
        --out outputs/pred_val_baseline.json

    # 測試集：拿來產生提交檔
    python src/baseline/predict_yolo.py --set test ^
        --eo-weights runs/eo_baseline/weights/best.pt --ir-weights runs/ir_baseline/weights/best.pt ^
        --out outputs/pred_test_baseline.json

信心門檻故意設很低（預設 0.05），讓後處理再決定要留哪些。
多邊形會簡化到 100 個頂點以內（提交上限）。
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

MODALITIES = ("EO", "IR")
MAX_VERTICES = 100


def load_val_scenes(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return set(d["val"]) if isinstance(d, dict) else set(d)


def simplify(poly):
    """把 mask 輪廓簡化成 3~100 個頂點；太小或退化時退回最小外接矩形。"""
    pts = np.asarray(poly, dtype=np.float32).reshape(-1, 1, 2)
    if len(pts) < 3:
        return None
    peri = cv2.arcLength(pts, True)
    eps = max(1.0, 0.005 * peri)
    approx = cv2.approxPolyDP(pts, eps, True)
    while len(approx) > MAX_VERTICES:
        eps *= 1.5
        approx = cv2.approxPolyDP(pts, eps, True)
    if len(approx) < 3:
        approx = cv2.boxPoints(cv2.minAreaRect(pts)).reshape(-1, 1, 2)
    return [[round(float(x), 1), round(float(y), 1)] for x, y in approx.reshape(-1, 2)]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=("val", "test"), required=True)
    ap.add_argument("--split", help="--set val 時必填")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--eo-weights", required=True)
    ap.add_argument("--ir-weights", required=True)
    ap.add_argument("--imgsz-eo", type=int, default=1280)
    ap.add_argument("--imgsz-ir", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--device", default=None, help="例如 0；不填由 YOLO 自動選")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from ultralytics import YOLO  # 放在這裡，沒裝也能看 --help

    if args.set == "val":
        if not args.split:
            sys.exit("--set val 需要 --split")
        scenes = load_val_scenes(args.split)
        sub = "train"
    else:
        scenes = None
        sub = "test"

    out = {}
    for mod, weights, imgsz in (("EO", args.eo_weights, args.imgsz_eo), ("IR", args.ir_weights, args.imgsz_ir)):
        model = YOLO(weights)
        names = model.names  # {0: 'solar_panel', 1: 'crack'} 等，來自 data.yaml
        image_dir = os.path.join(args.data_root, sub, mod, "image")
        files = sorted(f for f in os.listdir(image_dir) if f.lower().endswith(".jpg"))
        if scenes is not None:
            files = [f for f in files if os.path.splitext(f)[0] in scenes]
        paths = [os.path.join(image_dir, f) for f in files]
        print("{}：推論 {} 張（imgsz={}，權重 {}）".format(mod, len(paths), imgsz, weights))

        n_obj = 0
        for idx, path in enumerate(paths, 1):
            # 一張一張推論，避免整批影像同時塞進顯示卡造成記憶體不足
            r = model.predict(source=path, imgsz=imgsz, conf=args.conf, retina_masks=True,
                              max_det=500, batch=1, verbose=False, device=args.device)[0]
            if idx % 50 == 0 or idx == len(paths):
                print("  {}/{}".format(idx, len(paths)))
            key = "{}/{}/image/{}".format(sub, mod, os.path.basename(path))
            objs = []
            if r.masks is not None and len(r.masks) > 0:
                cls = r.boxes.cls.cpu().numpy().astype(int)
                conf = r.boxes.conf.cpu().numpy()
                for poly, c, s in zip(r.masks.xy, cls, conf):
                    pts = simplify(poly)
                    if pts is None:
                        continue
                    objs.append({"label": names[int(c)], "points": pts, "score": round(float(s), 4)})
            out[key] = objs
            n_obj += len(objs)
        print("  {} 個物件".format(n_obj))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print("已寫入 {}（{} 張影像）".format(args.out, len(out)))


if __name__ == "__main__":
    main()