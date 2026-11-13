# -*- coding: utf-8 -*-
"""步驟 3：在驗證集的模組切圖上評估熱斑分類器，幫忙選門檻。

分成「原尺寸」和「模擬遠拍」兩組報告。測試集偽彩色影像是遠拍，要特別看模擬遠拍那組。
因為驗證集的熱斑比例和測試集不同，精確率只能參考；主要看召回率和正常模組的誤判率。

用法（在專案根目錄執行）：
    python src/hotcls/eval_hotcls.py --model runs/classify/hotcls_v1/weights/best.pt
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np


def hot_probs(model, paths, imgsz, batch=256):
    hot_idx = [k for k, v in model.names.items() if v == "hot"][0]
    out = []
    for i in range(0, len(paths), batch):
        imgs = [cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR) for p in paths[i:i + batch]]
        for r in model.predict(imgs, imgsz=imgsz, verbose=False):
            out.append(float(r.probs.data[hot_idx]))
    return np.array(out)


def report(name, p_hot, p_norm, thrs):
    print("\n[{}] 熱斑 {} 片、正常 {} 片".format(name, len(p_hot), len(p_norm)))
    print("  門檻   召回率   正常誤判率   精確率   F1")
    best = (0, None)
    for t in thrs:
        tp = int((p_hot >= t).sum())
        fp = int((p_norm >= t).sum())
        rec = tp / max(len(p_hot), 1)
        fpr = fp / max(len(p_norm), 1)
        prec = tp / max(tp + fp, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        if f1 > best[0]:
            best = (f1, t)
        print("  {:.2f}   {:6.1%}   {:8.2%}     {:6.1%}   {:.3f}".format(t, rec, fpr, prec, f1))
    return best


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default=os.path.join("outputs", "hotcls_data", "val"))
    ap.add_argument("--imgsz", type=int, default=128)
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.model)

    thrs = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    for prefix, name in (("full_", "原尺寸"), ("small_", "模擬遠拍")):
        hot = sorted(glob.glob(os.path.join(args.data, "hot", prefix + "*.png")))
        norm = sorted(glob.glob(os.path.join(args.data, "normal", prefix + "*.png")))
        if not hot or not norm:
            sys.exit("找不到驗證切圖，請先執行 make_crops.py")
        f1, t = report(name, hot_probs(model, hot, args.imgsz), hot_probs(model, norm, args.imgsz), thrs)
        print("  → F1 最高的門檻：{}（F1 {:.3f}）".format(t, f1))


if __name__ == "__main__":
    main()
