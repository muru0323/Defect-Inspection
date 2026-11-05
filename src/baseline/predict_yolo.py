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

    # 測試集，偽彩色 IR 先轉灰階
    python src/baseline/predict_yolo.py --set test --ir-gray ^
        --eo-weights runs/eo_baseline/weights/best.pt --ir-weights runs/ir_baseline/weights/best.pt ^
        --out outputs/pred_test_irgray.json

    # 測試集，偽彩色 IR 轉灰階；灰階 IR 用 1280、偽彩色 IR 用 1600
    python src/baseline/predict_yolo.py --set test --ir-gray --imgsz-ir 1280 --imgsz-ir-color 1600 ^
        --eo-weights runs/eo_baseline/weights/best.pt --ir-weights runs/ir_baseline/weights/best.pt ^
        --out outputs/pred_test_mix.json

    # 測試集，IR 加上左右翻轉 TTA
    python src/baseline/predict_yolo.py --set test --ir-gray --imgsz-ir 1280 --tta-ir hflip ^
        --eo-weights runs/eo_baseline/weights/best.pt --ir-weights runs/ir_baseline/weights/best.pt ^
        --out outputs/pred_test_tta.json

信心門檻故意設很低（預設 0.05），讓後處理再決定要留哪些。
多邊形會簡化到 100 個頂點以內（提交上限）。

--ir-gray：把偽彩色的 IR 影像轉成灰階再推論（預設關閉，#2～#5 都是關閉的結果）。
    訓練集 IR 全是灰階，但測試集 IR 有 200/696 張是偽彩色（見 docs/experiments.md 10/24）。
    判斷方式：三個通道的平均差異 > COLOR_DIFF_THR 就視為彩色；灰階影像不受影響。
    轉換方式：OpenCV 的亮度公式（BGR2GRAY），偽彩色色板越熱越亮，所以大致保留冷熱順序。
    原始影像不會被修改，只在記憶體裡轉換。

--imgsz-ir-color：偽彩色 IR 改用另一個推論尺寸（預設不設，和 --imgsz-ir 相同）。
    偽彩色影像是遠拍（每張約 82 片模組，訓練集約 24 片），熱斑是小熱點，放大才看得到；
    灰階影像是近拍，放太大反而會漏掉模組。見 docs/experiments.md 10/31。

--tta-ir：IR 的翻轉 TTA（預設關閉）。例如 --tta-ir hflip、--tta-ir hflip vflip。
    Ultralytics 8.4 的分割模型不支援 augment=True（只會印警告、改回一般推論），所以自己做：
    原圖加上每種翻轉各推論一次，把框翻回原座標後全部放在一起輸出。
    同一片模組會有好幾個框，交給 make_submission_file.py 的去重（保留信心最高的）處理。
    注意：baseline 訓練時 fliplr=0.5、flipud=0.0，模型看過左右翻轉、沒看過上下翻轉。
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

MODALITIES = ("EO", "IR")
MAX_VERTICES = 100
COLOR_DIFF_THR = 5.0  # 灰階影像約為 0；偽彩色影像遠大於此


def is_pseudo_color(img):
    """img 為 OpenCV 讀進來的 BGR 影像。三個通道差異大就是彩色。"""
    a = img.astype(np.int16)
    diff = (np.abs(a[..., 0] - a[..., 1]) + np.abs(a[..., 1] - a[..., 2])).mean()
    return diff > COLOR_DIFF_THR


def to_gray_bgr(img):
    """轉灰階後再疊回三個通道，和訓練用的灰階影像格式一致。"""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


FLIP_CODES = {"hflip": 1, "vflip": 0}  # cv2.flip 的參數：1＝左右、0＝上下


def unflip(pts, mode, w, h):
    """把翻轉影像上的座標換回原影像座標。輪廓點是像素索引，所以鏡射是 (w - 1) - x。"""
    if mode == "hflip":
        return [[round(w - 1 - x, 1), y] for x, y in pts]
    return [[x, round(h - 1 - y, 1)] for x, y in pts]


def to_objs(r, names):
    """把一次推論的結果轉成預測檔的物件格式。"""
    objs = []
    if r.masks is not None and len(r.masks) > 0:
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()
        for poly, c, s in zip(r.masks.xy, cls, conf):
            pts = simplify(poly)
            if pts is None:
                continue
            objs.append({"label": names[int(c)], "points": pts, "score": round(float(s), 4)})
    return objs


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
    ap.add_argument("--ir-gray", action="store_true", help="偽彩色的 IR 影像先轉灰階再推論")
    ap.add_argument("--imgsz-ir-color", type=int, default=None, help="偽彩色 IR 的推論尺寸（不設就用 --imgsz-ir）")
    ap.add_argument("--tta-ir", nargs="*", choices=sorted(FLIP_CODES), default=[],
                    help="IR 翻轉 TTA，例如 hflip 或 hflip vflip（預設不做）")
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
        converted = []
        n_color = 0
        for idx, path in enumerate(paths, 1):
            source = path  # 預設直接給路徑，和 #2～#5 的做法完全相同
            size = imgsz
            tta = args.tta_ir if mod == "IR" else []
            img = None
            if mod == "IR" and (args.ir_gray or args.imgsz_ir_color or tta):
                img = cv2.imread(path)
                if img is None:
                    sys.exit("讀不到影像：{}".format(path))
                if is_pseudo_color(img):
                    n_color += 1
                    if args.ir_gray:
                        img = to_gray_bgr(img)
                        source = img
                        converted.append(os.path.basename(path))
                    if args.imgsz_ir_color:
                        size = args.imgsz_ir_color

            def run(src):
                # 一張一張推論，避免整批影像同時塞進顯示卡造成記憶體不足
                return model.predict(source=src, imgsz=size, conf=args.conf, retina_masks=True,
                                     max_det=500, batch=1, verbose=False, device=args.device)[0]

            objs = to_objs(run(source), names)
            if tta:
                h, w = img.shape[:2]
                for mode in tta:
                    for o in to_objs(run(cv2.flip(img, FLIP_CODES[mode])), names):
                        o["points"] = unflip(o["points"], mode, w, h)
                        objs.append(o)
            if idx % 50 == 0 or idx == len(paths):
                print("  {}/{}".format(idx, len(paths)))
            key = "{}/{}/image/{}".format(sub, mod, os.path.basename(path))
            out[key] = objs
            n_obj += len(objs)
        print("  {} 個物件".format(n_obj))
        if mod == "IR" and args.ir_gray:
            print("  偽彩色轉灰階：{} 張（例如 {}）".format(len(converted), converted[:5]))
        if mod == "IR" and args.imgsz_ir_color:
            print("  偽彩色 {} 張用 imgsz={}，其餘用 imgsz={}".format(n_color, args.imgsz_ir_color, imgsz))
        if mod == "IR" and args.tta_ir:
            print("  翻轉 TTA：{}（每張推論 {} 次，框未去重）".format(" ".join(args.tta_ir), 1 + len(args.tta_ir)))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print("已寫入 {}（{} 張影像）".format(args.out, len(out)))


if __name__ == "__main__":
    main()