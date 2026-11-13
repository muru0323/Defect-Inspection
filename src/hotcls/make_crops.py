# -*- coding: utf-8 -*-
"""步驟 1：從訓練集 IR 標註切出每一片模組，做成熱斑分類器的訓練資料。

輸出（Ultralytics 分類資料夾格式）：
    outputs/hotcls_data/train/hot/*.png      熱斑模組（每片做多份增強）
    outputs/hotcls_data/train/normal/*.png   正常模組（抽樣，各做一份增強）
    outputs/hotcls_data/val/hot、val/normal  驗證用，不做隨機增強；
        檔名開頭 full_ 是原尺寸、small_ 是模擬遠拍（縮小再放大）

驗證集以場景編號分組切分（每 20 個連號場景一組，每 5 組取 1 組），
避免連號影像拍到同一排模組、同時出現在訓練和驗證。

用法（在專案根目錄執行）：
    python src/hotcls/make_crops.py
"""
import argparse
import glob
import json
import os
import re
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crop_utils import augment, read_ir_gray, simulate_small, square_crop, to_model_size, write_image  # noqa: E402


def scene_index(stem):
    m = re.search(r"(\d+)$", stem)
    return int(m.group(1)) if m else 0


def is_val(stem):
    return (scene_index(stem) // 20) % 5 == 0


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out", default=os.path.join("outputs", "hotcls_data"))
    ap.add_argument("--hot-copies", type=int, default=10, help="每片熱斑模組做幾份增強")
    ap.add_argument("--normal-ratio", type=float, default=4.0, help="正常模組數量 = 熱斑增強後數量 × 這個倍數")
    ap.add_argument("--val-normal-max", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    label_dir = os.path.join(args.data_root, "train", "IR", "label")
    image_dir = os.path.join(args.data_root, "train", "IR", "image")
    files = sorted(glob.glob(os.path.join(label_dir, "*.json")))
    if not files:
        sys.exit("找不到 {}，請確認資料放在專案根目錄的 data/ 底下".format(label_dir))

    # 先收集所有模組，之後再抽樣
    modules = []  # (stem, split, cls, points)
    for path in files:
        stem = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8") as f:
            ann = json.load(f)
        split = "val" if is_val(stem) else "train"
        for shp in ann.get("shapes", []):
            lab = shp.get("label")
            if lab == "hotspot":
                modules.append((stem, split, "hot", shp["points"]))
            elif lab == "solar_panel":
                modules.append((stem, split, "normal", shp["points"]))

    count = {(s, c): sum(1 for m in modules if m[1] == s and m[2] == c) for s in ("train", "val") for c in ("hot", "normal")}
    print("標註中的模組：訓練 熱斑 {} / 正常 {}；驗證 熱斑 {} / 正常 {}".format(
        count[("train", "hot")], count[("train", "normal")], count[("val", "hot")], count[("val", "normal")]))

    # 決定每片模組要輸出幾份
    plan = []  # (module, copies)
    n_hot_train = count[("train", "hot")] * args.hot_copies
    n_norm_train = int(n_hot_train * args.normal_ratio)
    train_norm = [m for m in modules if m[1] == "train" and m[2] == "normal"]
    val_norm = [m for m in modules if m[1] == "val" and m[2] == "normal"]
    pick_train = set(rng.choice(len(train_norm), size=min(n_norm_train, len(train_norm)), replace=False).tolist())
    pick_val = set(rng.choice(len(val_norm), size=min(args.val_normal_max, len(val_norm)), replace=False).tolist())
    ti = vi = 0
    for m in modules:
        if m[2] == "hot":
            plan.append((m, args.hot_copies if m[1] == "train" else 1))
        elif m[1] == "train":
            if ti in pick_train:
                plan.append((m, 1))
            ti += 1
        else:
            if vi in pick_val:
                plan.append((m, 1))
            vi += 1

    if os.path.isdir(args.out):
        shutil.rmtree(args.out)
    for s in ("train", "val"):
        for c in ("hot", "normal"):
            os.makedirs(os.path.join(args.out, s, c), exist_ok=True)

    # 依影像分組，每張影像只讀一次
    by_stem = {}
    for m, copies in plan:
        by_stem.setdefault(m[0], []).append((m, copies))

    written = {k: 0 for k in count}
    skipped = 0
    for n, (stem, items) in enumerate(sorted(by_stem.items()), 1):
        gray = read_ir_gray(os.path.join(image_dir, stem + ".jpg"))
        for j, ((_, split, cls, pts), copies) in enumerate(items):
            crop, side = square_crop(gray, pts)
            if crop is None:
                skipped += 1
                continue
            folder = os.path.join(args.out, split, cls)
            if split == "train":
                for c in range(copies):
                    write_image(os.path.join(folder, "{}_{}_{}.png".format(stem, j, c)), augment(crop, side, rng))
                    written[(split, cls)] += 1
            else:
                write_image(os.path.join(folder, "full_{}_{}.png".format(stem, j)), to_model_size(crop))
                # 模擬遠拍：模組長邊固定縮成 12～30 像素（用檔名決定，結果每次都一樣）
                target = 12 + (scene_index(stem) * 7 + j * 3) % 19
                write_image(os.path.join(folder, "small_{}_{}.png".format(stem, j)),
                            simulate_small(crop, target * crop.shape[0] / max(side, 1)))
                written[(split, cls)] += 2
        if n % 200 == 0:
            print("  已處理 {} / {} 張影像".format(n, len(by_stem)))

    print("輸出：訓練 熱斑 {} / 正常 {}；驗證 熱斑 {} / 正常 {}（驗證含原尺寸和模擬遠拍各一份）".format(
        written[("train", "hot")], written[("train", "normal")], written[("val", "hot")], written[("val", "normal")]))
    if skipped:
        print("跳過太小的模組 {} 片".format(skipped))
    print("→ {}".format(args.out))


if __name__ == "__main__":
    main()
