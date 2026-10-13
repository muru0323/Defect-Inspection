# -*- coding: utf-8 -*-
"""把 Labelme 標註轉成 Ultralytics YOLO 分割格式（EO、IR 各一份資料集）。

用法（在專案根目錄執行）：
    python src/baseline/labelme_to_yolo.py --split splits/split_v1.json

輸出（在 outputs/ 底下，不會進 Git）：
    outputs/yolo/EO/images/{train,val}/*.jpg   影像（同一顆硬碟時用硬連結，不佔額外空間）
    outputs/yolo/EO/labels/{train,val}/*.txt   YOLO 分割標註
    outputs/yolo/EO/data.yaml                  訓練用設定檔
    outputs/yolo/IR/...                        同上

類別編號：
    EO：0 = solar_panel、1 = crack
    IR：0 = solar_panel、1 = hotspot
"""
import argparse
import json
import os
import shutil
import sys

CLASSES = {
    "EO": ["solar_panel", "crack"],
    "IR": ["solar_panel", "hotspot"],
}


def load_split(path):
    with open(path, encoding="utf-8") as f:
        if path.endswith(".json"):
            d = json.load(f)
            if isinstance(d, dict):
                return set(d["train"]), set(d["val"])
            sys.exit("切分檔格式不認得：需要含 train 與 val 的 JSON")
    sys.exit("請提供 JSON 格式的切分檔（含 train 與 val 清單）")


def link_or_copy(src, dst):
    if os.path.exists(dst):
        return
    try:
        os.link(src, dst)  # 硬連結：同一顆硬碟時不佔空間
    except OSError:
        shutil.copy2(src, dst)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--split", required=True, help="切分檔，例如 splits/split_v1.json")
    ap.add_argument("--out", default=os.path.join("outputs", "yolo"))
    args = ap.parse_args()

    train_set, val_set = load_split(args.split)
    print("切分檔：訓練 {} 個場景、驗證 {} 個場景".format(len(train_set), len(val_set)))

    for mod, names in CLASSES.items():
        cls_id = {n: i for i, n in enumerate(names)}
        root = os.path.abspath(os.path.join(args.out, mod))
        counts = {"train": [0, 0], "val": [0, 0]}  # [影像數, 物件數]
        skipped = 0
        for sub in ("train", "val"):
            os.makedirs(os.path.join(root, "images", sub), exist_ok=True)
            os.makedirs(os.path.join(root, "labels", sub), exist_ok=True)

        label_dir = os.path.join(args.data_root, "train", mod, "label")
        image_dir = os.path.join(args.data_root, "train", mod, "image")
        for fn in sorted(os.listdir(label_dir)):
            if not fn.endswith(".json"):
                continue
            scene = os.path.splitext(fn)[0]
            sub = "train" if scene in train_set else "val" if scene in val_set else None
            if sub is None:
                continue
            with open(os.path.join(label_dir, fn), encoding="utf-8") as f:
                d = json.load(f)
            W, H = float(d["imageWidth"]), float(d["imageHeight"])
            lines = []
            for s in d.get("shapes") or []:
                lab = s.get("label")
                pts = s.get("points") or []
                if lab not in cls_id or len(pts) < 3:
                    skipped += 1
                    continue
                coords = []
                for x, y in pts:
                    coords.append("{:.6f}".format(min(max(x / W, 0.0), 1.0)))
                    coords.append("{:.6f}".format(min(max(y / H, 0.0), 1.0)))
                lines.append("{} {}".format(cls_id[lab], " ".join(coords)))
            with open(os.path.join(root, "labels", sub, scene + ".txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))
            link_or_copy(os.path.join(image_dir, scene + ".jpg"), os.path.join(root, "images", sub, scene + ".jpg"))
            counts[sub][0] += 1
            counts[sub][1] += len(lines)

        yaml_path = os.path.join(root, "data.yaml")
        with open(yaml_path, "w", encoding="utf-8") as f:
            f.write("path: {}\n".format(root.replace("\\", "/")))
            f.write("train: images/train\nval: images/val\n")
            f.write("names:\n")
            for i, n in enumerate(names):
                f.write("  {}: {}\n".format(i, n))
        print("{}：訓練 {} 張 / {} 個物件；驗證 {} 張 / {} 個物件；略過 {} 個無效多邊形 → {}".format(
            mod, counts["train"][0], counts["train"][1], counts["val"][0], counts["val"][1], skipped, yaml_path))


if __name__ == "__main__":
    main()
