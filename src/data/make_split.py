# -*- coding: utf-8 -*-
"""以場景為單位切出訓練集與驗證集。

同一個場景的 EO 與 IR 一定在同一邊（兩者同檔名，例如 train_0001）。

用法（在專案根目錄執行）：
    python src/data/make_split.py
    python src/data/make_split.py --val-ratio 0.2 --block-size 10 --seed 42

--block-size：把編號連續的場景綁成一組再切。
    空拍時相鄰編號的影像常是同一排模組、畫面重疊，若一張在訓練集、
    隔壁那張在驗證集，本地分數會虛高。預設每 10 個連號場景一組。
    確認編號和拍攝順序無關後，可以改成 1（每個場景獨立切）。

輸出：splits/split_v1.json（要 commit 進 Git，全隊共用，定案後不再更動）
"""
import argparse
import json
import os
import random
import re
import sys
from collections import Counter

MODALITIES = ("EO", "IR")
ANOMALY = ("hotspot", "crack")


def scene_number(scene):
    m = re.search(r"(\d+)$", scene)
    return int(m.group(1)) if m else None


def count_labels(data_root, scenes):
    """回傳 {modality: Counter(label)} 以及 {modality: 有異常的影像數}。"""
    labels = {m: Counter() for m in MODALITIES}
    anom_imgs = Counter()
    for m in MODALITIES:
        for s in scenes:
            path = os.path.join(data_root, "train", m, "label", s + ".json")
            if not os.path.exists(path):
                continue
            with open(path, encoding="utf-8") as f:
                shapes = json.load(f).get("shapes") or []
            labs = [x.get("label") for x in shapes]
            labels[m].update(labs)
            if any(l in ANOMALY for l in labs):
                anom_imgs[m] += 1
    return labels, anom_imgs


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 終端機或導向檔案時避免中文亂碼
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--block-size", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=os.path.join("splits", "split_v1.json"))
    ap.add_argument("--force", action="store_true", help="覆蓋已存在的切分檔")
    args = ap.parse_args()

    if os.path.exists(args.out) and not args.force:
        sys.exit("{} 已存在。切分檔定案後不應更動；真的要重切請加 --force，並通知隊友。".format(args.out))

    eo = {os.path.splitext(f)[0] for f in os.listdir(os.path.join(args.data_root, "train", "EO", "label")) if f.endswith(".json")}
    ir = {os.path.splitext(f)[0] for f in os.listdir(os.path.join(args.data_root, "train", "IR", "label")) if f.endswith(".json")}
    scenes = sorted(eo | ir)
    if eo != ir:
        print("⚠ EO 與 IR 的場景不完全一致：只有 EO {} 個、只有 IR {} 個（仍會照場景切）".format(len(eo - ir), len(ir - eo)))

    # 依編號綁成區塊
    def block_of(s):
        n = scene_number(s)
        return (n // args.block_size) if (n is not None and args.block_size > 1) else s

    blocks = {}
    for s in scenes:
        blocks.setdefault(block_of(s), []).append(s)
    keys = sorted(blocks, key=str)
    rng = random.Random(args.seed)
    rng.shuffle(keys)

    target = round(len(scenes) * args.val_ratio)
    val = []
    for k in keys:
        if len(val) >= target:
            break
        val.extend(blocks[k])
    val_set = set(val)
    train = [s for s in scenes if s not in val_set]
    val = sorted(val_set)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({
            "seed": args.seed,
            "val_ratio": args.val_ratio,
            "block_size": args.block_size,
            "n_train": len(train),
            "n_val": len(val),
            "train": train,
            "val": val,
        }, f, ensure_ascii=False, indent=1)

    print("已寫入 {}：訓練 {} 個場景、驗證 {} 個場景（每個場景含 EO 與 IR 各一張）".format(args.out, len(train), len(val)))
    for name, ss in (("訓練", train), ("驗證", val)):
        labels, anom = count_labels(args.data_root, ss)
        for m in MODALITIES:
            print("  {} {}：{}；含異常的影像 {} 張".format(name, m, dict(labels[m].most_common()), anom[m]))
    print("檢查驗證集裡每個異常類別都有足夠的數量；太少的話換 --seed 重切（加 --force）。")


if __name__ == "__main__":
    main()
