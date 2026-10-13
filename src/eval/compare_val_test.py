# -*- coding: utf-8 -*-
"""比較驗證集與測試集：影像解析度、每張預測量、信心分數、多邊形大小。
用來找出「本地分數很好、Public 分數很差」的原因。

用法（在專案根目錄執行）：
    python src/eval/compare_val_test.py --split splits/split_v1.json \
        --val-pred outputs/pred_val_baseline.json --test-pred outputs/pred_test_baseline.json

預測檔請用含 score 的版本（predict_yolo.py 的輸出），不要用提交檔。
"""
import argparse
import json
import os
import statistics
import sys
from collections import Counter, defaultdict

MODALITIES = ("EO", "IR")
CLASSES = ("solar_panel", "crack", "hotspot")


def poly_area(pts):
    s = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def q(vals, ps=(0.1, 0.5, 0.9)):
    if not vals:
        return "-"
    v = sorted(vals)
    return "/".join("{:.3g}".format(v[min(len(v) - 1, int(p * len(v)))]) for p in ps)


def image_sizes(folder, names):
    from PIL import Image
    c = Counter()
    for n in names:
        with Image.open(os.path.join(folder, n)) as im:
            c[im.size] += 1
    return c


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--split", required=True)
    ap.add_argument("--val-pred", required=True)
    ap.add_argument("--test-pred", required=True)
    ap.add_argument("--thr", type=float, default=0.25, help="統計預測量時使用的信心門檻")
    args = ap.parse_args()

    with open(args.split, encoding="utf-8") as f:
        val_scenes = set(json.load(f)["val"])

    # ---------------- 影像解析度
    print("=" * 70)
    print("[影像解析度]")
    for mod in MODALITIES:
        tr_dir = os.path.join(args.data_root, "train", mod, "image")
        te_dir = os.path.join(args.data_root, "test", mod, "image")
        tr = sorted(os.listdir(tr_dir))
        te = sorted(os.listdir(te_dir))
        print("  {} 訓練：{}".format(mod, dict(image_sizes(tr_dir, tr).most_common(5))))
        print("  {} 測試：{}".format(mod, dict(image_sizes(te_dir, te).most_common(5))))

    # ---------------- 驗證集標準答案
    gt = defaultdict(list)  # (mod) -> list of (label, area_ratio)
    gt_per_img = defaultdict(list)
    for mod in MODALITIES:
        label_dir = os.path.join(args.data_root, "train", mod, "label")
        for fn in os.listdir(label_dir):
            scene = os.path.splitext(fn)[0]
            if scene not in val_scenes:
                continue
            with open(os.path.join(label_dir, fn), encoding="utf-8") as f:
                d = json.load(f)
            W, H = d["imageWidth"], d["imageHeight"]
            shapes = d.get("shapes") or []
            gt_per_img[mod].append(Counter(s["label"] for s in shapes))
            for s in shapes:
                gt[mod].append((s["label"], poly_area(s["points"]) / (W * H)))

    # ---------------- 預測
    def load(path, sub):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        res = {m: {"imgs": 0, "per_img": [], "objs": []} for m in MODALITIES}
        for key, objs in data.items():
            mod = "EO" if "/EO/" in key else "IR"
            res[mod]["imgs"] += 1
            kept = [o for o in objs if o.get("score", 1) >= args.thr]
            res[mod]["per_img"].append(Counter(o["label"] for o in kept))
            for o in objs:
                res[mod]["objs"].append((o["label"], o.get("score", 1), poly_area(o["points"])))
        return res

    vp = load(args.val_pred, "train")
    tp = load(args.test_pred, "test")
    W = {"EO": 1920 * 1080, "IR": 640 * 512}

    print("\n[每張影像的物件數]（信心 ≥ {}；平均值）".format(args.thr))
    for mod in MODALITIES:
        for name, per in (("驗證 GT", gt_per_img[mod]), ("驗證預測", vp[mod]["per_img"]), ("測試預測", tp[mod]["per_img"])):
            n = len(per) or 1
            avg = {c: round(sum(p[c] for p in per) / n, 2) for c in CLASSES}
            print("  {} {:<6} {} 張  {}".format(mod, name, len(per), avg))

    print("\n[信心分數分布]（10% / 中位數 / 90%，全部預測，不設門檻）")
    for mod in MODALITIES:
        for c in CLASSES:
            v = [s for l, s, a in vp[mod]["objs"] if l == c]
            t = [s for l, s, a in tp[mod]["objs"] if l == c]
            if v or t:
                print("  {} {:<11} 驗證 {:<20} 測試 {}".format(mod, c, q(v), q(t)))

    print("\n[多邊形面積佔影像比例]（10% / 中位數 / 90%；預測只算信心 ≥ {}）".format(args.thr))
    for mod in MODALITIES:
        for c in CLASSES:
            g = [a for l, a in gt[mod] if l == c]
            v = [a / W[mod] for l, s, a in vp[mod]["objs"] if l == c and s >= args.thr]
            t = [a / W[mod] for l, s, a in tp[mod]["objs"] if l == c and s >= args.thr]
            if g or v or t:
                print("  {} {:<11} 驗證GT {:<22} 驗證預測 {:<22} 測試預測 {}".format(mod, c, q(g), q(v), q(t)))
    print("=" * 70)
    print("註：測試集若解析度與訓練不同，面積比例的分母會有誤差，以解析度那段為準。")


if __name__ == "__main__":
    main()
