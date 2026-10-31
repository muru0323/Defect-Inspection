# -*- coding: utf-8 -*-
"""把預測框畫在影像上，用眼睛檢查模型在做什麼。

用法（在專案根目錄執行）：
    python src/eval/draw.py --pred outputs/1013_1425ab2_pred_test.json
    python src/eval/draw.py --pred outputs/pred_val.json --images test_001 test_042
    python src/eval/draw.py --pred outputs/pred_test.json --thr 0.25 --n-top 5 --n-rand 5
    python src/eval/draw.py --pred outputs/pred_test.json --labels hotspot --images test_001   # 只畫熱斑

預設每個模態畫「物件最多的 3 張」加「隨機 3 張」；用 --images 指定場景時只畫那些。
輸出：outputs/vis/<預測檔名>/<模態>_<top|rand|pick>_<場景>_n<物件數>.jpg
顏色：綠＝solar_panel、紅＝crack、青＝hotspot（偽彩色 IR 是紫橘黃，橘色會看不見）；框旁的數字是 score
異常（crack、hotspot）畫在最上層，不會被同一片模組的綠框蓋住。
"""
import argparse
import json
import os
import random
import sys

from PIL import Image, ImageDraw

MODALITIES = ("EO", "IR")
COLORS = {"solar_panel": (0, 255, 0), "crack": (255, 0, 0), "hotspot": (0, 255, 255)}
DRAW_ORDER = {"solar_panel": 0, "crack": 1, "hotspot": 1}  # 數字大的後畫（在上層）


def draw_one(img_path, objs, out_path):
    im = Image.open(img_path).convert("RGB")
    d = ImageDraw.Draw(im)
    lw = 3 if im.width > 1000 else 1
    for o in sorted(objs, key=lambda o: DRAW_ORDER.get(o.get("label"), 2)):
        pts = [(float(x), float(y)) for x, y in o.get("points") or []]
        if len(pts) < 2:
            continue
        c = COLORS.get(o.get("label"), (0, 200, 255))
        d.line(pts + [pts[0]], fill=c, width=lw)
        if "score" in o:
            d.text(pts[0], "{:.2f}".format(float(o["score"])), fill=c)
    im.save(out_path, quality=90)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out", default=os.path.join("outputs", "vis"))
    ap.add_argument("--thr", type=float, default=0.0, help="只畫信心 >= thr 的框")
    ap.add_argument("--labels", nargs="*", help="只畫這些類別，例如 hotspot")
    ap.add_argument("--images", nargs="*", help="指定場景，例如 test_001；給了就不挑 top/rand")
    ap.add_argument("--n-top", type=int, default=3)
    ap.add_argument("--n-rand", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with open(args.pred, encoding="utf-8") as f:
        data = json.load(f)
    out_dir = os.path.join(args.out, os.path.splitext(os.path.basename(args.pred))[0])
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(args.seed)

    n = 0
    for mod in MODALITIES:
        keys = sorted(k for k in data if "/{}/".format(mod) in k.replace("\\", "/"))
        if not keys:
            continue
        if args.images:
            want = set(args.images)
            picks = [("pick", k) for k in keys if os.path.splitext(os.path.basename(k))[0] in want]
        else:
            top = sorted(keys, key=lambda k: -len(data[k]))[:args.n_top]
            rest = [k for k in keys if k not in set(top)]
            picks = [("top", k) for k in top] + [("rand", k) for k in rng.sample(rest, min(args.n_rand, len(rest)))]
        for tag, k in picks:
            objs = [o for o in data[k] if float(o.get("score", 1.0)) >= args.thr
                    and (not args.labels or o.get("label") in args.labels)]
            scene = os.path.splitext(os.path.basename(k))[0]
            fn = "{}_{}_{}_n{}.jpg".format(mod, tag, scene, len(objs))
            draw_one(os.path.join(args.data_root, k), objs, os.path.join(out_dir, fn))
            n += 1
    print("已畫好 {} 張 → {}".format(n, out_dir))


if __name__ == "__main__":
    main()
