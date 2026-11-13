# -*- coding: utf-8 -*-
"""把 apply_hotcls.py 判斷過的模組切圖拼成一張大圖，用肉眼檢查分類器在測試集上判斷得對不對。

每一列是一組，各取最多 --n 片（依熱斑機率由高到低）：
    1. 偽彩色影像：判成熱斑（機率 ≥ 門檻）
    2. 偽彩色影像：差一點的（機率在門檻下方，最高的那些）
    3. 灰階影像：判成熱斑
    4. 偽彩色影像：機率最低的（當作正常模組的對照）
每片左上角標上熱斑機率。

用法（在專案根目錄執行，先跑過 apply_hotcls.py）：
    python src/hotcls/show_crops.py --sub outputs/submission_ir1280.json --thr 0.5 --out outputs/hotcls_check.png
"""
import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crop_utils import read_ir_gray, square_crop, to_model_size  # noqa: E402

TILE = 96


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True, help="套用分類器之前的提交檔（apply_hotcls.py 的 --sub）")
    ap.add_argument("--probs", default=os.path.join("outputs", "hotcls_probs.csv"))
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out", default=os.path.join("outputs", "hotcls_check.png"))
    args = ap.parse_args()

    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    with open(args.probs, encoding="utf-8-sig") as f:
        rows = [dict(r, p=float(r["p_hot"]), index=int(r["index"])) for r in csv.DictReader(f)]

    color = sorted([r for r in rows if r["palette"] == "color"], key=lambda r: -r["p"])
    gray = sorted([r for r in rows if r["palette"] == "gray"], key=lambda r: -r["p"])
    groups = [
        ("偽彩色：判成熱斑", [r for r in color if r["p"] >= args.thr][:args.n]),
        ("偽彩色：差一點", [r for r in color if r["p"] < args.thr][:args.n]),
        ("灰階：判成熱斑", [r for r in gray if r["p"] >= args.thr][:args.n]),
        ("偽彩色：機率最低", color[::-1][:args.n]),
    ]

    cache = {}
    lines = []
    for name, items in groups:
        tiles = []
        for r in items:
            key = r["key"]
            if key not in cache:
                cache[key] = read_ir_gray(os.path.join(args.data_root, key))
            crop, side = square_crop(cache[key], sub[key][r["index"]]["points"])
            t = cv2.cvtColor(to_model_size(crop, TILE), cv2.COLOR_GRAY2BGR)
            cv2.putText(t, "{:.2f}".format(r["p"]), (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            cv2.putText(t, "{}px".format(int(side)), (3, TILE - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
            tiles.append(t)
        while len(tiles) < args.n:
            tiles.append(np.zeros((TILE, TILE, 3), np.uint8))
        lines.append(np.hstack(tiles))
        print("{}：{} 片".format(name, len(items)))
    sheet = np.vstack([np.vstack([ln, np.full((6, ln.shape[1], 3), 255, np.uint8)]) for ln in lines])
    ok, buf = cv2.imencode(".png", sheet)
    buf.tofile(args.out)
    print("由上到下：偽彩色判成熱斑／偽彩色差一點／灰階判成熱斑／偽彩色機率最低")
    print("每片左上是熱斑機率、左下是模組在原圖的長邊像素 → {}".format(args.out))


if __name__ == "__main__":
    main()
