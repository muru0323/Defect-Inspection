# -*- coding: utf-8 -*-
"""找出預測檔裡互相重疊的框：同一片模組被框了好幾次，或同時被標成不同類別。

提交格式沒有信心分數，重疊的框每一個都會算進 Precision 分母，所以重疊越多扣分越多。
數量、分數、面積的分布請用 compare_val_test.py，這支只看重疊。

用法（在專案根目錄執行）：
    python src/eval/overlaps.py --pred outputs/1013_1425ab2_pred_val.json outputs/1013_1425ab2_pred_test.json
    python src/eval/overlaps.py --pred outputs/pred_test.json --thr 0.25

重疊分三種：
    同類別    兩個同類別的框 IoU >= 0.5（重複偵測）
    跨類別    兩個不同類別的框 IoU >= 0.5（例如同一片同時是 solar_panel 和 hotspot）
    包含      IoU < 0.5，但小框有 80% 以上落在大框裡（例如一個框蓋住好幾片模組）
"""
import argparse
import json
import sys
from collections import Counter

try:
    from shapely.geometry import Polygon
    from shapely.strtree import STRtree
except ImportError:
    sys.exit("需要 shapely：pip install shapely")

MODALITIES = ("EO", "IR")
IOU_THR = 0.5
CONTAIN_THR = 0.8


def to_poly(points):
    if len(points) < 3:
        return None
    p = Polygon([(float(x), float(y)) for x, y in points])
    if not p.is_valid:
        p = p.buffer(0)
    return p if (not p.is_empty and p.area > 0) else None


def image_overlaps(objs):
    """回傳這張影像的 Counter：same / cross / contain，以及各類別配對的明細。"""
    items = [(o.get("label"), to_poly(o.get("points") or [])) for o in objs]
    items = [(lab, p) for lab, p in items if p is not None]
    out = Counter()
    if len(items) < 2:
        return out
    polys = [p for _, p in items]
    tree = STRtree(polys)
    for i, (li, pi) in enumerate(items):
        for j in tree.query(pi):
            j = int(j)
            if j <= i:
                continue
            lj, pj = items[j]
            inter = pi.intersection(pj).area
            if inter <= 0:
                continue
            iou = inter / (pi.area + pj.area - inter)
            if iou >= IOU_THR:
                kind = "same" if li == lj else "cross"
                out[kind] += 1
                out["{}:{}".format(kind, "+".join(sorted((li, lj))))] += 1
            elif inter / min(pi.area, pj.area) >= CONTAIN_THR:
                out["contain"] += 1
                out["contain:{}".format("+".join(sorted((li, lj))))] += 1
    return out


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", nargs="+", required=True, help="一個或多個預測檔")
    ap.add_argument("--thr", type=float, default=0.0, help="只看信心 >= thr 的框（預設全部）")
    args = ap.parse_args()

    for path in args.pred:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        print("=" * 70)
        print("預測檔：{}（信心 >= {}）".format(path, args.thr))
        for mod in MODALITIES:
            keys = sorted(k for k in data if "/{}/".format(mod) in k.replace("\\", "/"))
            if not keys:
                continue
            total = Counter()
            n_objs = 0
            imgs_hit = 0
            per_img = []
            worst = []
            for k in keys:
                raw = data[k]
                per_img.append(len(raw))
                objs = [o for o in raw if float(o.get("score", 1.0)) >= args.thr]
                n_objs += len(objs)
                c = image_overlaps(objs)
                total.update(c)
                bad = c["same"] + c["cross"] + c["contain"]
                if bad:
                    imgs_hit += 1
                    worst.append((bad, k))
            print("\n[{}] 影像 {} 張、框 {} 個（每張 {:.1f}）".format(mod, len(keys), n_objs, n_objs / len(keys)))
            print("  同類別重複 {}｜跨類別重疊 {}｜小框在大框內 {}｜有任何重疊的影像 {} 張".format(
                total["same"], total["cross"], total["contain"], imgs_hit))
            detail = sorted((k, v) for k, v in total.items() if ":" in k)
            for k, v in detail:
                print("    {:<40} {}".format(k, v))
            top = max(per_img)
            print("  單張最多 {} 個框，剛好等於 {} 的影像 {} 張（很多張剛好卡在同一個數字，代表被 max_det 截斷）".format(
                top, top, sum(c == top for c in per_img)))
            worst.sort(reverse=True)
            if worst:
                print("  重疊最多的影像：{}".format(", ".join("{}（{}）".format(k.split("/")[-1], n) for n, k in worst[:5])))
    print("=" * 70)


if __name__ == "__main__":
    main()
