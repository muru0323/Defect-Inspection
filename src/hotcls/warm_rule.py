# -*- coding: utf-8 -*-
"""找「整片偏熱」的模組：整片模組比旁邊的模組亮，而不是模組裡有一個亮點。

spot2.py 和殘差分類器都會先去掉模組自己的亮度平面，整片偏熱的模組（例如旁路二極體造成整條電池串發熱）
分數會很低、被漏掉。11/19 訓練集分析：二極體類熱斑整片平均比同張影像亮 +22.8，正常模組是 0。

每片模組算：
    rel  = 模組平均亮度 − 最近 8 片模組平均亮度的中位數（偽彩色用 R+G+B 總和，0～765）
    z    = rel ÷ 這張影像 rel 的雜訊大小（MAD）
只處理偽彩色影像。

用法（在專案根目錄執行）：
1) 先看分布、畫圖確認（不寫提交檔）：
    python src/hotcls/warm_rule.py --sub outputs/t250_200.json --dry --draw 12
   圖在 outputs/warm_draw/：紅框＝候選（目前是正常、z 很高），綠框＝目前已經是熱斑。
2) 確認候選真的是熱斑，再把 z ≥ 門檻的正常模組改成熱斑：
    python src/hotcls/warm_rule.py --sub outputs/t250_200.json --promote-z 6 --out outputs/w6.json
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter

import cv2
import numpy as np

REASONS = {
    "hotspot_without_crack": "該區出現異常高溫，推測與電池片隱裂或電性異常導致的電阻上升有關。",
    "hotspot_with_crack": "初步研判模組板破裂造成電流傳導異常，局部電阻升高而過熱。",
}


def read_bgr(path):
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def module_stats(inten, polys, k=8):
    """回傳每片模組的 (mean, rel, z)。"""
    n = len(polys)
    means = np.zeros(n)
    cent = np.zeros((n, 2))
    H, W = inten.shape
    for i, p in enumerate(polys):
        pts = np.round(np.asarray(p, np.float32)).astype(np.int32)
        x, y, w, h = cv2.boundingRect(pts)
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
        cent[i] = pts.mean(axis=0)
        if x1 - x0 < 2 or y1 - y0 < 2:
            means[i] = np.nan
            continue
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [pts - [x0, y0]], 1)
        m = cv2.erode(m, np.ones((3, 3), np.uint8)) if m.sum() > 30 else m  # 避開邊框
        vals = inten[y0:y1, x0:x1][m > 0]
        means[i] = vals.mean() if vals.size else np.nan
    rel = np.zeros(n)
    ok = ~np.isnan(means)
    if ok.sum() < 4:
        return means, rel, rel.copy()
    idx_ok = np.where(ok)[0]
    for i in idx_ok:
        d = np.hypot(*(cent[idx_ok] - cent[i]).T)
        nb = idx_ok[np.argsort(d)[1:k + 1]]
        rel[i] = means[i] - np.median(means[nb])
    r = rel[ok]
    scale = max(1.4826 * float(np.median(np.abs(r - np.median(r)))), 1.0)
    return means, rel, rel / scale


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--out")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--promote-z", type=float, default=6.0)
    ap.add_argument("--min-rel", type=float, default=15.0, help="rel 至少要這麼多（R+G+B 總和的單位），避免雜訊很小的影像全部過門檻")
    ap.add_argument("--draw", type=int, default=0, help="畫幾張候選最多的影像")
    ap.add_argument("--draw-dir", default=os.path.join("outputs", "warm_draw"))
    ap.add_argument("--palette", default=os.path.join("outputs", "ir_palette.csv"))
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--dump", default=os.path.join("outputs", "warm_scores.csv"))
    args = ap.parse_args()
    if not args.dry and not args.out:
        sys.exit("需要 --out，或加 --dry 只看分布")

    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    with open(args.palette, encoding="utf-8-sig") as f:
        kind = {r["file"]: r["type"] for r in csv.DictReader(f) if r["set"] == "test"}
    eo_crack = {os.path.basename(k) for k, v in sub.items() if "/EO/" in k and any(o["label"] == "crack" for o in v)}
    keys = [k for k in sub if "/IR/" in k and kind.get(os.path.basename(k)) == "color"]

    rows = []  # key, i, label, rel, z
    for n, key in enumerate(keys, 1):
        idx = [i for i, o in enumerate(sub[key]) if o["label"] in ("solar_panel", "hotspot")]
        if not idx:
            continue
        inten = read_bgr(os.path.join(args.data_root, key)).astype(np.float32).sum(axis=2)
        _, rel, z = module_stats(inten, [sub[key][i]["points"] for i in idx])
        for i, r, zz in zip(idx, rel, z):
            rows.append((key, i, sub[key][i]["label"], float(r), float(zz)))
        if n % 50 == 0:
            print("  已處理 {} / {} 張".format(n, len(keys)))

    lab = np.array([r[2] for r in rows])
    rel = np.array([r[3] for r in rows])
    z = np.array([r[4] for r in rows])
    hot = lab == "hotspot"
    print("\n偽彩色影像 {} 張、模組 {} 片（目前熱斑 {}）".format(len(keys), len(rows), int(hot.sum())))
    print("rel 中位數：目前的熱斑 {:+.1f}、正常模組 {:+.1f}".format(np.median(rel[hot]) if hot.any() else 0, np.median(rel[~hot])))
    print("  z 門檻   正常模組過門檻（每張）   目前熱斑過門檻")
    for t in (3, 4, 5, 6, 8, 10, 15):
        m = (z >= t) & (rel >= args.min_rel)
        print("  ≥ {:4.0f}   {:6d}（{:4.1f}）          {:6d}".format(t, int((m & ~hot).sum()), (m & ~hot).sum() / max(len(keys), 1), int((m & hot).sum())))

    with open(args.dump, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "index", "label", "rel", "z"])
        for r in rows:
            w.writerow([r[0], r[1], r[2], "{:.1f}".format(r[3]), "{:.2f}".format(r[4])])

    cand = (z >= args.promote_z) & (rel >= args.min_rel) & ~hot
    if args.draw:
        os.makedirs(args.draw_dir, exist_ok=True)
        per = Counter(rows[j][0] for j in np.where(cand)[0])
        pick = [k for k, _ in per.most_common(args.draw)]
        for key in pick:
            img = read_bgr(os.path.join(args.data_root, key))
            big = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
            for j, r in enumerate(rows):
                if r[0] != key or not (cand[j] or hot[j]):
                    continue
                pts = (np.asarray(sub[key][r[1]]["points"], np.float32) * 2).round().astype(np.int32)
                cv2.polylines(big, [pts], True, (0, 0, 255) if cand[j] else (0, 255, 0), 1)
                if cand[j]:
                    x, y = pts.min(axis=0)
                    cv2.putText(big, "{:.0f}".format(r[4]), (int(x), int(y) - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)
            ok, buf = cv2.imencode(".png", np.hstack([cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST), big]))
            buf.tofile(os.path.join(args.draw_dir, os.path.basename(key).replace(".jpg", ".png")))
        print("畫了 {} 張（左：原圖，右：紅框＝候選 z ≥ {}、綠框＝目前熱斑）→ {}".format(len(pick), args.promote_z, args.draw_dir))

    if args.dry:
        print("（--dry：沒有寫提交檔）")
        return
    stats = Counter()
    for j in np.where(cand)[0]:
        key, i = rows[j][0], rows[j][1]
        o = sub[key][i]
        o["label"] = "hotspot"
        o["reason"] = REASONS["hotspot_with_crack" if os.path.basename(key) in eo_crack else "hotspot_without_crack"]
        stats["改成熱斑"] += 1
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False)
    total = Counter(o["label"] for k, v in sub.items() if "/IR/" in k for o in v)
    print("z ≥ {}、rel ≥ {} → {}".format(args.promote_z, args.min_rel, dict(stats)))
    print("IR 結果：正常模組 {}、熱斑 {} → {}".format(total["solar_panel"], total["hotspot"], args.out))


if __name__ == "__main__":
    main()
