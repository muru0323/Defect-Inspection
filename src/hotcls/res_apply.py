# -*- coding: utf-8 -*-
"""把殘差熱斑分類器（res_train.py 訓練的）套到提交檔上，取代流程裡 spot2.py 那一步。

輸入和 spot2.py 一樣是 outputs/submission_hotcls_color.json，只處理偽彩色影像。
每片模組算一個分數，然後：
- 正常模組裡分數最高的 --promote-n 片改成熱斑
- 原本的熱斑裡分數最低的 --demote-n 片改回正常
預設 617／699 片，和目前最佳 #43（spot2 promote 250／demote 200）改的片數完全一樣，
所以上傳後分數的差別只來自「挑哪幾片」，可以直接看出分類器有沒有比 spot2 準。

分數可以選：
- 只用分類器（預設）
- 和 spot2 平均：加 --spot2 outputs/spot2_p250_d200.csv --blend 0.5（兩者各自換成排名百分比再加權）

用法（在專案根目錄執行）：
    python src/hotcls/res_apply.py --sub outputs/submission_hotcls_color.json --out outputs/submission_res.json
接下來和原本流程一樣，接 add_hotspots.py --dedupe --only gray 和 diode_reasons.py。
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from res_common import build_model, image_features, pct_rank, read_intensity  # noqa: E402

REASONS = {
    "hotspot_without_crack": "該區出現異常高溫，推測與電池片隱裂或電性異常導致的電阻上升有關。",
    "hotspot_with_crack": "初步研判模組板破裂造成電流傳導異常，局部電阻升高而過熱。",
}


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.path.join("outputs", "rescls", "rescls.pt"))
    ap.add_argument("--promote-n", type=int, default=617, help="正常模組改成熱斑的片數（#43 是 617）")
    ap.add_argument("--demote-n", type=int, default=699, help="原本熱斑改回正常的片數（#43 是 699）")
    ap.add_argument("--spot2", help="spot2.py 的 --dump 檔，和分類器一起用")
    ap.add_argument("--blend", type=float, default=0.0, help="spot2 的權重：0 只用分類器、0.5 各半")
    ap.add_argument("--only", choices=("color", "gray"), default="color")
    ap.add_argument("--palette", default=os.path.join("outputs", "ir_palette.csv"))
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--dump", default=os.path.join("outputs", "rescls_scores.csv"))
    args = ap.parse_args()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.model, map_location=device)
    model = build_model().to(device)
    model.load_state_dict(ck["state"])
    model.eval()
    print("模型 {}（第 {} 個 epoch，驗證 group {}）".format(args.model, ck.get("epoch"), ",".join(ck.get("val_groups", []))))

    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    with open(args.palette, encoding="utf-8-sig") as f:
        kind = {r["file"]: r["type"] for r in csv.DictReader(f) if r["set"] == "test"}
    eo_crack = {os.path.basename(k) for k, v in sub.items() if "/EO/" in k and any(o["label"] == "crack" for o in v)}

    s2 = {}
    if args.blend > 0:
        if not args.spot2:
            sys.exit("--blend 需要 --spot2（spot2.py 的 --dump 檔）")
        with open(args.spot2, encoding="utf-8-sig") as f:
            s2 = {(r["key"], int(r["index"])): float(r["spot2"]) for r in csv.DictReader(f)}

    keys = [k for k in sub if "/IR/" in k and kind.get(os.path.basename(k)) == args.only]
    rows = []  # key, idx, label, p
    for n, key in enumerate(keys, 1):
        idx = [i for i, o in enumerate(sub[key]) if o["label"] in ("solar_panel", "hotspot")]
        if not idx:
            continue
        inten = read_intensity(os.path.join(args.data_root, key), args.only == "color")
        feats, _, ok = image_features(inten, [sub[key][i]["points"] for i in idx])
        with torch.no_grad():
            x = torch.from_numpy(feats).to(device).float()
            p = ((torch.sigmoid(model(x)) + torch.sigmoid(model(x.flip(3)))) / 2).cpu().numpy()
        p[~ok] = 0.0
        for i, pi in zip(idx, p):
            rows.append((key, i, sub[key][i]["label"], float(pi)))
        if n % 50 == 0:
            print("  已處理 {} / {} 張".format(n, len(keys)))

    prob = np.array([r[3] for r in rows])
    if args.blend > 0:
        missing = sum((r[0], r[1]) not in s2 for r in rows)
        if missing:
            sys.exit("spot2 檔裡找不到 {} 片模組，請確認 --spot2 和 --sub 是同一份輸入產生的".format(missing))
        sp = np.array([s2[(r[0], r[1])] for r in rows])
        score = args.blend * pct_rank(sp) + (1 - args.blend) * pct_rank(prob)
    else:
        sp = None
        score = prob

    was_hot = np.array([r[2] == "hotspot" for r in rows])
    print("\n偽彩色影像 {} 張、模組 {} 片（原本熱斑 {}）".format(len(keys), len(rows), int(was_hot.sum())))
    print("分類器機率中位數：原本的熱斑 {:.3f}、正常模組 {:.3f}".format(
        np.median(prob[was_hot]) if was_hot.any() else 0, np.median(prob[~was_hot])))
    for t in (0.3, 0.5, 0.7, 0.9):
        print("  機率 ≥ {:.1f}：{:5d} 片（每張約 {:.1f}）".format(t, int((prob >= t).sum()), (prob >= t).sum() / max(len(keys), 1)))

    norm_idx = np.where(~was_hot)[0]
    hot_idx = np.where(was_hot)[0]
    promote = norm_idx[np.argsort(-score[norm_idx], kind="mergesort")[:args.promote_n]]
    demote = hot_idx[np.argsort(score[hot_idx], kind="mergesort")[:args.demote_n]]

    if sp is not None or args.spot2:
        if sp is None:
            with open(args.spot2, encoding="utf-8-sig") as f:
                s2 = {(r["key"], int(r["index"])): float(r["spot2"]) for r in csv.DictReader(f)}
            sp = np.array([s2.get((r[0], r[1]), np.nan) for r in rows])
        print("和 #43（spot2 promote 250／demote 200）比：改成熱斑的 {} 片裡，spot2 也會改的 {} 片；改回正常的 {} 片裡，spot2 也會改的 {} 片".format(
            len(promote), int((sp[promote] >= 250).sum()), len(demote), int((sp[demote] < 200).sum())))

    stats = Counter()
    for j in promote:
        key, i = rows[j][0], rows[j][1]
        o = sub[key][i]
        o["label"] = "hotspot"
        o["reason"] = REASONS["hotspot_with_crack" if os.path.basename(key) in eo_crack else "hotspot_without_crack"]
        stats["改成熱斑"] += 1
    for j in demote:
        o = sub[rows[j][0]][rows[j][1]]
        o["label"] = "solar_panel"
        o.pop("reason", None)
        stats["改回正常"] += 1

    with open(args.dump, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "index", "label_before", "p_res", "score"])
        for r, s in zip(rows, score):
            w.writerow([r[0], r[1], r[2], "{:.4f}".format(r[3]), "{:.4f}".format(s)])
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False)
    total = Counter(o["label"] for k, v in sub.items() if "/IR/" in k for o in v)
    print("{}（spot2 權重 {}）".format(dict(stats), args.blend))
    print("IR 結果：正常模組 {}、熱斑 {} → {}".format(total["solar_panel"], total["hotspot"], args.out))


if __name__ == "__main__":
    main()
