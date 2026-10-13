# -*- coding: utf-8 -*-
"""本地評測：用訓練資料的標準答案，評估一份提交格式的預測檔。

輸出和排行榜相同的五個數字：
    F1_TIoU、F1_TEXT、TIoU_crack、TIoU_hotspot、TIoU_solar_panel

官方 evaluation kit 尚未公布，以下是依規則與公開文獻寫的近似版：
- 配對：同一張影像、同一類別，多邊形 IoU >= 0.5 視為配對成功（由 IoU 高到低一對一配對）。
- TIoU：參考場景文字偵測的 Tightness-aware IoU。配對成功的每一組，
    召回端得分 = IoU × (GT 被覆蓋的比例)
    精確端得分 = IoU × (1 − 預測框蓋到「其他 GT」的比例)
  再分別除以 GT 數與預測數，得到 TIoU-Recall、TIoU-Precision，取調和平均為該類別分數。
  同時也輸出一般的 F1（配對成功即算 1 分），兩者差距代表多邊形「框得夠不夠貼」。
- F1_TIoU 的跨類別整合方式未知，同時輸出兩種：
    macro：三個類別分數的平均
    micro：所有類別合併計算
  有了第一次正式提交後，對照排行榜即可判斷官方用哪一種。
- F1_TEXT：只對配對成功的異常（crack、hotspot）計算 BERTScore F1。
    precision 端除以預測的異常數、recall 端除以 GT 的異常數，再取調和平均；
    也輸出「配對成功者的平均分數」供參考。reason 空白的配對記 0 分。

用法（在專案根目錄執行）：
    python src/eval/evaluate.py --pred outputs/pred.json
    python src/eval/evaluate.py --pred outputs/pred.json --split splits/split_v1.json
    python src/eval/evaluate.py --pred outputs/pred.json --no-text

需要套件：shapely（必要）、bert-score（算文字分數時需要）
    pip install shapely bert-score
"""
import argparse
import json
import os
import sys
from collections import defaultdict

try:
    from shapely.geometry import Polygon, box
except ImportError:
    sys.exit("需要 shapely：pip install shapely")

CLASSES = ("solar_panel", "crack", "hotspot")
ANOMALY = ("crack", "hotspot")
MODALITIES = ("EO", "IR")
IOU_THR = 0.5
W_LOC, W_TEXT = 0.7, 0.3


# ---------------------------------------------------------------- 幾何
def to_poly(points):
    pts = [(float(x), float(y)) for x, y in points]
    if len(pts) == 2:  # 官方：兩點視為對角矩形
        (x1, y1), (x2, y2) = pts
        return box(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
    if len(pts) < 3:
        return None
    p = Polygon(pts)
    if not p.is_valid:
        p = p.buffer(0)
    return p if (not p.is_empty and p.area > 0) else None


def bbox_overlap(a, b):
    ax1, ay1, ax2, ay2 = a.bounds
    bx1, by1, bx2, by2 = b.bounds
    return ax1 < bx2 and bx1 < ax2 and ay1 < by2 and by1 < ay2


# ---------------------------------------------------------------- 讀檔
def load_split(path):
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if isinstance(d, dict):
            for k in ("val", "valid", "validation"):
                if k in d:
                    return set(d[k])
            sys.exit("{} 裡找不到 val 清單".format(path))
        return set(d)
    with open(path, encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def scene_of(key):
    return os.path.splitext(os.path.basename(key))[0]


def modality_of(key):
    parts = key.replace("\\", "/").split("/")
    for m in MODALITIES:
        if m in parts:
            return m
    return "?"


def load_gt(data_root, scenes=None):
    gt = {}
    for mod in MODALITIES:
        label_dir = os.path.join(data_root, "train", mod, "label")
        for fn in sorted(os.listdir(label_dir)):
            if not fn.endswith(".json"):
                continue
            scene = os.path.splitext(fn)[0]
            if scenes is not None and scene not in scenes:
                continue
            with open(os.path.join(label_dir, fn), encoding="utf-8") as f:
                d = json.load(f)
            objs = []
            for s in d.get("shapes") or []:
                p = to_poly(s.get("points") or [])
                if p is None:
                    continue
                objs.append({"label": s.get("label"), "poly": p, "reason": s.get("reason") or ""})
            gt["train/{}/image/{}.jpg".format(mod, scene)] = objs
    return gt


def load_pred(path, keys):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        sys.exit("預測檔最外層必須是物件（以影像路徑為 key）")
    pred = {}
    bad = 0
    for k in keys:
        objs = []
        for o in data.get(k, []):
            p = to_poly(o.get("points") or [])
            if p is None:
                bad += 1
                continue
            objs.append({"label": o.get("label"), "poly": p,
                         "reason": o.get("reason") if isinstance(o.get("reason"), str) else ""})
        pred[k] = objs
    extra = [k for k in data if k not in keys]
    return pred, bad, extra


# ---------------------------------------------------------------- 配對
def match_image(gts, preds):
    """回傳 {class: [(gi, pi, iou, tiou_r, tiou_p), ...]}，以及每類的 GT 數與預測數。"""
    out = {}
    for c in CLASSES:
        G = [(i, g) for i, g in enumerate(gts) if g["label"] == c]
        P = [(j, p) for j, p in enumerate(preds) if p["label"] == c]
        cand = []
        for gi, g in G:
            for pj, p in P:
                if not bbox_overlap(g["poly"], p["poly"]):
                    continue
                inter = g["poly"].intersection(p["poly"]).area
                if inter <= 0:
                    continue
                union = g["poly"].area + p["poly"].area - inter
                iou = inter / union
                if iou >= IOU_THR:
                    cand.append((iou, gi, pj, inter))
        cand.sort(reverse=True)
        used_g, used_p, pairs = set(), set(), []
        for iou, gi, pj, inter in cand:
            if gi in used_g or pj in used_p:
                continue
            used_g.add(gi)
            used_p.add(pj)
            gpoly, ppoly = gts[gi]["poly"], preds[pj]["poly"]
            tiou_r = iou * (inter / gpoly.area)
            other = 0.0
            outside = ppoly.difference(gpoly)  # 預測框超出自己 GT 的部分
            if not outside.is_empty:
                for k, g2 in enumerate(gts):  # 其中蓋到其他 GT 的面積（任何類別）
                    if k != gi and bbox_overlap(g2["poly"], outside):
                        other += g2["poly"].intersection(outside).area
            tiou_p = iou * max(0.0, 1.0 - other / ppoly.area)
            pairs.append((gi, pj, iou, tiou_r, tiou_p))
        out[c] = (pairs, len(G), len(P))
    return out


def prf(tp_r, tp_p, n_g, n_p):
    r = tp_r / n_g if n_g else (1.0 if n_p == 0 else 0.0)
    p = tp_p / n_p if n_p else (1.0 if n_g == 0 else 0.0)
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f


# ---------------------------------------------------------------- 文字
def bertscore_f1(cands, refs, model, batch_size):
    from bert_score import score  # 延遲載入，沒裝也能只算定位
    kw = {"lang": "zh", "verbose": False, "batch_size": batch_size}
    if model:
        kw["model_type"] = model
    _, _, f = score(cands, refs, **kw)
    return [float(x) for x in f]


# ---------------------------------------------------------------- 主程式
def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="提交格式的預測檔（key 為 train/EO/image/xxx.jpg）")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--split", help="切分檔；給了就只評 val 清單裡的場景")
    ap.add_argument("--no-text", action="store_true", help="不算文字分數（不需要 bert-score）")
    ap.add_argument("--bert-model", default=None, help="BERTScore 模型，預設為 lang=zh 的 bert-base-chinese")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", help="把結果另存成 JSON")
    args = ap.parse_args()

    scenes = load_split(args.split) if args.split else None
    gt = load_gt(args.data_root, scenes)
    pred, bad, extra = load_pred(args.pred, set(gt))
    if not gt:
        sys.exit("沒有讀到任何標準答案，請確認 --data-root 與 --split")

    # 累計：(模態 or ALL, 類別) -> [tiou_r 合計, tiou_p 合計, 配對數, GT 數, 預測數]
    acc = defaultdict(lambda: [0.0, 0.0, 0, 0, 0])
    text_pairs = []  # (pred reason, gt reason)
    n_anom_pred = n_anom_gt = 0
    for key in gt:
        mod = modality_of(key)
        res = match_image(gt[key], pred.get(key, []))
        for c, (pairs, ng, np_) in res.items():
            for scope in (mod, "ALL"):
                a = acc[(scope, c)]
                a[0] += sum(x[3] for x in pairs)
                a[1] += sum(x[4] for x in pairs)
                a[2] += len(pairs)
                a[3] += ng
                a[4] += np_
            if c in ANOMALY:
                n_anom_gt += ng
                n_anom_pred += np_
                for gi, pj, *_ in pairs:
                    text_pairs.append((pred[key][pj]["reason"], gt[key][gi]["reason"]))

    def class_scores(scope):
        rows = {}
        for c in CLASSES:
            tr, tp, m, ng, np_ = acc[(scope, c)]
            p_t, r_t, f_t = prf(tr, tp, ng, np_)
            p_s, r_s, f_s = prf(m, m, ng, np_)
            rows[c] = {"gt": ng, "pred": np_, "matched": m,
                       "tiou_p": p_t, "tiou_r": r_t, "tiou_f1": f_t,
                       "p": p_s, "r": r_s, "f1": f_s}
        return rows

    def micro(scope):
        tr = sum(acc[(scope, c)][0] for c in CLASSES)
        tp = sum(acc[(scope, c)][1] for c in CLASSES)
        ng = sum(acc[(scope, c)][3] for c in CLASSES)
        np_ = sum(acc[(scope, c)][4] for c in CLASSES)
        return prf(tr, tp, ng, np_)[2]

    allc = class_scores("ALL")
    f1_macro = sum(allc[c]["tiou_f1"] for c in CLASSES) / len(CLASSES)
    f1_micro = micro("ALL")

    # 文字
    text = None
    if args.no_text:
        pass
    elif not text_pairs:
        text = {"pairs": 0, "mean_matched": 0.0, "f1": 0.0}
    else:
        nonempty = [(i, c, r) for i, (c, r) in enumerate(text_pairs) if c.strip()]
        scores = [0.0] * len(text_pairs)
        if nonempty:
            try:
                fs = bertscore_f1([c for _, c, _ in nonempty], [r for _, _, r in nonempty],
                                  args.bert_model, args.batch_size)
            except ImportError:
                sys.exit("算文字分數需要 bert-score：pip install bert-score（或加 --no-text 跳過）")
            for (i, _, _), f in zip(nonempty, fs):
                scores[i] = f
        s = sum(scores)
        p_t = s / n_anom_pred if n_anom_pred else 0.0
        r_t = s / n_anom_gt if n_anom_gt else 0.0
        f_t = 2 * p_t * r_t / (p_t + r_t) if (p_t + r_t) > 0 else 0.0
        text = {"pairs": len(text_pairs), "mean_matched": s / len(text_pairs), "f1": f_t}

    # ---------------- 輸出
    n_img = len(gt)
    print("=" * 66)
    print("本地評測  預測檔：{}".format(args.pred))
    print("影像 {} 張（{}）".format(n_img, "驗證集" if args.split else "全部訓練資料"))
    if bad:
        print("⚠ 有 {} 個預測多邊形無效（點數不足或面積為 0），已忽略".format(bad))
    if extra:
        print("提醒：預測檔中有 {} 個 key 不在本次評測範圍（例如 {}），已忽略".format(len(extra), extra[:2]))
    print("=" * 66)
    print("\n[排行榜對照]")
    for c in ("crack", "hotspot", "solar_panel"):
        print("  TIoU_{:<12} {:.4f}".format(c, allc[c]["tiou_f1"]))
    print("  F1_TIoU（macro，三類平均）  {:.4f}".format(f1_macro))
    print("  F1_TIoU（micro，合併計算）  {:.4f}".format(f1_micro))
    if text is not None:
        print("  F1_TEXT                    {:.4f}   （配對成功者平均 {:.4f}，共 {} 組）".format(
            text["f1"], text["mean_matched"], text["pairs"]))
        print("  總分估計（macro）          {:.4f}".format(W_LOC * f1_macro + W_TEXT * text["f1"]))
        print("  總分估計（micro）          {:.4f}".format(W_LOC * f1_micro + W_TEXT * text["f1"]))
    else:
        print("  F1_TEXT                    （未計算）")

    print("\n[各類別明細]  TIoU 版 P/R/F1 ｜ 一般 P/R/F1（IoU≥{}）｜ GT 數 / 預測數 / 配對數".format(IOU_THR))
    for scope in ("ALL",) + MODALITIES:
        rows = class_scores(scope)
        for c in CLASSES:
            r = rows[c]
            if r["gt"] == 0 and r["pred"] == 0:
                continue
            print("  {:<3} {:<11} {:.3f}/{:.3f}/{:.3f} ｜ {:.3f}/{:.3f}/{:.3f} ｜ {}/{}/{}".format(
                scope, c, r["tiou_p"], r["tiou_r"], r["tiou_f1"], r["p"], r["r"], r["f1"],
                r["gt"], r["pred"], r["matched"]))
    print("=" * 66)
    print("註：官方 evaluation kit 尚未公布，以上為近似值，用來比較不同版本的相對好壞。")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"pred": args.pred, "split": args.split, "images": n_img,
                       "F1_TIoU_macro": f1_macro, "F1_TIoU_micro": f1_micro,
                       "classes": allc, "text": text}, f, ensure_ascii=False, indent=1)
        print("結果已存到 {}".format(args.out))


if __name__ == "__main__":
    main()
