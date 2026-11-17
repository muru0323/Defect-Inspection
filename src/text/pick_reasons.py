# -*- coding: utf-8 -*-
"""用 BERTScore 挑根因句子，讓 F1_TEXT 盡量接近 1。

評分方式（evaluation kit 第 7 節）：
- 每個異常的標準答案屬於一個「成因類別」，每類有多個參考描述（不公開）。
- 單句分數 s = 我們的句子與該類「每個」參考描述的 BERTScore F1（rescale）取最高。
- 各類別平均 s 取調和平均得到 raw，F1_TEXT = (raw − 0.3) / 0.4，raw ≥ 0.7 就是 1。
  調和平均受最差的類別影響最大，所以要讓「每一類」都夠高。

我們看不到正式的參考描述，所以用訓練集的根因當替代，依內容分成五類：
    crack_with_hotspot     裂痕，同場景 IR 也有熱斑
    crack_without_hotspot  裂痕，同場景 IR 沒有熱斑
    hotspot_with_crack     熱斑，同場景 EO 有裂痕
    hotspot_internal       熱斑，EO 沒裂痕，內部隱裂／電性異常
    hotspot_diode          熱斑，EO 沒裂痕，根因提到旁路二極體／串列（不發電）

提交時我們只分得出「同場景有沒有另一種異常」四種情況，其中 hotspot_without_crack
會同時配到 internal 和 diode 兩類，所以這一格要挑「兩類都高」的句子。

候選句子 = 訓練集所有不重複的根因 +（可選）--extra 檔案裡自己寫的句子（一行一句）。

用法（在專案根目錄執行，第一次會下載 bert-base-chinese，約 400 MB）：
    pip install bert-score
    python src/text/pick_reasons.py
輸出 configs/reason_best.json，給 src/text/set_reasons.py 使用。
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

DIODE_WORDS = ("二極體", "串列", "串接", "不發電", "旁路")

CURRENT = {  # #22 用的句子，拿來比較
    "crack_with_hotspot": "模組板結構破裂，電流路徑的完整性受到破壞。",
    "crack_without_hotspot": "模組表層局部碎裂，損傷範圍有限。",
    "hotspot_with_crack": "初步研判模組板破裂造成電流傳導異常，局部電阻升高而過熱。",
    "hotspot_without_crack": "該區出現異常高溫，推測與電池片隱裂或電性異常導致的電阻上升有關。",
}

SLOTS = {  # 提交時的四種情況 → 會配到的成因類別
    "crack_with_hotspot": ["crack_with_hotspot"],
    "crack_without_hotspot": ["crack_without_hotspot"],
    "hotspot_with_crack": ["hotspot_with_crack"],
    "hotspot_without_crack": ["hotspot_internal", "hotspot_diode"],
}


def load_train_reasons(root):
    scenes = defaultdict(dict)  # stem -> {"EO": [...], "IR": [...]}
    for mod in ("EO", "IR"):
        for path in glob.glob(os.path.join(root, "train", mod, "label", "*.json")):
            stem = os.path.splitext(os.path.basename(path))[0]
            with open(path, encoding="utf-8") as f:
                ann = json.load(f)
            scenes[stem][mod] = [(s.get("label"), (s.get("reason") or "").strip()) for s in ann.get("shapes", [])]
    cats = defaultdict(list)
    for stem, d in scenes.items():
        eo_crack = any(l == "crack" for l, _ in d.get("EO", []))
        ir_hot = any(l == "hotspot" for l, _ in d.get("IR", []))
        for l, r in d.get("EO", []):
            if l == "crack" and r:
                cats["crack_with_hotspot" if ir_hot else "crack_without_hotspot"].append(r)
        for l, r in d.get("IR", []):
            if l == "hotspot" and r:
                if eo_crack:
                    cats["hotspot_with_crack"].append(r)
                elif any(w in r for w in DIODE_WORDS):
                    cats["hotspot_diode"].append(r)
                else:
                    cats["hotspot_internal"].append(r)
    return cats


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--extra", help="自己寫的候選句子，一行一句")
    ap.add_argument("--out", default=os.path.join("configs", "reason_best.json"))
    ap.add_argument("--top", type=int, default=5)
    args = ap.parse_args()

    cats = load_train_reasons(args.data_root)
    if not cats:
        sys.exit("找不到訓練集標註，請確認 data/train/EO/label 與 data/train/IR/label")
    print("訓練集根因分類（筆數／不重複句數）：")
    for k in ("crack_with_hotspot", "crack_without_hotspot", "hotspot_with_crack", "hotspot_internal", "hotspot_diode"):
        uniq = sorted(set(cats.get(k, [])))
        print("  {:24s} {:4d} / {:3d}  例：{}".format(k, len(cats.get(k, [])), len(uniq), uniq[0][:40] if uniq else "（無）"))

    cands = sorted({r for v in cats.values() for r in v} | set(CURRENT.values()))
    if args.extra:
        with open(args.extra, encoding="utf-8") as f:
            cands += [ln.strip() for ln in f if ln.strip()]
        cands = sorted(set(cands))
    print("\n候選句子 {} 句，開始計算 BERTScore（設定同官方：bert-base-chinese、第 8 層、rescale）...".format(len(cands)))

    from bert_score import BERTScorer
    scorer = BERTScorer(model_type="bert-base-chinese", num_layers=8, lang="zh", rescale_with_baseline=True)

    score = {}  # (category) -> list of s per candidate
    for k, refs in cats.items():
        refs = sorted(set(refs))
        _, _, F = scorer.score(cands, [refs] * len(cands))
        score[k] = [float(x) for x in F]
        print("  {} 完成".format(k))

    best = {}
    print()
    for slot, ks in SLOTS.items():
        ks = [k for k in ks if k in score]
        ranked = sorted(range(len(cands)), key=lambda i: -min(score[k][i] for k in ks))
        print("[{}] 要兼顧：{}".format(slot, "、".join(ks)))
        for i in ranked[:args.top]:
            print("  最低 {:.3f}  （{}）  {}".format(
                min(score[k][i] for k in ks), "、".join("{:.3f}".format(score[k][i]) for k in ks), cands[i]))
        best[slot] = cands[ranked[0]]

    # 穩健版：同一個類別（裂痕／熱斑）只用一句，不管同場景有沒有另一種異常都用它。
    # 好處是我們判斷錯「同場景有沒有另一種異常」時，分數不會掉。
    groups = {"crack": ["crack_with_hotspot", "crack_without_hotspot"],
              "hotspot": ["hotspot_with_crack", "hotspot_internal", "hotspot_diode"]}
    robust = {}
    for lab, ks in groups.items():
        ks = [k for k in ks if k in score]
        ranked = sorted(range(len(cands)), key=lambda i: -min(score[k][i] for k in ks))
        print("\n[穩健版 {}] 一句兼顧：{}".format(lab, "、".join(ks)))
        for i in ranked[:args.top]:
            print("  最低 {:.3f}  （{}）  {}".format(
                min(score[k][i] for k in ks), "、".join("{:.3f}".format(score[k][i]) for k in ks), cands[i]))
        robust[lab] = ranked[0]

    def hm(vals):
        return len(vals) / sum(1 / v for v in vals) if all(v > 0 for v in vals) else 0.0

    def f1(raw):
        return min(max((raw - 0.3) / 0.4, 0), 1)

    idx = {s: cands.index(t) for s, t in best.items()}
    spec = [score["crack_with_hotspot"][idx["crack_with_hotspot"]], score["crack_without_hotspot"][idx["crack_without_hotspot"]],
            score["hotspot_with_crack"][idx["hotspot_with_crack"]], score["hotspot_internal"][idx["hotspot_without_crack"]],
            score["hotspot_diode"][idx["hotspot_without_crack"]]]
    rob = [score["crack_with_hotspot"][robust["crack"]], score["crack_without_hotspot"][robust["crack"]],
           score["hotspot_with_crack"][robust["hotspot"]], score["hotspot_internal"][robust["hotspot"]],
           score["hotspot_diode"][robust["hotspot"]]]
    cur = {s: cands.index(t) for s, t in CURRENT.items()}
    now = [score["crack_with_hotspot"][cur["crack_with_hotspot"]], score["crack_without_hotspot"][cur["crack_without_hotspot"]],
           score["hotspot_with_crack"][cur["hotspot_with_crack"]], score["hotspot_internal"][cur["hotspot_without_crack"]],
           score["hotspot_diode"][cur["hotspot_without_crack"]]]
    print("\n估計（假設每一類都有配對、參考描述和訓練集相近）：")
    print("  目前（#22）：五類 s = {}，調和平均 {:.3f} → F1_TEXT 約 {:.2f}".format(
        "、".join("{:.2f}".format(v) for v in now), hm(now), f1(hm(now))))
    print("  分情況版：五類 s = {}，調和平均 {:.3f} → F1_TEXT 約 {:.2f}（前提：同場景有沒有另一種異常都判斷對）".format(
        "、".join("{:.2f}".format(v) for v in spec), hm(spec), f1(hm(spec))))
    print("  穩健版　：五類 s = {}，調和平均 {:.3f} → F1_TEXT 約 {:.2f}（判斷錯也不受影響）".format(
        "、".join("{:.2f}".format(v) for v in rob), hm(rob), f1(hm(rob))))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(best, f, ensure_ascii=False, indent=2)
    out_rob = os.path.splitext(args.out)[0] + "_robust.json"
    with open(out_rob, "w", encoding="utf-8") as f:
        json.dump({"crack_with_hotspot": cands[robust["crack"]], "crack_without_hotspot": cands[robust["crack"]],
                   "hotspot_with_crack": cands[robust["hotspot"]], "hotspot_without_crack": cands[robust["hotspot"]]},
                  f, ensure_ascii=False, indent=2)
    print("\n分情況版 → {}".format(args.out))
    print("穩健版　 → {}".format(out_rob))
    print("提醒：這裡用訓練集根因當參考描述，分數只能參考；s 達 0.7 以上的類別，F1_TEXT 才有機會是 1。")


if __name__ == "__main__":
    main()
