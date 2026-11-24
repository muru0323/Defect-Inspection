# -*- coding: utf-8 -*-
"""訓練殘差熱斑分類器（輸入見 res_common.py），並在依 group 切出的驗證集上和 spot2 比較。

和 11/13 的分類器 v1 不同的地方：
1. 輸入是「模組減掉同張影像的典型模組」的殘差（spot2 的做法），再用每張影像的雜訊大小正規化，
   灰階訓練、偽彩色套用時比較不會差太多。
2. 驗證集以 train_groups.csv 的 group 為單位切（v1 照編號切，近乎重複的影像同時出現在訓練和驗證）。
3. 驗證時同一批模組也算 spot2 分數，直接比較誰分得比較好，再決定要不要上傳。

訓練資料每張影像做好幾份：第 1 份原樣，其他份隨機縮小模組（模擬遠拍）、改變亮度曲線、加雜訊。
驗證集做兩份：原尺寸、模擬遠拍（測試集偽彩色都是遠拍，主要看這份）。

用法（在專案根目錄執行）：
    python src/hotcls/res_train.py
第一次會切圖並存成 outputs/rescls/data.npz（幾分鐘），之後重訓會直接讀；要重切加 --rebuild。
模型存在 outputs/rescls/rescls.pt，結果另存一份在 outputs/rescls/report.txt。
"""
import argparse
import csv
import glob
import itertools
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from res_common import CH, CW, auc, build_model, image_features, pct_rank, read_intensity  # noqa: E402


class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s)
        self.f.write(s + "\n")
        self.f.flush()


def load_labels(data_root):
    files = sorted(glob.glob(os.path.join(data_root, "train", "IR", "label", "*.json")))
    if not files:
        sys.exit("找不到 {}/train/IR/label/*.json".format(data_root))
    out = {}
    for path in files:
        stem = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8") as f:
            shapes = [s for s in json.load(f).get("shapes", []) if s.get("label") in ("hotspot", "solar_panel")]
        out[stem] = shapes
    return out


def choose_val_groups(groups, labels, given, log):
    frames, hots = {}, {}
    for stem, shapes in labels.items():
        g = groups.get(stem)
        if g is None:
            continue
        frames[g] = frames.get(g, 0) + 1
        hots[g] = hots.get(g, 0) + sum(s["label"] == "hotspot" for s in shapes)
    names = sorted(frames)
    F, Hh = sum(frames.values()), max(sum(hots.values()), 1)
    log("各 group 的影像數／熱斑數：" + "、".join("{} {}/{}".format(g, frames[g], hots[g]) for g in names))
    if given:
        val = [g.strip() for g in given.split(",") if g.strip()]
    else:
        best = None
        for k in range(1, len(names)):
            for sub in itertools.combinations(names, k):
                fs = sum(frames[g] for g in sub) / F
                hs = sum(hots[g] for g in sub) / Hh
                if fs > 0.35 or sum(hots[g] for g in sub) < 40:
                    continue
                cost = abs(fs - 0.2) + abs(hs - 0.2)
                if best is None or cost < best[0]:
                    best = (cost, sub)
        if best is None:
            sys.exit("找不到合適的驗證 group，請用 --val-groups 指定")
        val = list(best[1])
    fs = sum(frames.get(g, 0) for g in val) / F
    hs = sum(hots.get(g, 0) for g in val) / Hh
    log("驗證 group：{}（影像 {:.0%}、熱斑 {:.0%}）".format(",".join(val), fs, hs))
    return set(val)


def random_curve(inten, rng):
    x = np.clip(inten / 765.0, 0, 1)
    x = np.power(x, rng.uniform(0.6, 1.6))
    lo, hi = rng.uniform(0.0, 0.15), rng.uniform(0.85, 1.0)
    x = np.clip((x - lo) / max(hi - lo, 1e-3), 0, 1)
    if rng.random() < 0.3:
        x = x + rng.normal(0, rng.uniform(0.008, 0.03), x.shape)
    return (x * 765.0).astype(np.float32)


def build_data(args, labels, val_groups, groups, log):
    rng = np.random.default_rng(args.seed)
    img_dir = os.path.join(args.data_root, "train", "IR", "image")
    tr_x, tr_y = [], []
    va = {"full": ([], [], []), "far": ([], [], [])}  # x, y, spot2
    t0 = time.time()
    stems = sorted(labels)
    for n, stem in enumerate(stems, 1):
        shapes = labels[stem]
        if not shapes:
            continue
        y = np.array([s["label"] == "hotspot" for s in shapes])
        polys = [s["points"] for s in shapes]
        base = read_intensity(os.path.join(img_dir, stem + ".jpg"), False)
        if groups.get(stem) in val_groups:
            for name, L in (("full", None), ("far", 14 + (n * 7) % 35)):
                f, sp, ok = image_features(base, polys, L)
                va[name][0].append(f[ok])
                va[name][1].append(y[ok])
                va[name][2].append(sp[ok])
            continue
        for p in range(args.passes):
            if p == 0:
                inten, L = base, None
            else:
                inten = random_curve(base, rng)
                L = rng.uniform(14, 48) if rng.random() < 0.8 else None
            f, _, ok = image_features(inten, polys, L)
            hard = f[:, 0].astype(np.float32).max(axis=(1, 2)) > 6
            keep = ok & (y | hard | (rng.random(len(y)) < args.normal_keep))
            tr_x.append(f[keep])
            tr_y.append(y[keep])
        if n % 100 == 0:
            log("  已處理 {} / {} 張（{:.0f} 秒）".format(n, len(stems), time.time() - t0))
    data = {"tr_x": np.concatenate(tr_x), "tr_y": np.concatenate(tr_y)}
    for name, (x, yy, sp) in va.items():
        data["va_{}_x".format(name)] = np.concatenate(x)
        data["va_{}_y".format(name)] = np.concatenate(yy)
        data["va_{}_s".format(name)] = np.concatenate(sp)
    return data


def recall_at_fpr(pos, neg, fpr):
    t = np.quantile(neg, 1 - fpr)
    return float((np.asarray(pos) > t).mean())


def report(log, title, y, s):
    pos, neg = s[y], s[~y]
    log("  {:<12} AUC {:.3f}   召回率 @誤判1% {:5.1%}  @誤判3% {:5.1%}  @誤判5% {:5.1%}".format(
        title, auc(pos, neg), recall_at_fpr(pos, neg, 0.01), recall_at_fpr(pos, neg, 0.03), recall_at_fpr(pos, neg, 0.05)))


def predict(model, x, device, bs=1024):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            xb = torch.from_numpy(x[i:i + bs]).to(device).float()
            p = (torch.sigmoid(model(xb)) + torch.sigmoid(model(xb.flip(3)))) / 2  # 左右翻轉平均
            out.append(p.cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--groups", default=os.path.join("data", "SolarDefectDataset_supplement", "train_groups.csv"))
    ap.add_argument("--val-groups", help="手動指定驗證 group，例如 G02,G10（不給就自動挑約 20%%）")
    ap.add_argument("--out-dir", default=os.path.join("outputs", "rescls"))
    ap.add_argument("--rebuild", action="store_true", help="重新切圖（改了 res_common.py 或 --passes 之後要加）")
    ap.add_argument("--passes", type=int, default=5, help="每張訓練影像做幾份")
    ap.add_argument("--normal-keep", type=float, default=0.25, help="正常模組保留比例（明顯有亮點的一律保留）")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--pos-frac", type=float, default=0.25, help="每個 batch 裡熱斑的比例")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    os.makedirs(args.out_dir, exist_ok=True)
    log = Tee(os.path.join(args.out_dir, "report.txt"))
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log("裝置：{}".format(torch.cuda.get_device_name(0) if device == "cuda" else "CPU（會比較慢）"))

    cache = os.path.join(args.out_dir, "data.npz")
    if os.path.exists(cache) and not args.rebuild:
        z = np.load(cache, allow_pickle=True)
        data = {k: z[k] for k in z.files if k != "val_groups"}
        log("讀取已切好的資料 {}（驗證 group：{}）".format(cache, ",".join(z["val_groups"].tolist())))
        val_groups = list(z["val_groups"].tolist())
    else:
        if not os.path.exists(args.groups):
            sys.exit("找不到 {}（官方補充檔的 train_groups.csv），請用 --groups 指定".format(args.groups))
        with open(args.groups, encoding="utf-8-sig") as f:
            groups = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
        labels = load_labels(args.data_root)
        val_groups = choose_val_groups(groups, labels, args.val_groups, log)
        data = build_data(args, labels, val_groups, groups, log)
        np.savez(cache, val_groups=np.array(sorted(val_groups)), **data)
        log("已存 {}".format(cache))

    xtr, ytr = data["tr_x"], data["tr_y"]
    log("訓練樣本 {}（熱斑 {}）；驗證 原尺寸 {}（熱斑 {}）、模擬遠拍 {}（熱斑 {}）".format(
        len(ytr), int(ytr.sum()), len(data["va_full_y"]), int(data["va_full_y"].sum()),
        len(data["va_far_y"]), int(data["va_far_y"].sum())))

    log("\n比較基準 spot2（同一批驗證模組）：")
    for name in ("full", "far"):
        report(log, "原尺寸" if name == "full" else "模擬遠拍", data["va_{}_y".format(name)], data["va_{}_s".format(name)])

    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (len(ytr) // args.batch + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.15)
    lossf = torch.nn.BCEWithLogitsLoss()
    yt = torch.from_numpy(ytr.astype(np.float32))
    n_pos = max(int(ytr.sum()), 1)
    w = torch.where(yt > 0, args.pos_frac / n_pos, (1 - args.pos_frac) / max(len(ytr) - n_pos, 1)).double()
    g = torch.Generator().manual_seed(args.seed)

    best = (-1, None, None)
    log("\n開始訓練（每個 epoch 結束看一次驗證 AUC，用「模擬遠拍」為主挑最好的）")
    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        idx = torch.multinomial(w, len(ytr), replacement=True, generator=g)
        tot = 0.0
        for i in range(0, len(idx), args.batch):
            b = idx[i:i + args.batch].numpy()
            xb = torch.from_numpy(xtr[b]).to(device).float()
            yb = yt[b].to(device)
            m = len(b)
            fh = torch.rand(m, device=device) < 0.5
            xb = torch.where(fh[:, None, None, None], xb.flip(3), xb)
            fv = torch.rand(m, device=device) < 0.5
            xb = torch.where(fv[:, None, None, None], xb.flip(2), xb)
            xb = xb * torch.exp(torch.empty(m, 1, 1, 1, device=device).uniform_(-0.3, 0.3))
            xb = xb + 0.1 * torch.randn_like(xb)
            loss = lossf(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * m
        p_full = predict(model, data["va_full_x"], device)
        p_far = predict(model, data["va_far_x"], device)
        yf, yr = data["va_full_y"], data["va_far_y"]
        a_full, a_far = auc(p_full[yf], p_full[~yf]), auc(p_far[yr], p_far[~yr])
        score = 0.7 * a_far + 0.3 * a_full
        mark = ""
        if score > best[0]:
            best = (score, ep, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            mark = "  ← 目前最好"
        log("  epoch {:2d}  loss {:.4f}  驗證 AUC 原尺寸 {:.3f}、模擬遠拍 {:.3f}（{:.0f} 秒）{}".format(
            ep, tot / len(idx), a_full, a_far, time.time() - t0, mark))

    model.load_state_dict(best[2])
    path = os.path.join(args.out_dir, "rescls.pt")
    torch.save({"state": best[2], "cw": CW, "ch": CH, "epoch": best[1], "val_groups": sorted(val_groups)}, path)

    log("\n最終結果（第 {} 個 epoch 的模型）：".format(best[1]))
    for name, title in (("full", "原尺寸"), ("far", "模擬遠拍")):
        y, s = data["va_{}_y".format(name)], data["va_{}_s".format(name)]
        p = predict(model, data["va_{}_x".format(name)], device)
        log("[{}] 熱斑 {} 片、正常 {} 片".format(title, int(y.sum()), int((~y).sum())))
        report(log, "spot2", y, s)
        report(log, "分類器", y, p)
        report(log, "兩者平均", y, 0.5 * pct_rank(s) + 0.5 * pct_rank(p))
    log("\n→ 模型 {}".format(path))
    log("判斷方式：看「模擬遠拍」那組。分類器或兩者平均的 AUC 和召回率明顯比 spot2 高，才值得上傳。")


if __name__ == "__main__":
    main()
