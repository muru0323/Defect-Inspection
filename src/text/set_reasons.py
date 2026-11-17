# -*- coding: utf-8 -*-
"""把提交檔裡所有 hotspot／crack 的根因換成 configs/reason_best.json 裡的句子。

依同場景（同檔名）另一個模態有沒有異常，選四種情況之一：
    crack_with_hotspot / crack_without_hotspot / hotspot_with_crack / hotspot_without_crack
只改 reason，框和類別都不動，所以不影響定位分數，也不影響配對。

用法（在專案根目錄執行，上傳前最後一步）：
    python src/text/set_reasons.py --sub outputs/submission_xxx.json --out outputs/submission_xxx_r.json
"""
import argparse
import json
import os
import sys
from collections import Counter


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--reasons", default=os.path.join("configs", "reason_best.json"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.reasons, encoding="utf-8") as f:
        reasons = json.load(f)
    need = {"crack_with_hotspot", "crack_without_hotspot", "hotspot_with_crack", "hotspot_without_crack"}
    if need - set(reasons):
        sys.exit("{} 缺少：{}".format(args.reasons, "、".join(sorted(need - set(reasons)))))
    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)

    eo_crack = {os.path.basename(k) for k, v in sub.items() if "/EO/" in k and any(o["label"] == "crack" for o in v)}
    ir_hot = {os.path.basename(k) for k, v in sub.items() if "/IR/" in k and any(o["label"] == "hotspot" for o in v)}

    cnt = Counter()
    for k, objs in sub.items():
        name = os.path.basename(k)
        for o in objs:
            if o["label"] == "crack":
                g = "crack_with_hotspot" if name in ir_hot else "crack_without_hotspot"
            elif o["label"] == "hotspot":
                g = "hotspot_with_crack" if name in eo_crack else "hotspot_without_crack"
            else:
                continue
            o["reason"] = reasons[g]
            cnt[g] += 1

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False, allow_nan=False)
    print("已更新根因：{}".format(dict(cnt)))
    print("→ {}".format(args.out))


if __name__ == "__main__":
    main()
