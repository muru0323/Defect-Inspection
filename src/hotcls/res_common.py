# -*- coding: utf-8 -*-
"""殘差分類器（res_train.py、res_apply.py）共用的部分：模組特徵和模型。

每片模組做成 3 個通道、48×32（高×寬，橫放的模組先轉成直放）：
    0  殘差：這片模組減掉「同張影像的典型模組」（逐點中位數），和 spot2.py 的做法相同
    1  模組本身（去掉亮度平面）
    2  局部對比：模組減掉自己的平滑版本
三個通道都除以「這張影像殘差的雜訊大小」（MAD），灰階和偽彩色的亮度尺度就能放在一起比。
訓練集全是灰階、測試要套在偽彩色上，這一步是為了讓兩者看起來一樣。
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spot2 import read_intensity, remove_plane  # noqa: E402,F401

CW, CH = 32, 48
CLIP = (-10.0, 40.0)
MIN_TEMPLATE = 6


def _resize(c, w, h):
    interp = cv2.INTER_AREA if c.shape[1] > w or c.shape[0] > h else cv2.INTER_LINEAR
    return cv2.resize(c, (w, h), interpolation=interp)


def image_features(inten, polys, degrade_long=None):
    """回傳 (features, spot2, ok)：
    features  float16 陣列 (N, 3, CH, CW)
    spot2     和 spot2.py 同定義的亮點分數（沒有正規化），驗證時當比較基準
    ok        這片模組有沒有成功切出來
    degrade_long：訓練時模擬遠拍，把模組長邊先縮到這麼多像素再放大回來。
    """
    n = len(polys)
    feats = np.zeros((n, 3, CH, CW), np.float16)
    spot = np.zeros(n, np.float32)
    ok = np.zeros(n, bool)
    if n == 0:
        return feats, spot, ok
    H, W = inten.shape
    crops = [None] * n
    for i, p in enumerate(polys):
        x, y, w, h = cv2.boundingRect(np.round(np.asarray(p, np.float32)).astype(np.int32))
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        c = inten[y0:y1, x0:x1]
        if c.shape[1] > c.shape[0]:
            c = c.T
        if degrade_long:
            s = degrade_long / max(c.shape)
            if s < 1:
                c = cv2.resize(c, (max(2, round(c.shape[1] * s)), max(3, round(c.shape[0] * s))),
                               interpolation=cv2.INTER_AREA)
        crops[i] = remove_plane(_resize(np.ascontiguousarray(c), CW, CH))
        ok[i] = True
    valid = [c for c in crops if c is not None]
    template = np.median(np.stack(valid), axis=0) if len(valid) >= MIN_TEMPLATE else None

    res = [None] * n
    for i, c in enumerate(crops):
        if c is None:
            continue
        res[i] = c - template if template is not None else c - cv2.GaussianBlur(c, (0, 0), 4)
    allr = np.concatenate([r.ravel() for r in res if r is not None]) if valid else np.zeros(1)
    scale = max(1.4826 * float(np.median(np.abs(allr - np.median(allr)))), 1.5)

    for i, c in enumerate(crops):
        if c is None:
            continue
        r = res[i]
        rs = cv2.GaussianBlur(r, (3, 3), 0)[1:-1, 1:-1]
        spot[i] = float(rs.max())
        local = c - cv2.GaussianBlur(c, (0, 0), 3)
        f = np.stack([r, c, local]) / scale
        feats[i] = np.clip(f, *CLIP).astype(np.float16)
    return feats, spot, ok


def build_model():
    import torch.nn as nn

    def block(cin, cout):
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    class ResCls(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Sequential(block(3, 32), nn.MaxPool2d(2), block(32, 64), nn.MaxPool2d(2), block(64, 128))
            self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(256, 1))

        def forward(self, x):
            import torch
            h = self.f(x)
            h = torch.cat([h.amax(dim=(2, 3)), h.mean(dim=(2, 3))], 1)  # 最大池化：模組裡任何一處有亮點就看得到
            return self.head(h).squeeze(1)

    return ResCls()


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort(kind="mergesort").argsort(kind="mergesort") + 1.0
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def pct_rank(v):
    v = np.asarray(v, float)
    return (v.argsort(kind="mergesort").argsort(kind="mergesort") + 0.5) / max(len(v), 1)
