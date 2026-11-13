# -*- coding: utf-8 -*-
"""熱斑分類器共用的工具：讀 IR 影像、切出單片模組、資料增強。

三支程式（make_crops.py、eval_hotcls.py、apply_hotcls.py）都用這裡的函式，
確保訓練和套用時切模組的方式完全一樣。
"""
import cv2
import numpy as np

CROP_SIZE = 128   # 切下來的模組統一縮放成 128×128
MARGIN = 0.15     # 模組外框往外多留 15%，讓模型看得到邊界


def read_ir_gray(path):
    """讀 IR 影像並轉成灰階。偽彩色影像用 OpenCV 的亮度公式轉換，和 predict_yolo.py --ir-gray 相同。"""
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)  # 支援中文路徑
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def square_crop(gray, points, margin=MARGIN):
    """以模組外框中心切出正方形（保留長寬比），超出影像的部分用邊緣像素補齊。
    回傳原始解析度的切圖，以及模組長邊的像素數。"""
    pts = np.asarray(points, dtype=np.float32)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    side_module = float(max(x1 - x0, y1 - y0))
    if side_module < 2:
        return None, side_module
    side = int(round(side_module * (1 + 2 * margin)))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left, top = int(round(cx - side / 2)), int(round(cy - side / 2))
    h, w = gray.shape
    pad = max(0, -left, -top, left + side - w, top + side - h)
    if pad:
        gray = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        left += pad
        top += pad
    crop = gray[top:top + side, left:left + side]
    return crop, side_module


def to_model_size(crop, size=CROP_SIZE):
    interp = cv2.INTER_AREA if crop.shape[0] > size else cv2.INTER_CUBIC
    return cv2.resize(crop, (size, size), interpolation=interp)


def simulate_small(crop, target_side, size=CROP_SIZE):
    """模擬遠拍：先把切圖縮到只剩 target_side 像素，再放大回來。"""
    s = max(4, int(target_side))
    if s >= crop.shape[0]:
        return to_model_size(crop, size)
    small = cv2.resize(crop, (s, s), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC)


def random_intensity(img, rng):
    """隨機改變亮度曲線，模擬不同色板轉灰階後的對比差異。熱點仍然是最亮的地方。"""
    x = img.astype(np.float32) / 255.0
    gamma = rng.uniform(0.6, 1.6)
    x = np.power(x, gamma)
    lo, hi = rng.uniform(0.0, 0.15), rng.uniform(0.85, 1.0)
    x = np.clip((x - lo) / max(hi - lo, 1e-3), 0, 1)
    return (x * 255).astype(np.uint8)


def augment(crop, side_module, rng, size=CROP_SIZE):
    """訓練用增強：兩個類別都用同一套，避免模型學到「有增強的就是熱斑」。"""
    if rng.random() < 0.7 and side_module > 10:
        # 測試集偽彩色遠拍的模組長邊大多只有十幾到幾十像素
        target = rng.uniform(8, min(side_module, 60))           # 模組長邊縮成幾個像素
        out = simulate_small(crop, target * crop.shape[0] / side_module, size)
    else:
        out = to_model_size(crop, size)
    if rng.random() < 0.8:
        out = random_intensity(out, rng)
    if rng.random() < 0.3:
        noise = rng.normal(0, rng.uniform(2, 8), out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    k = rng.integers(0, 4)  # 模組可能橫放或直放，隨機轉 90 度
    return np.ascontiguousarray(np.rot90(out, k))


def gray_to_bgr(img):
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def write_image(path, img):
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise IOError(path)
    buf.tofile(path)
