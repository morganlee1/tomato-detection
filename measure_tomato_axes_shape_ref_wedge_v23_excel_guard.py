#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# v23_excel_guard: 在 v22_tiltconfirm 基础上增加 Excel 同名文件提醒/覆盖保护。
# 一行版命令示例：
# python measure_tomato_axes_shape_ref_wedge_v23_excel_guard.py ^  --input "D:\cs\potato\test_images" ^  --output_dir "D:\cs\potato\test_out_v23" ^  --ref_cm 2 ^  --ref_color shape ^  --ref_shape wedge ^  --ref_position any ^  --ref_mode height ^  --axis_mode auto ^  --axis_estimator hybrid ^  --axis_length_method chord ^  --axis_angle_threshold 10 ^  --axis_centerline_min_r2 0.25 ^  --axis_centerline_min_shift 0.08 ^  --axis_centerline_width_ratio 0.30 ^  --axis_center_bias true ^  --axis_center_tolerance 0.94 ^  --neck_protect true ^  --pear_aspect_threshold 1.10 ^  --top_width_ratio 0.48 ^  --stem_margin_ratio 0.04 ^  --stem_open_ratio 0.060 ^  --stem_green_remove true ^  --stem_green_top_ratio 0.50 ^  --color_exclude_green true ^  --excel_if_exists ask ^  --debug

# 换行版命令示例：
# python measure_tomato_axes_shape_ref_wedge_v23_excel_guard.py ^
#   --input "D:\cs\potato\test_images" ^
#   --output_dir "D:\cs\potato\test_out_v23" ^
#   --ref_cm 2 ^
#   --ref_color shape ^
#   --ref_shape wedge ^
#   --ref_position any ^
#   --ref_mode height ^
#   --axis_mode auto ^
#   --axis_estimator hybrid ^
#   --axis_length_method chord ^
#   --axis_angle_threshold 10 ^
#   --axis_centerline_min_r2 0.25 ^
#   --axis_centerline_min_shift 0.08 ^
#   --axis_centerline_width_ratio 0.30 ^
#   --axis_center_bias true ^
#   --axis_center_tolerance 0.94 ^
#   --neck_protect true ^
#   --pear_aspect_threshold 1.10 ^
#   --top_width_ratio 0.48 ^
#   --stem_margin_ratio 0.04 ^
#   --stem_open_ratio 0.060 ^
#   --stem_green_remove true ^
#   --stem_green_top_ratio 0.50 ^
#   --color_exclude_green true ^
#   --excel_if_exists ask ^
#   --debug

import os
import cv2
import argparse
import numpy as np
import pandas as pd

# v16: projection-based axes + conservative orientation. Reduces line offset and wrong tilt for near-round fruits.


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def atomic_imwrite(path: str, img: np.ndarray):
    root, ext = os.path.splitext(path)
    tmp = root + '.__tmp__' + (ext if ext else '.png')
    ok = cv2.imwrite(tmp, img)
    if not ok:
        raise RuntimeError(f'图片保存失败: {path}')
    os.replace(tmp, path)


def collect_images(input_path: str):
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp', '.JPG', '.JPEG', '.PNG', '.BMP', '.TIF', '.TIFF', '.WEBP'}
    if os.path.isdir(input_path):
        files = []
        for name in sorted(os.listdir(input_path)):
            p = os.path.join(input_path, name)
            if os.path.isfile(p) and os.path.splitext(name)[1] in exts:
                files.append(p)
        return files
    return [input_path]


def resize_for_processing(bgr: np.ndarray, target_max_dim: int = 1800):
    h, w = bgr.shape[:2]
    scale = target_max_dim / float(max(h, w))
    if scale >= 1.0:
        return bgr.copy(), 1.0
    out = cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    return out, scale


def _build_reference_color_mask(bgr: np.ndarray, ref_color: str):
    """
    根据颜色生成参考比例尺候选掩模。

    说明：
    - white 保留旧版白块检测逻辑；
    - yellow / blue / red / pink 用 HSV 阈值检测彩色比例尺；
    - auto 会在 detect_reference_block() 中依次尝试；当 ref_shape=wedge 时会优先做纯形状检索；
    - shape 表示不限定颜色，只根据黑背景上的前景形状寻找楔形/五边形比例尺。
    """
    ref_color = str(ref_color).lower()
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    if ref_color == 'white':
        # 旧版白块逻辑。若图中有白色尼龙编号条，建议使用彩色比例尺，或配合 --ref_shape square 过滤长条标签。
        mask = (((v > 185) & (s < 55)) | (gray > 210)).astype(np.uint8) * 255
    elif ref_color == 'yellow':
        mask = ((h >= 15) & (h <= 45) & (s > 55) & (v > 65)).astype(np.uint8) * 255
    elif ref_color == 'blue':
        mask = ((h >= 85) & (h <= 135) & (s > 45) & (v > 45)).astype(np.uint8) * 255
    elif ref_color == 'red':
        mask = (((h <= 12) | (h >= 168)) & (s > 55) & (v > 45)).astype(np.uint8) * 255
    elif ref_color == 'pink':
        # 粉色/玫红色通常在 140~175 附近；下限放宽以适应不同光照。
        mask = ((h >= 135) & (h <= 178) & (s > 35) & (v > 55)).astype(np.uint8) * 255
    else:
        raise ValueError(f'不支持的 ref_color: {ref_color}，可选 auto / shape / white / yellow / blue / red / pink')

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def _build_reference_shape_mask(bgr: np.ndarray):
    """
    不依赖颜色的比例尺候选掩模。

    适用于黑色背景 + 彩色/白色实体比例尺。这里不会限定 hue，
    只要目标相对黑背景更亮或更有饱和度，就会进入候选。
    后续再用 wedge 五边形/楔形几何特征筛掉番茄和白色编号标签。
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    # 黑背景上的前景。比果实检测略严格一点，减少背景噪声。
    mask = (((gray > 28) & (v > 24)) | ((s > 38) & (v > 35))).astype(np.uint8) * 255

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    return mask


def _wedge_profile_features(comp: np.ndarray):
    """
    计算楔形比例尺的轴向宽度剖面特征。

    楔形/箭头形比例尺的典型特征：
    1) 整体是长条；
    2) 沿长轴方向，一端逐渐收窄到尖端，另一端保持较宽；
    3) 形状基本凸，轮廓顶点数接近 5。

    返回：tip_ratio 越小越像尖端；base_ratio 越大越像平底宽端。
    """
    ys, xs = np.where(comp > 0)
    if len(xs) < 20:
        return {
            'tip_ratio': 1.0,
            'base_ratio': 0.0,
            'profile_score': -5000.0,
        }

    pts = np.column_stack([xs.astype(np.float32), ys.astype(np.float32)])
    center = pts.mean(axis=0, keepdims=True)
    pts0 = pts - center
    cov = np.cov(pts0.T)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    u = vecs[:, order[0]].astype(np.float32)  # 长轴方向
    v = vecs[:, order[1]].astype(np.float32)  # 短轴方向
    t = pts0 @ u
    q = pts0 @ v

    t_min, t_max = float(t.min()), float(t.max())
    length = max(t_max - t_min, 1.0)
    bins = 12
    edges = np.linspace(t_min, t_max, bins + 1)
    widths = []
    counts = []
    for k in range(bins):
        if k == bins - 1:
            m = (t >= edges[k]) & (t <= edges[k + 1])
        else:
            m = (t >= edges[k]) & (t < edges[k + 1])
        counts.append(int(np.count_nonzero(m)))
        if np.count_nonzero(m) < 5:
            widths.append(0.0)
        else:
            qq = q[m]
            widths.append(float(np.percentile(qq, 97) - np.percentile(qq, 3)))

    widths = np.asarray(widths, dtype=np.float32)
    max_width = float(widths.max()) if widths.size else 0.0
    if max_width <= 1e-6:
        return {
            'tip_ratio': 1.0,
            'base_ratio': 0.0,
            'profile_score': -5000.0,
        }

    # 两端宽度，用前/后 2 个 bin 的中值增强抗噪性。
    end1 = float(np.median(widths[:2]))
    end2 = float(np.median(widths[-2:]))
    tip_width = min(end1, end2)
    base_width = max(end1, end2)
    tip_ratio = tip_width / max_width
    base_ratio = base_width / max_width

    # 如果两个端点都很窄，通常是椭圆/圆形果实；如果两个端点都很宽，通常是长方形标签。
    both_ends_narrow = (end1 / max_width < 0.55) and (end2 / max_width < 0.55)
    both_ends_wide = (end1 / max_width > 0.72) and (end2 / max_width > 0.72)

    profile_score = 0.0
    profile_score += 6200.0 * max(0.0, 0.62 - tip_ratio)       # 一端越尖越好
    profile_score += 3200.0 * min(base_ratio, 1.0)              # 另一端越宽越好
    profile_score -= 5000.0 if both_ends_narrow else 0.0
    profile_score -= 3600.0 if both_ends_wide else 0.0

    return {
        'tip_ratio': float(tip_ratio),
        'base_ratio': float(base_ratio),
        'profile_score': float(profile_score),
    }


def _reference_shape_ok(aspect: float, ref_shape: str):
    ref_shape = str(ref_shape).lower()
    if ref_shape == 'square':
        return aspect <= 1.65
    if ref_shape == 'rect':
        # 普通长方形/短尺，允许中等长宽比。
        return aspect <= 8.0
    if ref_shape == 'longrect':
        # 长条形比例尺/尼龙条/尺子，要求明显长条，避免把近圆形番茄误判成比例尺。
        return 2.0 <= aspect <= 14.0
    if ref_shape == 'wedge':
        # 楔形比例尺：矩形 + 三角形拼接，外接框可能不是严格长方形。
        # 这里允许中等到较长的长宽比，后续再用多边形顶点数和紧致度打分。
        return 1.80 <= aspect <= 14.0
    if ref_shape == 'any':
        return aspect <= 14.0
    raise ValueError(f'不支持的 ref_shape: {ref_shape}，可选 square / rect / longrect / wedge / any')


def _reference_position_ok(cx: float, cy: float, W: int, H: int, ref_position: str):
    """按位置限制比例尺候选，适合比例尺固定在右侧/右上角的拍摄流程。"""
    ref_position = str(ref_position).lower()
    if ref_position == 'any':
        return True
    if ref_position == 'right':
        return cx >= 0.60 * W
    if ref_position == 'left':
        return cx <= 0.40 * W
    if ref_position == 'top':
        return cy <= 0.45 * H
    if ref_position == 'bottom':
        return cy >= 0.55 * H
    if ref_position == 'right_top':
        return (cx >= 0.55 * W) and (cy <= 0.55 * H)
    if ref_position == 'right_bottom':
        return (cx >= 0.55 * W) and (cy >= 0.45 * H)
    raise ValueError(f'不支持的 ref_position: {ref_position}，可选 any / right / left / top / bottom / right_top / right_bottom')


def _score_reference_candidates(bgr: np.ndarray, mask: np.ndarray, ref_color: str, ref_shape: str, ref_position: str = 'any'):
    H, W = bgr.shape[:2]
    img_area = H * W
    num, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)

    min_area = max(300, int(0.00020 * img_area))
    max_area = int(0.10 * img_area)

    best = None
    best_score = -1e18

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area < min_area or area > max_area:
            continue

        aspect = max(w, h) / max(1, min(w, h))
        if not _reference_shape_ok(aspect, ref_shape):
            continue

        comp = (labels == i).astype(np.uint8)
        cnts, _ = cv2.findContours((comp * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        area_cnt = cv2.contourArea(cnt)
        if area_cnt < min_area:
            continue

        rect = cv2.minAreaRect(cnt)
        (_, _), (rw, rh), _ = rect
        rect_area = max(float(rw * rh), 1.0)
        rectangularity = float(area_cnt / rect_area)

        bbox_area = max(float(w * h), 1.0)
        extent = float(area / bbox_area)

        peri = max(cv2.arcLength(cnt, True), 1e-6)
        circularity = float(4 * np.pi * area_cnt / (peri * peri))
        hull = cv2.convexHull(cnt)
        hull_area = max(cv2.contourArea(hull), 1.0)
        convexity = float(area_cnt / hull_area)
        approx = cv2.approxPolyDP(cnt, 0.025 * peri, True)
        n_vertices = int(len(approx))

        wedge_feat = _wedge_profile_features(comp) if ref_shape == 'wedge' else {'profile_score': 0.0, 'tip_ratio': 1.0, 'base_ratio': 0.0}

        ys, xs = np.where(comp > 0)
        pix_hsv = hsv[ys, xs].astype(np.float32)
        # 参考块通常颜色均匀，HSV 标准差越小越好。
        hsv_std = float(np.mean(np.std(pix_hsv, axis=0))) if len(pix_hsv) else 999.0

        cx, cy = cents[i]
        if not _reference_position_ok(float(cx), float(cy), W, H, ref_position):
            continue

        # 纯形状检索时加一道硬约束，避免在没有楔形尺时把标签/果实误当作比例尺。
        if ref_shape == 'wedge' and ref_color == 'shape':
            if aspect < 1.80:
                continue
            if float(wedge_feat.get('tip_ratio', 1.0)) > 0.75:
                continue
            if float(wedge_feat.get('base_ratio', 0.0)) < 0.55:
                continue
            if circularity > 0.62:
                continue

        # 形状得分：square 偏好近正方；rect 允许长方形；longrect 明确偏好长条比例尺；
        # wedge 用于“矩形 + 三角形”拼接的楔形/近五边形比例尺，允许 rectangularity 低于纯矩形。
        if ref_shape == 'square':
            shape_score = -9000.0 * abs(1.0 - aspect)
        elif ref_shape == 'rect':
            shape_score = -900.0 * max(0.0, aspect - 6.0)
        elif ref_shape == 'longrect':
            shape_score = 2800.0 * min(aspect, 8.0) - 3500.0 * max(0.0, 2.0 - aspect) - 550.0 * max(0.0, aspect - 10.0)
        elif ref_shape == 'wedge':
            # 形状固定时，重点看：长条 + 一端尖一端宽 + 轮廓顶点数接近五边形。
            vertex_score = 5000.0 if 4 <= n_vertices <= 8 else -1000.0 * abs(n_vertices - 5)
            # 楔形一般比纯矩形少一块三角缺口，所以 rectangularity 通常低于 1；但因尖端比例不同，范围要放宽。
            wedge_fill_score = 2300.0 * (1.0 - min(abs(rectangularity - 0.84), 0.45))
            convex_score = 2600.0 * min(convexity, 1.0)
            shape_score = (
                2600.0 * min(aspect, 9.0)
                - 1700.0 * max(0.0, 1.8 - aspect)
                - 520.0 * max(0.0, aspect - 13.0)
                + vertex_score
                + wedge_fill_score
                + convex_score
                + float(wedge_feat.get('profile_score', 0.0))
            )
        else:
            shape_score = -250.0 * max(0.0, aspect - 10.0)

        # 红色比例尺容易和红果混淆；其他颜色也轻微惩罚近圆目标，降低把番茄当比例尺的概率。
        if ref_color == 'red':
            round_penalty = 5000.0 * circularity
        elif ref_color == 'shape':
            # 形状检索时强烈惩罚近圆目标，避免把番茄当比例尺。
            round_penalty = 5200.0 * circularity
        else:
            round_penalty = 1200.0 * circularity

        # 如果用户没有指定位置，纯形状检索不再默认偏好右侧/上方；否则按给定区域过滤即可。
        if ref_position == 'any' and ref_color == 'shape':
            position_score = 0.0
        else:
            position_score = 3000.0 * (cx / W) - 1000.0 * (cy / H)

        if ref_shape == 'wedge':
            rect_weight = 5200.0
            extent_weight = 1800.0
        else:
            rect_weight = 9500.0
            extent_weight = 3000.0

        score = (
            1.5 * float(area)
            + rect_weight * rectangularity
            + extent_weight * extent
            + shape_score
            + position_score
            - 80.0 * hsv_std
            - round_penalty
        )

        if score > best_score:
            best_score = score
            best = (i, x, y, w, h, area, rect, score)

    if best is None:
        return None

    i, x, y, w, h, area, rect, score = best
    comp = (labels == i).astype(np.uint8) * 255
    (_, _), (rw, rh), _ = rect
    side_px = (float(rw) + float(rh)) / 2.0
    width_px = max(float(rw), float(rh))
    height_px = min(float(rw), float(rh))

    return {
        'bbox': (int(x), int(y), int(w), int(h)),
        'mask': comp,
        'side_px': float(side_px),
        'width_px': float(width_px),
        'height_px': float(height_px),
        'rect': rect,
        'ref_color_detected': str(ref_color),
        'score': float(score),
    }


def detect_reference_block(bgr: np.ndarray, ref_color: str = 'auto', ref_shape: str = 'square', ref_position: str = 'any'):
    """
    检测比例尺/参考块。

    推荐：
    - 编号标签固定为白色时，不建议再用白色比例尺；
    - 优先把比例尺做成 yellow / blue / pink；
    - 如果必须使用 red，由于番茄本身可能是红色，建议配合 --ref_shape square 或把比例尺放在固定角落。
    """
    ref_color = str(ref_color).lower()
    ref_shape = str(ref_shape).lower()
    ref_position = str(ref_position).lower()

    if ref_color == 'auto':
        # 对楔形/五边形比例尺，颜色可能变化，优先做纯形状检索。
        if ref_shape == 'wedge':
            mask = _build_reference_shape_mask(bgr)
            ref = _score_reference_candidates(bgr, mask, 'shape', ref_shape, ref_position)
            if ref is not None:
                return ref

        # 彩色比例尺优先；只有没有检测到彩色比例尺时，才回退到白色。
        trials = ['yellow', 'blue', 'pink', 'red']
        for color in trials:
            mask = _build_reference_color_mask(bgr, color)
            ref = _score_reference_candidates(bgr, mask, color, ref_shape, ref_position)
            if ref is not None:
                return ref
        mask = _build_reference_color_mask(bgr, 'white')
        ref = _score_reference_candidates(bgr, mask, 'white', ref_shape, ref_position)
        if ref is not None:
            return ref
        raise RuntimeError('未检测到参考比例尺。若比例尺为固定楔形，可使用 --ref_color shape --ref_shape wedge。')

    if ref_color == 'shape':
        if ref_shape != 'wedge':
            raise RuntimeError('--ref_color shape 目前建议与 --ref_shape wedge 配合使用。')
        mask = _build_reference_shape_mask(bgr)
        ref = _score_reference_candidates(bgr, mask, 'shape', ref_shape, ref_position)
        if ref is None:
            raise RuntimeError('未按楔形/五边形形状检测到参考比例尺。可尝试 --ref_position any，或检查比例尺是否被果实遮挡。')
        return ref

    mask = _build_reference_color_mask(bgr, ref_color)
    ref = _score_reference_candidates(bgr, mask, ref_color, ref_shape, ref_position)
    if ref is None:
        raise RuntimeError(f'未检测到 {ref_color} 参考比例尺。可尝试 --ref_color shape --ref_shape wedge，或放宽 --ref_position any。')
    return ref


def detect_white_reference_block(bgr: np.ndarray):
    """兼容旧函数名。"""
    return detect_reference_block(bgr, ref_color='white', ref_shape='square', ref_position='right_top')


def get_foreground_mask(bgr: np.ndarray, ref_bbox):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    # 黑背景上的所有前景：亮一点或者有一定饱和度
    mask = (((gray > 22) & (v > 20)) | ((s > 35) & (v > 25))).astype(np.uint8) * 255

    # 去掉参考白块
    x, y, w, h = ref_bbox
    pad = 8
    cv2.rectangle(mask, (max(0, x - pad), max(0, y - pad)), (min(mask.shape[1]-1, x + w + pad), min(mask.shape[0]-1, y + h + pad)), 0, -1)

    kernel1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel1, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel2, iterations=2)
    return mask


def find_tomato_candidates(bgr: np.ndarray, fg_mask: np.ndarray):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    H, W = bgr.shape[:2]
    img_area = H * W

    num, labels, stats, cents = cv2.connectedComponentsWithStats(fg_mask, 8)
    candidates = []

    min_area = max(250, int(0.0018 * img_area))
    max_area = int(0.12 * img_area)

    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area < min_area or area > max_area:
            continue

        aspect = max(w, h) / max(1, min(w, h))
        if aspect > 2.5:
            continue

        # 去掉右侧长标尺
        if x > 0.84 * W and h > 0.20 * H:
            continue

        comp = (labels == i).astype(np.uint8)
        ys, xs = np.where(comp > 0)
        pix = hsv[ys, xs]
        mean_s = float(pix[:, 1].mean()) if len(pix) else 0.0
        mean_v = float(pix[:, 2].mean()) if len(pix) else 0.0

        # 颜色组成：用于过滤白色编号标签/带蓝字纸条，同时保留红果、橙果、绿果。
        if len(pix):
            hh = pix[:, 0]
            ss = pix[:, 1]
            vv = pix[:, 2]
            white_like_ratio = float(np.mean((ss < 65) & (vv > 115)))
            blue_ink_ratio = float(np.mean((hh >= 85) & (hh <= 135) & (ss > 45) & (vv > 35)))
            red_like = (((hh <= 13) | (hh >= 168)) & (ss > 45) & (vv > 35))
            orange_yellow_like = ((hh >= 8) & (hh <= 48) & (ss > 35) & (vv > 40))
            green_like = ((hh >= 35) & (hh <= 100) & (ss > 18) & (vv > 35))
            fruit_like_ratio = float(np.mean(red_like | orange_yellow_like | green_like))
        else:
            white_like_ratio = 0.0
            blue_ink_ratio = 0.0
            fruit_like_ratio = 0.0

        # 去掉白色编号标签/纸条。旧版只看 mean_s，遇到蓝色手写字会漏掉；
        # 这里改为“白底比例高 + 果实颜色比例低/有蓝字”才剔除，避免误删浅绿色番茄。
        if (white_like_ratio > 0.42 and fruit_like_ratio < 0.22):
            continue
        if (white_like_ratio > 0.25 and blue_ink_ratio > 0.015 and fruit_like_ratio < 0.35):
            continue
        # v16 加强过滤：白纸标签通常是“白底 + 蓝字 + 长条/矩形”，果实颜色比例很低。
        # 浅绿色番茄虽然亮，但 green_like 比例会较高，因此不会被下面规则误删。
        if (white_like_ratio > 0.18 and aspect > 1.45 and fruit_like_ratio < 0.45):
            continue
        if (white_like_ratio > 0.15 and fruit_like_ratio < 0.12):
            continue
        if (blue_ink_ratio > 0.006 and fruit_like_ratio < 0.18):
            continue
        if mean_s < 25 and mean_v > 95:
            continue

        cnts, _ = cv2.findContours((comp * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        area_cnt = cv2.contourArea(cnt)
        hull = cv2.convexHull(cnt)
        hull_area = max(cv2.contourArea(hull), 1.0)
        solidity = area_cnt / hull_area
        peri = max(cv2.arcLength(cnt, True), 1e-6)
        circ = 4 * np.pi * area_cnt / (peri * peri)

        # 番茄主体通常比较饱满，这里放宽一些
        if solidity < 0.55 and mean_s < 55:
            continue
        if circ < 0.08 and aspect > 1.8:
            continue

        candidates.append({
            'bbox': (int(x), int(y), int(w), int(h)),
            'mask': comp.astype(np.uint8) * 255,
            'center': (float(cents[i][0]), float(cents[i][1])),
            'area': int(area),
        })

    if not candidates:
        raise RuntimeError('未检测到番茄。建议检查图片是否被明显缩小，或把 debug 图发给我。')
    return candidates


def clean_fruit_mask(comp_mask: np.ndarray, bbox, bgr: np.ndarray = None,
                     top_width_ratio: float = 0.55,
                     stem_margin_ratio: float = 0.03,
                     neck_protect: bool = True,
                     pear_aspect_threshold: float = 1.15,
                     stem_open_ratio: float = 0.055,
                     stem_green_remove: bool = True,
                     stem_green_top_ratio: float = 0.50):
    """
    清理番茄果实掩模，重点去掉顶部蒂部、叶片等非果实结构。

    v6 改动：
    1) 先利用颜色/亮度差异去掉顶部偏暗的叶片、蒂部；
    2) 再用“从果实最宽处向上回溯”的行宽剖面，定位果实肩部；
    3) 测量前裁掉肩部以上的窄小附属物，避免纵向线被叶片拉长。

    top_width_ratio 越大，顶部裁剪越强。常用 0.50~0.65；
    如果仍把叶片算进去，可在命令中加 --top_width_ratio 0.60 或 0.65。
    """
    x, y, w, h = bbox
    roi = comp_mask[y:y + h, x:x + w].copy()
    if roi.size == 0:
        return comp_mask

    roi = (roi > 0).astype(np.uint8) * 255

    def keep_largest_component(bin_roi: np.ndarray) -> np.ndarray:
        bin_roi = (bin_roi > 0).astype(np.uint8)
        num, labels, stats, _ = cv2.connectedComponentsWithStats(bin_roi, 8)
        if num <= 1:
            return bin_roi * 255
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return ((labels == largest).astype(np.uint8) * 255)

    use = roi.copy()
    fruit_like_roi = None  # 记录与果实主体颜色一致的区域，用来保护靠近蒂部的果实颈部
    green_stem_roi = None  # v21: 记录顶部绿色蒂叶区域，最后再次扣除，避免高度轴偏长
    pear_like = (h / max(1.0, float(w))) >= float(pear_aspect_threshold)

    # ---------- 1. 颜色/亮度先验：顶部叶片通常比果实主体更暗 ----------
    if bgr is not None:
        roi_bgr = bgr[y:y + h, x:x + w]
        if roi_bgr.shape[:2] == roi.shape[:2]:
            hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
            v = hsv[:, :, 2].astype(np.float32)

            yy = np.arange(h, dtype=np.int32)[:, None]
            fg = use > 0
            lower_zone = fg & (yy >= int(round(0.38 * h)))
            if np.count_nonzero(lower_zone) < 20:
                lower_zone = fg

            if np.count_nonzero(lower_zone) > 20:
                fruit_v_med = float(np.median(v[lower_zone]))
                fruit_s_med = float(np.median(hsv[:, :, 1][lower_zone]))
                fruit_h_med = float(np.median(hsv[:, :, 0][lower_zone]))

                # v20: 构建“果实主体同色区域”。黄色/红色/浅绿色果实靠近蒂部会自然变窄，
                # 旧版行宽裁剪容易把这部分当成蒂部删掉；这里用主体颜色把果实颈部保护下来。
                hh = hsv[:, :, 0].astype(np.float32)
                ss = hsv[:, :, 1].astype(np.float32)
                vv = hsv[:, :, 2].astype(np.float32)
                hue_diff = np.abs(hh - fruit_h_med)
                hue_diff = np.minimum(hue_diff, 180.0 - hue_diff)
                hue_th = 18.0 if fruit_s_med >= 45 else 26.0
                fruit_like_roi = (
                    fg
                    & (vv >= max(35.0, 0.45 * fruit_v_med))
                    & (ss >= max(10.0, 0.30 * fruit_s_med))
                    & (hue_diff <= hue_th)
                )
                # 对高亮黄色/浅色果实，S 有时偏低，额外允许亮度足够且色相接近的区域。
                fruit_like_roi = fruit_like_roi | (
                    fg
                    & (vv >= max(60.0, 0.62 * fruit_v_med))
                    & (hue_diff <= max(14.0, hue_th * 0.75))
                )

                # 阈值不要太高，避免误删果实顶部阴影；只用于顶部区域。
                v_th = max(35.0, min(185.0, fruit_v_med * 0.62))
                top_zone = yy < int(round(0.55 * h))
                dark_top = fg & top_zone & (v < v_th)

                # v21: 对黄色/红色等非绿色果实，顶部绿色高饱和区域大概率是蒂叶。
                # 这一步比单纯亮度阈值更可靠，可解决 v20 颈部保护过强后绿色高度轴偏长的问题。
                is_green_fruit = (35.0 <= fruit_h_med <= 95.0) and (fruit_s_med >= 35.0)
                green_top_zone = yy < int(round(float(stem_green_top_ratio) * h))
                green_hue = (hh >= 35.0) & (hh <= 95.0)
                green_stem_roi = (
                    fg
                    & green_top_zone
                    & green_hue
                    & (ss >= max(35.0, 0.45 * fruit_s_med))
                    & (vv >= 28.0)
                ) if (bool(stem_green_remove) and not is_green_fruit) else None

                color_roi = use.copy()
                color_roi[dark_top] = 0
                if green_stem_roi is not None and np.count_nonzero(green_stem_roi) >= max(6, int(0.006 * max(1, np.count_nonzero(fg)))):
                    color_roi[green_stem_roi] = 0

                k_color = max(3, int(round(min(w, h) * 0.018)))
                if k_color % 2 == 0:
                    k_color += 1
                kernel_color = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_color, k_color))
                color_roi = cv2.morphologyEx(color_roi, cv2.MORPH_OPEN, kernel_color, iterations=1)

                # v20: 梨形/长形果实的上端颈部是果实颜色时，不让颜色清理把它误删。
                if bool(neck_protect) and fruit_like_roi is not None:
                    protect_top = fruit_like_roi & (yy < int(round(0.55 * h)))
                    if np.count_nonzero(protect_top) >= max(8, int(0.012 * max(1, np.count_nonzero(fg)))):
                        color_roi[protect_top] = 255

                # 只要没有把主体破坏太严重，就采用颜色清理结果。
                if color_roi.sum() >= 0.25 * max(1, use.sum()):
                    use = color_roi

    # ---------- 2. 形态学开运算：断开细小蒂部/叶片连接 ----------
    # v20: 对梨形/长形果实，过大的开运算会把靠近蒂部的细颈切断，导致绿色高度轴偏短。
    # 因此在 pear_like 或开启 neck_protect 时使用更温和的核。
    open_ratio = float(stem_open_ratio) if (bool(neck_protect) or pear_like) else 0.075
    k = max(3 if (bool(neck_protect) or pear_like) else 5, int(round(min(w, h) * open_ratio)))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    opened = cv2.morphologyEx(use, cv2.MORPH_OPEN, kernel, iterations=1)
    if bool(neck_protect) and fruit_like_roi is not None:
        yy = np.arange(h, dtype=np.int32)[:, None]
        protect_top = fruit_like_roi & (yy < int(round(0.58 * h)))
        if np.count_nonzero(protect_top) >= max(8, int(0.010 * max(1, np.count_nonzero(use > 0)))):
            opened[protect_top] = 255
    if opened.sum() >= 0.30 * max(1, use.sum()):
        use = opened
    use = keep_largest_component(use)

    # ---------- 3. 行宽剖面裁剪：从最宽处向上回溯，找真正果实肩部 ----------
    binary = (use > 0).astype(np.uint8)
    row_count = binary.sum(axis=1).astype(np.float32)
    if row_count.max() > 0:
        smooth_k = max(5, int(round(h * 0.035)))
        if smooth_k % 2 == 0:
            smooth_k += 1
        smooth_k = min(smooth_k, h if h % 2 == 1 else max(1, h - 1))
        if smooth_k >= 3:
            filt = np.ones(smooth_k, dtype=np.float32) / float(smooth_k)
            row_smooth = np.convolve(row_count, filt, mode='same')
        else:
            row_smooth = row_count

        max_width = float(row_smooth.max())
        peak_y = int(np.argmax(row_smooth))
        # v21: 不再把 pear_like 的 top_width_ratio 强行压到 0.38。
        # v20 过度保护颈部时，顶部绿色蒂叶会残留，导致高度轴偏长。
        # 这里完全尊重命令行中的 top_width_ratio：数值越大，顶部裁剪越强。
        effective_top_width_ratio = float(top_width_ratio)
        width_th = max(8.0, effective_top_width_ratio * max_width)
        gap_len = max(3, int(round(h * 0.020)))

        # 从最宽行向上找“连续窄行”，该窄行以上多为蒂部/叶片，以下进入果实主体。
        top_body = 0
        for r in range(max(0, peak_y - gap_len), -1, -1):
            seg = row_smooth[r:r + gap_len]
            if len(seg) == gap_len and np.mean(seg < width_th) >= 0.80:
                top_body = r + gap_len
                break

        effective_stem_margin_ratio = float(stem_margin_ratio)
        if bool(neck_protect) and pear_like:
            effective_stem_margin_ratio = max(effective_stem_margin_ratio, 0.07)
        shoulder_margin = max(2, int(round(h * effective_stem_margin_ratio)))
        top_cut = max(0, int(top_body - shoulder_margin))

        # v20: 如果 top_cut 上方仍存在明显“果实主体同色”的连续区域，说明这是果实颈部，
        # 不是蒂部/叶片，应把裁剪线向上移动，避免绿色高度轴偏短。
        if bool(neck_protect) and fruit_like_roi is not None and top_cut > 0:
            fl = (fruit_like_roi > 0).astype(np.uint8)
            fl_row = fl.sum(axis=1).astype(np.float32)
            if fl_row.max() > 0:
                fl_th = max(2.0, 0.10 * float(fl_row.max()))
                valid = np.where(fl_row[:max(1, top_cut)] >= fl_th)[0]
                if len(valid) > 0:
                    fruit_top = int(valid[0])
                    # 只在保护范围合理时调整，避免把真正绿色叶片大面积并回果实。
                    if fruit_top < top_cut and (top_cut - fruit_top) <= int(round(0.35 * h)):
                        top_cut = max(0, fruit_top - max(1, int(round(0.015 * h))))

        # 裁剪过大时认为误判，避免把整个果实上半部分削掉。
        max_cut_ratio = 0.30 if (bool(neck_protect) and pear_like) else 0.45
        if top_cut > max(2, int(round(0.01 * h))) and top_cut < int(round(max_cut_ratio * h)):
            binary[:top_cut, :] = 0
            # 保护后的果实颜色颈部重新并回，主要解决梨形/长形果实靠近蒂部高度偏短。
            if bool(neck_protect) and fruit_like_roi is not None:
                binary[fruit_like_roi > 0] = 1
            # v21: 重新保护果实颈部后，再次扣除顶部绿色蒂叶，避免高度轴被蒂叶拉长。
            if green_stem_roi is not None:
                binary[green_stem_roi > 0] = 0
            use = keep_largest_component(binary * 255)

    # v21: 在最终闭运算前再次扣除顶部绿色蒂叶，防止闭运算把蒂叶重新连回果实。
    if green_stem_roi is not None:
        use[green_stem_roi > 0] = 0
        use = keep_largest_component(use)

    # ---------- 4. 轻微闭运算，填补果实边缘小缺口 ----------
    k2 = max(3, int(round(min(w, h) * 0.025)))
    if k2 % 2 == 0:
        k2 += 1
    kernel2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k2, k2))
    use = cv2.morphologyEx(use, cv2.MORPH_CLOSE, kernel2, iterations=1)
    if green_stem_roi is not None:
        use[green_stem_roi > 0] = 0
    use = keep_largest_component(use)

    out = np.zeros_like(comp_mask)
    out[y:y + h, x:x + w] = use
    return out


# def longest_horizontal_vertical(mask: np.ndarray):
#     ys, xs = np.where(mask > 0)
#     if len(xs) == 0:
#         raise RuntimeError('目标掩模为空。')
#     y_min, y_max = ys.min(), ys.max()
#     x_min, x_max = xs.min(), xs.max()

#     best_h_len = -1
#     best_h_line = None
#     for y in range(y_min, y_max + 1):
#         xs_row = np.where(mask[y, :] > 0)[0]
#         if len(xs_row) == 0:
#             continue
#         span = int(xs_row[-1] - xs_row[0] + 1)
#         if span > best_h_len:
#             best_h_len = span
#             best_h_line = (int(xs_row[0]), int(y), int(xs_row[-1]), int(y))

#     best_v_len = -1
#     best_v_line = None
#     for x in range(x_min, x_max + 1):
#         ys_col = np.where(mask[:, x] > 0)[0]
#         if len(ys_col) == 0:
#             continue
#         span = int(ys_col[-1] - ys_col[0] + 1)
#         if span > best_v_len:
#             best_v_len = span
#             best_v_line = (int(x), int(ys_col[0]), int(x), int(ys_col[-1]))

#     return best_h_len, best_v_len, best_h_line, best_v_line
def _longest_continuous_run(indices: np.ndarray):
    """返回一维索引中的最长连续段起止位置。"""
    if len(indices) == 0:
        return None
    best_start = int(indices[0])
    best_end = int(indices[0])
    start = int(indices[0])
    prev = int(indices[0])
    for v in indices[1:]:
        v = int(v)
        if v != prev + 1:
            if prev - start > best_end - best_start:
                best_start, best_end = start, prev
            start = v
        prev = v
    if prev - start > best_end - best_start:
        best_start, best_end = start, prev
    return best_start, best_end


def _keep_largest_component_full(mask: np.ndarray) -> np.ndarray:
    """保留二值图最大连通域。"""
    bin_mask = (mask > 0).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, 8)
    if num <= 1:
        return bin_mask * 255
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return ((labels == largest).astype(np.uint8) * 255)


def _mask_centroid(mask: np.ndarray):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def _axis_estimation_core_mask(mask: np.ndarray) -> np.ndarray:
    """
    用于估计果实方向的主体核心掩模。

    v15 目的：
    - 第二行这类果实容易因为顶部蒂部/缺口/阴影导致 PCA 方向偏斜；
    - 这里用距离变换保留果实厚实主体，削弱细叶、蒂部和边缘锯齿对方向估计的影响。
    """
    m = (mask > 0).astype(np.uint8) * 255
    if np.count_nonzero(m) < 30:
        return m

    # 先轻微闭运算，补边缘小缺口。
    ys, xs = np.where(m > 0)
    h = int(ys.max() - ys.min() + 1)
    w = int(xs.max() - xs.min() + 1)
    k = max(3, int(round(min(w, h) * 0.025)))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m2 = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=1)
    m2 = _keep_largest_component_full(m2)

    dist = cv2.distanceTransform((m2 > 0).astype(np.uint8), cv2.DIST_L2, 3)
    max_dist = float(dist.max())
    if max_dist <= 1.0:
        return m2

    # 只保留较厚的果实核心。阈值不要过高，否则小果实会被削得太小。
    th = max(2.0, 0.10 * max_dist)
    core = ((dist >= th).astype(np.uint8) * 255)
    core = cv2.morphologyEx(core, cv2.MORPH_CLOSE, kernel, iterations=1)
    core = _keep_largest_component_full(core)

    # 如果核心面积太小，退回轻微闭运算后的主体。
    if np.count_nonzero(core) < max(30, int(0.25 * np.count_nonzero(m2))):
        return m2
    return core


def _collect_best_runs_along_rows(mask: np.ndarray, y_min: int, y_max: int):
    runs = []
    max_len = -1
    for y in range(y_min, y_max + 1):
        xs_row = np.where(mask[y, :] > 0)[0]
        run = _longest_continuous_run(xs_row)
        if run is None:
            continue
        x1, x2 = run
        span = int(x2 - x1 + 1)
        max_len = max(max_len, span)
        runs.append((span, int(x1), int(y), int(x2), int(y)))
    return runs, max_len


def _collect_best_runs_along_cols(mask: np.ndarray, x_min: int, x_max: int):
    runs = []
    max_len = -1
    for x in range(x_min, x_max + 1):
        ys_col = np.where(mask[:, x] > 0)[0]
        run = _longest_continuous_run(ys_col)
        if run is None:
            continue
        y1, y2 = run
        span = int(y2 - y1 + 1)
        max_len = max(max_len, span)
        runs.append((span, int(x), int(y1), int(x), int(y2)))
    return runs, max_len


def _choose_run_with_center_bias(runs, max_len: int, center_xy, center_tolerance: float, line_kind: str):
    """
    在“接近最长”的候选线中，选择最靠近果实中心的一条。

    v14 直接取绝对最长行/列。若果实边缘有小凸起、缺口或旋转锯齿，最长线可能落到偏上/偏下位置，
    标注看起来像“位置偏移”。v15 改为：长度达到最长值一定比例的线都视为有效候选，优先选靠近中心的线。
    """
    if not runs:
        return -1, None
    if center_xy is None:
        best = max(runs, key=lambda t: t[0])
        return int(best[0]), tuple(int(v) for v in best[1:])

    cx, cy = center_xy
    tol = float(np.clip(center_tolerance, 0.50, 1.00))
    min_allowed = max(1, int(np.floor(float(max_len) * tol)))
    candidates = [r for r in runs if r[0] >= min_allowed]
    if not candidates:
        candidates = runs

    def score_row(r):
        span, x1, y1, x2, y2 = r
        mid_x = 0.5 * (x1 + x2)
        # 以接近中心为主，长度为辅。这样尺寸基本保持最长，但线不会跑到边缘。
        return (abs(y1 - cy), 0.08 * abs(mid_x - cx), -span)

    def score_col(r):
        span, x1, y1, x2, y2 = r
        mid_y = 0.5 * (y1 + y2)
        return (abs(x1 - cx), 0.08 * abs(mid_y - cy), -span)

    best = min(candidates, key=score_row if line_kind == 'row' else score_col)
    return int(best[0]), tuple(int(v) for v in best[1:])


def longest_horizontal_vertical(mask: np.ndarray,
                                prefer_center: bool = True,
                                center_tolerance: float = 0.96,
                                center_xy=None):
    """
    横轴、纵轴均统计最长连续果实主体段。

    v15 改动：
    - 不再简单选择“绝对最长”的那一行/列；
    - 在长度达到最长值 center_tolerance 比例的候选中，选择最靠近果实中心的线；
    - 这样第二行这类果实的标注线不会因为局部凸起/缺口/旋转锯齿而明显偏移。
    """
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        raise RuntimeError('目标掩模为空。')

    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())

    if center_xy is None:
        center_xy = _mask_centroid(mask)

    row_runs, max_h_len = _collect_best_runs_along_rows(mask, y_min, y_max)
    col_runs, max_v_len = _collect_best_runs_along_cols(mask, x_min, x_max)

    if prefer_center:
        best_h_len, best_h_line = _choose_run_with_center_bias(row_runs, max_h_len, center_xy, center_tolerance, 'row')
        best_v_len, best_v_line = _choose_run_with_center_bias(col_runs, max_v_len, center_xy, center_tolerance, 'col')
    else:
        best_h = max(row_runs, key=lambda t: t[0]) if row_runs else None
        best_v = max(col_runs, key=lambda t: t[0]) if col_runs else None
        best_h_len = -1 if best_h is None else int(best_h[0])
        best_v_len = -1 if best_v is None else int(best_v[0])
        best_h_line = None if best_h is None else tuple(int(v) for v in best_h[1:])
        best_v_line = None if best_v is None else tuple(int(v) for v in best_v[1:])

    if best_h_line is None or best_v_line is None:
        raise RuntimeError('目标掩模为空或无法形成连续测量段。')

    return best_h_len, best_v_len, best_h_line, best_v_line



def _normalize_angle_pm90(angle_deg: float) -> float:
    """把角度归一化到 [-90, 90) 区间，便于表示相对竖直方向的倾斜。"""
    a = float(angle_deg)
    while a < -90.0:
        a += 180.0
    while a >= 90.0:
        a -= 180.0
    return a


def estimate_fruit_vertical_axis(mask: np.ndarray):
    """
    估计果实自身的“竖直方向”。

    v15 改动：先提取果实主体核心掩模，再做 PCA，削弱蒂部、叶片、边缘缺口对方向估计的影响。
    对接近圆形的果实，方向本身不稳定，因此仍返回 confidence / elongation 供 auto 模式回退。
    """
    core = _axis_estimation_core_mask(mask)
    ys, xs = np.where(core > 0)
    if len(xs) < 20:
        ys, xs = np.where(mask > 0)
    if len(xs) < 20:
        return {
            'theta_deg': 90.0,
            'tilt_deg': 0.0,
            'axis_confidence': 0.0,
            'axis_elongation': 1.0,
            'axis_core_area_ratio': 0.0,
        }

    pts = np.column_stack([xs.astype(np.float32), ys.astype(np.float32)])
    pts = pts - pts.mean(axis=0, keepdims=True)
    cov = np.cov(pts, rowvar=False)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals = vals[order].astype(np.float64)
    vecs = vecs[:, order].astype(np.float64)

    best_theta = 90.0
    best_tilt_abs = 1e18
    for k in range(2):
        v = vecs[:, k]
        n = max(float(np.linalg.norm(v)), 1e-8)
        v = v / n
        if v[1] < 0:
            v = -v
        theta = float(np.degrees(np.arctan2(v[1], v[0])))
        tilt = _normalize_angle_pm90(theta - 90.0)
        if abs(tilt) < best_tilt_abs:
            best_tilt_abs = abs(tilt)
            best_theta = theta

    l0 = max(float(vals[0]), 1e-8)
    l1 = max(float(vals[1]), 1e-8)
    confidence = float((l0 - l1) / max(l0 + l1, 1e-8))
    elongation = float(np.sqrt(l0 / l1))
    tilt = _normalize_angle_pm90(best_theta - 90.0)
    core_ratio = float(np.count_nonzero(core) / max(1, np.count_nonzero(mask)))

    return {
        'theta_deg': float(best_theta),
        'tilt_deg': float(tilt),
        'axis_confidence': confidence,
        'axis_elongation': elongation,
        'axis_core_area_ratio': core_ratio,
    }



def estimate_fruit_vertical_axis_centerline(mask: np.ndarray,
                                           width_ratio: float = 0.30,
                                           top_ignore: float = 0.10,
                                           bottom_ignore: float = 0.06):
    """
    v22：基于果实主体“行中心线”的倾斜估计。

    目的：
    - PCA 对接近圆形果实容易被局部阴影、边缘缺口、蒂部残留带偏；
    - 行中心线只看果实主体从上到下的中心漂移，只有中心线确实连续偏移时才认为果实倾斜；
    - 更适合“整体尽量摆正，少数果实明显歪斜”的拍摄场景。
    """
    m = (mask > 0).astype(np.uint8) * 255
    ys_all, xs_all = np.where(m > 0)
    if len(xs_all) < 30:
        return {
            'theta_deg': 90.0,
            'tilt_deg': 0.0,
            'axis_confidence': 0.0,
            'axis_elongation': 1.0,
            'axis_core_area_ratio': 0.0,
            'axis_centerline_r2': 0.0,
            'axis_centerline_shift_ratio': 0.0,
            'axis_centerline_rows': 0,
            'axis_centerline_span_ratio': 0.0,
        }

    y_min, y_max = int(ys_all.min()), int(ys_all.max())
    x_min, x_max = int(xs_all.min()), int(xs_all.max())
    h = max(1, y_max - y_min + 1)
    w = max(1, x_max - x_min + 1)

    row_items = []
    max_width = 0
    for y in range(y_min, y_max + 1):
        xs = np.where(m[y, :] > 0)[0]
        run = _longest_continuous_run(xs)
        if run is None:
            continue
        x1, x2 = run
        width = int(x2 - x1 + 1)
        max_width = max(max_width, width)
        row_items.append((y, 0.5 * (x1 + x2), width))

    if max_width <= 2 or len(row_items) < 8:
        return {
            'theta_deg': 90.0,
            'tilt_deg': 0.0,
            'axis_confidence': 0.0,
            'axis_elongation': 1.0,
            'axis_core_area_ratio': 0.0,
            'axis_centerline_r2': 0.0,
            'axis_centerline_shift_ratio': 0.0,
            'axis_centerline_rows': len(row_items),
            'axis_centerline_span_ratio': 0.0,
        }

    wr = float(np.clip(width_ratio, 0.10, 0.80))
    ti = float(np.clip(top_ignore, 0.0, 0.35))
    bi = float(np.clip(bottom_ignore, 0.0, 0.30))
    y_lo = y_min + int(round(ti * h))
    y_hi = y_max - int(round(bi * h))

    # 宽度过滤只保留果实主体行，排除顶部蒂部/叶片和很窄的边缘行。
    selected = [(y, cx, wid) for (y, cx, wid) in row_items
                if (y_lo <= y <= y_hi and wid >= wr * max_width)]
    # 如果梨形果实上端较窄导致选行过少，适当放宽宽度阈值。
    if len(selected) < max(8, int(0.20 * len(row_items))):
        selected = [(y, cx, wid) for (y, cx, wid) in row_items
                    if (y_lo <= y <= y_hi and wid >= max(3, 0.20 * max_width))]

    if len(selected) < 8:
        return {
            'theta_deg': 90.0,
            'tilt_deg': 0.0,
            'axis_confidence': 0.0,
            'axis_elongation': float(h / max(1.0, w)),
            'axis_core_area_ratio': 0.0,
            'axis_centerline_r2': 0.0,
            'axis_centerline_shift_ratio': 0.0,
            'axis_centerline_rows': len(selected),
            'axis_centerline_span_ratio': 0.0,
        }

    yv = np.array([t[0] for t in selected], dtype=np.float64)
    xv = np.array([t[1] for t in selected], dtype=np.float64)
    ww = np.array([t[2] for t in selected], dtype=np.float64)
    weights = np.maximum(1.0, ww) ** 1.2

    span_y = float(yv.max() - yv.min() + 1.0)
    span_ratio = float(span_y / max(1.0, h))
    if span_y < max(8.0, 0.35 * h):
        return {
            'theta_deg': 90.0,
            'tilt_deg': 0.0,
            'axis_confidence': 0.0,
            'axis_elongation': float(h / max(1.0, w)),
            'axis_core_area_ratio': 0.0,
            'axis_centerline_r2': 0.0,
            'axis_centerline_shift_ratio': 0.0,
            'axis_centerline_rows': len(selected),
            'axis_centerline_span_ratio': span_ratio,
        }

    # 加权线性拟合：x = a*y + b。
    y_mean = float(np.average(yv, weights=weights))
    x_mean = float(np.average(xv, weights=weights))
    dy = yv - y_mean
    dx = xv - x_mean
    denom = float(np.sum(weights * dy * dy))
    if denom <= 1e-8:
        slope = 0.0
    else:
        slope = float(np.sum(weights * dy * dx) / denom)
    intercept = x_mean - slope * y_mean
    pred = slope * yv + intercept

    ss_res = float(np.sum(weights * (xv - pred) ** 2))
    ss_tot = float(np.sum(weights * (xv - x_mean) ** 2))
    r2 = 0.0 if ss_tot <= 1e-8 else float(max(0.0, 1.0 - ss_res / ss_tot))

    # 用上下主体中心的位移再校验一次，避免局部行波动导致误判。
    order = np.argsort(yv)
    n_edge = max(3, int(round(0.20 * len(order))))
    top_idx = order[:n_edge]
    bot_idx = order[-n_edge:]
    top_x = float(np.average(xv[top_idx], weights=weights[top_idx]))
    bot_x = float(np.average(xv[bot_idx], weights=weights[bot_idx]))
    top_y = float(np.average(yv[top_idx], weights=weights[top_idx]))
    bot_y = float(np.average(yv[bot_idx], weights=weights[bot_idx]))
    dy_tb = max(1.0, bot_y - top_y)
    shift_px = float(bot_x - top_x)

    tilt_fit = float(np.degrees(np.arctan(slope)))
    tilt_tb = float(np.degrees(np.arctan2(shift_px, dy_tb)))
    # 两个估计方向一致时取均值，否则以更稳的上下中心位移为准。
    if np.sign(tilt_fit) == np.sign(tilt_tb) or abs(tilt_fit) < 1e-6 or abs(tilt_tb) < 1e-6:
        tilt = 0.55 * tilt_tb + 0.45 * tilt_fit
    else:
        tilt = tilt_tb
    tilt = _normalize_angle_pm90(tilt)
    theta = 90.0 + tilt

    shift_ratio = float(abs(shift_px) / max(1.0, h))
    elongation = float(h / max(1.0, w))
    # confidence 这里表示中心线倾斜的综合可信度。
    confidence = float(min(1.0, shift_ratio * 3.0) * (0.35 + 0.65 * r2) * min(1.0, span_ratio / 0.60))

    return {
        'theta_deg': float(theta),
        'tilt_deg': float(tilt),
        'axis_confidence': confidence,
        'axis_elongation': elongation,
        'axis_core_area_ratio': float(np.count_nonzero(m) / max(1, np.count_nonzero(mask))),
        'axis_centerline_r2': float(r2),
        'axis_centerline_shift_ratio': float(shift_ratio),
        'axis_centerline_rows': int(len(selected)),
        'axis_centerline_span_ratio': float(span_ratio),
        'axis_centerline_tilt_fit': float(tilt_fit),
        'axis_centerline_tilt_tb': float(tilt_tb),
    }


def _transform_line_with_inverse_affine(line, inv_M: np.ndarray, x_min: int, y_min: int, off_x: int, off_y: int):
    """把旋转画布中的线段坐标映射回原始处理图坐标。"""
    def map_pt(px, py):
        px = float(px)
        py = float(py)
        cx = inv_M[0, 0] * px + inv_M[0, 1] * py + inv_M[0, 2]
        cy = inv_M[1, 0] * px + inv_M[1, 1] * py + inv_M[1, 2]
        ox = cx - float(off_x) + float(x_min)
        oy = cy - float(off_y) + float(y_min)
        return int(round(ox)), int(round(oy))

    x1, y1, x2, y2 = line
    p1 = map_pt(x1, y1)
    p2 = map_pt(x2, y2)
    return (p1[0], p1[1], p2[0], p2[1])



def _projection_axes_from_mask(mask: np.ndarray, theta_deg: float, robust_percentile: float = 0.0):
    """
    沿指定果实竖直方向做投影测量。

    与“旋转后逐行/逐列找最长连续段”不同，投影法直接计算果实掩模在两条正交轴上的
    外接范围：
    - H = 沿果实竖直方向的投影最大跨度；
    - W = 垂直于果实竖直方向的投影最大跨度。

    好处是线段天然经过果实中心附近，不容易因为某一行/列的局部凸起、边缘缺口或旋转锯齿
    跑到偏上/偏下位置。对第二行、第三行这种近圆或轻微倾斜果实更稳定。
    """
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        raise RuntimeError('目标掩模为空。')

    pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
    center = pts.mean(axis=0)
    rel = pts - center[None, :]

    theta = np.deg2rad(float(theta_deg))
    v_axis = np.array([np.cos(theta), np.sin(theta)], dtype=np.float64)       # 果实高方向
    u_axis = np.array([-np.sin(theta), np.cos(theta)], dtype=np.float64)      # 果实宽方向

    proj_v = rel @ v_axis
    proj_u = rel @ u_axis

    rp = float(max(0.0, min(10.0, robust_percentile)))
    if rp > 0:
        v_min, v_max = np.percentile(proj_v, [rp, 100.0 - rp])
        u_min, u_max = np.percentile(proj_u, [rp, 100.0 - rp])
    else:
        v_min, v_max = float(proj_v.min()), float(proj_v.max())
        u_min, u_max = float(proj_u.min()), float(proj_u.max())

    height_px = int(round(max(1.0, v_max - v_min + 1.0)))
    width_px = int(round(max(1.0, u_max - u_min + 1.0)))

    # 为了标注不偏移，线段放在投影外接框的中心位置。
    v_mid = 0.5 * (v_min + v_max)
    u_mid = 0.5 * (u_min + u_max)

    p_h1 = center + u_min * u_axis + v_mid * v_axis
    p_h2 = center + u_max * u_axis + v_mid * v_axis
    p_v1 = center + u_mid * u_axis + v_min * v_axis
    p_v2 = center + u_mid * u_axis + v_max * v_axis

    width_line = (int(round(p_h1[0])), int(round(p_h1[1])), int(round(p_h2[0])), int(round(p_h2[1])))
    height_line = (int(round(p_v1[0])), int(round(p_v1[1])), int(round(p_v2[0])), int(round(p_v2[1])))
    return width_px, height_px, width_line, height_line


def estimate_fruit_vertical_axis_scan(mask: np.ndarray,
                                      max_angle: float = 35.0,
                                      step: float = 1.0,
                                      min_gain: float = 0.018):
    """
    v16：用角度搜索估计果实自身竖直方向。

    PCA 对第二行这类近圆果实很容易被蒂部、阴影、边缘缺口带偏。这里改为在 [-max_angle, max_angle]
    范围内搜索：只有当某个倾斜角能让“果实高度投影”相对 0° 明显变长时，才认为果实真的倾斜。
    如果高度提升很小，就回退为 0°，避免近圆果实出现随机斜线。
    """
    pca_info = estimate_fruit_vertical_axis(mask)
    core = _axis_estimation_core_mask(mask)
    if np.count_nonzero(core) < 30:
        core = (mask > 0).astype(np.uint8) * 255

    max_angle = float(max(0.0, min(60.0, max_angle)))
    step = float(max(0.25, step))
    min_gain = float(max(0.0, min_gain))

    angles = np.arange(-max_angle, max_angle + 0.5 * step, step, dtype=np.float64)
    if 0.0 not in angles:
        angles = np.unique(np.concatenate([angles, np.array([0.0])]))
        angles.sort()

    results = []
    for tilt in angles:
        theta = 90.0 + float(tilt)
        try:
            w_px, h_px, _, _ = _projection_axes_from_mask(core, theta, robust_percentile=0.0)
        except Exception:
            continue
        # 轻微惩罚大角度，使高度差很小时自动选择更接近竖直的方向。
        score = float(h_px) - 0.18 * abs(float(tilt))
        results.append((score, float(h_px), float(w_px), float(tilt), theta))

    if not results:
        out = dict(pca_info)
        out.update({
            'theta_deg': 90.0,
            'tilt_deg': 0.0,
            'axis_confidence': 0.0,
            'axis_scan_gain_ratio': 0.0,
            'axis_scan_gain_px': 0.0,
            'axis_estimator': 'scan',
        })
        return out

    # 0° 基准。
    base_item = min(results, key=lambda t: abs(t[3]))
    base_h = max(1.0, float(base_item[1]))

    # 先按 score，再按绝对角度小排序。
    best = max(results, key=lambda t: (t[0], -abs(t[3])))
    best_score, best_h, best_w, best_tilt, best_theta = best
    gain_px = float(best_h - base_h)
    gain_ratio = float(gain_px / base_h)

    # 如果提升很小，认为近圆/方向不可靠，回到竖直方向。
    if gain_ratio < min_gain or gain_px < 2.0:
        best_tilt = 0.0
        best_theta = 90.0
        best_h = base_h
        best_w = float(base_item[2])
        gain_px = 0.0
        gain_ratio = 0.0

    # 这里的 confidence 表示“旋转后比不旋转的高度提升”，比 PCA 对近圆果实更稳。
    out = dict(pca_info)
    out.update({
        'theta_deg': float(best_theta),
        'tilt_deg': float(best_tilt),
        'axis_confidence': float(gain_ratio),
        'axis_elongation': float(max(best_h, best_w) / max(1.0, min(best_h, best_w))),
        'axis_scan_gain_ratio': float(gain_ratio),
        'axis_scan_gain_px': float(gain_px),
        'axis_estimator': 'scan',
        'axis_scan_base_height_px': float(base_h),
        'axis_scan_best_height_px': float(best_h),
    })
    return out

def longest_oriented_axes(mask: np.ndarray,
                          theta_deg: float,
                          prefer_center: bool = True,
                          center_tolerance: float = 0.96):
    """
    沿果实自身坐标系测量宽/高。

    v15 改动：旋正后不再取绝对最长行/列，而是在接近最长的候选里选靠近中心的线，
    解决第二行果实轴线视觉偏移的问题。
    """
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        raise RuntimeError('目标掩模为空。')

    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    roi = (mask[y_min:y_max + 1, x_min:x_max + 1] > 0).astype(np.uint8) * 255
    rh, rw = roi.shape[:2]

    diag = int(np.ceil(np.sqrt(float(rw * rw + rh * rh))))
    side = max(diag + 24, rw + 24, rh + 24, 32)
    off_x = (side - rw) // 2
    off_y = (side - rh) // 2
    canvas = np.zeros((side, side), dtype=np.uint8)
    canvas[off_y:off_y + rh, off_x:off_x + rw] = roi

    rotate_deg = float(theta_deg) - 90.0
    center = ((side - 1) / 2.0, (side - 1) / 2.0)
    M = cv2.getRotationMatrix2D(center, rotate_deg, 1.0)
    rotated = cv2.warpAffine(canvas, M, (side, side), flags=cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    rotated = cv2.morphologyEx(rotated, cv2.MORPH_CLOSE, kernel, iterations=1)

    width_px, height_px, width_line_rot, height_line_rot = longest_horizontal_vertical(
        rotated,
        prefer_center=prefer_center,
        center_tolerance=center_tolerance,
    )

    inv_M = cv2.invertAffineTransform(M)
    width_line = _transform_line_with_inverse_affine(width_line_rot, inv_M, x_min, y_min, off_x, off_y)
    height_line = _transform_line_with_inverse_affine(height_line_rot, inv_M, x_min, y_min, off_x, off_y)

    return width_px, height_px, width_line, height_line


def measure_fruit_axes(mask: np.ndarray,
                       axis_mode: str = 'auto',
                       axis_angle_threshold: float = 12.0,
                       axis_min_confidence: float = 0.120,
                       axis_min_elongation: float = 1.15,
                       axis_center_bias: bool = True,
                       axis_center_tolerance: float = 0.96,
                       axis_estimator: str = 'pca',
                       axis_length_method: str = 'projection',
                       axis_scan_max_angle: float = 35.0,
                       axis_scan_step: float = 1.0,
                       axis_scan_min_gain: float = 0.018,
                       axis_centerline_min_r2: float = 0.25,
                       axis_centerline_min_shift: float = 0.075,
                       axis_centerline_width_ratio: float = 0.30):
    """
    统一的果实宽高测量入口。

    v16 重点：
    - 方向估计默认改为 scan：近圆果实只有在旋转后高度明显增加时才使用倾斜轴；
    - 长度默认改为 projection：直接用掩模在果实自身坐标系下的投影跨度，标注线经过果实中心附近；
    - 仍保留 chord 旧方法，便于和 v15 对比。
    """
    axis_mode = str(axis_mode).lower()
    axis_estimator = str(axis_estimator).lower()
    axis_length_method = str(axis_length_method).lower()

    if axis_mode not in ('image', 'oriented', 'auto'):
        raise ValueError(f'不支持的 axis_mode: {axis_mode}，可选 image / oriented / auto')
    if axis_estimator not in ('pca', 'scan', 'centerline', 'hybrid'):
        raise ValueError(f'不支持的 axis_estimator: {axis_estimator}，可选 pca / scan / centerline / hybrid')
    if axis_length_method not in ('chord', 'projection'):
        raise ValueError(f'不支持的 axis_length_method: {axis_length_method}，可选 chord / projection')

    if axis_estimator == 'scan':
        axis_info = estimate_fruit_vertical_axis_scan(
            mask,
            max_angle=axis_scan_max_angle,
            step=axis_scan_step,
            min_gain=axis_scan_min_gain,
        )
    elif axis_estimator == 'centerline':
        axis_info = estimate_fruit_vertical_axis_centerline(
            mask,
            width_ratio=axis_centerline_width_ratio,
        )
        axis_info['axis_estimator'] = 'centerline'
        axis_info['axis_scan_gain_ratio'] = 0.0
        axis_info['axis_scan_gain_px'] = 0.0
    elif axis_estimator == 'hybrid':
        # hybrid：以中心线为主。中心线不可靠时直接保持 image，避免 PCA 对近圆果实过度旋转。
        pca_info = estimate_fruit_vertical_axis(mask)
        cl_info = estimate_fruit_vertical_axis_centerline(
            mask,
            width_ratio=axis_centerline_width_ratio,
        )
        pca_tilt = float(pca_info.get('tilt_deg', 0.0))
        cl_tilt = float(cl_info.get('tilt_deg', 0.0))
        cl_r2 = float(cl_info.get('axis_centerline_r2', 0.0))
        cl_shift = float(cl_info.get('axis_centerline_shift_ratio', 0.0))
        cl_ok = (cl_r2 >= float(axis_centerline_min_r2)) and (cl_shift >= float(axis_centerline_min_shift))
        # 如果中心线很可靠，直接使用中心线角度；如果中心线和 PCA 同向且中心线接近可靠，则取二者加权。
        if cl_ok:
            axis_info = dict(cl_info)
            if abs(pca_tilt) > 1.0 and np.sign(pca_tilt) == np.sign(cl_tilt):
                mixed_tilt = 0.70 * cl_tilt + 0.30 * pca_tilt
                axis_info['tilt_deg'] = float(_normalize_angle_pm90(mixed_tilt))
                axis_info['theta_deg'] = float(90.0 + axis_info['tilt_deg'])
            axis_info['axis_hybrid_centerline_ok'] = True
        else:
            axis_info = dict(cl_info)
            axis_info['theta_deg'] = 90.0
            axis_info['tilt_deg'] = 0.0
            axis_info['axis_confidence'] = 0.0
            axis_info['axis_hybrid_centerline_ok'] = False
        axis_info['axis_estimator'] = 'hybrid'
        axis_info['axis_scan_gain_ratio'] = 0.0
        axis_info['axis_scan_gain_px'] = 0.0
        axis_info['axis_pca_tilt_deg'] = float(pca_tilt)
        axis_info['axis_pca_confidence'] = float(pca_info.get('axis_confidence', 0.0))
        axis_info['axis_pca_elongation'] = float(pca_info.get('axis_elongation', 1.0))
    else:
        axis_info = estimate_fruit_vertical_axis(mask)
        axis_info['axis_estimator'] = 'pca'
        axis_info['axis_scan_gain_ratio'] = 0.0
        axis_info['axis_scan_gain_px'] = 0.0

    tilt_abs = abs(float(axis_info['tilt_deg']))
    confidence = float(axis_info['axis_confidence'])
    elongation = float(axis_info.get('axis_elongation', 1.0))
    scan_gain = float(axis_info.get('axis_scan_gain_ratio', 0.0))

    if axis_estimator == 'scan':
        reliable_shape = (scan_gain >= float(axis_scan_min_gain))
    elif axis_estimator in ('centerline', 'hybrid'):
        reliable_shape = (
            float(axis_info.get('axis_centerline_r2', 0.0)) >= float(axis_centerline_min_r2)
            and float(axis_info.get('axis_centerline_shift_ratio', 0.0)) >= float(axis_centerline_min_shift)
        )
    else:
        reliable_shape = (confidence >= float(axis_min_confidence)) and (elongation >= float(axis_min_elongation))

    use_oriented = False
    if axis_mode == 'oriented':
        if axis_estimator == 'scan':
            # 强制模式仍要求角度搜索有一定收益，否则近圆果实会随机倾斜。
            use_oriented = (tilt_abs >= max(1.0, float(axis_angle_threshold) * 0.35)) and (scan_gain >= max(0.004, float(axis_scan_min_gain) * 0.45))
        elif axis_estimator in ('centerline', 'hybrid'):
            use_oriented = (tilt_abs >= max(1.0, float(axis_angle_threshold) * 0.35)) and (
                float(axis_info.get('axis_centerline_r2', 0.0)) >= max(0.05, float(axis_centerline_min_r2) * 0.50)
            )
        else:
            use_oriented = (confidence >= max(0.005, float(axis_min_confidence) * 0.35)) and (elongation >= max(1.01, float(axis_min_elongation) * 0.92))
    elif axis_mode == 'auto':
        use_oriented = (tilt_abs >= float(axis_angle_threshold)) and reliable_shape

    theta_use = float(axis_info['theta_deg']) if use_oriented else 90.0

    try:
        if axis_length_method == 'projection':
            width_px, height_px, width_line, height_line = _projection_axes_from_mask(mask, theta_use, robust_percentile=0.0)
        else:
            if use_oriented:
                width_px, height_px, width_line, height_line = longest_oriented_axes(
                    mask,
                    axis_info['theta_deg'],
                    prefer_center=axis_center_bias,
                    center_tolerance=axis_center_tolerance,
                )
            else:
                width_px, height_px, width_line, height_line = longest_horizontal_vertical(
                    mask,
                    prefer_center=axis_center_bias,
                    center_tolerance=axis_center_tolerance,
                )
    except Exception:
        width_px, height_px, width_line, height_line = longest_horizontal_vertical(
            mask,
            prefer_center=axis_center_bias,
            center_tolerance=axis_center_tolerance,
        )
        use_oriented = False
        axis_length_method = 'chord_fallback'

    axis_info['axis_mode_used'] = 'oriented' if use_oriented else 'image'
    axis_info['axis_center_bias'] = bool(axis_center_bias)
    axis_info['axis_center_tolerance'] = float(axis_center_tolerance)
    axis_info['axis_length_method'] = str(axis_length_method)
    axis_info['axis_theta_used_deg'] = float(theta_use)
    axis_info['axis_centerline_min_r2'] = float(axis_centerline_min_r2)
    axis_info['axis_centerline_min_shift'] = float(axis_centerline_min_shift)
    axis_info['axis_centerline_width_ratio'] = float(axis_centerline_width_ratio)
    return width_px, height_px, width_line, height_line, axis_info


def parse_bool(v):
    if isinstance(v, bool):
        return v
    v = str(v).strip().lower()
    if v in ('1', 'true', 'yes', 'y', 'on', '是', '启用'):
        return True
    if v in ('0', 'false', 'no', 'n', 'off', '否', '关闭'):
        return False
    raise argparse.ArgumentTypeError('布尔参数请使用 true/false')


def parse_rgb_triplet(text_value):
    if text_value is None or str(text_value).strip() == '':
        return None
    parts = str(text_value).replace('，', ',').split(',')
    if len(parts) != 3:
        raise argparse.ArgumentTypeError('RGB 标准颜色格式应为 R,G,B，例如 255,0,0')
    try:
        rgb = tuple(float(p.strip()) for p in parts)
    except ValueError:
        raise argparse.ArgumentTypeError('RGB 标准颜色必须是数字，例如 255,0,0')
    if any(v < 0 or v > 255 for v in rgb):
        raise argparse.ArgumentTypeError('RGB 标准颜色范围应为 0~255')
    return rgb


def _odd_kernel_size(value: int, min_value: int = 3):
    k = max(min_value, int(round(value)))
    if k % 2 == 0:
        k += 1
    return k


def _circular_mean_hue_deg(h_deg: np.ndarray):
    if len(h_deg) == 0:
        return None
    ang = np.deg2rad(h_deg.astype(np.float32))
    mean_ang = np.arctan2(np.mean(np.sin(ang)), np.mean(np.cos(ang)))
    deg = float(np.rad2deg(mean_ang))
    if deg < 0:
        deg += 360.0
    return deg


def classify_color_from_hsv(h_deg: float, s: float, v: float):
    """给一个粗略颜色类别，便于 Excel 中快速筛选。"""
    if h_deg is None:
        return '未提取'
    if v < 45:
        return '深色'
    if s < 25:
        return '低饱和/近灰白'
    if h_deg < 15 or h_deg >= 345:
        return '红色'
    if h_deg < 35:
        return '橙色'
    if h_deg < 70:
        return '黄色'
    if h_deg < 165:
        return '绿色'
    if h_deg < 255:
        return '蓝色'
    if h_deg < 300:
        return '紫色'
    return '粉/紫红'


def _standard_rgb_to_lab(standard_rgb):
    if standard_rgb is None:
        return None
    r, g, b = standard_rgb
    bgr = np.uint8([[[b, g, r]]])
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    return lab


def extract_largest_uniform_color_patch(bgr: np.ndarray,
                                        fruit_mask: np.ndarray,
                                        color_patch_min_area: int = 40,
                                        exclude_green: bool = True,
                                        standard_rgb=None):
    """
    在果实内部找“颜色尽量均匀且连通面积最大”的色块，并提取平均 RGB/HSV/Lab。

    核心思路：
    1) 先腐蚀果实掩模，避开边缘阴影；
    2) 排除明显高光、暗噪声；默认排除绿色蒂部/叶片；
    3) 在 Lab 空间做粗量化，选择最大连通色块；
    4) 对该色块求平均 RGB、HSV、Lab 和 RGB 标准差。
    """
    empty = {
        'color_patch_center_x': None,
        'color_patch_center_y': None,
        'color_patch_area_px': 0,
        'color_mean_r': None,
        'color_mean_g': None,
        'color_mean_b': None,
        'color_mean_h_deg': None,
        'color_mean_s': None,
        'color_mean_v': None,
        'color_mean_l': None,
        'color_mean_a': None,
        'color_mean_b_lab': None,
        'color_rgb_std': None,
        'color_label': '未提取',
        'color_delta_e_to_standard': None,
    }

    mask = (fruit_mask > 0).astype(np.uint8)
    if np.count_nonzero(mask) == 0:
        return empty, np.zeros_like(mask, dtype=np.uint8)

    ys, xs = np.where(mask > 0)
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    bw = x_max - x_min + 1
    bh = y_max - y_min + 1

    erode_k = _odd_kernel_size(max(3, min(bw, bh) * 0.045), 3)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_k, erode_k))
    interior = cv2.erode(mask * 255, kernel, iterations=1) > 0
    if np.count_nonzero(interior) < max(20, 0.15 * np.count_nonzero(mask)):
        interior = mask > 0

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    h = hsv[:, :, 0]

    valid = interior.copy()
    valid &= (v > 25)
    valid &= ~((v > 245) & (s < 45))  # 排除白色强高光

    if exclude_green:
        # 排除绿色蒂部/叶片；但如果整个果实主体都是绿色/浅绿色，则自动保留绿色果肉。
        green = (h >= 35) & (h <= 100) & (s > 35) & (v > 35)
        green_interior_ratio = float(np.count_nonzero(green & interior) / max(1, np.count_nonzero(interior)))
        valid_without_green = valid & (~green)
        # 只有绿色面积不像“绿果主体”时才排除；否则会把绿熟/未熟番茄的果肉也删掉。
        if green_interior_ratio < 0.55 and np.count_nonzero(valid_without_green) >= max(20, 0.12 * np.count_nonzero(interior)):
            valid = valid_without_green

    if np.count_nonzero(valid) < 20:
        valid = interior.copy()

    valid_y, valid_x = np.where(valid)
    if len(valid_x) == 0:
        return empty, np.zeros_like(mask, dtype=np.uint8)

    lab_valid = lab[valid_y, valid_x].astype(np.int32)
    # Lab 粗量化。L 控制明暗，a/b 控制色度；量化越细越强调“均匀”。
    l_bin = lab_valid[:, 0] // 12
    a_bin = lab_valid[:, 1] // 8
    b_bin = lab_valid[:, 2] // 8
    keys = l_bin * 2048 + a_bin * 64 + b_bin

    uniq, counts = np.unique(keys, return_counts=True)
    order = np.argsort(-counts)
    top_keys = uniq[order[:min(40, len(order))]]

    best_mask = None
    best_area = -1

    for key in top_keys:
        bin_mask = np.zeros(mask.shape, dtype=np.uint8)
        pos = keys == key
        bin_mask[valid_y[pos], valid_x[pos]] = 255

        # 小闭运算把同一均匀色块中的微小孔洞连起来。
        close_k = _odd_kernel_size(max(3, min(bw, bh) * 0.018), 3)
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
        bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, close_kernel, iterations=1)

        num, labels, stats, cents = cv2.connectedComponentsWithStats((bin_mask > 0).astype(np.uint8), 8)
        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area > best_area:
                best_area = area
                best_mask = (labels == i)

    if best_mask is None or best_area <= 0:
        return empty, np.zeros_like(mask, dtype=np.uint8)

    # 如果最大均匀块过小，仍返回结果，但 Excel 中面积会提示可信度较低。
    pix_bgr = bgr[best_mask].astype(np.float32)
    pix_rgb = pix_bgr[:, ::-1]
    pix_hsv = hsv[best_mask].astype(np.float32)
    pix_lab = lab[best_mask].astype(np.float32)

    mean_rgb = pix_rgb.mean(axis=0)
    mean_h_deg = _circular_mean_hue_deg(pix_hsv[:, 0] * 2.0)
    mean_s = float(pix_hsv[:, 1].mean())
    mean_v = float(pix_hsv[:, 2].mean())
    mean_lab = pix_lab.mean(axis=0)
    rgb_std = float(np.mean(np.std(pix_rgb, axis=0)))

    ys2, xs2 = np.where(best_mask)
    cx = float(xs2.mean())
    cy = float(ys2.mean())

    delta_e = None
    std_lab = _standard_rgb_to_lab(standard_rgb)
    if std_lab is not None:
        delta_e = float(np.linalg.norm(mean_lab.astype(np.float32) - std_lab.astype(np.float32)))

    info = {
        'color_patch_center_x': cx,
        'color_patch_center_y': cy,
        'color_patch_area_px': int(best_area),
        'color_mean_r': float(mean_rgb[0]),
        'color_mean_g': float(mean_rgb[1]),
        'color_mean_b': float(mean_rgb[2]),
        'color_mean_h_deg': float(mean_h_deg) if mean_h_deg is not None else None,
        'color_mean_s': mean_s,
        'color_mean_v': mean_v,
        'color_mean_l': float(mean_lab[0]),
        'color_mean_a': float(mean_lab[1]),
        'color_mean_b_lab': float(mean_lab[2]),
        'color_rgb_std': rgb_std,
        'color_label': classify_color_from_hsv(mean_h_deg, mean_s, mean_v),
        'color_delta_e_to_standard': delta_e,
    }
    return info, (best_mask.astype(np.uint8) * 255)


def assign_rows(records, y_gap=180):
    if not records:
        return records
    records = sorted(records, key=lambda r: r['center_y'])
    row_id = 1
    anchor_y = records[0]['center_y']
    records[0]['row_id'] = row_id
    for i in range(1, len(records)):
        if records[i]['center_y'] - anchor_y > y_gap:
            row_id += 1
            anchor_y = records[i]['center_y']
        records[i]['row_id'] = row_id
    return records


def draw_annotations(img: np.ndarray, records, font_scale=1.0, thickness=2):
    """
    标注规则：
    1) 横轴数值放在蓝色横线最右端；
    2) 纵轴数值放在绿色纵线最下端；
    3) 果实编号仍放在果实中心附近；
    4) 颜色均匀块中心用小圆点标出，圆点颜色为该色块平均 RGB 对应颜色。
    """
    out = img.copy()
    H, W = out.shape[:2]
    text_th = max(1, thickness - 1)
    value_font_scale = font_scale * 0.72
    pad = max(6, int(round(8 * font_scale)))

    for r in records:
        hx1, hy1, hx2, hy2 = r['horizontal_line']
        vx1, vy1, vx2, vy2 = r['vertical_line']

        cv2.line(out, (hx1, hy1), (hx2, hy2), (255, 0, 0), thickness)
        cv2.line(out, (vx1, vy1), (vx2, vy2), (0, 255, 0), thickness)

        cx, cy = int(r['center_x']), int(r['center_y'])
        cv2.putText(out, f"#{r['fruit_id']}", (cx - 18, cy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 255), thickness, cv2.LINE_AA)

        # 颜色块位置：只画小圆点，避免标注图太乱。
        if r.get('color_patch_center_x') is not None and r.get('color_patch_center_y') is not None:
            pcx = int(round(r['color_patch_center_x']))
            pcy = int(round(r['color_patch_center_y']))
            pr = max(5, int(round(7 * font_scale)))
            rr = r.get('color_mean_r')
            gg = r.get('color_mean_g')
            bb = r.get('color_mean_b')
            if rr is not None and gg is not None and bb is not None:
                dot_bgr = (int(np.clip(bb, 0, 255)), int(np.clip(gg, 0, 255)), int(np.clip(rr, 0, 255)))
            else:
                dot_bgr = (255, 255, 255)
            cv2.circle(out, (pcx, pcy), pr + 2, (255, 255, 255), -1)
            cv2.circle(out, (pcx, pcy), pr, dot_bgr, -1)
            cv2.circle(out, (pcx, pcy), pr + 2, (0, 0, 0), 1)

        w_text = f"W={r['horizontal_cm']:.5f}cm"
        h_text = f"H={r['vertical_cm']:.5f}cm"

        (w_tw, w_th_text), w_bl = cv2.getTextSize(w_text, cv2.FONT_HERSHEY_SIMPLEX, value_font_scale, text_th)
        (h_tw, h_th_text), h_bl = cv2.getTextSize(h_text, cv2.FONT_HERSHEY_SIMPLEX, value_font_scale, text_th)

        # 横轴数值：对于旋转轴，先选择更靠右的端点；若超界则左移。
        if (hx1 > hx2) or (hx1 == hx2 and hy1 > hy2):
            w_anchor_x, w_anchor_y = hx1, hy1
        else:
            w_anchor_x, w_anchor_y = hx2, hy2
        wx = w_anchor_x + pad
        wy = w_anchor_y + max(w_th_text + 2, pad)
        if wx + w_tw > W - 2:
            wx = max(2, w_anchor_x - w_tw - pad)
        wy = min(H - 2, max(w_th_text + 2, wy))
        cv2.putText(out, w_text, (int(wx), int(wy)),
                    cv2.FONT_HERSHEY_SIMPLEX, value_font_scale, (255, 180, 0), text_th, cv2.LINE_AA)

        # 纵轴数值：对于旋转轴，先选择更靠下的端点；若超界则上移或左移。
        if (vy1 > vy2) or (vy1 == vy2 and vx1 > vx2):
            h_anchor_x, h_anchor_y = vx1, vy1
        else:
            h_anchor_x, h_anchor_y = vx2, vy2
        hx = h_anchor_x + pad
        hy = h_anchor_y + h_th_text + pad
        if hx + h_tw > W - 2:
            hx = max(2, h_anchor_x - h_tw - pad)
        if hy > H - 2:
            hy = max(h_th_text + 2, h_anchor_y - pad)
        cv2.putText(out, h_text, (int(hx), int(hy)),
                    cv2.FONT_HERSHEY_SIMPLEX, value_font_scale, (0, 255, 120), text_th, cv2.LINE_AA)
    return out


def scale_line(line, inv_scale):
    return tuple(int(round(v * inv_scale)) for v in line)


def get_reference_pixels_per_cm(ref: dict, ref_cm: float, ref_mode: str):
    ref_mode = str(ref_mode).lower()
    if ref_mode == 'square':
        ref_px = float(ref['side_px'])
    elif ref_mode == 'width':
        ref_px = float(ref['width_px'])
    elif ref_mode == 'height':
        ref_px = float(ref['height_px'])
    else:
        raise ValueError(f'不支持的 ref_mode: {ref_mode}，可选 square / width / height')
    if ref_px <= 0 or ref_cm <= 0:
        raise RuntimeError('参考块尺寸无效。')
    return ref_px / float(ref_cm), ref_px


def process_one_image(img_path: str, output_dir: str, ref_cm: float, ref_mode: str, debug: bool,
                      top_width_ratio: float = 0.55, stem_margin_ratio: float = 0.03,
                      neck_protect: bool = True, pear_aspect_threshold: float = 1.15,
                      stem_open_ratio: float = 0.055, stem_green_remove: bool = True,
                      stem_green_top_ratio: float = 0.50,
                      ref_color: str = 'auto', ref_shape: str = 'square', ref_position: str = 'any',
                      color_patch_min_area: int = 40, color_exclude_green: bool = True,
                      color_standard_rgb=None,
                      axis_mode: str = 'auto', axis_angle_threshold: float = 12.0,
                      axis_min_confidence: float = 0.120,
                      axis_min_elongation: float = 1.15,
                      axis_center_bias: bool = True,
                      axis_center_tolerance: float = 0.96,
                      axis_estimator: str = 'pca',
                      axis_length_method: str = 'projection',
                      axis_scan_max_angle: float = 35.0,
                      axis_scan_step: float = 1.0,
                      axis_scan_min_gain: float = 0.018,
                      axis_centerline_min_r2: float = 0.25,
                      axis_centerline_min_shift: float = 0.075,
                      axis_centerline_width_ratio: float = 0.30):
    bgr0 = cv2.imread(img_path)
    if bgr0 is None:
        raise RuntimeError(f'无法读取图片: {img_path}')

    image_name = os.path.basename(img_path)
    stem = os.path.splitext(image_name)[0]

    bgr, scale = resize_for_processing(bgr0, target_max_dim=1800)
    H, W = bgr.shape[:2]
    inv_scale = 1.0 / scale

    ref = detect_reference_block(bgr, ref_color=ref_color, ref_shape=ref_shape, ref_position=ref_position)
    pixels_per_cm, ref_px = get_reference_pixels_per_cm(ref, ref_cm, ref_mode)

    fg_mask = get_foreground_mask(bgr, ref['bbox'])
    candidates = find_tomato_candidates(bgr, fg_mask)
    candidates = sorted(candidates, key=lambda c: (c['center'][1], c['center'][0]))

    records = []
    vis_comp = bgr.copy()
    debug_clean_mask = np.zeros((H, W), dtype=np.uint8) if debug else None
    debug_color_mask = np.zeros((H, W), dtype=np.uint8) if debug else None

    for idx, c in enumerate(candidates, start=1):
        clean_mask = clean_fruit_mask(c['mask'], c['bbox'], bgr=bgr,
                                      top_width_ratio=top_width_ratio,
                                      stem_margin_ratio=stem_margin_ratio,
                                      neck_protect=neck_protect,
                                      pear_aspect_threshold=pear_aspect_threshold,
                                      stem_open_ratio=stem_open_ratio,
                                      stem_green_remove=stem_green_remove,
                                      stem_green_top_ratio=stem_green_top_ratio)
        if debug_clean_mask is not None:
            debug_clean_mask = cv2.bitwise_or(debug_clean_mask, clean_mask)

        h_px, v_px, h_line, v_line, axis_info = measure_fruit_axes(
            clean_mask,
            axis_mode=axis_mode,
            axis_angle_threshold=axis_angle_threshold,
            axis_min_confidence=axis_min_confidence,
            axis_min_elongation=axis_min_elongation,
            axis_center_bias=axis_center_bias,
            axis_center_tolerance=axis_center_tolerance,
            axis_estimator=axis_estimator,
            axis_length_method=axis_length_method,
            axis_scan_max_angle=axis_scan_max_angle,
            axis_scan_step=axis_scan_step,
            axis_scan_min_gain=axis_scan_min_gain,
            axis_centerline_min_r2=axis_centerline_min_r2,
            axis_centerline_min_shift=axis_centerline_min_shift,
            axis_centerline_width_ratio=axis_centerline_width_ratio,
        )

        color_info, color_patch_mask = extract_largest_uniform_color_patch(
            bgr,
            clean_mask,
            color_patch_min_area=color_patch_min_area,
            exclude_green=color_exclude_green,
            standard_rgb=color_standard_rgb,
        )
        if debug_color_mask is not None:
            debug_color_mask = cv2.bitwise_or(debug_color_mask, color_patch_mask)

        x, y, w, h = c['bbox']
        cx, cy = c['center']

        cv2.rectangle(vis_comp, (x, y), (x + w, y + h), (0, 255, 255), 2)
        cv2.putText(vis_comp, str(idx), (x, max(20, y - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 255), 2, cv2.LINE_AA)

        # 颜色块坐标和面积恢复到原图尺度。
        color_patch_center_x = None
        color_patch_center_y = None
        color_patch_area_px = 0
        if color_info.get('color_patch_center_x') is not None:
            color_patch_center_x = round(float(color_info['color_patch_center_x'] * inv_scale), 2)
            color_patch_center_y = round(float(color_info['color_patch_center_y'] * inv_scale), 2)
            color_patch_area_px = int(round(float(color_info['color_patch_area_px']) * inv_scale * inv_scale))

        records.append({
            'image_name': image_name,
            'fruit_id': idx,
            'row_id': 0,
            'center_x': round(float(cx * inv_scale), 2),
            'center_y': round(float(cy * inv_scale), 2),
            'bbox_x': int(round(x * inv_scale)),
            'bbox_y': int(round(y * inv_scale)),
            'bbox_w': int(round(w * inv_scale)),
            'bbox_h': int(round(h * inv_scale)),
            'horizontal_px': int(round(h_px * inv_scale)),
            'vertical_px': int(round(v_px * inv_scale)),
            'pixels_per_cm': round(float(pixels_per_cm * scale), 4),
            'horizontal_cm': round(float(h_px / pixels_per_cm), 5),
            'vertical_cm': round(float(v_px / pixels_per_cm), 5),
            'ref_color_detected': ref.get('ref_color_detected', ref_color),
            'ref_shape': ref_shape,
            'ref_position': ref_position,
            'axis_mode_used': axis_info.get('axis_mode_used', 'image'),
            'axis_tilt_deg': round(float(axis_info.get('tilt_deg', 0.0)), 2),
            'axis_tilt_abs_deg': round(abs(float(axis_info.get('tilt_deg', 0.0))), 2),
            'axis_confidence': round(float(axis_info.get('axis_confidence', 0.0)), 4),
            'axis_elongation': round(float(axis_info.get('axis_elongation', 1.0)), 4),
            'axis_core_area_ratio': round(float(axis_info.get('axis_core_area_ratio', 0.0)), 4),
            'axis_center_bias': bool(axis_info.get('axis_center_bias', True)),
            'axis_center_tolerance': round(float(axis_info.get('axis_center_tolerance', 0.96)), 3),
            'axis_estimator': axis_info.get('axis_estimator', axis_estimator),
            'axis_length_method': axis_info.get('axis_length_method', axis_length_method),
            'axis_scan_gain_ratio': round(float(axis_info.get('axis_scan_gain_ratio', 0.0)), 4),
            'axis_scan_gain_px': round(float(axis_info.get('axis_scan_gain_px', 0.0)), 2),
            'axis_theta_used_deg': round(float(axis_info.get('axis_theta_used_deg', 90.0)), 2),
            'color_patch_center_x': color_patch_center_x,
            'color_patch_center_y': color_patch_center_y,
            'color_patch_area_px': color_patch_area_px,
            'color_mean_r': None if color_info.get('color_mean_r') is None else round(float(color_info['color_mean_r']), 2),
            'color_mean_g': None if color_info.get('color_mean_g') is None else round(float(color_info['color_mean_g']), 2),
            'color_mean_b': None if color_info.get('color_mean_b') is None else round(float(color_info['color_mean_b']), 2),
            'color_mean_h_deg': None if color_info.get('color_mean_h_deg') is None else round(float(color_info['color_mean_h_deg']), 2),
            'color_mean_s': None if color_info.get('color_mean_s') is None else round(float(color_info['color_mean_s']), 2),
            'color_mean_v': None if color_info.get('color_mean_v') is None else round(float(color_info['color_mean_v']), 2),
            'color_mean_l': None if color_info.get('color_mean_l') is None else round(float(color_info['color_mean_l']), 2),
            'color_mean_a': None if color_info.get('color_mean_a') is None else round(float(color_info['color_mean_a']), 2),
            'color_mean_b_lab': None if color_info.get('color_mean_b_lab') is None else round(float(color_info['color_mean_b_lab']), 2),
            'color_rgb_std': None if color_info.get('color_rgb_std') is None else round(float(color_info['color_rgb_std']), 2),
            'color_label': color_info.get('color_label', '未提取'),
            'color_delta_e_to_standard': None if color_info.get('color_delta_e_to_standard') is None else round(float(color_info['color_delta_e_to_standard']), 2),
            'horizontal_line_scaled': h_line,
            'vertical_line_scaled': v_line,
        })

    records = assign_rows(records, y_gap=max(90, H // 8))
    records = sorted(records, key=lambda r: (r['row_id'], r['center_x']))
    for i, r in enumerate(records, start=1):
        r['fruit_id'] = i
        r['horizontal_line'] = scale_line(r.pop('horizontal_line_scaled'), inv_scale)
        r['vertical_line'] = scale_line(r.pop('vertical_line_scaled'), inv_scale)

    annotated = draw_annotations(bgr0, records, font_scale=max(0.9, bgr0.shape[1] / 1700.0), thickness=max(2, bgr0.shape[1] // 700))

    x, y, w, h = ref['bbox']
    x, y, w, h = [int(round(v * inv_scale)) for v in (x, y, w, h)]
    cv2.rectangle(annotated, (x, y), (x + w, y + h), (255, 255, 0), 3)
    cv2.putText(annotated, f"ref={ref.get('ref_color_detected', ref_color)}/{ref_mode} {ref_cm:.1f}cm  px/cm={(pixels_per_cm * scale):.2f}",
                (max(20, x - 240), max(30, y - 12)), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 0), 2, cv2.LINE_AA)

    df = pd.DataFrame([{
        '图片名': r['image_name'],
        '果实编号': r['fruit_id'],
        '横轴长度(cm)': r['horizontal_cm'],
        '纵轴长度(cm)': r['vertical_cm'],
        '比例尺颜色': r['ref_color_detected'],
        '轴测量模式': r['axis_mode_used'],
        '果实倾斜角(°)': r['axis_tilt_deg'],
        '倾斜角绝对值(°)': r['axis_tilt_abs_deg'],
        '方向置信度': r['axis_confidence'],
        '形状伸长比': r['axis_elongation'],
        '方向核心面积比例': r.get('axis_core_area_ratio', 0.0),
        '轴线中心约束': r.get('axis_center_bias', True),
        '中心候选长度比例': r.get('axis_center_tolerance', 0.96),
        '方向估计方法': r.get('axis_estimator', 'scan'),
        '轴长计算方法': r.get('axis_length_method', 'projection'),
        '角度搜索收益比例': r.get('axis_scan_gain_ratio', 0.0),
        '角度搜索收益(px)': r.get('axis_scan_gain_px', 0.0),
        '实际使用方向角(°)': r.get('axis_theta_used_deg', 90.0),
        '颜色块中心X': r['color_patch_center_x'],
        '颜色块中心Y': r['color_patch_center_y'],
        '颜色块面积(px)': r['color_patch_area_px'],
        '颜色块R均值': r['color_mean_r'],
        '颜色块G均值': r['color_mean_g'],
        '颜色块B均值': r['color_mean_b'],
        '颜色块H均值(°)': r['color_mean_h_deg'],
        '颜色块S均值': r['color_mean_s'],
        '颜色块V均值': r['color_mean_v'],
        '颜色块L均值': r['color_mean_l'],
        '颜色块a均值': r['color_mean_a'],
        '颜色块b均值': r['color_mean_b_lab'],
        '颜色RGB标准差': r['color_rgb_std'],
        '颜色判定': r['color_label'],
        '与标准色ΔE': r['color_delta_e_to_standard'],
    } for r in records])

    ensure_dir(output_dir)
    img_out = os.path.join(output_dir, f'{stem}_annotated.jpg')
    atomic_imwrite(img_out, annotated)

    if debug:
        # debug 图只在显式 --debug 时输出，便于检查颜色块是否取在果肉区域。
        debug_color_vis = bgr.copy()
        debug_color_vis[debug_color_mask > 0] = (0, 255, 255)
        atomic_imwrite(os.path.join(output_dir, f'{stem}_debug_color_patch.jpg'), debug_color_vis)

    return df, img_out


def save_summary_excel(df: pd.DataFrame, excel_path: str):
    """保存汇总 Excel，并自动调整列宽，避免打开后需要手动拖动。"""
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='测量结果')
        ws = writer.sheets['测量结果']

        from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
        from openpyxl.utils import get_column_letter

        header_fill = PatternFill(fill_type='solid', fgColor='D9EAF7')
        thin = Side(style='thin', color='D9D9D9')
        border = Border(left=thin, right=thin, top=thin, bottom=thin)

        ws.freeze_panes = 'A2'

        for cell in ws[1]:
            cell.font = Font(bold=True)
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal='center', vertical='center')
            cell.border = border

        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(horizontal='center', vertical='center')
                cell.border = border
                if isinstance(cell.value, float):
                    cell.number_format = '0.00000'

        # 自动列宽，同时给常用列留足空间。
        for col_idx, col_cells in enumerate(ws.columns, start=1):
            col_letter = get_column_letter(col_idx)
            header = str(ws.cell(row=1, column=col_idx).value or '')
            max_len = len(header)
            for cell in col_cells:
                if cell.value is not None:
                    max_len = max(max_len, len(str(cell.value)))
            ws.column_dimensions[col_letter].width = min(max(12, max_len * 1.8 + 2), 28)

        ws.column_dimensions['A'].width = 28
        ws.row_dimensions[1].height = 24



def make_nonconflicting_path(path: str) -> str:
    """如果 path 已存在，自动生成不冲突的新路径：xxx_001.xlsx、xxx_002.xlsx ..."""
    if not os.path.exists(path):
        return path
    root, ext = os.path.splitext(path)
    for i in range(1, 10000):
        candidate = f'{root}_{i:03d}{ext}'
        if not os.path.exists(candidate):
            return candidate
    raise RuntimeError(f'无法为已存在文件生成新文件名: {path}')


def resolve_excel_output_path(excel_path: str, excel_if_exists: str) -> str:
    """
    处理 Excel 汇总文件已存在时的策略。

    excel_if_exists:
    - ask: 交互式询问覆盖/重命名/停止；默认重命名，避免误覆盖；
    - overwrite: 直接覆盖，但打印提醒；
    - rename: 自动重命名为 测量结果汇总_001.xlsx；
    - stop: 直接停止，保护旧文件。
    """
    excel_if_exists = str(excel_if_exists).lower()
    if not os.path.exists(excel_path):
        return excel_path

    if excel_if_exists == 'overwrite':
        print(f'[WARNING] Excel 已存在，将覆盖原文件: {excel_path}')
        return excel_path

    if excel_if_exists == 'rename':
        new_path = make_nonconflicting_path(excel_path)
        print(f'[WARNING] Excel 已存在，不覆盖，自动另存为: {new_path}')
        return new_path

    if excel_if_exists == 'stop':
        raise RuntimeError(f'Excel 已存在，为避免覆盖已停止: {excel_path}')

    if excel_if_exists == 'ask':
        print('\n[WARNING] 输出目录中已存在同名 Excel 文件：')
        print(f'  {excel_path}')
        print('请选择处理方式：')
        print('  o / overwrite = 覆盖原文件')
        print('  r / rename    = 自动重命名保存，推荐')
        print('  s / stop      = 停止程序，不保存新的 Excel')
        try:
            choice = input('请输入选择 [默认 r]: ').strip().lower()
        except EOFError:
            choice = 'r'
        if choice in ('o', 'overwrite', 'y', 'yes'):
            print(f'[WARNING] 将覆盖原 Excel: {excel_path}')
            return excel_path
        if choice in ('s', 'stop', 'n', 'no'):
            raise RuntimeError(f'用户选择停止，未覆盖已有 Excel: {excel_path}')
        # 默认自动重命名
        new_path = make_nonconflicting_path(excel_path)
        print(f'[INFO] 不覆盖原 Excel，自动另存为: {new_path}')
        return new_path

    raise ValueError(f'不支持的 excel_if_exists: {excel_if_exists}，可选 ask / overwrite / rename / stop')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='单张图片路径，或包含多张图片的文件夹路径')
    parser.add_argument('--output_dir', required=True, help='输出目录')
    parser.add_argument('--ref_cm', type=float, default=5.0, help='参考比例尺对应的实际厘米数，默认 5 cm')
    parser.add_argument('--ref_mode', type=str, default='square', choices=['square', 'width', 'height'],
                        help='参考比例尺标定方式：square=按边长，width=按长边/宽度，height=按短边/高度')
    parser.add_argument('--ref_color', type=str, default='auto',
                        choices=['auto', 'shape', 'white', 'yellow', 'blue', 'red', 'pink'],
                        help='参考比例尺颜色。shape=不限定颜色，只按楔形/五边形形状检索；默认 auto')
    parser.add_argument('--ref_shape', type=str, default='square', choices=['square', 'rect', 'longrect', 'wedge', 'any'],
                        help='参考比例尺形状。square=方块；rect=长方形；longrect=长条尺/尼龙条；wedge=矩形+三角形拼接楔形/近五边形；any=最宽松。形状固定时建议 wedge')
    parser.add_argument('--ref_position', type=str, default='any',
                        choices=['any', 'right', 'left', 'top', 'bottom', 'right_top', 'right_bottom'],
                        help='限制比例尺所在区域。比例尺固定在右侧时建议设为 right，可避免把番茄误判成比例尺')
    parser.add_argument('--debug', action='store_true',
                        help='输出 debug_color_patch 图，检查颜色均匀色块是否落在果肉区域')
    parser.add_argument('--excel_if_exists', type=str, default='ask', choices=['ask', 'overwrite', 'rename', 'stop'],
                        help='汇总 Excel 已存在时的处理方式：ask=询问；overwrite=覆盖；rename=自动重命名；stop=停止。默认 ask')
    parser.add_argument('--top_width_ratio', type=float, default=0.55,
                        help='顶部去蒂叶强度。越大裁得越强，建议 0.50~0.65，默认 0.55')
    parser.add_argument('--stem_margin_ratio', type=float, default=0.03,
                        help='果实肩部向上保留的余量比例，默认 0.03')
    parser.add_argument('--neck_protect', type=parse_bool, default=True,
                        help='是否保护靠近蒂部的果实颜色颈部，避免梨形/长形果实高度偏短，默认 true')
    parser.add_argument('--pear_aspect_threshold', type=float, default=1.15,
                        help='判断梨形/长形果实的 bbox 高宽比阈值，默认 1.15')
    parser.add_argument('--stem_open_ratio', type=float, default=0.055,
                        help='去蒂叶开运算核比例；越小越保留果实颈部，默认 0.055')
    parser.add_argument('--stem_green_remove', type=parse_bool, default=True,
                        help='是否额外去除顶部绿色蒂部/叶片，默认 true')
    parser.add_argument('--stem_green_top_ratio', type=float, default=0.50,
                        help='只在果实上方该比例区域内去除绿色蒂部/叶片，默认 0.50')
    parser.add_argument('--color_patch_min_area', type=int, default=40,
                        help='均匀色块最小参考面积(px)。较小果实可设 20~30，默认 40')
    parser.add_argument('--color_exclude_green', type=parse_bool, default=True,
                        help='颜色提取时是否排除绿色蒂部/叶片，默认 true。若果实本身为绿色，设为 false')
    parser.add_argument('--color_standard_rgb', type=parse_rgb_triplet, default=None,
                        help='可选标准颜色 RGB，用于计算与标准色的 ΔE，例如 "255,0,0"；不填则不计算')
    parser.add_argument('--axis_mode', type=str, default='auto', choices=['image', 'oriented', 'auto'],
                        help='果实宽高测量方式。image=旧版绝对水平/竖直；oriented=按果实自身方向；auto=可靠倾斜时自动旋转，默认 auto')
    parser.add_argument('--axis_angle_threshold', type=float, default=12.0,
                        help='axis_mode=auto 时，倾斜角超过该阈值才启用旋转轴测量。v17 保守默认 12 度；果实尽量正放时建议 10~15')
    parser.add_argument('--axis_min_confidence', type=float, default=0.120,
                        help='axis_mode=auto 时，方向置信度低于该值则退回旧版水平/竖直测量。v17 保守默认 0.120；近圆果实建议 0.12~0.16')
    parser.add_argument('--axis_min_elongation', type=float, default=1.15,
                        help='axis_mode=auto 时，形状伸长比低于该值则退回旧版水平/竖直测量。v17 保守默认 1.15；果实尽量正放时建议 1.15~1.25')
    parser.add_argument('--axis_center_bias', type=parse_bool, default=True,
                        help='轴线定位是否优先靠近果实中心，默认 true，可减少第二行果实线段偏移')
    parser.add_argument('--axis_center_tolerance', type=float, default=0.96,
                        help='中心约束候选线长度比例。0.96 表示长度达到最长值 96%% 的线都可选，再选最靠近中心者。默认 0.96')
    parser.add_argument('--axis_estimator', type=str, default='pca', choices=['pca', 'scan', 'centerline', 'hybrid'],
                        help='果实方向估计方法。pca=主体核心PCA；scan=角度搜索备用；centerline=主体中心线；hybrid=中心线确认后才旋转。默认 pca')
    parser.add_argument('--axis_length_method', type=str, default='projection', choices=['projection', 'chord'],
                        help='轴长计算方法。projection=沿果实方向投影外接跨度，线更居中；chord=旋正后最长连续线段。默认 projection')
    parser.add_argument('--axis_scan_max_angle', type=float, default=35.0,
                        help='axis_estimator=scan 时搜索的最大倾斜角，默认 35 度')
    parser.add_argument('--axis_scan_step', type=float, default=1.0,
                        help='axis_estimator=scan 时角度搜索步长，默认 1 度')
    parser.add_argument('--axis_scan_min_gain', type=float, default=0.018,
                        help='角度搜索最小高度收益比例。低于该值认为近圆/方向不可靠，回退水平竖直。默认 0.018')
    parser.add_argument('--axis_centerline_min_r2', type=float, default=0.25,
                        help='centerline/hybrid 要求主体中心线拟合R2，越大越保守，默认 0.25')
    parser.add_argument('--axis_centerline_min_shift', type=float, default=0.075,
                        help='centerline/hybrid 要求上下主体中心水平位移/果实高度比例，越大越保守，默认 0.075')
    parser.add_argument('--axis_centerline_width_ratio', type=float, default=0.30,
                        help='centerline 估计时保留主体行的宽度阈值比例，默认 0.30')
    args = parser.parse_args()

    img_paths = collect_images(args.input)
    if not img_paths:
        print('未找到可处理的图片。')
        return

    all_df = []
    success = 0
    total = len(img_paths)
    print(f'共检测到 {total} 张图片，开始批量处理...')
    print(f'参考比例尺设置: ref_color={args.ref_color}, ref_shape={args.ref_shape}, ref_position={args.ref_position}, ref_mode={args.ref_mode}, ref_cm={args.ref_cm}')
    print(f'Excel 输出设置: excel_if_exists={args.excel_if_exists}')
    print(f'颜色提取设置: color_exclude_green={args.color_exclude_green}, color_patch_min_area={args.color_patch_min_area}')
    print(f'去蒂叶/颈部保护设置: top_width_ratio={args.top_width_ratio}, stem_margin_ratio={args.stem_margin_ratio}, neck_protect={args.neck_protect}, pear_aspect_threshold={args.pear_aspect_threshold}, stem_open_ratio={args.stem_open_ratio}, stem_green_remove={args.stem_green_remove}, stem_green_top_ratio={args.stem_green_top_ratio}')
    print(f'轴测量设置: axis_mode={args.axis_mode}, axis_estimator={args.axis_estimator}, axis_length_method={args.axis_length_method}, axis_angle_threshold={args.axis_angle_threshold}, axis_scan_min_gain={args.axis_scan_min_gain}, axis_center_bias={args.axis_center_bias}, axis_center_tolerance={args.axis_center_tolerance}, axis_centerline_min_r2={args.axis_centerline_min_r2}, axis_centerline_min_shift={args.axis_centerline_min_shift}')
    for idx, img_path in enumerate(img_paths, start=1):
        try:
            print(f'[{idx}/{total}] 正在处理: {os.path.basename(img_path)}')
            df, img_out = process_one_image(
                img_path,
                args.output_dir,
                args.ref_cm,
                args.ref_mode,
                args.debug,
                top_width_ratio=args.top_width_ratio,
                stem_margin_ratio=args.stem_margin_ratio,
                neck_protect=args.neck_protect,
                pear_aspect_threshold=args.pear_aspect_threshold,
                stem_open_ratio=args.stem_open_ratio,
                stem_green_remove=args.stem_green_remove,
                stem_green_top_ratio=args.stem_green_top_ratio,
                ref_color=args.ref_color,
                ref_shape=args.ref_shape,
                ref_position=args.ref_position,
                color_patch_min_area=args.color_patch_min_area,
                color_exclude_green=args.color_exclude_green,
                color_standard_rgb=args.color_standard_rgb,
                axis_mode=args.axis_mode,
                axis_angle_threshold=args.axis_angle_threshold,
                axis_min_confidence=args.axis_min_confidence,
                axis_min_elongation=args.axis_min_elongation,
                axis_center_bias=args.axis_center_bias,
                axis_center_tolerance=args.axis_center_tolerance,
                axis_estimator=args.axis_estimator,
                axis_length_method=args.axis_length_method,
                axis_scan_max_angle=args.axis_scan_max_angle,
                axis_scan_step=args.axis_scan_step,
                axis_scan_min_gain=args.axis_scan_min_gain,
                axis_centerline_min_r2=args.axis_centerline_min_r2,
                axis_centerline_min_shift=args.axis_centerline_min_shift,
                axis_centerline_width_ratio=args.axis_centerline_width_ratio,
            )
            all_df.append(df)
            success += 1
            print(f'[OK] {os.path.basename(img_path)} -> {img_out}')
        except Exception as e:
            print(f'[FAILED] {os.path.basename(img_path)}: {e}')

    if success == 0:
        print('\n没有成功处理的图片。')
        return

    all_df = pd.concat(all_df, ignore_index=True)
    excel_path = os.path.join(args.output_dir, '测量结果汇总.xlsx')
    excel_path = resolve_excel_output_path(excel_path, args.excel_if_exists)
    save_summary_excel(all_df, excel_path)
    print(f'\n全部完成。输出内容包括：')
    print(f'1) 标注后的图片 -> {args.output_dir}')
    print(f'2) 汇总 Excel -> {excel_path}')
    if args.debug:
        print(f'3) debug_color_patch 图片 -> {args.output_dir}')


if __name__ == '__main__':
    main()
