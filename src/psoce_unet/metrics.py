"""Segmentation metrics for training and evaluation."""
from __future__ import annotations

import numpy as np
import tensorflow as tf
import tensorflow.keras.backend as K
from scipy.ndimage import binary_erosion
from scipy.spatial.distance import cdist

SMOOTH = 1e-6


def dice_coef_tf(y_true, y_pred, smooth: float = SMOOTH):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2.0 * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)


def dice_loss(y_true, y_pred):
    return 1.0 - dice_coef_tf(y_true, y_pred)


def jaccard_index_tf(y_true, y_pred, smooth: float = SMOOTH):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    union = K.sum(y_true_f) + K.sum(y_pred_f) - intersection
    return (intersection + smooth) / (union + smooth)


def binarize(mask: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    return (np.squeeze(mask) >= threshold).astype(np.uint8)


def dice_np(y_true: np.ndarray, y_pred: np.ndarray, smooth: float = SMOOTH) -> float:
    y_true = binarize(y_true, threshold=0.5)
    y_pred = binarize(y_pred, threshold=0.5)
    intersection = np.sum(y_true * y_pred)
    return float((2.0 * intersection + smooth) / (np.sum(y_true) + np.sum(y_pred) + smooth))


def jaccard_np(y_true: np.ndarray, y_pred: np.ndarray, smooth: float = SMOOTH) -> float:
    y_true = binarize(y_true, threshold=0.5)
    y_pred = binarize(y_pred, threshold=0.5)
    intersection = np.sum(y_true * y_pred)
    union = np.sum(y_true) + np.sum(y_pred) - intersection
    return float((intersection + smooth) / (union + smooth))


def _surface_points(mask: np.ndarray) -> np.ndarray:
    mask = binarize(mask)
    if mask.sum() == 0:
        return np.empty((0, 2), dtype=np.int64)
    eroded = binary_erosion(mask)
    surface = mask ^ eroded
    return np.argwhere(surface > 0)


def hausdorff_distance(mask_true: np.ndarray, mask_pred: np.ndarray) -> float:
    a = _surface_points(mask_true)
    b = _surface_points(mask_pred)
    if len(a) == 0 or len(b) == 0:
        return float("inf")
    distances = cdist(a, b)
    return float(max(distances.min(axis=1).max(), distances.min(axis=0).max()))


def hd95(mask_true: np.ndarray, mask_pred: np.ndarray) -> float:
    a = _surface_points(mask_true)
    b = _surface_points(mask_pred)
    if len(a) == 0 or len(b) == 0:
        return float("inf")
    distances = cdist(a, b)
    forward = distances.min(axis=1)
    backward = distances.min(axis=0)
    return float(np.percentile(np.concatenate([forward, backward]), 95))


def assd(mask_true: np.ndarray, mask_pred: np.ndarray) -> float:
    a = _surface_points(mask_true)
    b = _surface_points(mask_pred)
    if len(a) == 0 or len(b) == 0:
        return float("inf")
    distances = cdist(a, b)
    return float((distances.min(axis=1).mean() + distances.min(axis=0).mean()) / 2.0)


def evaluate_prediction(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = binarize(y_prob, threshold=threshold)
    y_true_bin = binarize(y_true, threshold=0.5)
    return {
        "DSC": dice_np(y_true_bin, y_pred),
        "JI": jaccard_np(y_true_bin, y_pred),
        "HD": hausdorff_distance(y_true_bin, y_pred),
        "HD95": hd95(y_true_bin, y_pred),
        "ASSD": assd(y_true_bin, y_pred),
    }
