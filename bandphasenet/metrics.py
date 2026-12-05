"""Pooled foreground metrics and validation-only selection on native annotation grids."""

import cv2
import numpy as np
from .inference import codes, probabilities


def histogram(model, images, truth, device, batch_size=6):
    hist = np.zeros((2, 256), np.int64)
    for field, gold in zip(
        probabilities(model, images, device, batch_size), truth, strict=True
    ):
        score = codes(
            cv2.resize(
                field, (gold.shape[1], gold.shape[0]), interpolation=cv2.INTER_LINEAR
            )
        )
        hist[0] += np.bincount(score.ravel(), minlength=256)
        hist[1] += np.bincount(score[gold], minlength=256)
    return hist


def dice_curve(hist):
    predicted, hit = hist[:, ::-1].cumsum(1)[:, ::-1]
    return 200 * hit / np.maximum(1, predicted + hist[1].sum())


def validation_cut(hist):
    curve = dice_curve(hist)
    cut = int(1 + np.flatnonzero(curve[1:] == curve[1:].max())[-1])
    return cut, float(curve[cut])


def scores(hist, cut):
    tp = int(hist[1, cut:].sum())
    pred = int(hist[0, cut:].sum())
    gold = int(hist[1].sum())
    return dict(
        cut=cut,
        tp=tp,
        fp=pred - tp,
        fn=gold - tp,
        dice=200 * tp / max(1, pred + gold),
        iou=100 * tp / max(1, pred + gold - tp),
    )
