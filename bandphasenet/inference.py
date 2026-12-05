"""Field and sliding-window probabilities at the original image resolution."""

import cv2
import numpy as np
import torch
from .runtime import autocast


@torch.inference_mode()
def probabilities(model, images, device, batch_size=6):
    for start in range(0, len(images), batch_size):
        tensor = torch.from_numpy(
            np.ascontiguousarray(images[start : start + batch_size])
        )[:, None].to(device)
        with autocast(device):
            batch = model(tensor).float().sigmoid()[:, 0].cpu().numpy()
        yield from batch


def starts(length):
    if length <= 512:
        return [0]
    return list(range(0, length - 512, 384)) + [length - 512]


def native_probability(model, image, device, tiles=False, batch_size=4):
    h, w = image.shape
    if not tiles:
        field = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
        p = next(probabilities(model, field[None], device, 1))
        return cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)
    boxes = [
        (y, x, min(y + 512, h), min(x + 512, w)) for y in starts(h) for x in starts(w)
    ]
    merged = np.zeros((h, w), np.float32)
    hits = np.zeros((h, w), np.int32)
    for i in range(0, len(boxes), batch_size):
        group = boxes[i : i + batch_size]
        fields = np.stack(
            [
                cv2.resize(image[y:y2, x:x2], (256, 256), interpolation=cv2.INTER_AREA)
                for y, x, y2, x2 in group
            ]
        )
        for (y, x, y2, x2), p in zip(
            group, probabilities(model, fields, device, batch_size)
        ):
            merged[y:y2, x:x2] += cv2.resize(
                p, (x2 - x, y2 - y), interpolation=cv2.INTER_LINEAR
            )
            hits[y:y2, x:x2] += 1
    merged /= hits
    return merged


def codes(prob):
    return np.rint(255 * np.clip(prob, 0, 1)).astype(np.uint8)
