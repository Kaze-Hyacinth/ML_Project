"""Foreground masks for RPC Syn images on the default uniform gray background."""
import cv2
import numpy as np
import torch


def syn_foreground(source, *, expand=True):
    # Input tensors are CPU RGB images normalized from [0, 255] to [-1, 1].
    gray = 232 / 127.5 - 1
    masks = (source.sub(gray).abs().amax(dim=1) > 12 / 127.5).numpy().astype(np.uint8)
    for mask in masks:
        if expand:
            cv2.dilate(mask, np.ones((5, 5), dtype=np.uint8), dst=mask)
        # Fill enclosed light areas without treating image edges as objects.
        padded = np.pad(mask, 1)
        cv2.floodFill(padded, None, (0, 0), 2)
        mask[:] = padded[1:-1, 1:-1] != 2
    return torch.from_numpy(masks).unsqueeze(1)


def preserve_foreground(rendered, original, hard_mask):
    # Blend inward from the contour. Outside pixels come entirely from the render.
    alpha = []
    for mask in hard_mask[:, 0].numpy():
        distance = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
        alpha.append(np.clip((distance - 1) / 3, 0, 1))
    weight = torch.from_numpy(np.stack(alpha)).unsqueeze(1).to(rendered)
    return torch.where(weight == 1, original, torch.lerp(rendered, original, weight))
