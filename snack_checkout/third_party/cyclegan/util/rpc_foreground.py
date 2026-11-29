"""Foreground masks for RPC Syn images on the default uniform gray background."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def background_artifact_loss(fake, foreground, bounds):
    """Suppress repeated fine edges on the table and out-of-range colour on distant tiles."""
    horizontal = F.max_pool2d(foreground, (1, 17), stride=1, padding=(0, 8))
    far = 1 - F.max_pool2d(horizontal, (17, 1), stride=1, padding=(8, 0))
    weight = (1 - foreground) * (0.35 + 0.65 * far)
    curvature = fake.new_zeros(())
    for rgb, weights in ((fake, weight), (fake.transpose(2, 3), weight.transpose(2, 3))):
        # All three pixels must belong to the background; ramps cast by shadows cost zero.
        valid = torch.minimum(torch.minimum(weights[..., :-2], weights[..., 1:-1]), weights[..., 2:])
        second = rgb[..., :-2] - 2 * rgb[..., 1:-1] + rgb[..., 2:]
        curvature = curvature + (second.abs() * valid).sum() / (3 * valid.sum()).clamp_min(1)
    r, g, b = F.avg_pool2d(fake, 16, stride=16).unbind(1)
    colour = torch.stack((0.299 * r + 0.587 * g + 0.114 * b, r - g, b - g), dim=1)
    valid = 1 - F.max_pool2d(1 - far, 16, stride=16)
    outside = (bounds[0] - colour).relu() + (colour - bounds[1]).relu()
    return curvature * 0.5 + (outside * valid).sum() / (3 * valid.sum()).clamp_min(1)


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
