"""Mask extraction and orthographic voxel shadows for the fixed pilot."""

from math import cos, radians, sin

import numpy as np
from PIL import Image
from scipy import ndimage


def largest_component(mask, connectivity):
    labels, count = ndimage.label(
        mask, structure=ndimage.generate_binary_structure(mask.ndim, connectivity)
    )
    if not count:
        return mask.copy()
    sizes = np.bincount(labels.ravel())[1:]
    return labels == (sizes.argmax() + 1)


def extract_mask(image):
    foreground = np.asarray(image.convert("L")) < 128
    component = largest_component(foreground, 2)
    occupancy = float(foreground.mean())
    share = int(component.sum()) / max(1, int(foreground.sum()))
    if not 0.02 <= occupancy <= 0.80:
        raise ValueError(f"Foreground occupancy {occupancy:.3f} outside [0.02, 0.80]")
    if share < 0.80:
        raise ValueError(f"Largest component share {share:.3f} below 0.80")
    return component, {"occupancy": occupancy, "foreground_share": share}


def normalize_masks(key, bird, side):
    crops = []
    for mask in (key, bird):
        rows, cols = np.nonzero(mask)
        crops.append(mask[rows.min():rows.max() + 1, cols.min():cols.max() + 1])
    height = min(80, *(104 * crop.shape[0] // crop.shape[1] for crop in crops))
    if height < 28:
        raise ValueError(f"Common silhouette height {height} below 28 pixels")
    targets = []
    for crop in crops:
        width = max(1, round(height * crop.shape[1] / crop.shape[0]))
        resized = Image.fromarray(crop).resize((width, height), Image.Resampling.NEAREST)
        target = np.zeros((side, side), dtype=bool)
        top, left = (side - height) // 2, (side - width) // 2
        target[top:top + height, left:left + width] = np.asarray(resized)
        targets.append(target)
    return (*targets, height)


def hull(key, bird):
    return key[:, None, :] & bird[:, :, None]


def screen_mask(mask, width):
    extra = width - mask.shape[1]
    return np.pad(mask, ((0, 0), (extra // 2, extra - extra // 2)))


def project_indices(coordinates, side, angle, width):
    z, y, x = coordinates
    center = side // 2
    theta = radians(angle)
    u = np.rint((x - center) * cos(theta) + (y - center) * sin(theta))
    return z, u.astype(np.intp) + width // 2


def project(volume, angle, width):
    shadow = np.zeros((volume.shape[0], width), dtype=bool)
    shadow[project_indices(np.nonzero(volume), volume.shape[1], angle, width)] = True
    return shadow


def carve(baseline, key, bird, offset, dilation):
    points = np.nonzero(baseline)
    keep = np.ones(points[0].size, dtype=bool)
    row, col = np.ogrid[-dilation:dilation + 1, -dilation:dilation + 1]
    disk = row**2 + col**2 <= dilation**2
    for center, target in ((0, key), (90, bird)):
        allowed = ndimage.binary_dilation(target, structure=disk)
        for angle in (center - offset, center + offset):
            indices = project_indices(points, baseline.shape[1], angle, target.shape[1])
            keep &= allowed[indices]
    cut = np.zeros_like(baseline)
    cut[tuple(axis[keep] for axis in points)] = True
    return cut


def enclosed_background(mask):
    labels, _ = ndimage.label(~mask)
    border = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    labels[np.isin(labels, border)] = 0
    return labels


def largest_hole(mask, minimum=9):
    labels = enclosed_background(mask)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    label = sizes.argmax()
    return labels == label if sizes[label] >= minimum else None


def retains_hole(mask, target_hole):
    if target_hole is None:
        return False
    labels = enclosed_background(mask)
    counts = np.bincount(labels[target_hole])
    counts[0] = 0
    return bool(2 * counts.max() >= int(target_hole.sum()))
