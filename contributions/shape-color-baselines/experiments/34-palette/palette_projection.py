"""Fit connected primary-color bands to an SDXL prediction with fixed RGB totals."""

import numpy as np


PALETTE = np.array([[1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)


def path_match(cost):
    """Find one vertically connected path per band through per-row placement costs."""
    height, bands, width = cost.shape
    window = 4
    movement = 0.07 * np.abs(np.arange(-window, window + 1))
    previous = cost[0]
    links = np.zeros(cost.shape, dtype=np.int8)
    columns = np.arange(width)
    for row in range(1, height):
        padded = np.pad(previous, ((0, 0), (window, window)), constant_values=np.inf)
        alternatives = np.lib.stride_tricks.sliding_window_view(padded, 2 * window + 1, axis=-1) + movement
        winners = alternatives.argmin(axis=-1)
        links[row] = winners - window
        previous = cost[row] + np.take_along_axis(alternatives, winners[..., None], axis=-1)[..., 0]
    path = np.empty((height, bands), dtype=int)
    path[-1] = previous.argmin(axis=-1)
    for row in range(height-1, 0, -1):
        path[row-1] = path[row] + links[row, np.arange(bands), path[row]]
    return path


def project(rgb, target, *, center_radius=None, smoothing=11):
    """Return a raster with the target row-wise RGB means and palette-separated intervals."""
    height, width, _ = rgb.shape
    bands = target.shape[1]
    pitch = width // bands
    assert target.shape == (height, bands, 3) and width % bands == 0
    white = target.min(axis=-1, keepdims=True)
    widths = pitch * np.concatenate((white, target - white), axis=-1)
    ends = widths.cumsum(axis=-1)
    left_edges = ends - widths
    proposal = rgb.reshape(height, bands, pitch, 3)

    # Relative cost of turning a black pixel into each of the four emitting colors.
    palette_cost = np.sum(PALETTE**2, axis=-1) - 2 * (proposal @ PALETTE.T)
    prefix = np.pad(palette_cost.cumsum(axis=2), ((0,0),(0,0),(1,0),(0,0)))
    sites = np.arange(pitch)[None,None,:]
    cost = np.zeros((height,bands,pitch), dtype=np.float32)
    for i in range(len(PALETTE)):
        a = (sites + np.rint(left_edges[..., i, None])).astype(int).clip(0, pitch)
        b = (sites + np.rint(ends[..., i, None])).astype(int).clip(0, pitch)
        cost += np.take_along_axis(prefix[..., i], b, axis=2) - np.take_along_axis(prefix[..., i], a, axis=2)
    inside = (sites >= 1) & ((sites + ends[..., -1, None]) <= pitch - 1)
    if center_radius is not None:
        center = (pitch - ends[..., -1]) / 2
        inside &= np.abs(sites - center[..., None]) <= center_radius
    cost = np.where(inside, cost, np.inf)
    assert np.all(inside.any(axis=2))
    path = path_match(cost)
    pad = smoothing // 2
    padded = np.pad(path.astype(np.float32), ((pad, pad), (0, 0)), mode="edge")
    path = np.lib.stride_tricks.sliding_window_view(padded, smoothing, axis=0).mean(axis=-1)
    low, high = 1, pitch - 1 - ends[..., -1]
    if center_radius is not None:
        low = np.maximum(low, center - center_radius)
        high = np.minimum(high, center + center_radius)
    path = np.clip(path, low, high)

    left = path[..., None] + left_edges
    right = path[..., None] + ends
    x = np.arange(pitch)[None, None, None, :]
    coverage = np.maximum(0, np.minimum(x + 1, right[..., None]) - np.maximum(x, left[..., None]))
    rendered = np.einsum("hbkx,kc->hbxc", coverage, PALETTE)
    assert np.max(np.abs(rendered.mean(axis=2)-target)) < 5e-6
    return rendered.reshape(height, width, 3).astype(np.float32)
