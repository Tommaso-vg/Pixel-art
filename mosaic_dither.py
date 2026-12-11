"""Ordered dithering with two existing tile colors per mixture."""

import numpy as np

from mosaic_colors import linear_rgb_to_oklab, srgb_to_linear_rgb


# Thresholds are tied to the tile grid so adjacent regions share the same phase.
_BAYER = np.array([
    [0, 8, 2, 10],
    [12, 4, 14, 6],
    [3, 11, 1, 9],
    [15, 7, 13, 5],
])
_FRACTIONS = np.arange(1, _BAYER.size) / _BAYER.size
_FULL_PALETTE_LIMIT = 16
_NEARBY_COLORS = 8
_DISTANCE_BATCH = 262_144
_BASE_BLEND_MIN_GAIN = 0.035  # Avoid patterning a shape for a marginal OKLab improvement.


def _distance_offsets(samples, candidates):
    # The squared norm of each sample is constant across its candidates.
    dots = np.einsum("ij,kj->ik", samples, candidates)
    return np.sum(candidates**2, axis=1) - 2 * dots


def _pair_mixtures(palette_linear, left, right):
    starts = palette_linear[left][..., None, :]
    change = palette_linear[right][..., None, :] - starts
    return linear_rgb_to_oklab(starts + change * _FRACTIONS[:, None])


def blend_cover_rules(palette_rgb, tolerance):
    """List the solid colors or checkerboard pairs that can stand in for each color."""
    palette_linear = srgb_to_linear_rgb(palette_rgb)
    palette_lab = linear_rgb_to_oklab(palette_linear)
    count = len(palette_lab)
    bits = [1 << index for index in range(count)]
    limit = tolerance * tolerance + 1e-14
    distances = palette_lab[:, None] - palette_lab[None, :]
    solid_matches = np.sum(distances**2, axis=-1) <= limit
    rules = [[bits[index] for index in np.flatnonzero(row)] for row in solid_matches]
    if solid_matches.all(axis=0).any():
        return rules

    left, right = np.triu_indices(count, k=1)
    batch_size = max(1, _DISTANCE_BATCH // (count * len(_FRACTIONS)))
    for start in range(0, len(left), batch_size):
        stop = start + batch_size
        first, second = left[start:stop], right[start:stop]
        mixtures = _pair_mixtures(palette_linear, first, second)
        differences = palette_lab[:, None, None] - mixtures[None, :]
        best_error = np.einsum("...i,...i->...", differences, differences).min(axis=-1)
        # A pair adds nothing for a target either endpoint can already cover alone.
        valid = (best_error <= limit) & ~solid_matches[:, first] & ~solid_matches[:, second]
        for target, pair in zip(*np.nonzero(valid), strict=True):
            rules[target].append(bits[first[pair]] | bits[second[pair]])
    return rules


def _full_palette_blends(samples, palette_linear):
    left, right = np.triu_indices(len(palette_linear), k=1)
    blends = _pair_mixtures(palette_linear, left, right).reshape(-1, 3)
    batch_size = _DISTANCE_BATCH // len(blends)
    for start in range(0, len(samples), batch_size):
        stop = start + batch_size
        batch = samples[start:stop]
        closest = np.argmin(_distance_offsets(batch, blends), axis=1)
        pairs, levels = np.divmod(closest, len(_FRACTIONS))
        yield slice(start, stop), left[pairs], right[pairs], levels + 1, blends[closest]


def _nearby_palette_blends(samples, palette_linear, palette_lab, anchors=None):
    # Shortlist endpoints per sample when enumerating the entire palette would
    # grow quadratically. Order those indices to keep the dither phase stable.
    left_columns, right_columns = np.triu_indices(_NEARBY_COLORS, k=1)
    batch_size = min(128, max(1, _DISTANCE_BATCH // len(palette_lab)))
    for start in range(0, len(samples), batch_size):
        stop = start + batch_size
        batch = samples[start:stop]
        if len(palette_lab) <= _FULL_PALETTE_LIMIT:
            nearby = np.arange(len(palette_lab))
        else:
            distances = _distance_offsets(batch, palette_lab)
            nearby = np.argpartition(distances, _NEARBY_COLORS - 1, axis=1)[:, :_NEARBY_COLORS]
            nearby.sort(axis=1)
        if anchors is None:
            left, right = nearby[:, left_columns], nearby[:, right_columns]
        else:
            base = anchors[start:stop, None]
            left, right = np.minimum(base, nearby), np.maximum(base, nearby)
        blends = _pair_mixtures(palette_linear, left, right).reshape(len(batch), -1, 3)
        closest = np.argmin(np.sum((blends - batch[:, None, :]) ** 2, axis=-1), axis=1)
        pairs, levels = np.divmod(closest, len(_FRACTIONS))
        rows = np.arange(len(batch))
        yield slice(start, stop), left[rows, pairs], right[rows, pairs], levels + 1, blends[rows, closest]


def checkerboard_labels(rgb, art_mask, palette_rgb, nearest, *, anchor_to_base=False):
    """Use linear-light mixtures to select palette labels with an ordered pattern."""
    result = nearest.copy()
    if len(palette_rgb) < 2:
        return result

    sample_rgb = rgb[art_mask]
    solid_labels = nearest[art_mask]
    # Exact palette matches are already optimal and stay solid.
    eligible = np.any(sample_rgb != palette_rgb[solid_labels], axis=1)
    if not eligible.any():
        return result

    rows, cols = np.nonzero(art_mask)
    rows, cols = rows[eligible], cols[eligible]
    thresholds = _BAYER[rows % _BAYER.shape[0], cols % _BAYER.shape[1]]
    samples = linear_rgb_to_oklab(srgb_to_linear_rgb(sample_rgb[eligible]))
    palette_linear = srgb_to_linear_rgb(palette_rgb)
    palette_lab = linear_rgb_to_oklab(palette_linear)
    solid_error = np.sum((samples - palette_lab[solid_labels[eligible]]) ** 2, axis=1)

    if anchor_to_base:
        solid_error = np.maximum(0, np.sqrt(solid_error) - _BASE_BLEND_MIN_GAIN) ** 2
        candidates = _nearby_palette_blends(samples, palette_linear, palette_lab, solid_labels[eligible])
    elif len(palette_rgb) <= _FULL_PALETTE_LIMIT:
        candidates = _full_palette_blends(samples, palette_linear)
    else:
        candidates = _nearby_palette_blends(samples, palette_linear, palette_lab)

    for batch, left, right, levels, mixture_lab in candidates:
        blend_error = np.sum((samples[batch] - mixture_lab) ** 2, axis=1)
        better = blend_error < solid_error[batch]
        blend_labels = np.where(thresholds[batch] < levels, right, left)
        result[rows[batch][better], cols[batch][better]] = blend_labels[better]
    return result
