"""Trace connected painting colors and fit their outlines to the tile grid."""

import numpy as np

from mosaic_colors import nearest_colors, rgb_to_oklab


SAMPLES_PER_TILE = 4
_STRONG_EDGE = 0.16  # Perceptual distance in OKLab.


def _connected_regions(colors):
    # Each horizontal run is already connected. Join matching runs on adjacent
    # rows, including diagonal contacts so narrow slanting outlines stay linked.
    height, width = colors.shape
    new_run = np.ones(colors.shape, dtype=bool)
    new_run[:, 1:] = colors[:, 1:] != colors[:, :-1]
    rows, starts = np.nonzero(new_run)
    stops = np.r_[starts[1:], 0]
    stops[stops == 0] = width
    boundaries = np.r_[0, np.cumsum(new_run.sum(axis=1))].tolist()
    run_colors = colors[rows, starts].tolist()
    starts, stops = starts.tolist(), stops.tolist()
    parents = list(range(len(run_colors)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for row in range(1, height):
        above = boundaries[row - 1]
        above_end = boundaries[row]
        for run in range(boundaries[row], boundaries[row + 1]):
            while above < above_end and stops[above] < starts[run]:
                above += 1
            neighbor = above
            while neighbor < above_end and starts[neighbor] <= stops[run]:
                if run_colors[neighbor] == run_colors[run]:
                    parents[root(run)] = root(neighbor)
                neighbor += 1

    _, region = np.unique([root(i) for i in range(len(parents))], return_inverse=True)
    lengths = np.subtract(stops, starts)
    return np.repeat(region, lengths).reshape(colors.shape)


def _strong_boundaries(lab, labels):
    # A contour exactly on a tile boundary has no mixed tiles of its own.
    step = SAMPLES_PER_TILE
    height, width = labels.shape
    horizontal = np.linalg.norm(lab[step::step] - lab[step - 1:-1:step], axis=-1)
    horizontal = horizontal.reshape(height - 1, width, step).mean(axis=-1)
    vertical = np.linalg.norm(lab[:, step::step] - lab[:, step - 1:-1:step], axis=-1)
    vertical = vertical.reshape(height, step, width - 1).mean(axis=1)
    horizontal = (horizontal >= _STRONG_EDGE) & (labels[1:] != labels[:-1])
    vertical = (vertical >= _STRONG_EDGE) & (labels[:, 1:] != labels[:, :-1])
    protected = np.zeros_like(labels, dtype=bool)
    protected[:-1] |= horizontal
    protected[1:] |= horizontal
    protected[:, :-1] |= vertical
    protected[:, 1:] |= vertical
    return protected


def _fit_regions(regions, colors, lab):
    step = SAMPLES_PER_TILE
    height, width = (dimension // step for dimension in regions.shape)
    tile_count = height * width
    region_count = int(regions.max()) + 1
    tile_map = np.repeat(np.arange(tile_count).reshape(height, width), step, axis=0)
    tile_map = np.repeat(tile_map, step, axis=1)
    keys, first, membership, coverage = np.unique(
        (tile_map * region_count + regions).ravel(),
        return_index=True, return_inverse=True, return_counts=True,
    )
    tiles, region = np.divmod(keys, region_count)
    color = colors.ravel()[first]

    most_covered = np.zeros(tile_count, dtype=np.intp)
    np.maximum.at(most_covered, tiles, coverage)
    dominant = coverage == most_covered[tiles]
    winner = np.full(tile_count, len(keys), dtype=np.intp)
    np.minimum.at(winner, tiles[dominant], np.flatnonzero(dominant))

    # Compare real samples at the boundary, rather than the contrast between
    # palette colors, which can exaggerate weak transitions near a color cutoff.
    region_color = np.stack([
        np.bincount(membership, weights=channel) / coverage
        for channel in lab.reshape(-1, 3).T
    ], axis=-1)
    contrast = np.linalg.norm(region_color - region_color[winner[tiles]], axis=-1)
    different_color = color != color[winner[tiles]]
    area = np.bincount(regions.ravel(), minlength=region_count)
    supported = coverage >= step - 1
    ink_detail = (coverage >= 2) & (area[region] >= step) & (contrast >= 0.24)
    strong_overlap = different_color & (contrast >= _STRONG_EDGE) & (supported | ink_detail)
    protected = np.zeros(tile_count, dtype=bool)
    protected[tiles[strong_overlap]] = True

    # Keep both sides of a visible contour solid. Leave the space next to a
    # represented outline available for the shape it surrounds.
    tile_ids = np.pad(np.arange(tile_count).reshape(height, width), 1,
                      constant_values=tile_count)
    adjacent_region = np.r_[region[winner], -1]
    neighbors = (tile_ids[:-2, 1:-1], tile_ids[2:, 1:-1],
                 tile_ids[1:-1, :-2], tile_ids[1:-1, 2:])
    continued = np.zeros(len(keys), dtype=bool)
    for near in neighbors:
        near_tiles = near.ravel()[tiles]
        same_shape = adjacent_region[near_tiles] == region
        protected[near_tiles[same_shape & strong_overlap]] = True
        continued |= same_shape

    # Keep narrow connected shapes even when each tile mostly covers a wider
    # neighbor. Reserve a tile for already visible regions unless a close shade
    # is also present and can carry that part of the shape.
    visible = np.bincount(region[winner], minlength=region_count)
    anchored = np.zeros(tile_count, dtype=bool)
    anchors = np.lexsort((-coverage[winner], region[winner]))
    _, first_anchor = np.unique(region[winner[anchors]], return_index=True)
    anchored[anchors[first_anchor]] = True
    close_shade = different_color & supported & (contrast < 0.10)
    anchored[tiles[close_shade]] = False
    footprint = np.bincount(region, minlength=region_count)
    narrow = area * 2 <= footprint * step**2
    rescue = strong_overlap & (narrow[region] | (visible[region] == 0))
    rescue &= ~anchored[tiles] & ~continued
    options = np.flatnonzero(rescue)
    scores = coverage[options] * contrast[options]
    ordered = options[np.lexsort((-scores, tiles[options]))]
    _, best_option = np.unique(tiles[ordered], return_index=True)
    chosen = ordered[best_option]
    winner[tiles[chosen]] = chosen

    labels = color[winner].reshape(height, width)
    protected = protected.reshape(height, width)
    protected |= _strong_boundaries(lab, labels)
    return labels, protected


def trace_shapes(detail_rgb, art_mask, source_rgb):
    """Return tile labels and a mask where strong outlines should stay solid."""
    labels = np.full(art_mask.shape, -1, dtype=np.intp)
    protected = np.zeros_like(art_mask)
    rows, cols = np.nonzero(art_mask)
    if not len(rows):
        return labels, protected

    top, bottom = rows.min(), rows.max() + 1
    left, right = cols.min(), cols.max() + 1
    step = SAMPLES_PER_TILE
    lab = rgb_to_oklab(detail_rgb[top * step:bottom * step, left * step:right * step])
    colors = nearest_colors(lab.reshape(-1, 3), rgb_to_oklab(source_rgb)).reshape(lab.shape[:2])
    regions = _connected_regions(colors)
    art_labels, art_protected = _fit_regions(regions, colors, lab)
    labels[top:bottom, left:right] = art_labels
    protected[top:bottom, left:right] = art_protected
    labels[~art_mask] = -1
    protected[~art_mask] = False
    return labels, protected
