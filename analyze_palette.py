"""Find representative painting colors at a chosen LEGO mosaic resolution."""

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image

from mosaic_colors import format_hex_color, parse_hex_color, rgb_to_oklab, terminal_swatch
from mosaic_dither import blend_cover_rules
from mosaic_image import sample_image
from mosaic_minimum import minimum_cover
from mosaic_palette import GRID_SIZES, PALETTE_VERSION, save_palette


DEFAULT_BLEND_TOLERANCE = 0.045


def _neighbor_contrast(lab):
    total = np.zeros(lab.shape[:2])
    neighbors = np.zeros(lab.shape[:2], dtype=np.int16)
    for axis in (0, 1):
        distances = np.linalg.norm(np.diff(lab, axis=axis), axis=-1)
        first = (slice(None, -1), slice(None)) if axis == 0 else (slice(None), slice(None, -1))
        second = (slice(1, None), slice(None)) if axis == 0 else (slice(None), slice(1, None))
        total[first] += distances
        total[second] += distances
        neighbors[first] += 1
        neighbors[second] += 1
    return np.divide(total, neighbors, out=total, where=neighbors > 0)


def _candidate_groups(rgb, lab, requested, minimum_cells):
    # Start with visually similar groups. Split them more finely if a small gamut
    # would otherwise use fewer colors than requested.
    coarse_to_fine = [np.rint(lab / step) for step in (0.045, 0.030, 0.015)]
    best = None
    best_count = -1
    for keys in (*coarse_to_fine, rgb):
        _, membership, counts = np.unique(
            keys, axis=0, return_inverse=True, return_counts=True
        )
        eligible_count = np.count_nonzero(counts >= minimum_cells)
        if eligible_count > best_count:
            best = (membership, counts)
            best_count = eligible_count
        if eligible_count >= requested:
            break
    return best


def _pick_colors(lab, scores, number):
    # Give chromatic differences more weight so gray-to-brown gradations do not
    # crowd out a smaller patch with a distinct hue.
    colors = lab * np.array([0.5, 1.0, 1.0])
    similar_distance = 0.12
    distinct_distance = 0.15
    remaining = scores.copy()
    nearest = np.full(len(colors), np.inf)
    similar_count = np.zeros(len(colors), dtype=np.intp)
    selection = []
    for _ in range(number):
        separation = np.clip(nearest / distinct_distance, 0.12, 1.0) ** 1.5
        ranking = remaining * separation
        # A second shade adds depth. Defer a third nearby shade while other
        # candidates are available, then fill the requested count as usual.
        has_room = (remaining >= 0) & (similar_count < 2)
        if has_room.any():
            ranking[~has_room] = -1
        index = int(np.argmax(ranking))
        selection.append(index)
        remaining[index] = -1
        distance = np.linalg.norm(colors - colors[index], axis=-1)
        nearest = np.minimum(nearest, distance)
        similar_count += distance < similar_distance
    return selection


def analyze_colors(rgb, art_mask, requested, min_coverage, accent_weight):
    """Find source colors that account for coverage and visually strong accents."""
    colors, _ = _analyze_colors(rgb, art_mask, requested, min_coverage, accent_weight)
    return colors


def _analyze_colors(rgb, art_mask, requested, min_coverage, accent_weight, blend_tolerance=DEFAULT_BLEND_TOLERANCE):
    # Centered padding leaves a rectangular painting area. Excluding the padding
    # keeps the border out of both the coverage and local-contrast calculations.
    art = rgb[art_mask.any(axis=1)][:, art_mask.any(axis=0)]
    art_lab = rgb_to_oklab(art)
    flat_rgb = art.reshape(-1, 3)
    flat_lab = art_lab.reshape(-1, 3)
    local_contrast = _neighbor_contrast(art_lab).ravel()

    minimum_cells = max(1, math.ceil(len(flat_rgb) * min_coverage / 100))
    # Minimum mode uses the coarsest grouping with qualifying colors.
    groups_needed = 1 if requested == "min" else requested
    membership, counts = _candidate_groups(flat_rgb, flat_lab, groups_needed, minimum_cells)
    eligible = counts >= minimum_cells
    if not eligible.any():
        raise ValueError(
            f"No color group meets the {min_coverage:g}% minimum coverage. "
            "Try a lower --min-coverage."
        )

    centers = np.zeros((len(counts), 3))
    np.add.at(centers, membership, flat_lab)
    centers /= counts[:, None]
    distance_to_center = np.linalg.norm(flat_lab - centers[membership], axis=-1)
    closest_first = np.argsort(distance_to_center, kind="stable")
    _, first_in_group = np.unique(membership[closest_first], return_index=True)
    representative = closest_first[first_in_group][eligible]

    coverage = counts[eligible] / len(flat_rgb)
    chroma = np.linalg.norm(centers[eligible, 1:], axis=-1)
    contrast_total = np.bincount(membership, weights=local_contrast)
    contrast = contrast_total[eligible] / counts[eligible]
    prominence = (chroma / 0.18 + contrast / 0.16) / 2
    scores = np.sqrt(coverage) * (
        1 / (1 + accent_weight) + prominence * (accent_weight / (1 + accent_weight))
    )
    analysis = {"min_coverage_percent": min_coverage, "accent_weight": accent_weight}
    if requested == "min":
        priority = np.argsort(-scores, kind="stable")
        rules = blend_cover_rules(flat_rgb[representative[priority]], blend_tolerance)
        selected, optimal = minimum_cover(rules)
        selection = priority[sorted(selected)]
        analysis.update({
            "mode": "minimum",
            "blend_tolerance": blend_tolerance,
            "qualifying_colors": len(coverage),
            "optimal": optimal,
        })
    else:
        selection = _pick_colors(centers[eligible], scores, min(requested, len(coverage)))

    colors = []
    for index in selection:
        # Pick an observed grid color so each distinct source has a matching cell.
        color = format_hex_color(flat_rgb[representative[index]])
        colors.append({
            "source": color,
            "target": color,
            "coverage_percent": round(float(coverage[index] * 100), 4),
            "prominence": round(float(prominence[index]), 4),
        })
    return colors, analysis


def _color_request(value):
    if value.lower() == "min":
        return "min"
    try:
        return int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("enter a whole number or 'min'") from error


def add_analysis_options(parser):
    parser.add_argument("--size", required=True, type=int, choices=GRID_SIZES, help="studs per side")
    parser.add_argument("--colors", required=True, type=_color_request, metavar="COUNT|MIN",
                        help="number of painting colors, or 'min' to minimize through checkerboard blends")
    parser.add_argument("--blend-tolerance", type=float,
                        help=f"maximum OKLab color difference for --colors min (default {DEFAULT_BLEND_TOLERANCE})")
    parser.add_argument("--frame", choices=("crop", "pad"), default="crop", help="how to make the image square (default: crop)")
    parser.add_argument("--crop-center", type=float, nargs=2, metavar=("X", "Y"), help="crop position from 0 to 1 on each axis (default: 0.5 0.5)")
    parser.add_argument("--border", help="solid hex color for padding (default: #FFFFFF)")
    parser.add_argument("--min-coverage", type=float, default=0.5, help="minimum percent of painting cells covered by a color group (default: 0.5)")
    parser.add_argument("--accent-weight", type=float, default=1.0, help="weight for vividness and local contrast (default 1, use 0 to prioritize area)")


def analyze_image(args):
    """Build a palette from the shared image and analysis arguments."""
    if args.colors != "min" and not 1 <= args.colors <= args.size**2:
        raise ValueError(f"--colors must be between 1 and {args.size**2} for this grid.")
    blend_tolerance = getattr(args, "blend_tolerance", None)
    if blend_tolerance is not None:
        if args.colors != "min":
            raise ValueError("--blend-tolerance requires --colors min.")
        if not math.isfinite(blend_tolerance) or blend_tolerance < 0:
            raise ValueError("--blend-tolerance must be a finite number of at least 0.")
    else:
        blend_tolerance = DEFAULT_BLEND_TOLERANCE
    if not 0 <= args.min_coverage <= 100:
        raise ValueError("--min-coverage must be a percentage from 0 to 100.")
    if not math.isfinite(args.accent_weight) or args.accent_weight < 0:
        raise ValueError("--accent-weight must be a finite number of at least 0.")
    if args.frame == "pad" and args.crop_center is not None:
        raise ValueError("--crop-center requires --frame crop.")
    if args.frame == "crop" and args.border is not None:
        raise ValueError("--border requires --frame pad.")

    if args.frame == "pad":
        border = format_hex_color(parse_hex_color("#FFFFFF" if args.border is None else args.border))
        framing = {"mode": "pad", "border": border}
    else:
        center = args.crop_center or [0.5, 0.5]
        if not all(0 <= coordinate <= 1 for coordinate in center):
            raise ValueError("--crop-center coordinates must be between 0 and 1.")
        framing = {"mode": "crop", "center": center}

    rgb, art_mask = sample_image(args.image, args.size, framing)
    colors, analysis = _analyze_colors(
        rgb, art_mask, args.colors, args.min_coverage, args.accent_weight, blend_tolerance
    )
    return {
        "version": PALETTE_VERSION,
        "grid_size": args.size,
        "requested_colors": len(colors) if args.colors == "min" else args.colors,
        "framing": framing,
        "analysis": analysis,
        "colors": colors,
    }


def print_palette_summary(palette, output):
    colors = palette["colors"]
    size = palette["grid_size"]
    requested = palette["requested_colors"]
    print(f"Saved {len(colors)} painting colors for a {size}x{size} mosaic to {output}")
    for index, row in enumerate(colors, 1):
        color = row["source"]
        swatch = terminal_swatch(color)
        label = f"{swatch} {color}" if swatch else color
        print(f"{index:3d}. {label}  {row['coverage_percent']:6.2f}% coverage")
    analysis = palette.get("analysis", {})
    if analysis.get("mode") == "minimum":
        status = "Minimum" if analysis["optimal"] else "Smallest palette found"
        print(
            f"{status} at tolerance {analysis['blend_tolerance']:g}: "
            f"{len(colors)} tile colors cover {analysis['qualifying_colors']} qualifying shades."
        )
    elif len(colors) < requested:
        print(f"Requested {requested} colors. Found {len(colors)} at the current coverage threshold.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="source painting image (.png, .jpg, or .jpeg)")
    add_analysis_options(parser)
    parser.add_argument("-o", "--output", type=Path, default=Path("palette.json"), help="palette JSON path")
    args = parser.parse_args(argv)

    try:
        if args.image.resolve() == args.output.resolve():
            raise ValueError("The palette output cannot overwrite the source image.")
        palette = analyze_image(args)
        save_palette(args.output, palette)
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        parser.error(str(error))

    print_palette_summary(palette, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
