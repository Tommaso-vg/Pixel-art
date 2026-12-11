"""Convert a painting and an edited palette into a tile mosaic."""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from mosaic_colors import format_hex_color, nearest_colors, parse_hex_color, rgb_to_oklab
from mosaic_dither import checkerboard_labels
from mosaic_image import sample_image
from mosaic_palette import load_palette, save_palette
from mosaic_shapes import SAMPLES_PER_TILE, trace_shapes


def _dither(samples, art_mask, colors, nearest):
    """Diffuse the OKLab error on the source painting with Floyd–Steinberg weights."""
    working = samples.copy()
    labels = nearest.copy()
    height, width = art_mask.shape
    diffusion = ((0, 1, 7 / 16), (1, -1, 3 / 16), (1, 0, 5 / 16), (1, 1, 1 / 16))
    for row, col in np.argwhere(art_mask):
        differences = working[row, col] - colors
        index = np.argmin(np.sum(differences ** 2, axis=1))
        labels[row, col] = index

        for dy, dx, weight in diffusion:
            y, x = row + dy, col + dx
            if y < height and 0 <= x < width and art_mask[y, x]:
                working[y, x] += differences[index] * weight

    # If dithering erased a color, reserve one nearest cell per selected color.
    closest = nearest[art_mask]
    dithered = labels[art_mask]
    required = np.unique(closest)
    if not np.all(np.isin(required, dithered)):
        errors = np.sum((samples[art_mask] - colors[closest]) ** 2, axis=1)
        for index in required:
            candidates = np.flatnonzero(closest == index)
            if not np.any(dithered[candidates] == index):
                dithered[candidates[np.argmin(errors[candidates])]] = index
        labels[art_mask] = dithered
    return labels


def render_grid(image_path, palette, dither=False, *, checkerboard=False, shapes=False):
    """Map source colors to edited colors and return the grid and its painting color count."""
    grid, painting_colors, _ = _render_grids(
        image_path, palette, dither=dither, checkerboard=checkerboard, shapes=shapes
    )
    return grid, painting_colors


def _render_grids(image_path, palette, *, dither=False, checkerboard=False, shapes=False):
    size = palette["grid_size"]
    source_rgb = np.array([parse_hex_color(row["source"]) for row in palette["colors"]], dtype=np.uint8)
    targets = np.array([parse_hex_color(row["target"]) for row in palette["colors"]], dtype=np.uint8)
    shape_grid = None
    if shapes:
        detail, detail_mask = sample_image(
            image_path, size, palette["framing"], samples_per_tile=SAMPLES_PER_TILE
        )
        art_mask = detail_mask[::SAMPLES_PER_TILE, ::SAMPLES_PER_TILE]
        rgb = np.asarray(Image.fromarray(detail).resize((size, size), Image.Resampling.BOX))
        indices, protected = trace_shapes(detail, art_mask, source_rgb)
        shape_grid = rgb.copy()
        shape_grid[art_mask] = targets[indices[art_mask]]
        shadeable = art_mask & ~protected
    else:
        rgb, art_mask = sample_image(image_path, size, palette["framing"])
        indices = np.full(art_mask.shape, -1, dtype=np.intp)
        indices[art_mask] = nearest_colors(rgb_to_oklab(rgb[art_mask]), rgb_to_oklab(source_rgb))
        shadeable = art_mask

    if checkerboard:
        indices = checkerboard_labels(rgb, shadeable, source_rgb, indices, anchor_to_base=shapes)
    elif dither:
        indices = _dither(rgb_to_oklab(rgb), shadeable, rgb_to_oklab(source_rgb), indices)

    painting = targets[indices[art_mask]]
    grid = rgb.copy()
    grid[art_mask] = painting
    return grid, len(np.unique(painting, axis=0)), shape_grid


def _draw_grid(preview, pixels, tile_size):
    draw = ImageDraw.Draw(preview)
    lightness = pixels @ np.array([0.2126, 0.7152, 0.0722])
    height, width = lightness.shape
    dark_line, light_line = (45, 45, 45), (218, 218, 218)
    for row in range(height):
        top, bottom = row * tile_size, (row + 1) * tile_size - 1
        for col in range(1, width):
            x = col * tile_size
            color = dark_line if lightness[row, col - 1:col + 1].mean() >= 128 else light_line
            draw.line((x, top, x, bottom), fill=color)

    for row in range(1, height):
        y = row * tile_size
        for col in range(width):
            left, right = col * tile_size, (col + 1) * tile_size - 1
            color = dark_line if lightness[row - 1:row + 1, col].mean() >= 128 else light_line
            draw.line((left, y, right, y), fill=color)


def _write_outputs(output_dir, grid, tile_size, input_paths, *, shape_grid=None, generated_palette=None):
    names = ["mosaic.png", "mosaic_grid.png", "color_counts.csv"]
    if shape_grid is not None:
        names.append("mosaic_shapes.png")
    preview_paths = tuple(output_dir / name for name in names)
    if generated_palette is not None:
        names.append("palette.json")
    paths = [output_dir / name for name in names]
    for path in paths:
        for source in input_paths:
            if path.resolve() == source.resolve() or (path.exists() and path.samefile(source)):
                raise ValueError(f"output would replace an input file: {path}")
        if path.is_dir():
            raise ValueError(f"output file path is a directory: {path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    counts = Counter(format_hex_color(pixel) for pixel in grid.reshape(-1, 3))
    with TemporaryDirectory(dir=output_dir) as temporary_dir:
        staged = {name: Path(temporary_dir) / name for name in names}
        height, width = grid.shape[:2]
        preview_size = (width * tile_size, height * tile_size)
        if shape_grid is not None:
            with Image.fromarray(shape_grid).resize(preview_size, Image.Resampling.NEAREST) as shape_preview:
                shape_preview.save(staged["mosaic_shapes.png"])
        preview = Image.fromarray(grid).resize(preview_size, Image.Resampling.NEAREST)
        preview.save(staged["mosaic.png"])
        _draw_grid(preview, grid, tile_size)
        preview.save(staged["mosaic_grid.png"])
        with staged["color_counts.csv"].open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("color", "tiles"))
            writer.writerows(sorted(counts.items(), key=lambda row: (-row[1], row[0])))
        if generated_palette is not None:
            save_palette(staged["palette.json"], generated_palette)

        for path in paths:
            staged[path.name].replace(path)
    return preview_paths, len(counts)


def add_render_options(parser, *, output_dir="mosaic_output"):
    parser.add_argument("--output-dir", type=Path, default=Path(output_dir),
                        help="directory for the generated files (default: %(default)s)")
    parser.add_argument("--tile-size", type=int, default=24,
                        help="width and height of each tile in the preview PNGs, in pixels (default: %(default)s)")
    parser.add_argument("--shapes", action="store_true", help="trace connected color regions and save a shape-only preview")
    dithering = parser.add_mutually_exclusive_group()
    dithering.add_argument("--dither", action="store_true", help="blend adjacent tiles with Floyd–Steinberg dithering")
    dithering.add_argument("--checkerboard", action="store_true", help="blend pairs of palette colors with an ordered tile pattern")


def render_files(args, palette, input_paths, *, include_palette=False):
    """Render a palette and write the previews, counts, and optional palette."""
    if not 2 <= args.tile_size <= 64:
        raise ValueError("--tile-size must be between 2 and 64")
    grid, painting_colors, shape_grid = _render_grids(
        args.image, palette, dither=args.dither, checkerboard=args.checkerboard, shapes=args.shapes
    )
    paths, total_colors = _write_outputs(
        args.output_dir, grid, args.tile_size, input_paths,
        shape_grid=shape_grid, generated_palette=palette if include_palette else None,
    )

    size = palette["grid_size"]
    print(f"Rendered {size}×{size} tiles ({size ** 2:,}) using {total_colors} colors.")
    if painting_colors != palette["requested_colors"]:
        print(f"Painting area uses {painting_colors} of {palette['requested_colors']} requested colors.", file=sys.stderr)
    for path in paths:
        print(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="source image used to create the palette (.png, .jpg, or .jpeg)")
    parser.add_argument("palette", type=Path, help="JSON palette from analyze_palette.py or shift_palette.py")
    add_render_options(parser)
    args = parser.parse_args(argv)

    try:
        palette = load_palette(args.palette)
        render_files(args, palette, (args.image, args.palette))
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
