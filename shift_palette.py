"""Adjust the output colors of an analyzed mosaic palette."""

import argparse
import math
from pathlib import Path
import sys

import numpy as np

from mosaic_colors import format_hex_color, oklab_to_rgb, parse_hex_color, rgb_to_oklab, terminal_swatch
from mosaic_palette import load_palette, save_palette


def finite_number(value):
    number = float(value)
    if not math.isfinite(number):
        raise argparse.ArgumentTypeError("Enter a finite number.")
    return number


def adjust_colors(colors, *, brightness, contrast, saturation, hue, anchor):
    lab = rgb_to_oklab(colors)
    lab[:, 0] = (lab[:, 0] - 0.5) * contrast + 0.5 + brightness

    angle = math.radians(math.remainder(hue, 360))
    sine, cosine = math.sin(angle), math.cos(angle)
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    lab[:, 1:] = (lab[:, 1:] @ rotation.T) * saturation

    if anchor is not None:
        index, new_color = anchor
        lab += rgb_to_oklab(new_color) - lab[index]

    rgb = oklab_to_rgb(lab)
    if anchor is not None:
        rgb[index] = new_color
    return rgb


def _show_palette(entries):
    for index, entry in enumerate(entries, start=1):
        source, target = entry["source"], entry["target"]
        swatch = terminal_swatch(target, width=4)
        label = f"{target}  {swatch}" if swatch else target
        print(f"{index:>3}  {source}  ->  {label}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("palette", type=Path, help="Palette JSON from analysis or a previous shift")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output palette JSON")
    parser.add_argument(
        "--brightness", type=finite_number, default=0.0, metavar="OFFSET",
        help="Add to OKLab lightness, from -1 to 1 (default 0)",
    )
    parser.add_argument(
        "--contrast", type=finite_number, default=1.0, metavar="FACTOR",
        help="Scale deviations from mid-lightness by this nonnegative factor (default 1)",
    )
    parser.add_argument(
        "--saturation", type=finite_number, default=1.0, metavar="FACTOR",
        help="Scale chroma by this nonnegative factor (default 1, use 0 for grayscale)",
    )
    parser.add_argument(
        "--hue", type=finite_number, default=0.0, metavar="DEGREES",
        help="Rotate the palette hues by this many degrees (default 0)",
    )
    parser.add_argument(
        "--anchor", nargs=2, metavar=("INDEX", "HEX"),
        help="After other adjustments, move this 1-based color to HEX and shift every color by the same amount",
    )
    args = parser.parse_args(argv)
    if not -1 <= args.brightness <= 1:
        parser.error("--brightness must be between -1 and 1")
    if args.contrast < 0 or args.saturation < 0:
        parser.error("--contrast and --saturation must be nonnegative")

    try:
        palette = load_palette(args.palette)
        entries = palette["colors"]
        anchor = None
        if args.anchor is not None:
            index = int(args.anchor[0]) - 1
            if not 0 <= index < len(entries):
                raise ValueError(f"The anchor index must be between 1 and {len(entries)}.")
            anchor = (index, parse_hex_color(args.anchor[1]))

        colors = [parse_hex_color(entry["target"]) for entry in entries]
        adjusted = adjust_colors(
            colors, brightness=args.brightness, contrast=args.contrast,
            saturation=args.saturation, hue=args.hue, anchor=anchor,
        )
        for entry, rgb in zip(entries, adjusted, strict=True):
            entry["target"] = format_hex_color(rgb)
        save_palette(args.output, palette)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    _show_palette(entries)
    distinct_count = len({entry["target"] for entry in entries})
    if distinct_count < len(entries):
        print(
            f"The edited palette uses {distinct_count} distinct colors across {len(entries)} entries.",
            file=sys.stderr,
        )
    print(f"Saved palette to {args.output}")


if __name__ == "__main__":
    main()
