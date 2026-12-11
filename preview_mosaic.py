"""Analyze a painting and render a preview with its suggested palette."""

import argparse
from pathlib import Path

from PIL import Image

from analyze_palette import add_analysis_options, analyze_image, print_palette_summary
from render_mosaic import add_render_options, render_files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="source painting image (.png, .jpg, or .jpeg)")
    add_analysis_options(parser)
    add_render_options(parser, output_dir="mosaic_preview")
    args = parser.parse_args(argv)
    if args.colors == "min" and not args.dither:
        args.checkerboard = True

    try:
        palette = analyze_image(args)
        render_files(args, palette, (args.image,), include_palette=True)
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        parser.error(str(error))

    print_palette_summary(palette, args.output_dir / "palette.json")


if __name__ == "__main__":
    main()
