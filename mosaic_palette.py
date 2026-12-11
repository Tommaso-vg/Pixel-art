"""Read and write the palette shared by the three command-line scripts."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from mosaic_colors import format_hex_color, parse_hex_color


GRID_SIZES = (20, 48, 72, 96, 128)
PALETTE_VERSION = 1


def _normalize_color(value):
    return format_hex_color(parse_hex_color(value))


def _validate_framing(framing):
    if not isinstance(framing, dict):
        raise ValueError("Palette framing must be an object.")

    if framing.get("mode") == "pad":
        return {"mode": "pad", "border": _normalize_color(framing.get("border"))}
    if framing.get("mode") == "crop":
        center = framing.get("center", [0.5, 0.5])
        if not isinstance(center, list) or len(center) != 2 or not all(
            type(coordinate) in (int, float) and 0 <= coordinate <= 1
            for coordinate in center
        ):
            raise ValueError("Crop center must contain two numbers between 0 and 1.")
        return {"mode": "crop", "center": center}
    raise ValueError("Palette framing mode must be 'crop' or 'pad'.")


def _validate_palette(palette):
    if not isinstance(palette, dict) or type(palette.get("version")) is not int:
        raise ValueError("Expected a mosaic palette object with a version number.")
    if palette["version"] != PALETTE_VERSION:
        raise ValueError(f"Unsupported palette version {palette['version']}.")

    size = palette.get("grid_size")
    if type(size) is not int or size not in GRID_SIZES:
        raise ValueError(f"Palette grid size must be one of {GRID_SIZES}.")
    requested = palette.get("requested_colors")
    if type(requested) is not int or not 1 <= requested <= size**2:
        raise ValueError(f"Requested color count must be between 1 and {size**2}.")

    framing = _validate_framing(palette.get("framing"))
    rows = palette.get("colors")
    if not isinstance(rows, list) or not 1 <= len(rows) <= size**2:
        raise ValueError(f"Palette must contain between 1 and {size**2} color entries.")

    colors = []
    sources = set()
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"Palette entry {index} must be an object.")
        try:
            source = _normalize_color(row.get("source"))
            target = _normalize_color(row.get("target"))
        except ValueError as error:
            raise ValueError(f"Palette entry {index}: {error}") from error
        if source in sources:
            raise ValueError(f"Source color {source} appears more than once in the palette.")
        sources.add(source)
        colors.append({**row, "source": source, "target": target})

    return {**palette, "framing": framing, "colors": colors}


def load_palette(path):
    """Load a palette file and canonicalize its hex colors."""
    with Path(path).open(encoding="utf-8-sig") as file:
        return _validate_palette(json.load(file))


def save_palette(path, palette):
    """Validate and write JSON atomically so a palette can be edited in place."""
    palette = _validate_palette(palette)
    path = Path(path)
    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as file:
            temporary_path = Path(file.name)
            json.dump(palette, file, indent=2, allow_nan=False)
            file.write("\n")
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
