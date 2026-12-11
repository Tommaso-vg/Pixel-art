"""Read an image and sample its painting area on the tile grid."""

from io import BytesIO

import numpy as np
from PIL import Image, ImageCms, ImageOps

from mosaic_colors import parse_hex_color


def _read_srgb(path, matte):
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened)
        alpha = None
        if "A" in image.getbands() or "transparency" in image.info:
            alpha = image.convert("RGBA").getchannel("A")

        profile = image.info.get("icc_profile")
        rgb = image.convert("RGB")
        if profile:
            try:
                # Preserve a valid grayscale or CMYK source profile during conversion.
                if image.mode in {"RGB", "L", "CMYK"}:
                    profile_input = image
                elif image.mode == "LA":
                    profile_input = image.getchannel("L")
                else:
                    profile_input = rgb
                rgb = ImageCms.profileToProfile(
                    profile_input, BytesIO(profile), ImageCms.createProfile("sRGB"),
                    outputMode="RGB",
                )
            except ImageCms.PyCMSError:
                # An unusable embedded profile should not prevent opening the image.
                pass

        if alpha is not None:
            background = Image.new("RGB", rgb.size, matte)
            background.paste(rgb, mask=alpha)
            rgb = background
        return rgb


def sample_image(path, grid_size, framing, *, samples_per_tile=1):
    """Sample the image area, optionally with a finer grid aligned to the tiles."""
    padded = framing["mode"] == "pad"
    border = parse_hex_color(framing["border"]) if padded else (255, 255, 255)
    image = _read_srgb(path, border)
    width, height = image.size
    side_samples = grid_size * samples_per_tile
    sample_shape = (side_samples, side_samples)

    if not padded:
        side = min(width, height)
        x, y = framing["center"]
        left, top = x * (width - side), y * (height - side)
        box = (left, top, left + side, top + side)
        sampled = image.resize(sample_shape, Image.Resampling.BOX, box=box)
        return np.asarray(sampled), np.ones(sample_shape, dtype=bool)

    scale = grid_size / max(width, height)
    columns = max(1, round(width * scale))
    rows = max(1, round(height * scale))
    left = (grid_size - columns) // 2
    top = (grid_size - rows) // 2
    art = np.s_[
        top * samples_per_tile:(top + rows) * samples_per_tile,
        left * samples_per_tile:(left + columns) * samples_per_tile,
    ]

    rgb = np.empty((*sample_shape, 3), dtype=np.uint8)
    rgb[:] = border
    rgb[art] = image.resize((columns * samples_per_tile, rows * samples_per_tile), Image.Resampling.BOX)
    mask = np.zeros(sample_shape, dtype=bool)
    mask[art] = True
    return rgb, mask
