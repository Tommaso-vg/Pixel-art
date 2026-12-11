"""Hex color handling and conversions between sRGB and OKLab."""

import os
import re
import sys

import numpy as np


# OKLab matrices by Björn Ottosson, https://bottosson.github.io/posts/oklab/
_LINEAR_RGB_TO_LMS = np.array([
    [0.4122214708, 0.5363325363, 0.0514459929],
    [0.2119034982, 0.6806995451, 0.1073969566],
    [0.0883024619, 0.2817188376, 0.6299787005],
])
_LMS_ROOT_TO_OKLAB = np.array([
    [0.2104542553, 0.7936177850, -0.0040720468],
    [1.9779984951, -2.4285922050, 0.4505937099],
    [0.0259040371, 0.7827717662, -0.8086757660],
])
_OKLAB_TO_LMS_ROOT = np.array([
    [1.0, 0.3963377774, 0.2158037573],
    [1.0, -0.1055613458, -0.0638541728],
    [1.0, -0.0894841775, -1.2914855480],
])
_LMS_TO_LINEAR_RGB = np.array([
    [4.0767416621, -3.3077115913, 0.2309699292],
    [-1.2684380046, 2.6097574011, -0.3413193965],
    [-0.0041960863, -0.7034186147, 1.7076147010],
])


def parse_hex_color(value):
    """Return the byte channels of a six-digit hex color."""
    if not isinstance(value, str) or not re.fullmatch(r"#?[0-9A-Fa-f]{6}", value):
        raise ValueError(f"Expected a six-digit RGB color such as #B65439, got {value!r}.")
    hex_digits = value.removeprefix("#")
    return tuple(int(hex_digits[offset:offset + 2], 16) for offset in (0, 2, 4))


def format_hex_color(rgb):
    red, green, blue = (int(channel) for channel in rgb)
    return f"#{red:02X}{green:02X}{blue:02X}"


def terminal_swatch(color, width=2):
    """Display an RGB swatch on a terminal or return an empty string."""
    if not sys.stdout.isatty() or os.environ.get("TERM") == "dumb" or "NO_COLOR" in os.environ:
        return ""
    red, green, blue = parse_hex_color(color)
    return f"\033[48;2;{red};{green};{blue}m{' ' * width}\033[0m"


def srgb_to_linear_rgb(rgb):
    """Convert sRGB values from 0 to 255 to linear-light RGB in [0, 1]."""
    srgb = np.asarray(rgb, dtype=np.float64) / 255.0
    return np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        ((srgb + 0.055) / 1.055) ** 2.4,
    )


def linear_rgb_to_oklab(linear_rgb):
    """Convert linear-light RGB, with RGB on the last axis, to OKLab."""
    lms_roots = np.cbrt(linear_rgb @ _LINEAR_RGB_TO_LMS.T)
    return lms_roots @ _LMS_ROOT_TO_OKLAB.T


def rgb_to_oklab(rgb):
    """Convert sRGB values from 0 to 255, with RGB on the last axis."""
    return linear_rgb_to_oklab(srgb_to_linear_rgb(rgb))


def nearest_colors(samples, colors):
    """Return the closest palette index for each OKLab sample."""
    batch_size = max(1, 262_144 // len(colors))
    color_norms = np.sum(colors ** 2, axis=1)
    indices = np.empty(len(samples), dtype=np.intp)
    for start in range(0, len(samples), batch_size):
        stop = start + batch_size
        dots = np.einsum("ij,kj->ik", samples[start:stop], colors)
        indices[start:stop] = np.argmin(color_norms - 2 * dots, axis=1)
    return indices


def _linear_rgb(lab):
    lms_roots = lab @ _OKLAB_TO_LMS_ROOT.T
    return (lms_roots ** 3) @ _LMS_TO_LINEAR_RGB.T


def _in_gamut(linear_rgb):
    tolerance = 1e-7
    return ((linear_rgb >= -tolerance) & (linear_rgb <= 1 + tolerance)).all(axis=-1)


def oklab_to_rgb(lab):
    """Return 8-bit sRGB, reducing chroma when a color lies outside the gamut."""
    colors = np.asarray(lab, dtype=np.float64)
    flattened = colors.reshape(-1, 3).copy()
    flattened[:, 0] = np.clip(flattened[:, 0], 0, 1)

    # Bound extreme adjustments before testing the gamut near each color's hue.
    chroma = np.hypot(flattened[:, 1], flattened[:, 2])
    flattened[:, 1:] *= (0.5 / np.maximum(chroma, 0.5))[:, None]
    linear_rgb = _linear_rgb(flattened)
    outside = ~_in_gamut(linear_rgb)
    if outside.any():
        original = flattened[outside]
        candidate = original.copy()
        low = np.zeros(len(candidate))
        high = np.ones(len(candidate))
        for _ in range(20):
            midpoint = (low + high) / 2
            candidate[:, 1:] = original[:, 1:] * midpoint[:, None]
            fits = _in_gamut(_linear_rgb(candidate))
            low = np.where(fits, midpoint, low)
            high = np.where(fits, high, midpoint)
        candidate[:, 1:] = original[:, 1:] * low[:, None]
        linear_rgb[outside] = _linear_rgb(candidate)

    linear_rgb = np.clip(linear_rgb, 0, 1)
    srgb = np.where(
        linear_rgb <= 0.0031308,
        12.92 * linear_rgb,
        1.055 * linear_rgb ** (1 / 2.4) - 0.055,
    )
    return np.rint(srgb * 255).astype(np.uint8).reshape(colors.shape)
