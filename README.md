# LEGO Pixel Paintings

Turn an image into a square mosaic designed for one smooth 1×1 tile per cell. Choose a 20×20, 48×48, 72×72, 96×96, or 128×128 grid.

Use a PNG (`.png`) or JPEG (`.jpg` or `.jpeg`) as the source image.

## Set up

Create a virtual environment and install the dependencies from this directory in a bash terminal.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Preview in one command

```bash
python preview_mosaic.py 'Weiwei_examples/Girl with pearl - Original.jpeg' \
  --size 48 --colors 8 --checkerboard
```

This detects the palette and renders with those colors immediately. It saves `palette.json`, `mosaic.png`, `mosaic_grid.png`, and `color_counts.csv` in `mosaic_preview/` by default. Omit `--checkerboard` for a solid-color preview or set `--output-dir` to save a separate version.

### Find the smallest palette for checkerboard shading

```bash
python preview_mosaic.py painting.png --size 128 --colors min --output-dir mosaic_min
```

`--colors min` tests the qualifying shades against solid tiles and the same two-color blends used by `--checkerboard`. It finds the smallest set of detected colors that can match all those shades within `--blend-tolerance`, and the preview uses checkerboard shading automatically. The default tolerance is `0.045` in OKLab. Use a smaller value such as `0.035` for closer color matches, or a larger value to allow more substitution. The tolerance measures the predicted average color of a blend against a shade representative. The render still fits individual tiles and can keep strong contours solid with `--shapes`.

For a complex palette, the search may return the smallest valid palette found within its time limit and report that the minimum was unproved. You can also use `--colors min` with `analyze_palette.py`, then pass the saved palette to `render_mosaic.py` with `--checkerboard`.

### Trace shapes before shading

```bash
python preview_mosaic.py painting.png --size 128 --colors 8 \
  --shapes --checkerboard --output-dir mosaic_shapes
```

`--shapes` traces connected color regions on a finer grid before fitting them to the tile layout. It saves that first pass as `mosaic_shapes.png`. With `--checkerboard`, `mosaic.png` adds shading using each region's base color and protects strong contours and small details from shading. The grid and tile counts describe the final mosaic. Region tracing uses color and contrast, so how much facial detail is visible depends on the source image, palette, and tile size.

`--shapes` also works with `render_mosaic.py` when you supply an existing palette.

## Work with the palette separately

Use the scripts below to analyze, edit, and render the palette in separate steps.

### 1. Find the painting colors

```bash
python analyze_palette.py 'Weiwei_examples/Girl with pearl - Original.jpeg' \
  --size 48 --colors 12 --output palette.json
```

The script prints the selected colors and their estimated coverage at the chosen grid size. In a color-capable terminal, it shows a swatch before each hex code. It also saves the grid size, square framing, and colors to `palette.json`. Square framing defaults to a centered crop. Run with `--crop-center 0.6 0.4` to move the crop toward the right and top. Use `--frame pad --border '#181818'` to keep the whole painting and fill the remaining cells with that border color.

The palette favors colors that look different, with extra weight on differences in hue. A second nearby shade can add depth. The analyzer defers a third nearby shade while more distinct candidates are available.

`--min-coverage 0.5` sets the minimum share of painting cells required for a color group to qualify, expressed as a percent. Lower it to include smaller accents. `--accent-weight 1` balances area with vividness and contrast against nearby cells. Increase it to emphasize accents or set it to `0` to prioritize coverage. The analysis adapts its grouping to find the requested number of distinct colors when enough groups meet the threshold. Border cells are separate from the requested painting color count.

### 2. Edit the palette

```bash
python shift_palette.py palette.json --output edited.json \
  --brightness 0.03 --contrast 1.1 --saturation 1.15 --hue 10
```

Brightness adds an OKLab lightness offset. Contrast and saturation are multipliers with `1` as the neutral setting. Hue is in degrees. To set one color to a specific hex value and shift the rest by the same amount in OKLab, use `--anchor INDEX HEX` with the printed, one-based palette index. This command anchors the third color at `#2E67A5`.

```bash
python shift_palette.py palette.json --output anchored.json --anchor 3 '#2E67A5'
```

Each JSON entry pairs a `source` color from the painting with the `target` color to place in the mosaic. Run further edits against `palette.json` or an edited file, or set individual `target` hex values in the JSON to match tiles you plan to use. Colors at the edge of the sRGB gamut may shift by a different amount when they are brought into range.

### 3. Render the mosaic

```bash
python render_mosaic.py 'Weiwei_examples/Girl with pearl - Original.jpeg' \
  edited.json --output-dir mosaic_output
```

- `mosaic.png` shows the finished colors.
- `mosaic_grid.png` adds thin cell boundaries for placing tiles.
- `color_counts.csv` lists the number of tiles needed per final hex color, including any border cells.

Run the renderer with the original palette to see the unshifted mosaic. Reuse the same source image you analyzed for the edited colors to follow its original shapes. Each script has a `--help` option listing its arguments.

#### Blend two colors across tiles

```bash
python render_mosaic.py 'Weiwei_examples/Girl with pearl - Original.jpeg' \
  edited.json --checkerboard --output-dir mosaic_checkerboard
```

`--checkerboard` uses an ordered pattern to reproduce intermediate shades with pairs of existing palette colors. An even mix forms a checkerboard, and other proportions gradually fill in more cells with one color as the shading changes. The renderer chooses the proportions from the source colors, then places their corresponding edited colors. Try a smaller `--colors` value when analyzing the palette to see how much detail you can keep with fewer tile colors. The separate `--dither` mode uses Floyd–Steinberg error diffusion for a less regular pattern.
