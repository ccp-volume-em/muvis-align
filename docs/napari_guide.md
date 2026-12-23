# Step by step in napari

A walk through the plugin, one tab at a time: every parameter on it, and what each of its
buttons does. It follows the plugin's first sample, **2D section**: a 2×2 tile set
(`data/S000/*.zarr` in this repository).
Open it as in [Following along on the sample](#following-along-on-the-sample) to run each step
as you read.
The [video tutorial](https://www.youtube.com/watch?v=CQI60OYpDpc) (YouTube) shows the same steps on the same sample.

## Opening the plugin

Start napari and open **Plugins → muvis-align**. Below, the sample has just been opened and
its sources read (**Process** on [input output](#2-input-output)).

![The plugin in napari](images/napari/window.png)

- **On the right**, the plugin itself: one tab per step, run from left to right.
- **At the bottom left**, the **muvis-align** overview: a small map of where the sources are,
  which stays put while you zoom into the main view.
- **In the main view**, the sources at their positions, with each overlap between two
  sources drawn as a shape: grey until registered, then coloured by the pair's registration
  quality.

A tab is enabled once the step before it has run: at the start only **project** is.
Each tab ends in a **Process** button that runs its step. While a step runs, the plugin's
other widgets are disabled, the button reads **Cancel** (it asks before cancelling, and the
partial result is discarded), and its progress shows in napari's **activity** panel at the
bottom right. Each step has one progress bar, which follows the work itself rather than the
number of dask tasks, so it does not restart partway through; the global optimisation is
followed through its own log. Exporting shows two bars in turn: the export, then drawing the
result.

Hover over any parameter to see its description.

## Following along on the sample

To follow this guide, open **File → Open Sample → muvis-align → 2D section**. The other two
samples try the plugin on more data, also without data of your own:

| Sample | Data |
|--------|------|
| 2D section | 2×2 tiles of 800×800 pixels (`data/S000`, the tile set in this guide) |
| 2D, two sections | two sections of 2×2 tiles each (`data/S000` and `data/S001`) |
| 3D | 2×2 tiles of 200×128×128 voxels (`data/3d`) |

A sample is one of the test projects in this repository, with its data. It opens in the plugin as if chosen on the
**project** tab, so its settings fill every tab and the next step is **Process** on
[input output](#2-input-output). The first time, it is downloaded from GitHub (11-22 MB) into your user cache
folder (`%LOCALAPPDATA%\muvis-align\Cache` on Windows, `~/Library/Caches/muvis-align` on macOS,
`~/.cache/muvis-align` on Linux), where its output is written too. Its project file is fetched again on every open,
so a sample always starts from the repository's settings; without a connection, a sample opened before still opens
from the cache.

## 1. Project

![The project tab](images/napari/project.png)

| Parameter | Description |
|-----------|-------------|
| Project path | The project file (`muvis_align_project.yml` by default) |

A sample fills this in itself. With your own data, **Select file** chooses an existing
project file, or names a new one. An existing project opens with its settings in every tab;
a new one is created with the defaults. Either way the next tabs are enabled. A project file
can also be opened with napari's **File → Open**, or dropped onto napari.

Every change on any tab is written straight back to this file, so the project reopens as you
left it. It has one section per tab, with paths relative to the project file's folder:

```yaml
input_output:
  input_path: data/*/*.tiff
  output_path: output
  source_scale_x: '0.004'
  source_position_x: fn[-2]*24
  overwrite: true
pre_processing:
  scale: 8
  normalisation: none
registration:
  operation: register
  method: phase_correlation
  transform_type: rigid
fusion:
  method: simple_average_fusion
  spacing: mean
  ome_version: '0.5'
```

The [command-line pipeline](pipeline.md) runs the same file: `python run.py project.yml`.

## 2. Input output

![The input output tab](images/napari/input_output.png)

| Parameter | Description |
|-----------|-------------|
| Input data | The sources, as a list of items: each a file, a folder (its files; a `.zarr` folder is one image) or a wildcard pattern such as `data/*/*.tiff` (TIFF, OME-TIFF, Zarr, OME-Zarr). **Add files...** and **Add folder...** add a row, **+** adds an empty row to type a path or pattern into, double-click a row to edit it, and **−**, **Up** and **Down** act on the selected row. Each item is a group: one channel when registering over **C**, and the unit pre-processing works per |
| Source position Z / Y / X | Where each source's position comes from: `source` reads it from the file's metadata (`source invert` negates it; `source y` takes the source's y, for a camera whose axes are the stage's swapped), or an expression over the file name, such as `filename[-2]*24` (the second-last number in the name, times 24; `fn[-2]*24` is the same). A number led by letters in the path is also available by those letters: for `S001/tile_000.tif` or `S001_tile_000.tif`, Source position Z `S*0.05` places section 1 at 0.05 µm (letters are case-sensitive: SBEMimage's `s00538` is `s`) |
| Source scale Z / Y / X | The pixel size, in the same way: `source`, a number, or an expression |
| Source rotation | The rotation, in the same way |
| Normalise rotated positions | Turn a rotated layout straight: positions are turned back by the sources' rotation, or by the tile grid's own angle where the metadata gives none |
| Preview downscale / pixel size | Resolution of the view: a downscale factor (e.g. `16`) or a pixel size with unit (e.g. `10um`) |
| Select coordinate system | Which positions the metadata table shows: the sources' own (**Source metadata**), or the registered ones once there are any |
| Metadata table | Read-only: each source's position and pixel size, ordered by (z, y, x) position; registering over **C**, each source's channel too, ordered by channel first |
| Registration dimension | What the sources are spread over: **Space** (tiles side by side), **Z** (a stack of slices), **C** (channels of the same field, one per input data item) or **T** (time points) |
| Channels table | Each channel's label and colour; click a colour cell to pick a colour |
| Output data | The output folder, relative to the project file |
| Overwrite output data | Overwrite any existing output |

**Process** reads the sources' metadata and draws their layout in the view and the overview,
without reading the image data in full. If some files lack a position or pixel size in their
metadata, or all share one position, a single message says so: set **Source position** or
**Source scale** for them. With flat-field quantiles set, the view shows the sources flat-field
corrected, each section's model made when it is first shown. If the output folder holds a
registration from an earlier run, it is loaded too, and the plugin carries on from where that run stopped. If
that registration was made with different source position, scale or rotation settings, the
plugin asks whether to **Reload** those settings or **Discard** the earlier output.

## 3. Pre processing

![The pre processing tab](images/napari/pre_processing.png)

These apply to the images used for registration; a step over several images (flat-field, global
normalisation) keeps each input data item apart. Flat-field correction is the exception: it
applies to the view and the fused output as well, with the same model.

| Parameter | Description |
|-----------|-------------|
| Downscale / pixel size | Resolution to register at: a downscale factor (e.g. `2`) or a pixel size with unit (e.g. `10um`). Usually the largest single speed-up. Also on the Registration tab, to try the preview at different downscales |
| Flat-field quantiles | One or two quantiles for flat-field correction, e.g. `0.5` or `0.01,0.99`; empty for none. A model per section, input data item and field of view (pixel size x image size); fewer than 5 such images are left uncorrected |
| Normalisation | **Single** (each tile on its own), **Global** (over all tiles of each input data item) or **None** |
| Gaussian sigma | Gaussian blur before registration, in pixels at the finest pixel size (the same physical blur in every image); 0 or empty for none |

**Process** pre-processes the sources and shows the result in the view, then moves on to the
registration tab. Running it is optional: registration pre-processes the sources itself
when they have not been yet. Running it again after a registration makes that registration
out of date, as it was made from the previous images.

## 4. Registration

![The registration tab](images/napari/registration.png)

Choose the **Operation** first, as it decides what the rest of the run does:

- **Register**: register the sources, then fuse them on the fusion tab.
- **Merge**: fuse the sources at their metadata positions, without registering. **Process**
  only moves on to the fusion tab. The output is named `merged` rather than `registered`.
- **Convert**: write each source out as its own OME-Zarr at its metadata position, with
  no registration and no fusion. Each source keeps its own pyramid levels; nothing is
  resampled. **Process** writes them to a `converted/` output folder. Worth doing first
  for sources without a pyramid, which make every preview slow.

Settings only some methods read are greyed out for the others.

| Parameter | Description |
|-----------|-------------|
| Downscale / pixel size | The pre-processing setting, shown here too to try **Preview** at different downscales without switching tabs |
| Operation | **Register**, **Merge** or **Convert**, as above |
| Registration channel | The channel to register on |
| Pairing | Which sources are registered against each other: **Default** (multiview-stitcher's own), **Orthogonal** (leaves out diagonal and very small overlaps), **Stack** (consecutive sources) or **Split: 2D x/y first** (each plane's or channel's tiles first, then the stitched planes or channels against each other) |
| Transform type | **Translation**, **Rigid**, **Affine** or **Similarity** |
| Method | Pairwise registration: **Phase correlation**, **SIFT**, **ORB**, **CPD**, **Elastix** or **ANTs** |
| Overlap margin | Widens each image by this fraction of its size when finding and registering overlaps (0.1 adds 10% on each side; in z only for 3D images), for overlaps the stage positions underestimate: pairs otherwise missed, or registered on too thin a crop. 0 or empty for none |
| Normalisation | SIFT, ORB and CPD: normalise each overlap before registering it (pre-processing's applies to every method) |
| Gaussian sigma | SIFT, ORB and CPD: Gaussian blur of each overlap; 0 or empty for none (pre-processing's applies to every method) |
| Max keypoints | SIFT, ORB and CPD: the most keypoints per image (CPD keeps the largest) |
| Inlier threshold factor | SIFT and ORB: RANSAC's inlier threshold, relative (0 to 1) |
| Max RANSAC trials | SIFT and ORB: the most RANSAC trials |
| RANSAC iterations | SIFT and ORB: the number of RANSAC runs |
| Parallel pairs | Pairs registered at once, each in its own process; empty to choose automatically |
| Registration preview image 1 / 2 | The pair that **Preview** and **Modify pair registration** work on |
| Split binning | Split pairing only: the binning of the stitched planes or channels when registering them against each other (1 is the pre-processed pixel size) |
| Metrics table | Read-only: each pair's registration quality, from source positions and once registered, ordered by position. The summary row is over all pairs. Each metric is coloured from red (poor) to green (good) over its own range: NCC, SSIM and phase correlation, Elastix or ANTs quality from -1 to 1, ONMI and feature-method quality from 0 to 1 |
| Global method | How the pair registrations are resolved into one position per source: **Robust linear** (fast, for large projects, translation or rigid only), **Global optimisation** (iterative, slow for many tiles), **Linear two-pass** (fastest, less robust to bad pairs) or **Shortest paths** |
| Minimum pair quality | Pairs registered at this quality or below are left out of the global registration, for weak or misleading pairs (e.g. tiles with little texture); a tile left without pairs keeps its metadata position. Blank: only failed pairs (0 or below) |

The buttons:

- **Preview** registers just the selected pair and shows the two overlaps, each outlined, with
  their matches, and the pair's metrics in the table. Much faster than a full run while trying out
  parameters: it pre-processes only the pair's two sources (global normalisation and flat-field
  read their input data items), unless pre-processing has already run with the current settings.
  To choose the pair, use the two dropdowns, click an overlap shape in the view,
  or click a pair's row in the metrics table.
- **Pair registration** registers every pair.
- **Modify pair registration** shows the selected pair in green and purple, to move one onto
  the other by hand with napari's transform tools. The pair's metrics follow the change,
  and the rest of the plugin is disabled meanwhile. Press it again to finish: it asks
  whether to store the change, which then replaces that pair's registration. See
  [Modifying a pair registration](#modifying-a-pair-registration) below.
- **Process** runs the global registration, which resolves the pair registrations into a
  position for each source, and shows the registered layout. It runs pair registration
  first if that has not been done. It saves the result in the output folder:
  `pair_mappings.json`, `mappings.json` and `mappings.csv` (the transforms), `metrics.csv`
  (each pair's metrics), `residuals.csv` (each pair's distance from the global solution)
  and an RO-Crate (`ro-crate-metadata.json`) describing the run.

### Modifying a pair registration

Where two sources overlap, the green and purple images add up: matching detail shows grey,
and a misalignment shows as green and purple edges side by side. The metrics table shows
that one pair while you move it, coloured from red (poor) to green (good).

A good overlap: the strip at the right edge, where the two tiles overlap, is grey, and the
metrics are high (ncc 0.77, ssim 0.78).

![A well aligned pair](images/napari/pair_good.png)

The same pair, moved slightly to the right: the overlap shows colour fringes, and the
metrics drop (ncc 0.22, ssim 0.51).

![A poorly aligned pair](images/napari/pair_poor.png)

Move the selected layer with the transform tool (press `2` in the view) until the overlap
is grey and the metrics are as high as they go, then press **Modify pair registration**
again to store it.

## 5. Fusion

![The fusion tab, its method list open](images/napari/fusion.png)

| Parameter | Description |
|-----------|-------------|
| Method | How overlapping sources combine: **Average**, **First view** (each pixel from the earliest acquired source covering it), either of these as **(nearest pixel, faster)** (the export places each just-shifted source on the nearest output pixel instead of interpolating: about twice as fast, up to half a pixel off; see [Fusion Methods](pipeline.md#fusion-options)) or **Compose** (no fusion: each source unresampled in an OME-Zarr 0.6 scene, at its registered and its source position; always 0.6, whatever OME version is set) |
| Spacing | Output pixel size: **Native** (each level at the sources' own pixel sizes, never upsampled), **Mean**, **Min** (highest resolution) or **Max** (lowest resolution) |
| Block size | Block size of the output: its OME-Zarr chunks, which are also the blocks fusion works in, or its TIFF tiles. Automatic (4096) is fastest; a smaller size makes smaller files to view but costs fusion time. See [Block size](pipeline.md#block-size) |
| Output format | **OME-Zarr** or **OME-TIFF**; a TIFF is fused as an OME-Zarr first and then converted. **Compose** needs OME-Zarr |
| OME version | OME-Zarr version to write: **0.4**, **0.5** or **0.6** |
| License | The output's licence, recorded in its RO-Crate: **CC BY 4.0** by default, or another Creative Commons or Open Data Commons licence |

The buttons:

- **Preview** fuses at the view's resolution and shows the result, which stays quick for a
  large dataset.
- **Process** exports the full-resolution fusion to the output folder, as `registered`
  (or `merged`). It first asks to confirm, with an estimate of the output size, and runs
  any registration still missing. It also writes an RO-Crate inside the OME-Zarr describing
  the acquisition and the registration (method, transforms, mean residual), and updates the
  one in the output folder.

## The registered result

After **Process** on the registration tab, the sources sit at their registered positions. Each
overlap, in the view, the overview and the metrics table, is coloured by its pair's
registration quality, from red (poor) to green (good). Here the sample's settings (phase
correlation, rigid) give each pair a good quality.

![The registered sample](images/napari/registered.png)

## The fused result

After **Process** on the fusion tab, the view shows the fused export from the output folder,
read at each of its pyramid levels rather than fused again. Hide the shapes layer to see the
fused image without the overlap outlines.

![The fused sample](images/napari/fused.png)
