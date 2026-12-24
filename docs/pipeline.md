# Running the muvis-align Pipeline

## Overview

The command-line pipeline, `run.py`, runs a project file: the same YAML file the
[napari plugin](napari_guide.md) saves. Set a project up interactively - load the dataset,
preview pairs and the fused result - then run it on a cluster without a display, or write
the file by hand.

## Basic Usage

```bash
python run.py project.yml
```

| Option | Description |
|--------|-------------|
| `--verbose` | muvis-align's own logging, echoed to the console as well as the log file (`log/muvis-align.log`). Also turns on the dask progress bar and per-phase timing |
| `--debug` | External libraries (`multiview_stitcher`, `zarr`) at `DEBUG` level |

The exit code is 0 unless the run raised an error, so a job or script sees a failed run as one.

## Project File Structure

A project file has four sections, with the names the project template gives them:
`input_output`, `pre_processing`, `registration` and `fusion`. A setting left out takes
the template's default, as in the plugin.

```yaml
input_output:
  input_path: data/S000/*.zarr
  output_path: ../../output/stitched/
  overwrite: True
registration:
  operation: register
  pairing: orthogonal
  transform_type: rigid
  method: sift
  gaussian_sigma: 1
  normalisation: True
  max_keypoints: 5000
fusion:
  format: ome.zarr
```

### Defined by a Bilayers template

The project file's format is defined in one place: the project template,
[`src/muvis_align/ui/project_template.yaml`](https://github.com/ccp-volume-em/muvis-align/blob/main/src/muvis_align/ui/project_template.yaml),
a workflow description in the [Bilayers](https://bilayers.org/) format. Each setting is one field of it, with its
section, type, default and, for a choice, its options:

```yaml
- name: format
  type: dropdown
  label: Output format
  description: File format of the fused output
  options:
  - label: OME-Zarr
    value: ome.zarr
  - label: OME-TIFF
    value: ome.tiff
  default: ome.zarr
  section_id: fusion
```

The same fields build the plugin's widgets, give `run.py` its defaults, and are linked from each run's RO-Crate
as the workflow that ran. So a project file written by the plugin runs unchanged from the command line, and the
reverse. A setting the template does not have is kept, and is listed in the RO-Crate as one it does not know.
Registration metrics (`registration.metrics`) are such a setting: they are passed from [Python](notebooks.md), and
the plugin always computes its own.

A file in a former layout - with `general` and a list of `operations`, or with
`operation`, `input` or `output` at its top level - is refused with an error saying how
to convert it: give each former operation its own project file, and use `--verbose` and
`--debug` instead of the `general` settings.

To run several projects, run each one: for example
`for project in projects/*.yml; do python run.py "$project"; done`, or a Slurm array job
with one project per task.

## Operation Types

The operation is `registration.operation`.

### `register` - Image Registration

Registers (aligns) images using feature matching or phase correlation.

**Variants:**

- `register` - Basic registration
- `fuse` / `merge` - Fuse without registering, using the source metadata positions as they are

The operation name also names the output: the verb is written in the past tense, so
`register` writes `registered.ome.zarr` and `fuse` writes `fused.ome.zarr`.

3D registration is not a separate variant - it follows from the data. Sources with a
real z extent are registered in 3D. Sections - sources at different z positions, e.g. from
`source_position_z: fn[-4]` - are registered as one volume: each section's tiles together,
then the sections to each other (`pairing: split`, as in the plugin).

Registering a z-stack is asked for with `pairing: stack`, not by the operation - see
the pairing strategies under [Registration Configuration](#registration-configuration).

!!! warning "Convert is implemented in the napari plugin only"
    Converting each source individually to OME-Zarr, keeping its native pyramid levels,
    is currently implemented only in the plugin - see [Registration](napari_guide.md#4-registration).
    `operation: convert` is accepted by the YAML pipeline (and
    `resources/params_test_convert.yml` uses it), but the pipeline has no convert step:
    it neither registers nor writes converted output. Use the plugin for this.

#### Input and Output Configuration

```yaml
input_output:
  input_path: data/S000/*.zarr        # File path pattern (supports wildcards), or a list of paths
  output_path: ../../output/stitched/ # Output directory
  overwrite: True                     # Overwrite existing output (default False)
  source_position_x: source           # Where each position, scale and rotation comes from
  source_position_y: source
  source_scale_x: '0.004'
  source_rotation: source
  normalise_rotated_positions: False
  preview_scale: 16                   # Preview downscale factor, or a physical size such as 1um
  channels_table: {label: [DAPI, GFP], color: ['(0, 0, 1)', '(0, 1, 0)']}
```

**Source position, scale and rotation** (`source_position_x/y/z`, `source_scale_x/y/z`,
`source_rotation`), as in the plugin:

- `source` - the source file's own value
- `source invert` - the source's own value, inverted
- `source y` - the source's value of another axis
- a value or expression, e.g. `fn[-3]*24` (see [Parameter Resolution](#parameter-resolution))

`normalise_rotated_positions` straightens a rotated tile grid.

#### Registration Configuration

```yaml
registration:
  operation: register

  # Registration method
  method: sift              # phase_correlation, sift, orb, feature, cpd, elastix, ants
  overlap_margin: 0         # widen each image by this fraction of its size (0.1 = 10% each side) to find/register overlaps

  # Overlap filtering (sift, orb and cpd only; pre-processing's apply to every method)
  gaussian_sigma: 1         # Gaussian filter sigma before detection
  normalisation: True

  max_keypoints: 5000       # Maximum number of keypoints to detect (sift, orb and cpd only)

  # Feature matching (sift and orb only; other methods ignore these)
  inlier_threshold_factor: 0.05
  max_trials: 1000
  ransac_iterations: 3

  # Transform type (rigid, translation, affine, similarity)
  transform_type: rigid

  # Pairing strategy
  pairing: orthogonal       # orthogonal, stack, split; default = multiview-stitcher's own pairing

  # Global resolution method
  groupwise_resolution_method: global_optimization  # or other methods

  # Quality filtering
  post_registration_quality_threshold: 0.5  # pairs at this quality or below are left out of the global solve

  # Parallel processing
  n_parallel_pairwise_regs: 1
```

**Registration Methods:**

- `phase_correlation` - Phase correlation (default)
- `sift` - Scale-Invariant Feature Transform (scikit-image)
- `orb` - Oriented FAST and Rotated BRIEF (OpenCV)
- `feature` - Generic feature-based registration
- `cpd` - Coherent Point Drift (requires `probreg`, not available for Windows or Python 3.13+)
- `elastix` - Elastix registration (requires `itk-elastix`)
- `ants` - Advanced Normalization Tools (requires `antspyx`)

The packages of these last three are installed with `muvis-align[all]`.

**Transform Types:**

- `translation` - Only translation
- `rigid` - Translation + rotation
- `affine` - Full affine transformation
- `similarity` - Rigid + uniform scaling

**Pairing Strategies:**

- `orthogonal` - Pair orthogonal tiles (X-Y grid), avoiding diagonal / very small overlaps
- `stack` - Treat the sources as a z-stack: pair consecutive views, and promote them to
  3D where the rest of the pipeline needs it
- `split` - Register each z plane's (or channel's) tiles together first, then the stitched planes or channels
  against each other
- unset - Use multiview-stitcher's own default pairing

The plugin preselects `orthogonal`: multiview-stitcher's own pairing adds corner-only diagonal pairs, on which a
feature method such as SIFT can fit an arbitrary rotation that throws tiles far off in the global registration.

`stack` pairs consecutive views - N to N+1, N+1 to N+2, and so on - so it is an
alternative to `orthogonal`, not a modifier on it: a stack is never paired
orthogonally. It max-projects z to register the pairs in 2D.

**Metrics:** the plugin's metrics table, or `metrics` in the registration settings passed from
[Python](notebooks.md), adds image metrics over each registered overlap:

- `ncc` - Normalized Cross Correlation
- `ssim` - Structural Similarity Index
- `onmi` - Overlapping Normalized Mutual Information

#### Preprocessing Options

```yaml
pre_processing:
  flatfield_quantiles: [0.5, 0.95]  # Flat-field quantiles: one = light image, two = dark, light image
  gaussian_sigma: 1                  # Gaussian blur sigma (optional)
  normalisation: global              # Image normalization: single, global or none
  scale: 4                           # Downsampling factor for processing, or a pixel size such as 1um
```

#### Fusion Options

Combine registered images into a single output, and write it.

```yaml
fusion:
  method: simple_average_fusion   # simple_average_fusion, first_view_fusion, compose; _nearest: faster export
  spacing: native          # native, mean, min, max
  format: ome.zarr          # ome.zarr or ome.tiff
  block_size: [4096, 4096]
  ome_version: '0.5'
```

**Fusion Methods:**

The methods are multiview-stitcher's fusion functions, by name; any other of them (e.g. `weighted_average_fusion`,
`max_fusion`) can be given too.

- `simple_average_fusion` (default) - Average overlapping pixels
- `first_view_fusion` - Each pixel from the earliest acquired source covering it (acquisition time from the
  sources' metadata, else source order), no blending
- `simple_average_fusion_nearest`, `first_view_fusion_nearest` (any fusion function with `_nearest` appended) - The
  same fusion, but the export places each source on the nearest output pixel instead of interpolating it: fusion is
  about twice as fast, and a source can land up to half a pixel from its registered position. Only output levels
  where every source is just shifted at the level's own pixel size are fused this way (the full resolution, for
  translation-only tiles); levels that downscale or rotate a source, and previews, still
  interpolate. One rotated source is enough for that; a warning says so if it concerns the full resolution. If the
  sources are not really rotated, register with `transform_type: translation`
- `compose` - No fusion: each source keeps its own pyramid, written as one OME-Zarr 0.6 scene with a
  `registered` and a `source_metadata` coordinate system (`registered` is the default view). Always OME-Zarr 0.6, whatever `ome_version` is set

Older names still work: `average` and `additive` (which was the same average) are `simple_average_fusion`,
`exclusive` is `first_view_fusion`.

**Fusion Options:**

| Parameter            | Type | Default | Description |
|----------------------|------|---------|-------------|
| `method`             | str | `average` | Fusion method, as above |
| `spacing`            | str | `native` | Output pixel size: `native` (each level at the sources' own pixel sizes, never upsampled; written to zarr only, else `mean`), `mean`, `min` (highest resolution) or `max` (lowest resolution) |
| `format`             | str | `ome.zarr` | Output format: `ome.zarr` or `ome.tiff`. A TIFF is fused as an OME-Zarr first (`<name>.tmp.ome.zarr`, removed after; it needs that disk space for a while) and converted: uncompressed, with the same pixels and pyramid levels. `compose` needs `ome.zarr` |
| `block_size`         | list | | Block size for the output `[x, y]` or `[x, y, z]`. Leave unset to size it automatically - see [Block size](#block-size) |
| `ome_version`        | str | `'0.5'` | OME-Zarr version to write: `'0.4'`, `'0.5'` or `'0.6'` |

### Block size

`fusion.block_size` does double duty for a zarr export: it is the on-disk chunk shape
*and* the block size the fusion is computed in. A small value therefore costs real time,
because the fixed per-block overhead is paid once per block. For a TIFF export it is the
TIFF tile size.

Left unset, it is 4096. Every CPU fuses blocks, and the blocks share a quarter of the
memory available to the process - the Slurm allocation or cgroup limit where there is
one, not the size of the machine: each block reserves what it needs before it runs, so
a block meeting many sources waits for room instead of every block being made smaller.
A level shrinks its blocks only where one alone would not fit. This is the recommended
setting; give an explicit value only when the on-disk layout matters more than the
export time. The napari plugin offers 1024, 2048, 4096 and 8192.

The size actually used is written to the log, so a run can be checked after the fact.

## Complete Example: 2D Stitching

```yaml
input_output:
  input_path: data/S000/*.zarr
  output_path: ../../output/stitched/
  overwrite: True
registration:
  operation: register
  pairing: orthogonal
  transform_type: rigid
  method: sift
  max_keypoints: 5000
  gaussian_sigma: 1
  normalisation: True
fusion:
  format: ome.zarr
```

## Advanced Examples

### Sections as One Volume

```yaml
input_output:
  input_path: /data/S???/*.tiff
  output_path: ../../stitched/
  source_scale_x: 0.004
  source_scale_y: 0.004
  source_position_x: fn[-2]*24
  source_position_y: fn[-3]*24
  source_position_z: fn[-4]
registration:
  operation: register
  method: orb
  pairing: split
  transform_type: translation
```

The tiles of folders S001, S002, ... are placed by the numbers in their filenames, each
folder on its own z plane: each section's tiles are registered together, then the
sections to each other, into one volume.

### Stack Registration

```yaml
input_output:
  input_path: ./registered.ome.zarr
  output_path: ../../aligned/
pre_processing:
  scale: 4
registration:
  operation: register
  pairing: stack
  method: orb
  transform_type: rigid
```

Registers slices as a z-stack, pairing them consecutively (N to N+1, N+1 to N+2, ...).

### Multi-Channel Registration

```yaml
input_output:
  input_path:
    - /data/channel0_registered.ome.zarr
    - /data/channel1_registered.ome.zarr
  output_path: /output/fused/
  registration_dimension: c
pre_processing:
  normalisation: single
registration:
  operation: register
  method: ants
  channel: 0  # Register using first channel
```

Combines multiple channels using registration from a specific channel.

## Running the Pipeline

1. **Save a project file** from the plugin, or write one (e.g., `project.yml`)
2. **Run the pipeline:**
   ```bash
   python run.py project.yml
   ```

3. **Check the log file** for progress and errors:
   ```bash
   tail -f log/muvis-align.log
   ```

On a Slurm cluster, [`run_pipeline.sh`](https://github.com/ccp-volume-em/muvis-align/blob/main/run_pipeline.sh)
runs the same command as a batch job:

```bash
sbatch run_pipeline.sh project.yml
```

The job's CPUs, memory and time limit are the `#SBATCH` lines at the top of the script; its `ml` and `conda` lines
load one cluster's Python environment, so adapt them to yours. Fusion runs on every CPU of the job, its blocks
sharing a quarter of the job's memory (`--mem`), so a smaller allocation makes busy blocks wait rather than run out.
The script's 64G is enough for a 34,000-tile project.

## Output Structure

After successful registration:

- `registered.ome.zarr` (or `registered.ome.tiff`) - Registered & fused output image (named after the operation)
- `mappings.json` / `mappings.csv` - Final registration mappings
- `pair_mappings.json` - Per-pair registration mappings; with split pairing also each group pair's, marked
  `"kind": "split_group"`
- `prereg_mappings.csv` - Pre-registration mappings
- `metrics.csv` - Each registered pair's metrics (quality, ncc, ssim, onmi) over its registered overlap; with
  split pairing, then each group pair's (e.g. two channels'), on the fused groups binned by `split_binning`, with no
  filenames
- `residuals.csv` - Each pair's residual from the global solution (RMS distance, physical units)
- `positions_original.pdf`, `positions_registered.pdf` - Position visualizations
- `ro-crate-metadata.json`, `parameters.yaml` - The run's RO-Crate, and every setting it used

## Troubleshooting

- **No files matched**: Check your `input_output.input_path` pattern and file extensions
- **No overlap found**: Verify source metadata (position/scale) or adjust pairing strategy
- **Out of memory**: Leave `block_size` unset so blocks are sized against available memory, or use `scale` to downsample
- **Poor registration**: Try different `method`, increase `max_keypoints`, or adjust `normalisation`

## Parameter Resolution

Source position, scale and rotation can be expressions of the numbers in each filename:

- `fn[-3]` (or `filename[-3]`) - the filename's numbers by position, e.g. `fn[-3]*24`
