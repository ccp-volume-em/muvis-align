# Technical overview

[muvis-align](https://github.com/ccp-volume-em/muvis-align) is an image registration package for aligning 2D and 3D images.
The package is implemented as a [napari](https://napari.org/stable/) plugin, notebooks using the package classes, and a command line interface (CLI) for batch processing.
The [napari](https://napari.org/stable/) plugin can also be run as a container on a local machine or on a cloud platform via an interactive web interface.

# muvis-align practices demonstrated in the source code

Repository: [https://github.com/ccp-volume-em/muvis-align](https://github.com/ccp-volume-em/muvis-align)

`muvis-align` demonstrates practical patterns for scalable, reproducible image registration workflows across a [napari](https://napari.org/stable/) plugin, notebooks, CLI execution, batch/HPC use, and containerized interactive access.

---

## Next Generation File Formats (NGFF)

`muvis-align` uses OME-Zarr / NGFF as a primary output format.

OME-Zarr / NGFF writing is delegated to `to_multiscales` and `to_ngff_zarr` from [ngff-zarr](https://pypi.org/project/ngff-zarr/), including multiscale pyramid generation.

Source: [`src/muvis_align/image/ome_zarr_helper.py`](https://github.com/ccp-volume-em/muvis-align/blob/main/src/muvis_align/image/ome_zarr_helper.py)

```python
from ngff_zarr import to_ngff_image, to_multiscales, to_ngff_zarr


def save_ome_image(data, path, dim_order, pixel_size, channels, translation, rotation,
                   pyramid_downsample=None, compression=None, ome_version=default_ome_zarr_version):

    storage_options = {}
    compressor, compression_filters = create_compression_filter(compression)
    if compressor is not None:
        storage_options['compressor'] = compressor
    if compression_filters is not None:
        storage_options['filters'] = compression_filters

    axes_units = {dim: 'micrometer' for dim in dim_order if dim in 'xyz'}
    image = to_ngff_image(data, dims=dim_order, scale=pixel_size, translation=translation, axes_units=axes_units)
    multiscales = to_multiscales(image, scale_factors=pyramid_downsample, chunks=create_chunk_dict(default_chunk_size, dim_order))
    ...
    to_ngff_zarr(path, multiscales, chunks_per_shard=chunks_per_shard, version=ome_version, **storage_options)

    return multiscales.metadata
```

---

## Handling larger-than-memory data

The code uses [Dask](https://www.dask.org/)-backed image sources for lazy loading and chunked processing.

Source: [`src/muvis_align/image/source_helper.py`](https://github.com/ccp-volume-em/muvis-align/blob/main/src/muvis_align/image/source_helper.py)

```python
def create_image_source(filename, source_metadata=None, file_label=None, index=None, transform_key=None):
    kwargs = {'file_label': file_label, 'index': index}
    if transform_key is not None:
        kwargs['transform_key'] = transform_key
    ext = os.path.splitext(filename)[1].lstrip('.').lower()
    if ext.startswith('tif'):
        source = TiffImageSource(filename, source_metadata, **kwargs)
    elif '.zar' in filename.lower():
        source = ZarrImageSource(filename, source_metadata, **kwargs)
    else:
        if ext:
            raise ValueError(f'Unsupported file type: {ext}')
        else:
            raise ValueError(f'Unsupported: {filename}')
    return source
```

TIFF files are read lazily through tifffile's Zarr store (`aszarr`), each pyramid level wrapped as a [Dask](https://www.dask.org/) array, avoiding immediate full-volume loading.

Source: [`src/muvis_align/image/ome_tiff_helper.py`](https://github.com/ccp-volume-em/muvis-align/blob/main/src/muvis_align/image/ome_tiff_helper.py)

```python
with tifffile.TiffFile(filename) as tif:
    series = tif.series[0]
    axes = series.axes
    # multiscales=True: a group even for one level, levels ordered finest first
    group = zarr.open_group(store=tif.aszarr(series=0, multiscales=True), mode='r')
    attributes = group.attrs.get('ome', group.attrs)
    datasets = attributes['multiscales'][0]['datasets']
    arrays = []
    for dataset in datasets:
        array = group[dataset['path']]
        ...
for level, array in enumerate(arrays):
    # meta given, so dask does not probe the dtype with a read
    data = da.from_array(array, chunks=array.chunks, meta=np.empty((0,) * array.ndim, dtype=array.dtype),
                         name='tiff-' + tokenize(filename, stat.st_size, stat.st_mtime_ns, level))
    datas.append(data)
```

OME-Zarr metadata is read from the store's consolidated metadata (falling back to [ngff-zarr](https://pypi.org/project/ngff-zarr/)'s parser), and each multiscale level is opened directly as a Dask array.

Source: [`src/muvis_align/image/ZarrImageSource.py`](https://github.com/ccp-volume-em/muvis-align/blob/main/src/muvis_align/image/ZarrImageSource.py)

```python
def init_metadata(self):
    # metadata only, off consolidated metadata: the arrays wait for first access to self.data
    metadata = read_ome_zarr_source_metadata(self.filename)

    self.dimension_order = metadata['dimension_order']
    self.shapes = metadata['shapes']
    self.shape = self.shapes[0]
    self.dtype = metadata['dtype']
    ...

def _load_data(self):
    ...
    datas = []
    for path, sim_shape in zip(self._level_paths, self.shapes):
        data = da.from_zarr(self.filename, component=path)
        if tuple(data.shape) != tuple(sim_shape):
            data = data.reshape(sim_shape)
        datas.append(data)
    self._data = datas
```

Fusion writes directly to OME-Zarr, level by level and block by block, rather than creating a full fused array in memory first.

Source: [`src/muvis_align/MVSRegistration.py`](https://github.com/ccp-volume-em/muvis-align/blob/main/src/muvis_align/MVSRegistration.py), [`src/muvis_align/fusion_blocks.py`](https://github.com/ccp-volume-em/muvis-align/blob/main/src/muvis_align/fusion_blocks.py)

```python
with dask.config.set(scheduler='threads'), warnings.catch_warnings():
    if saving_zarr:
        levels = export_levels(source_spacings, output_stack_properties, scaled_dims, native=is_native)
        fused_image = fuse_levels_to_ome_zarr(
            msims, levels, output_filename, transform_key, output_stack_properties, output_chunksize,
            fusion_func=fuse_func, zarr_options=zarr_options,
            batch_options=self._fusion_batch_options(saving_zarr, max_workers=workers),
            ranks=source_spacings if is_native else None, average_levels=not is_native,
            level_weights=level_bytes)
    else:
        fused_image = fusion.fuse(msims, fusion_func=fuse_func, transform_key=transform_key,
                                  output_stack_properties=output_stack_properties,
                                  output_chunksize=output_chunksize)
```

---

## FAIR implementation

Rather than only documenting FAIR principles, `muvis-align` implements concrete FAIR-supporting mechanisms:

* project template defined as workflow schema in Bilayers format
* structured parameters in YAML
* OME-Zarr / OME-TIFF image outputs
* RO-Crate generation
* persistent mappings and metrics files
* napari and CLI interfaces
* container metadata for reproducible execution


## Declarative UI definition based on workflow schema

Source: [`src/muvis_align/ui/project_template.yaml`](https://github.com/ccp-volume-em/muvis-align/blob/main/src/muvis_align/ui/project_template.yaml)

The project_template.yaml file is written in the Bilayers format and serves as the declarative description of the muvis-align workflow.
The file is used to dynamically generate the [magicgui](https://pyapp-kit.github.io/magicgui/)-based [napari](https://napari.org/stable/) user interface, allowing workflow parameters, input definitions, and processing options to be defined in a structured configuration file rather than being hard-coded in the application.
This approach simplifies interface maintenance, improves reproducibility, and enables the same workflow definition to be reused across the [napari](https://napari.org/stable/) plugin, command-line execution, and containerized deployments.
It is also the one definition of the project file: the plugin saves its settings in the template's sections, and `run.py` ([`Pipeline`](https://github.com/ccp-volume-em/muvis-align/blob/main/src/muvis_align/Pipeline.py)) fills in what a project file leaves out from the template's defaults, so both run the same file (see [Project File Structure](pipeline.md#project-file-structure)).
Bilayers schemas are represented as a [Pydantic](https://docs.pydantic.dev/) model, which adds typed validation and structured serialization for this workflow definition layer.

Source: [`src/muvis_align/ui/bilayers_util.py`](https://github.com/ccp-volume-em/muvis-align/blob/main/src/muvis_align/ui/bilayers_util.py)

```python
from pydantic import BaseModel, ConfigDict, Field, field_validator


class BilayersField(BaseModel):
    model_config = ConfigDict(extra='allow')

    name: str
    type: str
    label: str | None = None
    default: Any = None
    description: str | None = None
    section_id: str | None = None
    section_key: str | None = None
    cli_order: int = 0
    options: list[BilayersOption] | None = None
    file_count: str | None = None
    output_dir_set: bool = False

    @field_validator('type', mode='before')
    @classmethod
    def _normalize_type(cls, value):
        return str(value).lower()

    @field_validator('cli_order', mode='before')
    @classmethod
    def _normalize_cli_order(cls, value):
        if value is None or value == '':
            return 0
        return int(value)


def get_section_dict(template, keys=None):
    sections = {}
    if keys is None:
        keys = [None]

    for key in keys:
        items = template.get(key, []) if key is not None else template
        for raw_item in items:
            item = BilayersField.model_validate({**raw_item, 'section_key': key})
            section_id = item.section_id or key
            sections.setdefault(section_id, []).append(item)

    return {
        section_id: [item.model_dump() for item in sorted(section_items, key=lambda item: item.cli_order)]
        for section_id, section_items in sections.items()
    }
```

The package creates a Workflow Run RO-Crate for each run, and one inside each fused OME-Zarr, with
[fair-metadata-integration](https://github.com/NL-BioImaging/fair-metadata-integration).

The run crate in the output folder links the project template (the Bilayers workflow), the run's parameter
values (`parameters.yaml`, nested by section as the template is), the source images and the results. The source
images are one `Dataset`, named "Source images", whose files are listed in `source-images.csv` in the crate. The crate
in an OME-Zarr records where the image came from: the source images it is based on, their acquisition
(instrument and times, from the first and last source's metadata), the fusion by muvis-align, the
registration metrics (scores, in the Units of Measurement Ontology's dimensionless unit), and the registration as
REMBI's image correlation: its method, `mappings.json` as the transform found, and the mean residual of the global
solution in µm as its error. A `fame.json` or `seek.json` (the ISA record of the data, e.g. in FAME) in the folder of the
source images is packaged in both crates as it is; with tiles in subfolders, it goes in each of them.

Source: [`MVSRegistration.write_ro_crates`](https://github.com/ccp-volume-em/muvis-align/blob/main/src/muvis_align/MVSRegistration.py)

```python
sources = {'name': 'Source images', 'paths': self.filenames, 'list_file': 'source-images.csv',
           'description': f'The {len(self.filenames)} source images registered by muvis-align'}
...
create_zarr_ro_crate(self.output + filename, source_paths=[sources],
                     acquisition_metadata=acquisition_metadata, measurements=measurements,
                     description=f'OME-Zarr image fused by muvis-align from {len(self.filenames)} sources',
                     derivation={'name': 'Fusion to OME-Zarr', 'software': software, 'end_time': end_time},
                     correlation=self.registration_correlation(params.get('registration', {}), sources, software))
...
create_ro_crate(output_dir, str(template_path), [sources], result_paths, parameters=params,
                name=f'muvis-align run: {get_filetitle(os.path.normpath(output_dir))}',
                run_name='muvis-align run', start_time=self.start_time, end_time=end_time, software=software)
```

---

## Persistent metadata

Input metadata is read from OME-TIFF or OME-Zarr and converted into physical units, positions, rotations, channels, scales, and transforms.

### Interoperable NGFF RFC 6 transforms

Registration transforms are written in the [OME-NGFF RFC 6 coordinate-transform format](https://github.com/ome/ngff-spec/blob/main/index.md#coordinatetransformations-metadata) rather than as application-specific matrix arrays. Each affine identifies its image path and names its input (`source_metadata`) and output (`registered`) coordinate systems. Using the `ome-zarr-models` v0.6 model for both serialization and validation makes the saved transforms portable to other tools that implement the NGFF coordinate-system and transformation model.

Source: [`src/muvis_align/file/transforms.py`](https://github.com/ccp-volume-em/muvis-align/blob/main/src/muvis_align/file/transforms.py)

```python
def metadata_models(path, transform, source_key='source_metadata', transform_key='registered'):
    affine = Affine(
        path=path,
        affine=transform,
        input=CoordinateSystemIdentifier(name=source_key),
        output=CoordinateSystemIdentifier(name=transform_key),
    )
    return affine.model_dump(exclude_none=True, exclude_defaults=True, exclude_unset=True)


def read_transforms(filename):
    transforms = import_json(filename)
    return {label: Affine.model_validate(transform).affine for label, transform in transforms.items()}
```

Source: [`src/muvis_align/image/ome_zarr_util.py`](https://github.com/ccp-volume-em/muvis-align/blob/main/src/muvis_align/image/ome_zarr_util.py)

```python
multiscale = multiscales[0]
file_dims = tuple(axis['name'] for axis in multiscale.get('axes', []))

file_shapes, scales, dtypes = [], [], set()
translation = {}
for index, dataset in enumerate(multiscale.get('datasets', [])):
    node = nodes.get(dataset.get('path'))
    transforms = dataset.get('coordinateTransformations', [])
    scale_values = next((transform['scale'] for transform in transforms
                         if transform.get('type') == 'scale'), None)
    shape = node.get('shape')
    file_shapes.append(tuple(shape))
    scales.append(dict(zip(file_dims, scale_values)))
    if index == 0:
        translation_values = next((transform['translation'] for transform in transforms
                                   if transform.get('type') == 'translation'), None)
        if translation_values is not None:
            translation = dict(zip(file_dims, translation_values))
```

The workflow builds an `MSIM` object for each source and performs pairwise/global registration on these multiscale spatial images.

Source: [`src/muvis_align/MVSRegistration.py`](https://github.com/ccp-volume-em/muvis-align/blob/main/src/muvis_align/MVSRegistration.py)

```python
def build_msim(index):
    return build_source_msim(self.sources[index], self._msim_output_order, self.positions[index],
                             self._msim_transforms[index], self.source_transform_key,
                             z_scale=self._msim_z_scale, from_level=from_levels[index] if from_levels else 0,
                             ends_only=ends_only)

msims = pooled_map(build_msim, len(self.sources), default_msim_build_workers, progress_factory,
                   desc='Building sources', weight=weight,
                   timing_label='Build msims' if self.logging_time else None)
...
results = self.register_global(self.pair_msims, params=params)
```

The parsed OME metadata (axes, units, voxel scale, translations/positions, channels, and coordinate transforms) is preserved in this [`xarray`](https://docs.xarray.dev/)-based `MSIM` (multiscale-spatial-image) representation, where image data remains in labeled dimensions and spatial context is stored as coordinates/attributes. This metadata is propagated through image operations, updated during pairwise/global registration, and carried into fusion/export (for example, OME-Zarr) to preserve physical-space interpretation and multiscale provenance.

The CLI runs a project file, as the napari plugin saves it; `Pipeline` fills unset settings with the project
template's defaults, as the plugin does.

Source: [`run.py`](https://github.com/ccp-volume-em/muvis-align/blob/main/run.py)

```python
with open(args.project, 'r', encoding='utf8') as file:
    params = yaml.safe_load(file)

pipeline = Pipeline(params, verbose=args.verbose, debug=args.debug)
sys.exit(0 if pipeline.run() else 1)
```

---

## Split pairing: planes first, then between them

Serial sections (or channels) are often better registered in two stages than all at once, and the **Split** pairing
does that with multiview-stitcher's own pieces:

1. **Within each plane or channel:** the usual pairwise and groupwise registration, with pairs only between tiles of
   the same z-plane or channel. multiview-stitcher's groupwise resolution resolves each connected component on its
   own, so each plane is stitched independently.
2. **Between them:** each stitched plane is fused at reduced resolution (the **Split binning** setting, default 8),
   consecutive planes are registered with the same pairwise method, and a groupwise resolution over the planes
   places them. The fused planes are registered channel-selected, as single tiles are, smoothed past the tile
   pattern every plane repeats and with their background filled: an empty background, the same in every plane, would
   otherwise match best at zero shift.

The plane-to-plane shifts then apply to every tile in a plane, on top of its within-plane transform.

---

## Performance metrics


`muvis-align` reports each registration's performance in three ways:

* **image similarity metrics** of every registered pair's overlap (NCC, SSIM, ONMI by default; an MSE-derived score on
  request), with the registration method's own **quality** score;
* **residuals**: how far each pair's registration disagrees with the global solution;
* **timing and memory** of each step in the log.

### Registration quality metrics

`muvis-align` computes several complementary image similarity metrics to evaluate registration quality. Each metric captures a different aspect of alignment quality, making it useful to evaluate multiple metrics together rather than relying on a single score.

| Metric  | Full name                                 | Measures                                             | Range   |
| ------- | ----------------------------------------- | ---------------------------------------------------- | ------- |
| NCC     | Normalized Cross-Correlation              | Intensity correlation between images                 | -1 to 1 |
| SSIM    | Structural Similarity Index Measure       | Similarity of local image structures                 | -1 to 1 |
| ONMI    | Overlapping Normalized Mutual Information | Shared information between overlapping image regions | 0 to 1  |
| MSE     | Inverse mean squared error (on request: `mse` in the registration settings' `metrics`, from Python) | Pixel-wise intensity difference | 0 upwards |
| Quality | The registration method's own score       | Spearman correlation of the overlap (phase correlation, Elastix, ANTs), or the share of matched points (feature methods, CPD) | -1 to 1, or 0 to 1 |

For the feature methods and CPD the quality is the match rate: the share of feature points whose transformed position
lies within the matching threshold of a point in the other image.

The plugin colours each metric from red (poor) to green (good) over its own range: for a -1 to 1 metric, 0 (no
correlation) is the middle of the scale.

The metrics are implemented in `metrics.py`:

```python
all_metric_funcs = {
    'ncc': multiview_stitcher.metrics.normalized_cross_correlation,
    'ssim': partial(ssim_metric, data_range=data_range),
    'onmi': lambda im1, im2:
        normalized_mutual_information(
            np.nan_to_num(im1),
            np.nan_to_num(im2)) - 1,
    'mse': lambda im1, im2:
        1 / mean_squared_error(im1, im2),
}
```

`ssim_metric` runs scikit-image's `structural_similarity` with its window narrowed to fit a thin overlap (a narrow
strip between tiles); below 3 pixels it gives no value.

Source: [`src/muvis_align/metrics.py`](https://github.com/ccp-volume-em/muvis-align/blob/main/src/muvis_align/metrics.py)

#### NCC — Normalized Cross-Correlation

NCC measures the correlation of image intensities between two images. It is particularly useful when corresponding structures have similar brightness values.

* `NCC = 1` indicates perfect correlation.
* `NCC = 0` indicates no correlation.
* Negative values indicate inverse correlation.

NCC is computationally efficient and widely used for rigid image registration, although it can be sensitive to intensity variations between acquisitions.

#### SSIM — Structural Similarity Index Measure

SSIM evaluates the similarity of local image structure by comparing:

* intensity
* contrast
* local texture

Unlike pixel-wise metrics, SSIM is sensitive to structural preservation and is therefore useful for assessing whether biological features remain aligned after registration.

* `SSIM = 1` indicates identical structure.
* Values close to zero indicate poor structural agreement.
* Negative values indicate inverse structure; overlapping tiles rarely score below zero.

SSIM is often more representative of perceived image quality than correlation-based metrics.

#### ONMI — Overlapping Normalized Mutual Information

ONMI measures the amount of shared information between overlapping image regions. scikit-image's normalized mutual
information runs from 1 (independent) to 2 (identical); `muvis-align` subtracts 1, so ONMI runs from 0 to 1.

Mutual information is particularly valuable when images originate from different modalities, channels, or acquisition conditions because it does not assume similar intensity values.

Higher ONMI values indicate that:

* corresponding image regions contain similar information,
* overlapping structures are well aligned,
* registration improves the statistical dependence between views.

Because ONMI is based on image information content rather than intensity similarity, it is often more robust for multimodal registration problems.

Using NCC, SSIM, and ONMI together provides complementary measures of registration quality:

* **NCC** evaluates intensity agreement.
* **SSIM** evaluates structural similarity.
* **ONMI** evaluates shared image information.

This combination gives a more robust assessment of registration performance than any single metric alone.

### Where the metrics are measured and reported

Each pair is measured over its overlap only, as the two images lie after registration: the moving image is resampled
onto the fixed image's pixels, and pixels outside the moving image count as missing. The metrics are computed
twice, after pair registration (each pair under its own registered transform) and after global registration (under
the final transforms); the saved values are the global ones.

* `metrics.csv` holds each registered pair's metrics and quality, and the plugin's metrics table shows them, each
  coloured over its range. Selecting a tile pair's row picks its two images for the registration preview.
* With split pairing, the group pairs (consecutive z-planes or channels, registered as whole fused images) follow
  in the same file and table, without filenames. They are measured on the two fused groups binned by
  `split_binning`, only where both groups have tiles. A group pair's transform and quality are also in
  `pair_mappings.json`.
* `residuals.csv` and the log give each pair's residual: the RMS distance (in physical units) between where its own
  registration and the global solution place it. A large residual marks a pair that disagrees with its neighbours,
  usually a failed registration. The log lists them largest first, with their mean, median and maximum.
* With `verbose` logging, the log times each step (`Time <step>: <seconds>`) with the process's memory (rss and
  peak).

---

## Storing data for resumable workflows

`muvis-align` stores intermediate registration state in mapping and metrics files, allowing workflows to continue from pairwise registration, global registration, or fused output.

Source: [`src/muvis_align/constants.py`](https://github.com/ccp-volume-em/muvis-align/blob/main/src/muvis_align/constants.py)

```python
default_pair_mappings_name = 'pair_mappings.json'
default_mappings_name = 'mappings.json'
metrics_name = 'metrics.csv'
residuals_name = 'residuals.csv'
default_mappings_tabular_name = 'mappings.csv'
```

The registration state machine tracks progress through the workflow.

Source: [`src/muvis_align/MVSRegistration.py`](https://github.com/ccp-volume-em/muvis-align/blob/main/src/muvis_align/MVSRegistration.py)

```python
class RegState(Enum):
    UNINIT = auto()
    INIT = auto()
    SIMS_INIT = auto()
    PAIRS_REG = auto()
    GLOBAL_REG = auto()
    FUSED = auto()
```

Existing output files are detected before re-running expensive steps.

Source: [`src/muvis_align/MVSRegistration.py`](https://github.com/ccp-volume-em/muvis-align/blob/main/src/muvis_align/MVSRegistration.py)

```python
def check_progress(self, output_filename, output_format):
    pair_mappings_filename = self.output + self.output_params.get('pair_mappings', default_pair_mappings_name)
    mappings_filename = self.output + self.output_params.get('mappings', default_mappings_name)
    if self.output_exists(output_filename, output_format):
        self.state = RegState.FUSED
    elif os.path.exists(mappings_filename):
        self.state = RegState.GLOBAL_REG
    elif os.path.exists(pair_mappings_filename):
        self.state = RegState.PAIRS_REG
```

Pair mappings, final mappings, and metrics are saved separately.

Source: [`src/muvis_align/MVSRegistration.py`](https://github.com/ccp-volume-em/muvis-align/blob/main/src/muvis_align/MVSRegistration.py)

```python
def register(self, register_msims=None, params=None):
    pair_results = self.register_pairs(register_msims=register_msims, params=params)
    self.save_pair_results(pair_results['pair_mappings'], metrics=pair_results['metrics'])
    results = self.register_global(self.pair_msims, params=params)
    self.save_group_pair_mappings()
    self.save_mappings(results['mappings'])
    self.save_metrics(results['metrics'])
    return results
```

### Restoring registered transforms from intermediate output

Registered alignment transforms are persisted as JSON intermediate outputs (`pair_mappings.json` and `mappings.json`) and reloaded on later runs when these files already exist.

Source: [`src/muvis_align/MVSRegistration.py`](https://github.com/ccp-volume-em/muvis-align/blob/main/src/muvis_align/MVSRegistration.py)

```python
def check_progress(self, output_filename, output_format):
    pair_mappings_filename = self.output + self.output_params.get('pair_mappings', default_pair_mappings_name)
    mappings_filename = self.output + self.output_params.get('mappings', default_mappings_name)
    if self.output_exists(output_filename, output_format):
        self.state = RegState.FUSED
    elif os.path.exists(mappings_filename):
        self.state = RegState.GLOBAL_REG
    elif os.path.exists(pair_mappings_filename):
        self.state = RegState.PAIRS_REG
```

When progress indicates pairwise/global registration already exists, `init_progress` loads saved mappings and reapplies transforms to the MSIMs instead of recomputing registration.

Source: [`src/muvis_align/MVSRegistration.py`](https://github.com/ccp-volume-em/muvis-align/blob/main/src/muvis_align/MVSRegistration.py)

```python
if self.is_global_registered():
    mappings = read_transforms(mappings_filename)
    ...
    self.mappings = {}
    for index, filename in enumerate(self.filenames):
        self.mappings[index] = xaffine_from_matrix(find_file_dict_item(mappings, filename))
    if self._msims is not None:
        self._apply_mappings(self._msims)
```

JSON persistence/reload is handled by shared utilities:

Source: [`src/muvis_align/util.py`](https://github.com/ccp-volume-em/muvis-align/blob/main/src/muvis_align/util.py)

```python
def import_json(filename):
    with open(filename, encoding='utf8') as file:
        data = json.load(file)
    return data


def export_json(filename, data):
    with open(filename, 'w', encoding='utf8') as file:
        json.dump(data, file, indent=4)
```

---

## Interactive interface with Xpra container

The Dockerfile defines a standard napari container and a second Xpra-enabled image for browser-based interactive use.

Source: [`Dockerfile`](https://github.com/ccp-volume-em/muvis-align/blob/main/Dockerfile). `docker-build-push.sh [version]`
builds the Xpra image and pushes it to `quay.io/ccp-volume-em/muvis-align-xpra`, tagged with the version (by default
the latest GitHub release) and `latest`; it needs `docker login quay.io`.

```dockerfile
FROM python:3.12-slim-bookworm AS muvis-align
...
COPY requirements.txt .

RUN python -m pip install --upgrade pip
RUN pip install -r requirements.txt
RUN pip install napari[all]
RUN pip install napari-ome-zarr

COPY run.py .
COPY pyproject.toml .
COPY src/ src/

RUN --mount=type=bind,source=.git,target=/app/.git \
    pip install .

ENTRYPOINT ["python3", "-m", "napari", "--plugin", "muvis-align"]
```

The Xpra stage installs Xpra and launches napari through a browser-accessible session.

Source: [`Dockerfile`](https://github.com/ccp-volume-em/muvis-align/blob/main/Dockerfile)

```dockerfile
FROM muvis-align AS muvis-align-xpra
...
RUN apt-get update && \
    apt-get install -yqq \
        xpra \
        xvfb \
        menu-xdg \
        xdg-utils \
        xterm \
        sshfs \
        x11-xkb-utils \
        xkb-data && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

ENV DISPLAY=:100
ENV XPRA_PORT=9876
ENV XPRA_START="python3 -c \"import napari; viewer = napari.Viewer(); viewer.window.add_plugin_dock_widget('muvis-align'); viewer.window._qt_window.showMaximized(); napari.run()\""
ENV XPRA_EXIT_WITH_CHILDREN="yes"
ENV XPRA_EXIT_WITH_CLIENT="no"
ENV XPRA_XVFB_SCREEN="8192x4096x24+32"
EXPOSE 9876
```

```dockerfile
CMD echo "Launching napari on Xpra. Connect via http://localhost:$XPRA_PORT or $(hostname -i):$XPRA_PORT"; \
    PATH=/usr/bin:/usr/local/bin:$PATH xpra start \
    --bind-tcp=0.0.0.0:$XPRA_PORT \
    --html=on \
    ...
    --resize-display=yes \
    --start-child="$XPRA_START" \
    --exit-with-children="$XPRA_EXIT_WITH_CHILDREN" \
    --exit-with-client="$XPRA_EXIT_WITH_CLIENT" \
    --daemon=no \
    --xvfb="/usr/bin/Xvfb +extension Composite +extension RANDR -screen 0 $XPRA_XVFB_SCREEN -dpi 96 -nolisten tcp -noreset" \
    --pulseaudio=no \
    --notifications=no \
    --bell=no \
    $DISPLAY
```

### On a Slurm cluster

On the cluster, Apptainer runs the Xpra image from a sandbox that `xpra-pull.sh` builds, and `xpra-run.sh`
starts it in a Slurm job. Both run from a folder holding the scripts, which also holds the container.

#### From your own machine

`xpra-connect.sh` does all of this from your own machine with one command:

```bash
bash xpra-connect.sh <user>@<login node> [folder on the cluster, default: muvis-align] [--pull]
```

On Windows, run it in Git Bash, or from PowerShell as `.\xpra-connect.sh <user>@<login node>`, which opens it in a
Git Bash window that waits for Enter before closing. `bash` in PowerShell is WSL's; there it uses Windows' own ssh
when WSL's cannot sign in.

It copies `xpra-run.sh` and `xpra-pull.sh` into the folder on the cluster (replacing what is there), builds the
container first if there is none yet (or with `--pull`), submits the job, tunnels to the compute node the job
starts on, and opens napari in your browser, already logged in. Closing napari ends the job; Ctrl-C closes the
connection and offers to cancel the job. `MUVIS_PARTITION`, `MUVIS_DATA_DIR` and `MUVIS_CONTAINER_DIR` set locally
are passed on to the cluster. With an
[SSH key](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/generating-a-new-ssh-key-and-adding-it-to-the-ssh-agent)
on the login node you are not asked for a password.

#### Step by step, on the cluster

With the two scripts in a folder on the cluster (e.g. a clone of this repository), on the login node:

```bash
bash xpra-pull.sh     # once, and to update: builds the container sandbox beside the scripts
bash xpra-run.sh      # submits the job, waits for it to start and prints how to connect
```

Then follow the printed steps on your own machine: open the `ssh -N -L ...` tunnel it shows, open
`http://localhost:9876/` in your browser and log in with the user name and password it shows. `sbatch xpra-run.sh`
works too; the steps are then in `muvis-align-<job id>.log` and the password in `~/.xpra/job-<job id>/passwd`.
The partition and data directory can be set with the same `MUVIS_*` variables; the job's resources are the
`#SBATCH` lines at the top of `xpra-run.sh`. Its memory (`--mem`) is passed into the container, where fusion's
blocks share a quarter of it and napari sizes its image cache against it: the script's 64G is enough for a
34,000-tile project.

`sbatch apptainer-check.sh` checks whether the compute nodes can run the image's SIF file directly, or unpack it on
every start, in which case the sandbox `xpra-pull.sh` builds is the faster choice; its verdict is at the end of
`muvis-align-apptainer-check-<job id>.log`.

---

## Summary table

| Practice                | Source-code implementation                                                  |
| ----------------------- | --------------------------------------------------------------------------- |
| NGFF                    | OME-Zarr default extension, NGFF v0.5, `to_ngff_zarr`                       |
| Larger-than-memory data | Dask-backed TIFF and Zarr sources, chunked fusion, direct Zarr output       |
| FAIR implementation     | package metadata, YAML configuration, RO-Crate generation, OME-Zarr outputs |
| Persistent metadata     | OME metadata parsing, `xarray`/`MSIM` spatial transforms, positions, scales, channels; interoperable NGFF RFC 6 affine transforms |
| Performance metrics     | NCC, SSIM, ONMI, MSE-derived score, registration quality (match rate), global residuals, timing logs |
| Resumable workflow      | state machine, pair mappings, global mappings, metrics CSV                  |
| Xpra interface          | Docker stage exposing browser-based napari over Xpra                        |

