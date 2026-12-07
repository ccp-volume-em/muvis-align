from muvis_align.constants import zarr_extension, tiff_extension, default_ome_zarr_version
from muvis_align.image.ome_tiff_helper import save_ome_tiff
from muvis_align.image.ome_zarr_helper import save_ome_zarr
from muvis_align.image.util import *


def save_image(filename, data, output_format=zarr_extension,
               transform_key=None, channels=None, translations0=None,
               block_size=None, ome_version=default_ome_zarr_version,
               verbose=False, progress_factory=None):
    """Write data as one OME-Zarr, or as one OME-TIFF when output_format is a tiff format. A multiscale `data`
    (such as a fused OME-Zarr read back) is written as a TIFF with its own levels."""
    levels, level_spacings = None, None
    if isinstance(data, xr.DataTree):
        level_sims = [msi_utils.get_sim_from_msim(data, scale=scale_key)
                      for scale_key in msi_utils.get_sorted_scale_keys(data)]
        levels = [level_sim.data for level_sim in level_sims]
        level_spacings = [round_significants(si_utils.get_spacing_from_sim(level_sim)['x'],
                                             pixel_size_significant_digits) for level_sim in level_sims]
        data = level_sims[0]
    if isinstance(data, list):
        data0 = data[0]
        positions = []
        rotations = []
        for index, data1 in enumerate(data):
            translation0 = translations0[index] if translations0 is not None else None
            position, rotation = get_data_mapping(data1, transform_key=transform_key, translation0=translation0)
            positions.append(position)
            rotations.append(rotation)
    else:
        data0 = data
        # metadata: only use coords of fused image
        translation0 = translations0[0] if translations0 is not None else None
        position, rotation = get_data_mapping(data, transform_key=transform_key, translation0=translation0)
        nplanes = data.sizes.get('z', 1) * data.sizes.get('c', 1) * data.sizes.get('t', 1)
        positions = [position] * nplanes
        rotations = [rotation] * nplanes

    if channels is None:
        channels = data.attrs.get('channels', [])

    if block_size:
        if not isinstance(block_size, (list, tuple)):
            block_size = [block_size] * 2
        if 'z' in data0.dims and len(block_size) < 3:
            block_size = list(block_size) + [1]
        block_size = tuple(reversed(block_size))
        chunking = dict(zip(data0.dims, retuple(block_size, data0.shape)))
        if isinstance(data, list):
            data = [data1.chunk(chunks=chunking) for data1 in data]
        else:
            data = data.chunk(chunks=chunking)

    dimension_order = ''.join(data0.dims)
    pixel_size = {dim: round_significants(spacing, pixel_size_significant_digits)
                  for dim, spacing in si_utils.get_spacing_from_sim(data0).items()}

    if 'tif' in (output_format or ''):
        if isinstance(data, list):
            raise ValueError('Compose keeps each source as it is, which only an OME-Zarr scene holds: '
                             'choose OME-Zarr as the fusion format')
        save_ome_tiff(str(filename) + tiff_extension, data.data, dimension_order, pixel_size,
                      channels, positions, rotation, tile_size=block_size, levels=levels, level_spacings=level_spacings,
                      progress_factory=progress_factory)
    else:
        save_ome_zarr(str(filename) + zarr_extension, data, dimension_order, pixel_size,
                      channels, positions, rotations, ome_version=ome_version,
                      pyramid_downsample=2, progress_factory=progress_factory)
