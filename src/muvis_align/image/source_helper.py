from collections import Counter
import numpy as np
import os

from muvis_align.image.TiffImageSource import TiffImageSource
from muvis_align.image.ZarrImageSource import ZarrImageSource
from muvis_align.util import get_grid_angle, get_unique_file_labels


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


def get_missing_metadata_summary(sources):
    """One text for all sources, by count only: the position or pixel size their files lack, and whether every
    file shares one position. '' when nothing is wrong."""
    nsources = len(sources)
    counts = Counter((kind, dims) for source in sources for kind, dims in source.missing_metadata.items())
    lines = [f'{kind.capitalize()} {"/".join(dims)} missing in {count} of {nsources} files'
             + (' (1 µm used)' if kind == 'pixel size' else '')
             for (kind, dims), count in sorted(counts.items())]
    positions = [tuple(sorted(source.get_position().items())) for source in sources if source.get_position()]
    if len(positions) > 1 and len(set(positions)) == 1:
        lines.append(f'All {len(positions)} files with a position have the same position')
    if lines:
        lines.append('Set Source position / Source scale in the project settings')
    return '\n'.join(lines)
