import numpy as np
import pytest

from tests.data_builders import make_sim


@pytest.mark.parametrize('order', [(0, 1), (1, 0)])
def test_first_view_fusion_keeps_the_earlier_source_where_tiles_overlap(order):
    from multiview_stitcher import fusion, msi_utils

    values, origins = (10, 20), (0.0, 6.0)
    sims = [make_sim(np.full((8, 8), values[index], np.uint16), translation={'y': 0.0, 'x': origins[index]},
                     transform_key='source')
            for index in order]
    msims = [msi_utils.get_msim_from_sim(sim, scale_factors=[]) for sim in sims]

    fused = fusion.fuse(msims, transform_key='source', fusion_func=fusion.first_view_fusion,
                        output_chunksize=4)
    fused = np.asarray(msi_utils.get_sim_from_msim(fused).data).squeeze()

    first = values[order[0]]
    # tiles overlap in x 6-7: the first source given wins there, whichever it is
    np.testing.assert_array_equal(fused[:, 6:8], first)
    np.testing.assert_array_equal(fused[:, :6], 10)
    np.testing.assert_array_equal(fused[:, 8:], 20)
