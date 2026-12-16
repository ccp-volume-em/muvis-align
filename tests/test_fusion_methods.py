import warnings

import numpy as np
import pytest

from tests.data_builders import make_sim

nan = np.nan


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


@pytest.mark.parametrize('views, shape, dtype', [
    (1, (64, 64), np.float32), (3, (1, 128, 96), np.float32), (7, (40, 50), np.float64)])
def test_the_one_pass_average_is_multiview_stitchers_exactly(views, shape, dtype):
    """The average, built without a stack and a NaN-free copy per view, gives multiview_stitcher's values bit for bit,
    including the pixels no view reaches - and additive, the average clipped, numpy's clipped nanmean."""
    from multiview_stitcher.fusion import simple_average_fusion
    from muvis_align.fusion_methods.FusionMethodAdditive import FusionMethodAdditive
    from muvis_align.fusion_methods.FusionMethodAverage import FusionMethodAverage

    rng = np.random.default_rng(0)
    stack = rng.uniform(-10, 65545, (views,) + shape).astype(dtype)
    stack[rng.random(stack.shape) < 0.4] = nan
    stack[..., :3] = nan

    result = FusionMethodAverage(np.zeros(1, np.uint16)).fusion(stack)
    additive = FusionMethodAdditive(np.zeros(1, np.uint16)).fusion(stack)

    assert result.dtype == stack.dtype
    np.testing.assert_array_equal(result, simple_average_fusion(stack))
    with np.errstate(invalid='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        expected_additive = np.nanmean(stack, axis=0, dtype=stack.dtype).clip(0, 65535)
    np.testing.assert_array_equal(additive, expected_additive)
