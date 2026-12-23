import glob
import threading
import logging
import time
from contextlib import nullcontext
import networkx as nx
import numpy as np
import pytest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from muvis_align.constants import default_fusion_memory_pool, default_fusion_workers
from muvis_align.MVSRegistration import MVSRegistration, RegState
from muvis_align.image.flatfield import apply_msim_flatfield_model
from muvis_align.image.util import get_msim_image0
from muvis_align.robust_resolution import find_reference_view
from tests.data_builders import DATA_DIR, TIFF_FILES, ZARR_FILES, make_msim, prepared_registration

S000_TILES = [(DATA_DIR / name).as_posix() for name in ZARR_FILES]
TWO_TILES = S000_TILES[:2]
TWO_TIFFS = [(DATA_DIR / name).as_posix() for name in TIFF_FILES[:2]]
ALL_TILES = sorted(glob.glob('data/S*/*.ome.zarr'))


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        (RegState.UNINIT, (False, False, False, False)),
        (RegState.INIT, (True, False, False, False)),
        (RegState.PAIRS_REG, (True, True, False, False)),
        (RegState.GLOBAL_REG, (True, True, True, False)),
        (RegState.FUSED, (True, True, True, True)),
    ],
    ids=lambda value: value.name if isinstance(value, RegState) else None,
)
def test_registration_state_predicates(state, expected):
    registration = MVSRegistration()
    registration.state = state

    actual = (
        registration.is_initialised(),
        registration.is_pairs_registered(),
        registration.is_global_registered(),
        registration.is_fused(),
    )

    assert actual == expected


def test_reset_clears_registration_state():
    registration = MVSRegistration()
    registration.state = RegState.FUSED
    registration.msims = [object()]
    registration.metrics = {"quality": 1}
    # a per-scale build is as stale as the full one once positions/transforms are rebuilt
    registration._scaled_msims = {'4': ['msim0']}
    registration.pairs_graph = object()
    registration.pair_msims = [object()]
    registration.pairs = [(0, 1)]

    registration.reset()

    assert registration.pairs_graph is None
    assert registration.pair_msims is None
    assert registration.pairs == []
    assert registration.state is RegState.UNINIT
    assert registration.msims == []
    assert registration.register_msims is None
    assert registration.sources == []
    assert registration.metrics == {}
    assert registration._scaled_msims == {}


@pytest.mark.parametrize(("metrics", "expected"), [
    # a registration run here: the summary of the registered overlaps, and the pairs' quality apart
    ({'summary': {'source_metadata': {'ncc': 0.25}, 'registered': {'ncc': 0.75, 'ssim': np.nan},
                  'transform': {'quality': 0.5}}},
     {'ncc': 0.75, 'quality': 0.5}),
    # loaded from the metrics file: the mean over its pairs
    ({'summary': {'transform': {'registered': 0.5}},
      'pairs': {(0, 1): {'registered': {'ncc': 0.5, 'quality': 0.25}}, (1, 2): {'registered': {'ncc': 1.0}}}},
     {'ncc': 0.75, 'quality': 0.25}),
    # not registered
    ({}, {}),
])
def test_summary_metrics(metrics, expected):
    reg = MVSRegistration()
    reg.metrics = metrics
    assert reg.summary_metrics() == expected


def test_init_with_explicit_files_sets_labels_and_output(tmp_path):
    # a list input_path is glob-expanded (it may also be unexpanded patterns, e.g. from a
    # comma-separated UI input path), so the files need to actually exist here
    inputs = [str(tmp_path / "tile_01.tif"), str(tmp_path / "tile_02.tif")]
    for path in inputs:
        Path(path).touch()

    registration = MVSRegistration()
    result = registration.init(
        operation="register",
        label="sample",
        input_path=inputs,
        input_labels=["left", "right"],
        output_path="results/",
    )

    assert result is True
    assert registration.state is RegState.INIT
    assert registration.filenames == [Path(path).as_posix() for path in inputs]
    assert registration.file_labels == ["left", "right"]
    assert registration.output == str(tmp_path / "results") + "/"


def test_init_expands_a_folder_item_to_its_files_but_keeps_a_zarr_folder_whole(tmp_path):
    (tmp_path / "tiles").mkdir()
    for name in ("tile_01.tif", "tile_02.tif"):
        (tmp_path / "tiles" / name).touch()
    (tmp_path / "image.ome.zarr").mkdir()
    (tmp_path / "image.ome.zarr" / "zarr.json").touch()

    registration = MVSRegistration()
    registration.init(operation="register", input_path=[str(tmp_path / "tiles"), str(tmp_path / "image.ome.zarr")],
                      output_path="results/")

    assert registration.filenames == [(tmp_path / "image.ome.zarr").as_posix(),
                                      (tmp_path / "tiles" / "tile_01.tif").as_posix(),
                                      (tmp_path / "tiles" / "tile_02.tif").as_posix()]
    assert registration.output == str(tmp_path / "tiles" / "results") + "/"
    assert registration.input_groups == [1, 0, 0]


def test_init_returns_false_when_pattern_has_no_files(tmp_path):
    registration = MVSRegistration()

    with patch("muvis_align.MVSRegistration.dir_regex", return_value=[]):
        result = registration.init(
            input_path=str(tmp_path / "*.tif"),
            output_path="results/",
        )

    assert result is False


def test_init_params_reads_the_project_sections():
    registration = MVSRegistration()
    params = {
        "input_output": {"input_path": "images/*.tif", "output_path": "results/", "overwrite": True,
                         "source_position_x": "source invert", "normalise_rotated_positions": True},
        "pre_processing": {"scale": 2},
        "registration": {"operation": "register", "method": "phase", "pairing": "stack"},
        "fusion": {"method": "max"},
    }
    with patch.object(registration, "init", return_value=True) as init:
        result = registration.init_params(params, verbose=True, debug=True)

    assert result is True
    assert registration.preprocess_params == {"scale": 2}
    assert registration.fusion_params == {"method": "max"}
    kwargs = init.call_args.kwargs
    assert (kwargs["operation"], kwargs["input_path"], kwargs["output_path"], kwargs["pairing"]) == (
        "register", "images/*.tif", "results/", "stack")
    assert kwargs["source_metadata"] == {"position": {"x": "source invert"}, "norm": True}
    assert (kwargs["overwrite"], kwargs["verbose"], kwargs["debug"]) == (True, True, True)


@pytest.mark.parametrize("params", [
    {"operation": "register", "input": "images/*.tif"},
    {"general": {}, "operations": [{"input_output": {"input_path": "images/*.tif"}}]},
], ids=["operation", "operations-list"])
def test_init_params_refuses_a_former_layout(params):
    with pytest.raises(ValueError, match="former layout"):
        MVSRegistration().init_params(params)


def _make_msims(count=1, size=8, pixel_size=1.0):
    # small single-level msims, cheap enough for preprocess() to really run its per-level steps
    return [make_msim(np.full((size, size), index + 1, dtype=np.uint16),
                      scale={'x': pixel_size, 'y': pixel_size}) for index in range(count)]


@pytest.mark.parametrize(
    ("kwargs", "expected_modified"),
    [
        ({}, False),
        ({"scale": 1}, False),
        ({"normalisation": "none"}, False),
        ({"normalisation": False}, False),
        ({"gaussian_sigma": 1}, True),
    ],
)
def test_preprocess_sets_modified_flag_for_enabled_steps(kwargs, expected_modified):
    registration = MVSRegistration()
    registration.scales = [{"x": 1.0, "y": 1.0}]
    registration.source_transform_key = "source_metadata"
    msims = _make_msims()

    _, modified = registration.preprocess(msims, **kwargs)

    assert modified is expected_modified


def _flatfield_registration(z_positions):
    """A registration of small uint16 sources at `z_positions` (a section per z), each source's msim built as itself,
    and the flat-field model stubbed: (registration, msims, the stub's calls, patches to enter, the model)."""
    import muvis_align.MVSRegistration as mvs_registration_module
    from muvis_align.image import flatfield

    registration = MVSRegistration()
    count = len(z_positions)
    registration.scales = [{"x": 1.0, "y": 1.0}] * count
    registration.positions = [{"x": index * 8.0, "y": 0.0, "z": z} for index, z in enumerate(z_positions)]
    msims = [make_msim(np.random.default_rng(index).integers(1000, 60000, (8, 8)).astype(np.uint16))
             for index in range(count)]
    registration.sources = [SimpleNamespace(index=index, get_size=lambda: {"y": 8, "x": 8}) for index in range(count)]
    registration._msim_output_order, registration._msim_z_scale = 'yx', None
    registration._msim_transforms = [None] * count
    light = (np.random.default_rng(9).random((1, 1, 8, 8)) * 0.3 + 0.6).astype(np.float32)
    model = flatfield.calc_flatfield_model(get_msim_image0(msims[0]).dims, [0.5], [light])
    model_calls = []

    def stub_model(model_msims, quantiles):
        model_calls.append((len(model_msims), tuple(quantiles)))
        return model

    patches = (patch.object(mvs_registration_module, "calc_msims_flatfield_model", stub_model),
               patch.object(mvs_registration_module, "build_source_msim",
                            lambda source, *args, **kwargs: msims[source.index]),
               # sections of a few tiles each: every one modelled
               patch.object(mvs_registration_module, "flatfield_min_images", 1))
    return registration, msims, model_calls, patches, model


def test_the_view_computes_a_sections_flatfield_model_from_its_own_tiles_only():
    # two tiles at z 0, one at z 1: viewing the second section reads its one tile; fusion adds only the first
    registration, msims, model_calls, patches, model = _flatfield_registration([0, 0, 1])
    params = {"flatfield_quantiles": "0.5"}
    phases = []
    with patches[0], patches[1], patches[2]:
        pending = [registration.flatfield_pending(params)]
        viewed = registration.flatfield_model(2, params)
        viewed_again = registration.flatfield_model(2, params)
        calls_after_view = list(model_calls)
        pending.append(registration.flatfield_pending(params))
        fuse_msims = registration.flatfield_corrected_msims(
            msims, params, progress_factory=lambda **kwargs: phases.append(kwargs) or nullcontext(MagicMock()))
        pending.append(registration.flatfield_pending(params))
        registration.flatfield_corrected_msims(msims, params, progress_factory=lambda **kwargs: phases.append(kwargs))

    # the first section is still missing after the view; fusion computes it, as one phase, and then none is
    assert pending == [True, True, False]
    assert [phase["desc"] for phase in phases] == ["Flat-field model"]
    assert viewed is model and viewed_again is model
    assert calls_after_view == [(1, (0.5,))]
    assert model_calls == [(1, (0.5,)), (2, (0.5,))]
    for msim, fuse_msim in zip(msims, fuse_msims):
        expected = get_msim_image0(apply_msim_flatfield_model(msim, model))
        np.testing.assert_array_equal(np.asarray(get_msim_image0(fuse_msim)), np.asarray(expected))


def test_flatfield_models_are_per_input_group_and_field_of_view():
    # one section: a field at two pixel sizes, a larger field alone (too few), and a second input item
    import muvis_align.MVSRegistration as mvs_registration_module

    registration, msims, model_calls, patches, model = _flatfield_registration([0] * 5)
    sizes = [8, 16, 16, 8, 8]
    registration.scales = [{"x": scale, "y": scale} for scale in [1.0, 0.5, 1.0, 1.0, 1.0]]
    registration.sources = [SimpleNamespace(index=index, get_size=lambda size=size: {"y": size, "x": size})
                            for index, size in enumerate(sizes)]
    registration.input_groups = [0, 0, 0, 1, 1]
    registration.file_labels = [f"tile-{index}" for index in range(5)]
    with patches[0], patches[1], patch.object(mvs_registration_module, "flatfield_min_images", 2):
        groups = registration.flatfield_groups()
        corrected = registration.flatfield_corrected_msims(msims, {"flatfield_quantiles": "0.5"})

    assert groups == [[0, 1], [2], [3, 4]]
    assert model_calls == [(2, (0.5,)), (2, (0.5,))]
    assert corrected[2] is msims[2]
    for index in (0, 1, 3, 4):
        np.testing.assert_array_equal(np.asarray(get_msim_image0(corrected[index])),
                                      np.asarray(get_msim_image0(apply_msim_flatfield_model(msims[index], model))))


def test_fusion_flatfield_corrects_every_source_with_the_pre_processing_model():
    # fusion applies only the flat-field, with the model pre-processing computed
    from muvis_align.image import flatfield

    registration, msims, model_calls, patches, model = _flatfield_registration([0, 0, 0])
    params = {"flatfield_quantiles": "0.5", "gaussian_sigma": 2, "normalisation": "global"}
    with patches[0], patches[1], patches[2]:
        registered_msims, _ = registration.preprocess(msims, **params)
        view_models = registration.flatfield_models(params)
        fuse_msims = registration.flatfield_corrected_msims(msims, params)
        unchanged = registration.flatfield_corrected_msims(msims, {**params, "flatfield_quantiles": ""})
        registration.flatfield_corrected_msims(msims, {**params, "flatfield_quantiles": "0.9"})

    assert view_models == [model] * 3
    assert len(registered_msims) == 3 and len(fuse_msims) == 3
    for msim, fuse_msim in zip(msims, fuse_msims):
        expected = flatfield.apply_msim_flatfield_model(msim, model)
        np.testing.assert_array_equal(np.asarray(get_msim_image0(fuse_msim)), np.asarray(get_msim_image0(expected)))
    assert unchanged is msims
    # pre-processing's model reused for the same settings, computed again for other quantiles
    assert model_calls == [(3, (0.5,)), (3, (0.9,))]


def _half_size_msims(msims, sources, scale, bin_shortfall=False):
    # per source alone, as the real downscale is: what each path gives a source cannot depend on the others
    return [make_msim(np.asarray(get_msim_image0(msim)).squeeze()[::scale, ::scale]) for msim in msims]


@pytest.mark.parametrize("params", [
    {"scale": "2"},
    {"flatfield_quantiles": "0.5", "gaussian_sigma": 1, "normalisation": "single"},
    {"flatfield_quantiles": "0.5", "normalisation": "global"},
], ids=["downscale", "flatfield-gaussian-individual", "global-normalisation"])
def test_preprocessing_two_sources_gives_their_pixels_of_a_full_run(params):
    # the registration preview pre-processes its pair alone: the result must be the full run's for those sources
    import muvis_align.MVSRegistration as mvs_registration_module

    registration, msims, _, patches, _ = _flatfield_registration([0, 0, 1])
    # two input items: global normalisation's stats are each item's own
    registration.input_groups = [0, 0, 1]
    pair = [0, 2]
    with patches[0], patches[1], patches[2], \
            patch.object(mvs_registration_module, "select_msim_subpyramid_at_scale", _half_size_msims), \
            patch.object(mvs_registration_module, "get_level_from_scale", lambda source, scale: (0, {}, None)):
        pair_msims = registration.preprocess_sources(pair, params)
        # nothing the pair path computed reused: the full run makes its own models and stats
        registration._flatfield_key = None
        registration._global_normalise_stats.clear()
        full_msims, _ = registration.preprocess(msims, **params)

    if params.get("normalisation") == "global":
        assert sorted(group for _, group in registration._global_normalise_stats) == [0, 1]
    for index, pair_msim in zip(pair, pair_msims):
        np.testing.assert_array_equal(np.asarray(get_msim_image0(pair_msim)),
                                      np.asarray(get_msim_image0(full_msims[index])))


def test_register_msims_are_current_only_for_the_settings_they_were_made_with():
    registration = MVSRegistration()
    registration.scales = [{"x": 1.0, "y": 1.0}]
    registration.source_transform_key = "source_metadata"
    registration.preprocess(_make_msims(), scale="1", gaussian_sigma="", normalisation="none")

    # written differently, the same pixels
    assert registration.register_msims_current({"scale": None, "gaussian_sigma": 0, "normalisation": False})
    assert not registration.register_msims_current({"scale": "2"})
    assert not registration.register_msims_current({"normalisation": "single"})


def test_gaussian_sigma_is_in_pixels_at_the_finest_pixel_size():
    # the same physical blur everywhere: a coarser image or level gets proportionally fewer pixels of sigma
    import muvis_align.MVSRegistration as mvs_registration_module

    registration = MVSRegistration()
    registration.scales = [{"x": 0.5, "y": 0.5}, {"x": 2.0, "y": 2.0}]
    registration.source_transform_key = "source_metadata"
    msims = [make_msim(np.ones((16, 16), dtype=np.uint16), scale={"x": scale, "y": scale}, scale_factors=[2])
             for scale in (0.5, 2.0)]
    sigmas = []

    def record_sigma(sim, transform_key, sigma):
        sigmas.append((float(sim.x[1] - sim.x[0]), sigma))
        return sim

    with patch.object(mvs_registration_module, "gaussian_filter_sim", record_sigma):
        registration.preprocess(msims, gaussian_sigma=4)

    assert sorted(sigmas) == [(0.5, 4.0), (1.0, 2.0), (2.0, 1.0), (4.0, 0.5)]


def test_preprocess_reports_an_option_it_does_not_recognise(caplog):
    """A project file may carry options preprocess() does not implement, so an unknown one is
    not fatal - but passing the whole section as one keyword (params=...) instead of expanding
    it leaves every step at its default, and registration then runs at full resolution with
    nothing to say why."""
    registration = MVSRegistration()
    registration.scales = [{"x": 1.0, "y": 1.0}]
    registration.source_transform_key = "source_metadata"
    msims = _make_msims()

    with caplog.at_level(logging.WARNING):
        _, modified = registration.preprocess(msims, params={"scale": 8}, typo=1)

    assert modified is False
    assert 'unknown pre-processing option' in caplog.text
    assert 'params' in caplog.text and 'typo' in caplog.text


def test_preprocess_applies_scale_via_select_msim_subpyramid():
    # `scale` selects a sub-pyramid of the msims given, not a resize or a second init_data()
    registration = MVSRegistration()
    registration.scales = [{"x": 1.0, "y": 1.0}]
    registration.source_transform_key = "source_metadata"
    registration.sources = [object()]
    msims = _make_msims()

    with patch(
        "muvis_align.MVSRegistration.select_msim_subpyramid_at_scale", return_value=msims,
    ) as select_msim_subpyramid_at_scale:
        _, modified = registration.preprocess(msims, scale=2)

    assert modified is True
    select_msim_subpyramid_at_scale.assert_called_once_with(msims, registration.sources, 2, bin_shortfall=True)


def test_validate_overlap_reports_near_images():
    registration = MVSRegistration()
    sims = [object(), object()]
    positions = [{"x": 0.0, "y": 0.0}, {"x": 0.5, "y": 0.0}]

    with (
        patch(
            "muvis_align.MVSRegistration.get_sim_position_final",
            side_effect=positions,
        ),
        patch(
            "muvis_align.MVSRegistration.get_sim_physical_size",
            return_value={"x": 1.0, "y": 1.0},
        ),
    ):
        distances, overlaps = registration.validate_overlap(
            sims, ["left", "right"]
        )

    assert len(distances) == 2
    assert overlaps == [True, True]


def test_get_metrics_supports_summary_tuple_and_numpy_pair():
    registration = MVSRegistration()
    registration.metrics = {
        "summary": {"source": {"quality": 0.5}},
        "pairs": {(0, 1): {"registered": {"quality": 0.8}}},
    }

    assert registration.get_metrics("quality") == 0.5
    assert registration.get_metrics(
        "quality", np.array([0, 1])
    ) == pytest.approx(0.8)
    assert registration.get_metrics(pair=(3, 4)) == {}


def test_output_exists_supports_zarr_and_regular_files(tmp_path):
    registration = MVSRegistration()
    registration.output = str(tmp_path) + "/"
    zarr_output = tmp_path / "fused.zarr"
    zarr_output.mkdir()
    (zarr_output / "zarr.json").write_text("{}", encoding="utf-8")
    (tmp_path / "preview.tif").write_bytes(b"image")

    assert registration.output_exists("fused", ".zarr")
    assert registration.output_exists("preview", "tif")
    assert not registration.output_exists("missing", ".zarr")


@pytest.mark.parametrize(
    ("output_exists", "existing_path", "expected_state"),
    [
        (True, None, RegState.FUSED),
        (False, "mappings.json", RegState.GLOBAL_REG),
        (False, "pair_mappings.json", RegState.PAIRS_REG),
    ],
)
def test_check_progress_uses_most_advanced_available_state(
    output_exists, existing_path, expected_state
):
    registration = MVSRegistration()
    registration.output = "output/"

    def path_exists(path):
        return existing_path is not None and path.endswith(existing_path)

    with (
        patch.object(
            registration, "output_exists", return_value=output_exists
        ),
        patch(
            "muvis_align.MVSRegistration.os.path.exists",
            side_effect=path_exists,
        ),
    ):
        registration.check_progress("fused", ".zarr")

    assert registration.state is expected_state


def test_discard_saved_progress_leaves_no_registration_to_resume(tmp_path):
    registration = MVSRegistration()
    registration.output = "elsewhere/"
    for name in ("pair_mappings.json", "mappings.json", "mappings.csv", "metrics.csv", "residuals.csv",
                 "project.yml"):
        (tmp_path / name).write_text("{}")
    assert len(registration.saved_progress_paths(str(tmp_path))) == 5

    registration.discard_saved_progress(str(tmp_path))

    assert registration.saved_progress_paths(str(tmp_path)) == []
    assert [path.name for path in tmp_path.iterdir()] == ["project.yml"]


def test_init_data_defers_msim_construction_to_first_msims_read(tmp_path):
    """init_data() should only resolve cheap per-source metadata (position/scale/rotation) -
    the expensive per-source msim build (build_source_msim(), the actual bottleneck when
    loading many tiles) must not run until something genuinely reads reg.msims."""
    reg = prepared_registration(TWO_TIFFS, tmp_path, preprocess=False)

    # cheap metadata is already fully resolved...
    assert reg._msims is None  # ... but the expensive msims list is not built yet
    assert len(reg.positions) == 2
    assert len(reg.scales) == 2
    assert len(reg.rotations) == 2
    assert all(source._msim is None for source in reg.sources)  # per-source msim deferred too

    # reading reg.msims (the property) triggers the deferred build, on demand
    msims = reg.msims
    assert len(msims) == 2
    assert reg._msims is msims
    # and not even then is each source's own msim built: the run's msims come straight off the
    # source's arrays, so the get_sim_from_array per level that one would cost never happens
    assert all(source._msim is None for source in reg.sources)


def test_register_overlap_registers_one_cached_overlap_crop_with_each_methods_params(tmp_path):
    """A caller (e.g. a UI preview) caches select_pair_overlap()'s crop and re-runs register_overlap() on it for
    parameter-only changes. The registration itself is stubbed: what is checked is the crop and result handling."""
    from multiview_stitcher.registration import get_affine_from_intrinsic_affine

    reg = prepared_registration(TWO_TILES, tmp_path)
    overlap1, overlap2, sims_pixel_space = reg.select_pair_overlap(reg.register_msims[0], reg.register_msims[1],
                                                                   params={'method': 'orb', 'pairing': 'orthogonal'})
    assert overlap1.ndim == 2 and overlap2.ndim == 2

    matrix = np.array([[1.0, 0.0, 3.0], [0.0, 1.0, -2.0], [0.0, 0.0, 1.0]])
    registered = []

    def pairwise_reg_func(fixed_data, moving_data, **kwargs):
        registered.append((fixed_data, moving_data))
        return {'affine_matrix': matrix, 'quality': 0.75, 'fixed_points': [], 'moving_points': []}

    with patch.object(reg, 'create_registration_method', return_value=(None, pairwise_reg_func, {})) as create:
        results = [reg.register_overlap(overlap1, overlap2, sims_pixel_space, params={'method': method})
                   for method in ('orb', 'sift')]

    assert [call.kwargs['params'] for call in create.call_args_list] == [{'method': 'orb'}, {'method': 'sift'}]
    for fixed_data, moving_data in registered:
        np.testing.assert_array_equal(fixed_data, registered[0][0])
        np.testing.assert_array_equal(moving_data, registered[0][1])
    expected = get_affine_from_intrinsic_affine(matrix, sims_pixel_space[0], sims_pixel_space[1],
                                                transform_key_fixed=reg.source_transform_key,
                                                transform_key_moving=reg.source_transform_key)
    for transform, quality, result in results:
        np.testing.assert_array_equal(np.asarray(transform), np.asarray(expected))
        assert quality == 0.75
        # the raw result survives: feature methods' points feed a napari preview overlay
        assert set(result) == {'affine_matrix', 'quality', 'fixed_points', 'moving_points'}


def test_register_pairs_computes_without_linear_fusion(tmp_path):
    """dask's linear fusion can give two pairs' fused chains one key (a 115-char prefix plus 4 hash
    digits), handing a pair another pair's crop - so both computes of register_pairs() run without it.
    The metrics run on threads with OpenBLAS at one thread: its own pool, started from many threads,
    crashed the process."""
    import dask
    import multiview_stitcher.metrics
    from threadpoolctl import threadpool_info
    import muvis_align.MVSRegistration as mvs_registration_module

    seen = {}

    def recording(name, func):
        def wrapper(*args, **kwargs):
            seen[name] = {
                'fuse': dask.config.get('optimization.fuse.active', None),
                'scheduler': dask.config.get('scheduler', None),
                # only OpenBLAS crashed; macOS numpy uses Accelerate, which has no pool to limit
                'openblas_threads': {pool['num_threads'] for pool in threadpool_info()
                                     if pool['internal_api'] == 'openblas'},
            }
            return func(*args, **kwargs)
        return wrapper

    reg = prepared_registration(TWO_TILES, tmp_path)
    with patch.object(mvs_registration_module, 'compute_pairwise_registrations',
                      recording('pairs', mvs_registration_module.compute_pairwise_registrations)),             patch.object(multiview_stitcher.metrics, 'tile_pair_image_metrics',
                         recording('metrics', multiview_stitcher.metrics.tile_pair_image_metrics)):
        reg.register_pairs(reg.register_msims, params={'method': 'phase_correlation', 'pairing': 'orthogonal',
                                                       'metrics': ['ncc']})

    assert seen['pairs']['fuse'] is False
    # one synchronous compute a pair, on several threads
    assert seen['metrics']['fuse'] is False
    # the synchronous scheduler, with its own (no) callbacks: see metrics._scheduler
    assert seen['metrics']['scheduler'].func is dask.local.get_sync
    assert seen['metrics']['scheduler'].keywords == {'callbacks': ()}
    assert seen['metrics']['openblas_threads'] <= {1}


def test_register_pairs_defers_link_quality_without_changing_results(tmp_path):
    """Only the chosen candidate's spearman quality is computed; the result must match computing
    all of them, and multiview_stitcher's function is put back afterwards."""
    import contextlib
    import networkx as nx
    from multiview_stitcher import registration
    import muvis_align.MVSRegistration as mvs_registration_module

    reg = prepared_registration(TWO_TILES, tmp_path)
    params = {'method': 'phase_correlation', 'pairing': 'orthogonal'}
    original = registration.link_quality_metric_func

    def register():
        reg.register_pairs(reg.register_msims, params=params)
        return {edge: (float(np.asarray(quality).squeeze()),
                       np.asarray(nx.get_edge_attributes(reg.pairs_graph, 'transform')[edge]))
                for edge, quality in nx.get_edge_attributes(reg.pairs_graph, 'quality').items()}

    deferred = register()
    assert registration.link_quality_metric_func is original
    with patch.object(mvs_registration_module, 'deferred_link_quality', contextlib.nullcontext):
        eager = register()

    assert deferred.keys() == eager.keys()
    for edge, (quality, transform) in eager.items():
        assert deferred[edge][0] == pytest.approx(quality, nan_ok=True)
        np.testing.assert_array_equal(deferred[edge][1], transform)


def test_register_pairs_one_compute_a_pair_matches_across_thread_counts(tmp_path):
    """Each pair is its own compute on a thread (when a pair cannot go to a worker process); results must
    not depend on how many threads. A lone thread keeps the threads scheduler so a single pair still runs
    its tasks in parallel. Pairs go largest estimated cost first."""
    import dask
    import networkx as nx
    import muvis_align.MVSRegistration as mvs_registration_module

    reg = prepared_registration(S000_TILES, tmp_path)
    original = mvs_registration_module.compute_pairwise_registrations
    original_graph = mvs_registration_module.build_view_adjacency_graph

    def register(threads):
        seen = []

        def recording(msims, g_reg, **kwargs):
            seen.append((g_reg.number_of_edges(), dask.config.get('scheduler', None)))
            order.append(tuple(sorted(g_reg.edges))[0])
            return original(msims, g_reg, **kwargs)

        def unequal_overlaps(*args, **kwargs):
            # the four tiles overlap their neighbours equally: the last pair in source order made the largest
            graph = original_graph(*args, **kwargs)
            graph.edges[2, 3]['overlap'] *= 10
            graph.edges[0, 1]['overlap'] *= 0.1
            return graph

        with patch.object(mvs_registration_module, 'compute_pairwise_registrations', recording),                 patch.object(mvs_registration_module, 'build_view_adjacency_graph', unequal_overlaps),                 patch.object(mvs_registration_module, 'picklable', lambda value: False):
            reg.register_pairs(reg.register_msims, params={'method': 'phase_correlation', 'pairing': 'orthogonal',
                                                           'n_parallel_pairwise_regs': threads})
        results = {edge: (float(np.asarray(quality).squeeze()),
                          np.asarray(nx.get_edge_attributes(reg.pairs_graph, 'transform')[edge]))
                   for edge, quality in nx.get_edge_attributes(reg.pairs_graph, 'quality').items()}
        return results, seen

    order = []
    single, single_seen = register(1)
    assert order[0] == (2, 3) and order[-1] == (0, 1)
    threaded, threaded_seen = register(3)

    assert len(single) > 1
    assert set(single_seen) == {(1, 'threads')}
    assert set(threaded_seen) == {(1, 'synchronous')}
    assert threaded.keys() == single.keys()
    for edge, (quality, transform) in single.items():
        assert threaded[edge][0] == pytest.approx(quality, nan_ok=True)
        np.testing.assert_array_equal(threaded[edge][1], transform)


@pytest.mark.parametrize('overlap_margin', [None, 0.3])
def test_register_pairs_default_pairing_hands_over_candidates_for_the_same_graph(tmp_path, overlap_margin):
    """Left to search itself, multiview_stitcher pairs every source within the largest one's
    diameter - with overview images among tiles, nearly every pair. It gets the bounding-box
    candidates instead, and must end up with the graph its own search gives, at the same margin."""
    import dask
    from multiview_stitcher import mv_graph
    import muvis_align.MVSRegistration as mvs_registration_module
    from muvis_align.image.util import overlap_margin_tolerance

    reg = prepared_registration(S000_TILES, tmp_path)
    original = mvs_registration_module.build_view_adjacency_graph
    handed = []

    def recording(msims, transform_key, pairs, **kwargs):
        handed.append((pairs, kwargs['overlap_tolerance']))
        return original(msims, transform_key, pairs, **kwargs)

    with patch.object(mvs_registration_module, 'build_view_adjacency_graph', recording):
        reg.register_pairs(reg.register_msims, params={'method': 'phase_correlation', 'pairing': 'default',
                                                       'overlap_margin': overlap_margin})
    tolerance = overlap_margin_tolerance(reg.pair_msims, overlap_margin) or 0
    with dask.config.set(scheduler='threads'):
        own = mv_graph.build_view_adjacency_graph_from_msims(reg.pair_msims, transform_key=reg.source_transform_key,
                                                             overlap_tolerance=tolerance)

    assert handed and handed[0][0] is not None
    assert handed[0][1] == tolerance
    assert {frozenset(edge) for edge in reg.pairs_graph.edges} == {frozenset(edge) for edge in own.edges}


def _channel_msim(labels):
    return make_msim(np.zeros((1, len(labels), 4, 4), dtype=np.uint8), dims='tcyx', c_coords=list(labels))


def test_registration_channel_by_index_by_label_or_the_only_one():
    from muvis_align.MVSRegistration import resolve_registration_channel

    assert resolve_registration_channel(_channel_msim(['#0', '#1']), 1) == '#1'
    assert resolve_registration_channel(_channel_msim(['#0', '#1']), '#1') == '#1'
    # a project set up for files that named their one channel differently
    assert resolve_registration_channel(_channel_msim(['#0']), 'channel 0') == '#0'
    with pytest.raises(ValueError, match="'#0', '#1'"):
        resolve_registration_channel(_channel_msim(['#0', '#1']), 'channel 0')


def test_registration_channel_is_chosen_once_per_set_of_labels(caplog):
    from muvis_align.MVSRegistration import resolve_registration_channel

    chosen = {}
    with caplog.at_level('WARNING'):
        labels = [resolve_registration_channel(_channel_msim([name]), 'channel 0', chosen)
                  for name in ('#0', '#0', 'other', '#0')]

    assert labels == ['#0', '#0', 'other', '#0']
    assert sum('not found' in message for message in caplog.messages) == 2


def test_register_pairs_registers_on_the_only_channel_whatever_it_is_called(caplog, tmp_path):
    import networkx as nx

    reg = prepared_registration(TWO_TILES, tmp_path)

    def register(channel):
        reg.register_pairs(reg.register_msims, params={'method': 'phase_correlation', 'pairing': 'orthogonal',
                                                       'channel': channel})
        return {edge: np.asarray(transform) for edge, transform in nx.get_edge_attributes(reg.pairs_graph, 'transform').items()}

    by_name = register('0')
    with caplog.at_level('WARNING'):
        by_wrong_name = register('channel 0')

    assert any("'channel 0' not found" in message for message in caplog.messages)
    assert by_wrong_name.keys() == by_name.keys()
    for edge, transform in by_name.items():
        np.testing.assert_array_equal(by_wrong_name[edge], transform)

    # sources of one project naming their channel differently: each registers on its own
    reg.register_msims[1] = reg.register_msims[1].map_over_datasets(
        lambda dataset: dataset.assign_coords(c=['other']) if 'c' in dataset.coords else dataset)
    for channel in ('0', 'channel 0'):
        caplog.clear()
        with caplog.at_level('WARNING'):
            mixed = register(channel)
        assert sum('not found' in message for message in caplog.messages) == (1 if channel == '0' else 2)
        assert mixed.keys() == by_name.keys()
        for edge, transform in by_name.items():
            np.testing.assert_array_equal(mixed[edge], transform)


def test_build_msims_is_parallel_but_keeps_source_order():
    """_build_msims does the per-file reading that sources defer out of init, so it runs
    threaded (as init_sources does). Futures complete in whatever order they finish, so the
    result must still be indexed back into source order - a shuffle here would silently pair
    every msim with the wrong position/transform.
    """
    from pathlib import Path

    from multiview_stitcher import spatial_image_utils as si_utils

    from muvis_align.MVSRegistration import MVSRegistration
    from muvis_align.image.source_helper import create_image_source
    from muvis_align.image.util import build_source_msim, get_msim_image0

    data_dir = Path(__file__).resolve().parent.parent / 'data' / 'S000'
    files = sorted(str(path) for path in data_dir.glob('*.tiff'))
    assert len(files) > 1, 'need several sources to exercise the thread pool'

    reg = MVSRegistration()
    reg.sources = [create_image_source(name) for name in files]
    # distinct positions, so a mis-paired msim is detectable from its origin alone
    reg.positions = [{'x': 100.0 * index, 'y': 10.0 * index} for index in range(len(files))]
    reg._msim_transforms = [None] * len(files)
    reg._msim_output_order = 'tcyx'
    reg._msim_z_scale = None
    reg.source_transform_key = 'source_metadata'
    reg.logging_time = False

    reg._build_msims()
    built = reg._msims

    assert len(built) == len(files)
    assert all(msim is not None for msim in built)

    expected = [build_source_msim(create_image_source(name), 'tcyx', position, None,
                                  'source_metadata')
                for name, position in zip(files, reg.positions)]
    for got, want in zip(built, expected):
        got_origin = si_utils.get_origin_from_sim(get_msim_image0(got))
        want_origin = si_utils.get_origin_from_sim(get_msim_image0(want))
        assert got_origin == pytest.approx(want_origin)
        assert get_msim_image0(got).shape == get_msim_image0(want).shape


@pytest.mark.parametrize(
    ("operation", "pairing", "expected"),
    [
        ("register", "stack", True),
        ("register", "orthogonal", False),
        ("register", "", False),
        # the operation no longer selects stacking - pairing does, and only pairing
        ("register stack", "", False),
        ("stack", "", False),
    ],
)
def test_is_stack_reads_pairing_only(operation, pairing, expected):
    reg = MVSRegistration.__new__(MVSRegistration)
    reg.operation = operation
    reg.pairing = pairing
    assert reg.is_stack is expected


def _scaled_source(factors=(1, 2, 4)):
    return SimpleNamespace(scale_factors=[{'y': factor, 'x': factor} for factor in factors],
                           get_pixel_size=lambda: {'y': 0.5, 'x': 0.5})


def test_ensure_msims_builds_each_scale_once_and_keeps_the_full_pyramid_shared():
    """Pre-processing at a coarse scale must not build the finer levels it is about to drop -
    but must also not turn scale 1 into a private second copy of the full-resolution build,
    which is the one self.msims caches for everything else.
    """
    registration = MVSRegistration()
    registration._msims = None
    registration.sources = [_scaled_source() for _ in range(3)]

    builds = []

    def record_build(progress_factory=None, from_levels=None, store=True, weight=1, **kwargs):
        builds.append((tuple(from_levels) if from_levels else None, store))
        msims = [f'msim{index}' for index in range(len(registration.sources))]
        if store:
            registration._msims = msims
        return msims

    registration._build_msims = record_build

    registration.ensure_msims()
    registration.ensure_msims()
    registration.ensure_msims(target_scale=1)
    registration.ensure_msims(target_scale=4)
    registration.ensure_msims(target_scale=4)
    registration.ensure_msims(target_scale=2)

    # scale 1 skips nothing, so it reuses the full build rather than adding a fourth
    assert builds == [(None, True), ((2, 2, 2), False), ((1, 1, 1), False)]
    assert sorted(registration._scaled_msims) == ['2', '4']


def test_register_pairs_in_worker_processes_matches_registering_in_this_process(tmp_path):
    """Pairs sent to worker processes (their sources pickled, reopened there) must register as they do
    here - compared with one native thread here too, as the workers run: threading changes BLAS sums."""
    import cv2
    from threadpoolctl import threadpool_limits
    import muvis_align.MVSRegistration as mvs_registration_module

    reg = prepared_registration(S000_TILES, tmp_path)

    def register(workers):
        reg.register_pairs(reg.register_msims, params={'method': 'phase_correlation', 'pairing': 'orthogonal',
                                                       'n_parallel_pairwise_regs': workers})
        return {edge: (float(np.asarray(reg.pairs_graph.edges[edge]['quality']).squeeze()),
                       np.asarray(reg.pairs_graph.edges[edge]['transform'])) for edge in reg.pairs_graph.edges}

    threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        with threadpool_limits(1):
            here = register(1)
    finally:
        cv2.setNumThreads(threads)
    with patch.object(mvs_registration_module, 'worker_process_pool',
                      wraps=mvs_registration_module.worker_process_pool) as pool:
        in_workers = register(2)

    assert pool.called
    assert len(here) > 2
    assert here.keys() == in_workers.keys()
    for edge in here:
        assert np.array_equal(here[edge][1], in_workers[edge][1])
        assert here[edge][0] == in_workers[edge][0] or (np.isnan(here[edge][0]) and np.isnan(in_workers[edge][0]))


def test_register_global_resolves_with_the_named_groupwise_method_and_reports_metrics_by_pair(monkeypatch, tmp_path,
                                                                                              caplog):
    """The robust linear method is selectable by name: register_global hands it to multiview_stitcher's resolution
    and maps every tile - not how close its fit comes to another method's, which is not this code's to decide. Its
    edge residuals are logged and saved by source, and the metrics are of the registered overlaps only."""
    import csv
    import muvis_align.MVSRegistration as mvs_module
    reg = prepared_registration(S000_TILES, tmp_path)
    params = {'method': 'phase_correlation', 'pairing': 'orthogonal', 'transform_type': 'rigid',
              'groupwise_resolution_method': 'robust_linear', 'metrics': ['ncc']}
    reg.register_pairs(reg.register_msims, params=params)
    methods = []
    residuals = {}
    original = mvs_module.groupwise_resolution

    def recorded(graph, method=None, **kwargs):
        methods.append((method, kwargs.get('transform')))
        transforms, info = original(graph, method=method, **kwargs)
        residuals.update({tuple(sorted(edge)): 0.5 + index for index, edge in enumerate(graph.edges)})
        return transforms, info | {'edge_residuals': {0: residuals}}
    monkeypatch.setattr(mvs_module, 'groupwise_resolution', recorded)

    with caplog.at_level(logging.INFO):
        results = reg.register_global(reg.pair_msims, params=params)
    reg.save_residuals(results['residual_errors'])

    assert methods == [('robust_linear', 'rigid')]
    assert sorted(results['mappings']) == list(range(len(reg.pair_msims)))
    expected = residuals
    assert results['residual_errors'] == expected
    worst = max(expected, key=expected.get)
    assert (f'{reg.file_labels[worst[0]]} - {reg.file_labels[worst[1]]}: {expected[worst]:.4g}' in caplog.text)
    with open(reg.output + 'residuals.csv', encoding='utf8') as file:
        rows = list(csv.DictReader(file))
    assert {(row['filename1'], row['filename2']): float(row['residual']) for row in rows} == {
        (reg.filenames[keys[0]], reg.filenames[keys[1]]): value for keys, value in expected.items()}
    assert list(results['metrics']['summary']) == [reg.reg_transform_key]
    assert all(list(pair) == [reg.reg_transform_key] for pair in results['metrics']['pairs'].values())


def test_a_cancel_stops_building_sources_without_building_the_rest():
    """The build used to submit every source at once, so a cancel waited for all of them."""
    import threading
    import muvis_align.MVSRegistration as mvs_registration_module
    from muvis_align.util import OperationCancelled, cancellable, request_cancel

    reg = MVSRegistration()
    reg.sources = [SimpleNamespace() for _ in range(400)]
    reg.positions = [{}] * 400
    reg._msim_transforms = [None] * 400
    reg._msim_output_order, reg._msim_z_scale, reg.source_transform_key = 'yx', None, 'source'
    built = []

    def slow_build(*args, **kwargs):
        time.sleep(0.05)
        built.append(1)
        return 'msim'

    class CancellingBar:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def update(self, n=1):
            if len(built) >= 10:
                request_cancel()
            from muvis_align.util import raise_if_cancelled
            raise_if_cancelled()

    with cancellable(), patch.object(mvs_registration_module, 'build_source_msim', slow_build):
        with pytest.raises(OperationCancelled):
            reg._build_msims(progress_factory=lambda **kwargs: CancellingBar())
    assert len(built) < 100


# an output smaller than one chunk made dask warn of an unsafe zarr write
@pytest.mark.filterwarnings('error:The input Dask array will be rechunked')
def test_a_set_spacing_export_fuses_level_0_from_reaching_sources_and_averages_the_levels_below(tmp_path):
    """Level 0 as one fusion of all sources gives it, each block from only the sources reaching it; every level after
    the 2x2 average of the one above, a section stack's z never averaged."""
    from multiview_stitcher import msi_utils

    reg = prepared_registration(ALL_TILES, tmp_path, preprocess=False)
    exported, saved = reg.fuse(reg.msims, fusion_method='average', transform_key=reg.source_transform_key,
                               output_spacing='mean', output_filename='fused', ome_version='0.5')
    in_memory, _ = reg.fuse(reg.msims, fusion_method='average', transform_key=reg.source_transform_key,
                            output_spacing='mean')

    assert saved
    levels = [np.asarray(msi_utils.get_sim_from_msim(exported, scale=key).data)
              for key in msi_utils.get_sorted_scale_keys(exported)]
    assert len(levels) > 1
    assert np.array_equal(levels[0], np.asarray(msi_utils.get_sim_from_msim(in_memory, scale='scale0').data))
    for finer, coarser in zip(levels, levels[1:]):
        assert coarser.shape[:-2] == finer.shape[:-2]
        height, width = coarser.shape[-2:]
        grouped = finer[..., :height * 2, :width * 2].reshape(finer.shape[:-2] + (height, 2, width, 2))
        assert np.array_equal(coarser, grouped.mean(axis=(-3, -1)).astype(finer.dtype))


def test_the_middle_section_is_the_middle_folders_files_registered_as_the_whole_labels_them(tmp_path):
    reg = MVSRegistration()
    reg.init(operation='register', input_path=sorted(glob.glob('data/S*/*.ome.zarr')),
             output_path=tmp_path.as_posix() + '/')

    indices = reg.middle_section_indices()
    section = reg.section_registration(indices)

    assert indices == [index for index, filename in enumerate(reg.filenames) if '/S000/' in filename]
    assert section.filenames == [reg.filenames[index] for index in indices]
    assert section.file_labels == [reg.file_labels[index] for index in indices]
    assert section.output == reg.output


@pytest.mark.parametrize('filenames, expected', [
    # SBEMimage: a folder per tile, the overviews of every slice in one folder
    (['ov/ov000/x_ov000_s00538.tif', 'ov/ov000/x_ov000_s00539.tif',
      'tiles/g0000/t0000/x_g0000_t0000_s00538.tif', 'tiles/g0000/t0000/x_g0000_t0000_s00539.tif',
      'tiles/g0000/t0001/x_g0000_t0001_s00538.tif', 'tiles/g0000/t0001/x_g0000_t0001_s00539.tif'], [0, 2, 4]),
    # the last number is a tile index here, the section is the labelled one
    (['S000/S000_000_000.ome.zarr', 'S000/S000_000_001.ome.zarr',
      'S001/S001_000_000.ome.zarr', 'S001/S001_000_001.ome.zarr'], [0, 1]),
    (['a/tile_0.tif', 'a/tile_1.tif', 'b/tile_0.tif'], [0, 1]),
    (['a/S000_0.tif', 'a/S000_1.tif'], None),
    (['S000/S000_000_000.ome.zarr', 'S000/S000_000_001.ome.zarr'], None),
    # the step napari's dims start on: sections sorted by number, int((n - 1) / 2)
    (['S002_0.tif', 'S000_0.tif', 'S001_0.tif', 'S001_1.tif'], [2, 3]),
    (['S010_0.tif', 'S003_0.tif', 'S007_0.tif', 'S004_0.tif'], [3]),
])
def test_the_middle_section_is_found_by_the_labelled_section_number_else_the_folder(filenames, expected):
    reg = MVSRegistration()
    reg.filenames = filenames

    assert reg.middle_section_indices() == expected


def test_ome_zarr_06_is_written_for_a_set_spacing_too(tmp_path):
    import json
    reg = prepared_registration(S000_TILES, tmp_path, preprocess=False)

    reg.fuse(reg.msims, fusion_method='average', transform_key=reg.source_transform_key, output_spacing='mean',
             output_filename='fused', ome_version='0.6')

    group = json.load(open(glob.glob(tmp_path.as_posix() + '/fused*/zarr.json')[0]))
    assert group['attributes']['ome']['version'] == '0.6'


@pytest.mark.parametrize('linear, registered_type', [
    (np.eye(2), 'translation'),
    (np.array([[0.0, -1.0], [1.0, 0.0]]), 'affine'),
], ids=['translation-only', 'rotated'])
def test_compose_writes_each_source_unresampled_in_a_registered_and_a_source_scene(tmp_path, linear, registered_type):
    import json
    import zarr
    from multiview_stitcher import msi_utils
    from muvis_align.image.ome_zarr_helper import read_ome_zarr_scene
    from multiview_stitcher import spatial_image_utils as si_utils
    from muvis_align.image.util import read_composed_msims, get_msim_image0
    reg = prepared_registration(TWO_TILES, tmp_path, preprocess=False)
    shifts = [(0.0, 0.0), (1.5, -2.25)]
    for msim, shift in zip(reg.msims, shifts):
        source = msi_utils.get_transform_from_msim(msim, reg.source_transform_key)
        correction = np.eye(3)
        correction[:2, :2], correction[:2, 2] = linear, shift
        registered = source.copy(data=np.asarray(source) @ correction)
        msi_utils.set_affine_transform(msim, registered, transform_key=reg.reg_transform_key)

    estimate = reg.estimate_fusion_size('compose')
    # a channel the UI has no colour for
    _, saved = reg.fuse(reg.msims, fusion_method='compose', output_filename='composed', ome_version='0.6',
                        extra_metadata={'channels': [{'label': 'grey', 'color': None}]})

    assert saved
    written_bytes = 0
    for label in reg.file_labels:
        group = zarr.open_group(str(tmp_path / 'composed.ome.zarr' / label), mode='r')
        written_bytes += sum(group[dataset['path']].nbytes
                             for dataset in group.attrs['ome']['multiscales'][0]['datasets'])
    assert estimate['bytes'] == written_bytes
    scene = json.loads((tmp_path / 'composed.ome.zarr' / 'zarr.json').read_text())['attributes']['ome']['scene']
    assert [system['name'] for system in scene['coordinateSystems']] == ['registered', 'source_metadata']
    # inline, as napari-ome-zarr reads it, with no matrix array left behind
    assert all(transform['type'] in transform and 'path' not in transform
               for transform in scene['coordinateTransformations'])
    assert not (tmp_path / 'composed.ome.zarr' / 'coordinateTransformations').exists()
    for label, msim in zip(reg.file_labels, reg.msims):
        types = {transform['output']['name']: transform['type']
                 for transform in scene['coordinateTransformations'] if transform['input']['path'] == label}
        assert types == {'registered': registered_type, 'source_metadata': 'translation'}
        group = zarr.open_group(str(tmp_path / 'composed.ome.zarr' / label), mode='r')
        assert group.attrs['ome']['omero']['channels'][0]['color'] == 'FFFFFF'
        datasets = group.attrs['ome']['multiscales'][0]['datasets']
        assert len(datasets) > 1
        assert all(transform['input']['path'] == dataset['path']
                   for dataset in datasets for transform in dataset['coordinateTransformations'])
        written = group['scale0/image']
        assert np.array_equal(written[...], np.asarray(msim['scale0'].ds['image'].data))

    def placement(msim, transform_key):
        """The source's pixel grid in the coordinate system: its affine after its origin."""
        origin = np.eye(3)
        origin[:2, 2] = list(si_utils.get_origin_from_sim(get_msim_image0(msim)).values())
        return np.asarray(msi_utils.get_transform_from_msim(msim, transform_key)).squeeze() @ origin

    path = str(tmp_path / 'composed.ome.zarr')
    for transform_key in ['registered', 'source_metadata']:
        read = read_composed_msims(path, read_ome_zarr_scene(path), transform_key)
        for read_msim, msim in zip(read, reg.msims):
            np.testing.assert_allclose(placement(read_msim, transform_key), placement(msim, transform_key),
                                       rtol=0, atol=1e-12)


def test_compose_writes_its_scene_as_ome_zarr_06_whatever_version_is_set(tmp_path):
    import json
    reg = prepared_registration(TWO_TILES, tmp_path, preprocess=False)

    _, saved = reg.fuse(reg.msims, fusion_method='compose', transform_key=reg.source_transform_key,
                        output_filename='composed', ome_version='0.5')

    ome = json.loads((tmp_path / 'composed.ome.zarr' / 'zarr.json').read_text())['attributes']['ome']
    assert saved
    assert (ome['version'], 'scene' in ome) == ('0.6', True)


def test_a_channel_overlay_fuses_each_input_item_as_one_channel(tmp_path):
    """Two input items of two tiles each: two channels, each the same as fusing that item's tiles alone."""
    source_metadata = {'scale': {'y': '0.032', 'x': '0.032'}}
    reg = MVSRegistration()
    reg.init(operation='register', input_path=['data/S000/000_*_0.tiff', 'data/S000/001_*_0.tiff'],
             output_path=tmp_path.as_posix() + '/', source_metadata=source_metadata)
    reg.init_data(source_metadata=source_metadata)

    fused_msim, _ = reg.fuse(reg.msims, transform_key=reg.source_transform_key, dimension='c',
                             extra_metadata={'channels': [{'label': 'first'}]})
    first_only, _ = reg.fuse(reg.msims[:2], transform_key=reg.source_transform_key)

    fused = fused_msim['scale0'].ds['image']
    assert reg.input_groups == [0, 0, 1, 1]
    # the set label, else the item's files' common label prefix
    assert list(fused.coords['c'].values) == ['first', reg.channel_labels()[1]]
    expected = first_only['scale0'].ds['image'].isel(c=0, drop=True)
    actual = fused.sel(c='first', drop=True).sel(y=expected.coords['y'], x=expected.coords['x'])
    assert np.array_equal(actual.values, expected.values)


@pytest.mark.parametrize('dimension, expected_zs', [('c', [0, 0, 0, 0]), (None, [0, 0, 1, 1])])
def test_channels_at_a_z_each_are_put_on_one_plane(tmp_path, dimension, expected_zs):
    """Two input items whose tiles sit at a z each (a focus offset): one plane in a channel registration."""
    source_metadata = {'position': {'z': 'fn[-3]'}, 'scale': {'y': '0.032', 'x': '0.032'}}
    reg = MVSRegistration()
    reg.registration_dimension = dimension
    reg.init(operation='register', input_path=['data/S000/000_*_0.tiff', 'data/S000/001_*_0.tiff'],
             output_path=tmp_path.as_posix() + '/', source_metadata=source_metadata)
    reg.init_data(source_metadata=source_metadata)

    assert [position['z'] for position in reg.positions] == expected_zs


@pytest.mark.parametrize('z_position, z_scale, expected_zs', [
    ('fn[-3] * 0.1', '0.1', [0, 0, 0.1, 0.1]),      # on the z scale's grid: unchanged
    ('fn[-3] * 7 + 2', '0.1', [2, 2, 2.1, 2.1]),    # a gap: closed, from the lowest z
    ('fn[-3] * 7 + 2', None, [2, 2, 9, 9]),         # no z scale: their spacing is the scale
])
def test_sections_are_packed_onto_the_fusion_z_planes(tmp_path, z_position, z_scale, expected_zs):
    """Sections at a z each: one output plane each, from the lowest z, every plane fused."""
    source_metadata = {'position': {'z': z_position}, 'scale': {'y': '0.032', 'x': '0.032'}}
    if z_scale is not None:
        source_metadata['scale']['z'] = z_scale
    reg = MVSRegistration()
    reg.init(operation='register', input_path=['data/S000/000_*_0.tiff', 'data/S000/001_*_0.tiff'],
             output_path=tmp_path.as_posix() + '/', source_metadata=source_metadata)
    reg.init_data(source_metadata=source_metadata)

    assert [position['z'] for position in reg.positions] == pytest.approx(expected_zs)

    fused = reg.fuse(reg.msims, transform_key=reg.source_transform_key)[0]['scale0'].ds['image']
    assert [bool(plane.any()) for plane in fused.transpose('z', ...).values] == [True, True]


@pytest.mark.parametrize('times, expected', [
    # e.g. a serpentine scan: the second row imaged right to left
    (['2026-11-25T14:30:55+00:00', '2026-11-25T14:33:50+00:00', '2026-11-25T14:39:40+00:00',
      '2026-11-25T14:36:45+00:00'], [0, 1, 3, 2]),
    # the same moment in another time zone
    (['2026-11-25T15:40:00+01:00', '2026-11-25T14:35:00+00:00'], [1, 0]),
    # one without a time: none can be placed
    (['2026-11-25T14:39:40+00:00', None, '2026-11-25T14:30:55+00:00'], [0, 1, 2]),
])
def test_acquisition_order_follows_the_metadata_times(times, expected):
    reg = MVSRegistration()
    reg.sources = [SimpleNamespace(acquisition_time=time) for time in times]

    assert reg.acquisition_order() == expected


@pytest.mark.parametrize('method, expected', [
    ('simple_average_fusion', 'simple_average_fusion'), ('max_fusion', 'max_fusion'),
    # the nearest-pixel variants fuse with the same function
    ('simple_average_fusion_nearest', 'simple_average_fusion'), ('first_view_fusion_nearest', 'first_view_fusion'),
    # names of projects saved before
    ('average', 'simple_average_fusion'), ('additive', 'simple_average_fusion'), ('exclusive', 'first_view_fusion'),
    # none, or not a multiview-stitcher fusion function
    ('', 'simple_average_fusion'), (None, 'simple_average_fusion'), ('fuse', 'simple_average_fusion'),
    ('compose', None),
])
def test_a_fusion_method_names_multiview_stitchers_function(method, expected):
    from muvis_align.MVSRegistration import get_fusion_function

    function = get_fusion_function(method)

    assert (function.__name__ if function else None) == expected


@pytest.mark.parametrize('method, expected', [('first_view_fusion', [1, 0]), ('exclusive', [1, 0]), ('average', [0, 1])])
def test_only_first_view_fusion_takes_the_sources_in_acquisition_order(tmp_path, method, expected):
    """First view keeps the first source covering a pixel, so the earliest acquired goes first (also as 'exclusive',
    its former name); average keeps the source order, so its pixels stay as they were."""
    import muvis_align.MVSRegistration as mvs_registration_module

    reg = MVSRegistration()
    reg.init(operation='register', input_path=['data/S000/000_000_0.tiff', 'data/S000/000_001_0.tiff'],
             output_path=tmp_path.as_posix() + '/', source_metadata={'scale': {'y': '0.032', 'x': '0.032'}})
    reg.init_data(source_metadata={'scale': {'y': '0.032', 'x': '0.032'}})
    reg.sources[0].acquisition_time, reg.sources[1].acquisition_time = '2026-11-25T14:39:40', '2026-11-25T14:30:55'
    given = []

    def recording_fuse(msims, **kwargs):
        given.extend(msims)
        return msims[0]

    msims = list(reg.msims)
    with patch.object(mvs_registration_module.fusion, 'fuse', recording_fuse), \
            patch.object(mvs_registration_module, 'unify_msim_channels', lambda msims: msims):
        reg.fuse(msims, fusion_method=method, transform_key=reg.source_transform_key)

    assert [next(index for index, msim in enumerate(msims) if msim is given_msim) for given_msim in given] == expected


def test_a_stack_is_stored_2d_and_becomes_3d_only_when_fused(tmp_path):
    """A stack's sources carry no z of their own: fuse() promotes them, spacing the slices by index."""
    source_metadata = {'scale': {'y': '0.032', 'x': '0.032'}}
    reg = MVSRegistration()
    reg.init(operation='register', pairing='stack',
             input_path=['data/S000/000_000_0.tiff', 'data/S000/000_001_0.tiff'],
             output_path=tmp_path.as_posix() + '/', source_metadata=source_metadata)
    reg.init_data(source_metadata=source_metadata)

    assert reg.is_stack
    assert not any('z' in position for position in reg.positions)
    assert all('z' not in msim['scale0'].ds['image'].dims for msim in reg.msims)

    fused_msim, _ = reg.fuse(reg.msims, transform_key=reg.source_transform_key)

    # one plane per source, while the sources stay as stored
    assert fused_msim['scale0'].ds['image'].sizes['z'] == 2
    assert all('z' not in msim['scale0'].ds['image'].dims for msim in reg.msims)


# a zarr export runs its fusion blocks on the workers; dask already parallelises the in-memory graph
@pytest.mark.parametrize('saving_zarr, workers, expected', [
    (False, None, None),    # the in-memory path builds a lazy graph dask already parallelises
    (True, 1, 1),
    (True, 4, 4),
    (True, None, default_fusion_workers),
])
def test_only_a_zarr_export_runs_its_blocks_on_the_workers(saving_zarr, workers, expected):
    options = MVSRegistration._fusion_batch_options(saving_zarr, max_workers=workers)
    assert (options['workers'] if options else None) == expected
    if options:
        assert options['memory_pool'] == default_fusion_memory_pool


def test_the_workers_fuse_every_block_once_and_concurrently():
    """Sequentially these would deadlock on the barrier, so reaching the assert is the test."""
    from muvis_align.fusion_blocks import _run_blocks

    workers = 4
    barrier = threading.Barrier(workers, timeout=10)
    fused, lock = [], threading.Lock()

    def fuse_chunk(block_id):
        barrier.wait()
        with lock:
            fused.append(block_id)

    blocks = [(0, index) for index in range(2 * workers)]
    _run_blocks(fuse_chunk, blocks, MVSRegistration._fusion_batch_options(True, max_workers=workers))

    assert sorted(fused) == sorted(blocks)


def test_a_failing_block_is_not_swallowed():
    """A block that raises must fail the export, not leave a hole in the output."""
    from muvis_align.fusion_blocks import _run_blocks

    def fuse_chunk(block_id):
        if block_id == 3:
            raise ValueError('block 3')

    with pytest.raises(ValueError, match='block 3'):
        _run_blocks(fuse_chunk, list(range(8)), MVSRegistration._fusion_batch_options(True, max_workers=4))


def test_init_progress_loads_a_pair_registration_without_building_msims(monkeypatch, tmp_path):
    """The graph comes from source geometry, so loading builds no msim."""
    import networkx as nx
    from unittest.mock import MagicMock
    from muvis_align import MVSRegistration as mvs_module

    (tmp_path / 'pair_mappings.json').write_text('{}', encoding='utf8')
    reg = MVSRegistration.__new__(MVSRegistration)
    reg.output = tmp_path.as_posix() + '/'
    reg.input_output_params = {}
    reg.state = RegState.PAIRS_REG
    reg.filenames = ['file-0']
    reg.source_transform_key = 'source_metadata'
    reg._msims = None
    reg.ensure_msims = MagicMock()
    reg.source_geometry = MagicMock(return_value=([{}], ['stack-props-0']))
    graphs = []
    monkeypatch.setattr(mvs_module, 'build_pairs_graph', lambda *args, **_: graphs.append(args) or nx.Graph())
    reg.init_progress('registered', 'zarr')

    assert not reg.ensure_msims.called and reg._msims is None
    assert graphs == [(['stack-props-0'], [])]


@pytest.mark.parametrize('spacing, registered, dimension', [('native', False, None), ('native', True, None),
                                                            ('mean', False, None), ('native', False, 'c')],
                         ids=['native', 'native-registered', 'dense', 'channel-overlay'])
def test_the_fusion_size_estimate_is_what_fusion_writes(tmp_path, monkeypatch, spacing, registered, dimension):
    """From source geometry alone: native fusion's written blocks level by level, or the dense pyramid's shapes;
    a channel overlay's whole bounding box per channel, as save() writes it."""
    from multiview_stitcher import msi_utils, param_utils
    from muvis_align import fusion_blocks
    from muvis_align.image.util import get_msim_image0

    reg = prepared_registration(ALL_TILES, tmp_path, preprocess=False)
    transform_key = reg.source_transform_key
    if registered:
        angle = np.deg2rad(5)
        correction = param_utils.affine_to_xaffine(np.array([[np.cos(angle), -np.sin(angle), 3.0],
                                                             [np.sin(angle), np.cos(angle), -2.0], [0, 0, 1]]))
        reg.mappings = {index: correction for index in range(len(reg.msims))}
        for msim in reg.msims:
            msi_utils.set_affine_transform(msim, correction, transform_key=reg.reg_transform_key,
                                           base_transform_key=reg.source_transform_key)
        transform_key = reg.reg_transform_key
    written = []
    level_blocks = fusion_blocks.level_blocks

    # every level, fused or averaged from the one above, writes the blocks level_blocks gives it
    def recording(views, output_properties, chunksize, *args, **kwargs):
        chunk, groups = level_blocks(views, output_properties, chunksize, *args, **kwargs)
        written.append(fusion_blocks.written_voxels(groups, output_properties, chunk))
        return chunk, groups

    monkeypatch.setattr(fusion_blocks, 'level_blocks', recording)

    estimate = reg.estimate_fusion_size('average', spacing, transform_key=transform_key, dimension=dimension)
    fused, is_saved = reg.fuse(reg.msims, fusion_method='average', output_spacing=spacing,
                               transform_key=transform_key, dimension=dimension, output_filename='fused',
                               ome_version='0.5')

    image = get_msim_image0(reg.msims[0])
    voxel_bytes = image.sizes['c'] * image.sizes.get('t', 1) * image.dtype.itemsize
    if dimension == 'c':
        assert not is_saved and not estimate['native']
        fused0 = get_msim_image0(fused)
        assert estimate['levels'][0]['shape'] == {dim: size for dim, size in fused0.sizes.items() if dim in 'zyx'}
        assert estimate['levels'][0]['bytes'] == int(np.prod(list(fused0.shape))) * fused0.dtype.itemsize
    elif spacing == 'native':
        assert estimate['native']
        assert [level['bytes'] for level in estimate['levels']] == [voxels * voxel_bytes for voxels in written]
    else:
        shapes = [dict(msi_utils.get_sim_from_msim(fused, scale=key).sizes)
                  for key in msi_utils.get_sorted_scale_keys(fused)]
        assert [level['shape'] for level in estimate['levels']] == [
            {dim: size for dim, size in shape.items() if dim in 'zyx'} for shape in shapes]


@pytest.mark.parametrize('with_t', [True, False], ids=['bbox-with-t', 'bbox-without-t'])
def test_pair_results_are_saved_with_each_pairs_quality_and_bbox(with_t):
    import networkx as nx
    import xarray as xr
    from unittest.mock import MagicMock
    from muvis_align.constants import default_quality_key, default_transform_key

    reg = MVSRegistration()
    bbox = xr.DataArray([[1, 2], [3, 4]], dims=('corner', 'axis'))
    reg.pairs_graph = nx.Graph()
    reg.pairs_graph.add_edge(0, 1, bbox=bbox.expand_dims({'t': [0]}) if with_t else bbox)
    reg.save_pair_mappings = MagicMock()
    metrics = {'pairs': {(0, 1): {default_transform_key: {default_quality_key: 0.9}},
                         (1, 2): {default_transform_key: {}}}}

    reg.save_pair_results({(0, 1): 'mapping'}, metrics=metrics)

    reg.save_pair_mappings.assert_called_once_with({(0, 1): 'mapping'}, {(0, 1): 0.9}, {(0, 1): [[1, 2], [3, 4]]})


@pytest.mark.parametrize('order, current', [(('mappings', 'fused'), True), (('fused', 'mappings'), False),
                                            (('mappings',), False)],
                         ids=['fused after registration', 'registered since', 'not fused'])
def test_the_fused_output_is_current_when_written_after_the_saved_registration(tmp_path, order, current):
    import os
    reg = MVSRegistration()
    reg.output = tmp_path.as_posix() + '/'
    reg.input_output_params = {}
    paths = {'mappings': tmp_path / 'mappings.json', 'fused': tmp_path / 'registered.ome.zarr' / 'zarr.json'}
    for time_stamp, name in enumerate(order, start=1):
        paths[name].parent.mkdir(exist_ok=True)
        paths[name].write_text('{}')
        os.utime(paths[name], (1000 * time_stamp, 1000 * time_stamp))

    path = reg.current_fused_output('registered')

    assert path == (reg.output + 'registered.ome.zarr' if current else None)


@pytest.mark.parametrize('promote_z', [False, True], ids=['flat', 'at their sections z'])
def test_registered_geometry_without_msims_is_what_the_registered_msims_give(tmp_path, promote_z):
    """A loaded registration's stack properties from source geometry and the mappings equal those the msims give
    once the mappings are applied to them (_apply_mappings) - plain, or promoted to their sections' z."""
    from multiview_stitcher import param_utils
    from muvis_align.image.util import msims_stack_props, promoted_geometry

    reg = prepared_registration(ALL_TILES, tmp_path, preprocess=False)
    angle = np.deg2rad(4)
    reg.mappings = {index: param_utils.affine_to_xaffine(np.array([[np.cos(angle), -np.sin(angle), 2.0 + index],
                                                                   [np.sin(angle), np.cos(angle), -1.0], [0, 0, 1]]))
                    for index in range(len(reg.sources))}
    reg._msims = None

    _, from_geometry = reg.source_geometry(reg.reg_transform_key, promote_z=promote_z)
    msims = reg.msims
    if promote_z:
        from_msims = [props | {'transform': param_utils.affine_to_xaffine(affine)} for props, affine in
                      (promoted_geometry(msim, reg.reg_transform_key, position.get('z', index))
                       for index, (msim, position) in enumerate(zip(msims, reg.positions)))]
    else:
        from_msims = msims_stack_props(msims, reg.reg_transform_key)

    assert len({position.get('z', 0) for position in reg.positions}) > 1
    for props, expected in zip(from_geometry, from_msims):
        for key in ('shape', 'spacing', 'origin'):
            assert props[key] == pytest.approx(expected[key])
        np.testing.assert_allclose(np.asarray(props['transform']).squeeze(), np.asarray(expected['transform']).squeeze(),
                                   atol=1e-9)


@pytest.mark.parametrize('saved', [True, False], ids=['saved', 'older project without metrics file'])
def test_a_loaded_global_registration_summarises_each_metric_under_the_registered_key(tmp_path, saved):
    """The saved metrics read back as they were saved, a metric a pair lacks left out; without the file, none."""
    import numpy as np
    from muvis_align.file.transforms import write_transforms

    reg = MVSRegistration()
    reg.output, reg.input_output_params = tmp_path.as_posix() + '/', {}
    reg.filenames = ['a.tif', 'b.tif', 'c.tif']
    reg.file_labels = ['a', 'b', 'c']
    reg._msims = None
    write_transforms(reg.output + 'mappings.json', {name: np.eye(3) for name in reg.filenames})
    pairs = {(0, 1): {reg.reg_transform_key: {'quality': 0.4, 'ncc': 0.6}},
             (1, 2): {reg.reg_transform_key: {'quality': 0.8}}}
    if saved:
        reg.save_metrics({'pairs': pairs})

    reg.init_progress('registered', 'zarr')

    if saved:
        assert reg.metrics['summary'] == {reg.reg_transform_key: {'quality': pytest.approx(0.6),
                                                                  'ncc': pytest.approx(0.6)}}
        assert reg.metrics['pairs'] == pairs
    else:
        assert reg.metrics['pairs'] == {}


def test_mappings_are_written_as_ome_zarr_affines_and_read_back_square_old_files_too(tmp_path):
    import json
    from muvis_align.file.transforms import write_transforms, read_transforms
    from muvis_align.util import export_json

    matrix = np.array([[0.0, -1.0, 2.5], [1.0, 0.0, -3.0], [0.0, 0.0, 1.0]])
    write_transforms(tmp_path / 'mappings.json', {'a.tif': matrix})
    old_square = json.loads((tmp_path / 'mappings.json').read_text())
    old_square['a.tif']['affine'] = matrix.tolist()
    export_json(tmp_path / 'old_mappings.json', old_square)
    # before the OME-Zarr model: the bare matrix
    export_json(tmp_path / 'bare_mappings.json', {'a.tif': matrix.tolist()})

    assert json.loads((tmp_path / 'mappings.json').read_text())['a.tif']['affine'] == matrix[:-1].tolist()
    for filename in ['mappings.json', 'old_mappings.json', 'bare_mappings.json']:
        assert np.array_equal(read_transforms(tmp_path / filename)['a.tif'], matrix)



def test_only_phase_correlation_defers_its_link_quality():
    """Other methods score at once: Elastix's resampled image is a view of a buffer freed once it returns."""
    from multiview_stitcher import registration
    from muvis_align.MVSRegistration import deferred_link_quality

    original = registration.link_quality_metric_func
    with deferred_link_quality(registration.registration_ITKElastix):
        assert registration.link_quality_metric_func is original
    with deferred_link_quality(registration.phase_correlation_registration):
        assert registration.link_quality_metric_func is not original
    assert registration.link_quality_metric_func is original


@pytest.mark.parametrize('transform_type, stages', [
    ('translation', ['translation']),
    ('rigid', ['translation', 'rigid']),
    ('similarity', ['translation', 'similarity']),
    ('affine', ['translation', 'affine']),
])
def test_elastix_runs_the_projects_transform_type_after_a_translation(monkeypatch, transform_type, stages):
    import sys
    from types import ModuleType
    from muvis_align.MVSRegistration import elastix_registration_or_identity

    # ITK-Elastix is optional: only its import is checked here
    fake_itk = ModuleType('itk')
    fake_itk.ElastixRegistrationMethod = object
    monkeypatch.setitem(sys.modules, 'itk', fake_itk)

    _, pairwise_reg_func, kwargs = MVSRegistration().create_registration_method(
        None, params={'method': 'elastix', 'transform_type': transform_type})

    assert pairwise_reg_func is elastix_registration_or_identity
    assert kwargs == {'transform_types': stages}



@pytest.mark.parametrize('fails', [False, True])
def test_a_pair_elastix_cannot_register_gets_the_identity_with_quality_0(monkeypatch, caplog, fails):
    """As the feature methods give for too few points, rather than the whole registration stopping."""
    from multiview_stitcher import registration
    from muvis_align.MVSRegistration import elastix_registration_or_identity

    registered = {'affine_matrix': np.eye(4), 'quality': 0.8}

    def elastix(fixed_data, moving_data, **kwargs):
        if fails:
            raise RuntimeError('ITK ERROR: Too many samples map outside moving image buffer: 1581 / 6400')
        return registered

    monkeypatch.setattr(registration, 'registration_ITKElastix', elastix)
    spacing = {dim: 1.0 for dim in 'zyx'}
    with caplog.at_level(logging.WARNING):
        result = elastix_registration_or_identity(
            None, None, fixed_origin=spacing, moving_origin=spacing, fixed_spacing=spacing, moving_spacing=spacing,
            initial_affine=np.eye(4))

    if fails:
        assert result['quality'] == 0
        np.testing.assert_array_equal(np.asarray(result['affine_matrix']).squeeze(), np.eye(4))
        assert 'Too many samples' in caplog.text
    else:
        assert result is registered


@pytest.mark.parametrize('threshold, qualities', [
    (None, (0.0, -0.2)),    # 0 as a failed method gives, and below 0 as a poor match can score
    ('', (0.0, -0.2)),      # a blank plugin field
    (0.05, (0.05, 0.03)),   # the minimum pair quality, at it or below
])
def test_pairs_at_the_minimum_quality_or_below_are_left_out_of_the_solve_and_their_tile_kept_in_place(
        monkeypatch, tmp_path, caplog, threshold, qualities):
    """A pair at the minimum quality or below (0 by default: a failed one, identity) is no constraint: a tile whose
    pairs all are keeps its metadata position, while its pairs stay in the pairs graph (saved and shown) all the same."""
    import muvis_align.MVSRegistration as mvs_module
    reg = prepared_registration(S000_TILES, tmp_path)
    params = {'method': 'phase_correlation', 'pairing': 'orthogonal', 'transform_type': 'translation',
              'groupwise_resolution_method': 'robust_linear', 'post_registration_quality_threshold': threshold}
    reg.register_pairs(reg.register_msims, params=params)
    tile = max(reg.pairs_graph.nodes)
    tile_pairs = list(reg.pairs_graph.edges(tile))
    for index, edge in enumerate(tile_pairs):
        reg.pairs_graph.edges[edge]['quality'] = qualities[min(index, 1)]
    # every other pair above the minimum, as the registration's own scores need not be
    for edge in set(reg.pairs_graph.edges) - set(tile_pairs) - {tuple(reversed(pair)) for pair in tile_pairs}:
        reg.pairs_graph.edges[edge]['quality'] = 1.0
    solved = []
    original = mvs_module.groupwise_resolution

    def recorded(graph, method=None, **kwargs):
        solved.append(graph)
        return original(graph, method=method, **kwargs)
    monkeypatch.setattr(mvs_module, 'groupwise_resolution', recorded)

    with caplog.at_level(logging.WARNING):
        results = reg.register_global(reg.pair_msims, params=params)

    assert not any(solved[0].has_edge(*edge) for edge in tile_pairs)
    assert all(reg.pairs_graph.has_edge(*edge) for edge in tile_pairs)
    np.testing.assert_array_equal(np.asarray(results['mappings'][tile]).squeeze(), np.eye(3))
    assert str(reg.file_labels[tile]) in caplog.text


def test_each_part_of_a_split_pairs_graph_keeps_its_own_reference_view_fixed(monkeypatch, tmp_path):
    """Tiles in two groups without a pair between them: each group's best-connected tile is its reference and stays
    where it is, rather than one group's reference left to multiview-stitcher's tie-break."""
    import muvis_align.MVSRegistration as mvs_module
    reg = prepared_registration(S000_TILES, tmp_path)
    params = {'method': 'phase_correlation', 'pairing': 'orthogonal', 'transform_type': 'translation',
              'groupwise_resolution_method': 'robust_linear'}
    reg.register_pairs(reg.register_msims, params=params)
    # 2x2 tiles: the pairs between rows fail, leaving one pair per row
    for edge in reg.pairs_graph.edges:
        rows = {reg.file_labels[node].split('_')[0] for node in edge}
        reg.pairs_graph.edges[edge]['quality'] = 0.0 if len(rows) > 1 else 1.0
    solved = []
    original = mvs_module.groupwise_resolution

    def recorded(graph, method=None, **kwargs):
        solved.append((graph, kwargs))
        return original(graph, method=method, **kwargs)
    monkeypatch.setattr(mvs_module, 'groupwise_resolution', recorded)

    results = reg.register_global(reg.pair_msims, params=params)

    graph, kwargs = solved[0]
    components = [component for component in nx.connected_components(graph) if len(component) > 1]
    assert len(components) == 2
    references = kwargs['reference_view']
    assert sorted(references) == sorted(find_reference_view(graph.subgraph(component)) for component in components)
    for reference in references:
        np.testing.assert_array_equal(np.asarray(results['mappings'][reference]).squeeze(), np.eye(3))
