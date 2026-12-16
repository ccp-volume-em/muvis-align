import glob
import json
import os.path

import numpy as np
import pytest
import yaml
import zarr
from multiview_stitcher import msi_utils
from multiview_stitcher import spatial_image_utils as si_utils

from muvis_align.MVSRegistration import MVSRegistration, RegState, check_project_layout
from muvis_align.file.project_yaml import get_unknown_params
from muvis_align.file.resources import get_project_template
from muvis_align.Pipeline import Pipeline
from muvis_align.image.util import get_msim_transform_keys, wrap_sims_as_msims
from muvis_align.ui.bilayers_util import get_section_dict
from muvis_align.util import operation_to_past_participle, resolve_to_project_dir
from tests.data_builders import registration_from_resource

test_filenames = [
    'params_test_2d.yml',
    'params_test_2d2.yml',
    'params_test_2d_overlay.yml',
]


@pytest.mark.parametrize('resource_file', test_filenames)
def test(resource_file, tmp_path):
    with open(os.path.join('resources', resource_file), 'r', encoding='utf8') as file:
        params = yaml.safe_load(file)
    params['input_output']['output_path'] = tmp_path.as_posix() + '/'

    pipeline = Pipeline(params)
    assert pipeline.run()


@pytest.mark.parametrize('project_file', sorted(glob.glob('tests/muvis_align_project*.yml')),
                         ids=os.path.basename)
def test_each_sample_project_registers_and_fuses(project_file, tmp_path):
    """The sample projects (2D and 3D repo data) end to end, as the plugin opens them."""
    with open(project_file, 'r', encoding='utf8') as file:
        params = yaml.safe_load(file)
    params['input_output']['input_path'] = resolve_to_project_dir(params['input_output']['input_path'],
                                                                  os.path.dirname(project_file))
    params['input_output']['output_path'] = tmp_path.as_posix() + '/'

    assert Pipeline(params).run()
    level0 = zarr.open_group(glob.glob(tmp_path.as_posix() + '/*.ome.zarr')[0], mode='r')['0']
    assert np.asarray(level0).max() > 0


PROJECT_FILES = sorted(glob.glob('skills/muvis-align/examples/*.yml') + glob.glob('resources/*.yml'))


@pytest.mark.parametrize('project_file', PROJECT_FILES)
def test_project_files_use_only_known_settings(project_file):
    # the published skill's examples are copied by users: a renamed setting must fail here, not silently there
    template = get_section_dict(get_project_template(), ['inputs', 'parameters', 'display_only', 'outputs'])
    with open(project_file, 'r', encoding='utf8') as file:
        params = yaml.safe_load(file)

    check_project_layout(params)
    assert get_unknown_params(template, params) == []


@pytest.mark.parametrize('outcome, expected', [
    (False, True),          # skipped on purpose (e.g. its output exists) is no error
    (ValueError('bad'), False),
], ids=['skipped', 'raised'])
def test_a_run_succeeds_only_if_it_raised_no_error(monkeypatch, outcome, expected):
    import muvis_align.Pipeline as pipeline_module
    monkeypatch.setattr(pipeline_module, 'init_logging', lambda **kwargs: None)
    pipeline = Pipeline({'input_output': {'input_path': 'unused'}})

    def run(self):
        if isinstance(outcome, Exception):
            raise outcome
        return outcome
    monkeypatch.setattr(pipeline_module.MVSRegistration, 'init_params', lambda self, params, **kwargs: True)
    monkeypatch.setattr(pipeline_module.MVSRegistration, 'run', run)

    assert pipeline.run() == expected


def test_the_pipeline_fills_unset_settings_with_the_template_defaults(monkeypatch):
    import muvis_align.Pipeline as pipeline_module
    monkeypatch.setattr(pipeline_module, 'init_logging', lambda **kwargs: None)

    pipeline = Pipeline({'input_output': {'input_path': 'unused'}, 'fusion': {'format': 'ome.tiff'}})

    assert pipeline.params['fusion']['format'] == 'ome.tiff'
    assert pipeline.params['fusion']['method'] and pipeline.params['registration']['operation'] == 'register'


def registered_from_resource(output_path):
    """params_test_2d registered by phase correlation: the tests using it check plumbing, not the method."""
    reg, operation_params = registration_from_resource('params_test_2d.yml', output_path)
    reg_params = dict(operation_params['registration'], method='phase_correlation')
    reg.preprocess(reg.msims)
    return reg, operation_params, reg_params


@pytest.mark.parametrize('preprocess_kwargs', [
    {},
    {'gaussian_sigma': 3, 'normalisation': 'global'},
    {'normalisation': 'individual'},
], ids=['none', 'gaussian+global-norm', 'individual-norm'])
def test_register_msims_keep_every_shrinking_pyramid_level(preprocess_kwargs, tmp_path):
    # preprocess() keeps msims-in/msims-out per pyramid level for the steps that generalise per level
    reg, _ = registration_from_resource('params_test_2d.yml', tmp_path)

    for msim in reg.msims:
        scale_keys = msi_utils.get_sorted_scale_keys(msim)
        assert scale_keys[0] == 'scale0'
        level_sims = [msi_utils.get_sim_from_msim(msim, scale=scale_key) for scale_key in scale_keys]
        for finer, coarser in zip(level_sims, level_sims[1:]):
            assert all(coarser.sizes[dim] <= finer.sizes[dim] for dim in si_utils.get_spatial_dims_from_sim(coarser))

    reg.preprocess(reg.msims, **preprocess_kwargs)

    assert len(reg.register_msims) == len(reg.msims)
    for msim in reg.register_msims:
        assert len(msi_utils.get_sorted_scale_keys(msim)) == len(reg.msims[0].children)


def test_register_global_writes_every_level_and_fuses_as_a_trivial_wrap_does(tmp_path):
    """register_global puts the transform on self.msims at every scale, not only on the msims it is given; and fusing
    the real pyramid gives what fusing a trivial single-level wrap of the same registered sims does."""
    reg, _, reg_params = registered_from_resource(tmp_path)
    reg.register_pairs(reg.register_msims, params=reg_params)
    pair_msims = wrap_sims_as_msims([msi_utils.get_sim_from_msim(msim, scale='scale0') for msim in reg.msims])
    reg.register_global(pair_msims, params=reg_params)

    assert len(reg.msims) == len(pair_msims)
    for pair_msim, msim in zip(pair_msims, reg.msims):
        affine_pair = si_utils.get_affine_from_sim(msi_utils.get_sim_from_msim(pair_msim, scale='scale0'),
                                                   reg.reg_transform_key)
        for scale_key in msi_utils.get_sorted_scale_keys(msim):
            level_sim = msi_utils.get_sim_from_msim(msim, scale=scale_key)
            assert (affine_pair.values == si_utils.get_affine_from_sim(level_sim, reg.reg_transform_key).values).all()

    # taken before fusing, which promotes reg.msims' transforms to 3D in place
    trivial_msims = wrap_sims_as_msims([msi_utils.get_sim_from_msim(msim, scale='scale0') for msim in reg.msims])
    fused_trivial, _ = reg.fuse(trivial_msims, output_filename='fused_trivial')
    fused_pyramid, _ = reg.fuse(reg.msims, output_filename='fused_pyramid')

    trivial = np.asarray(msi_utils.get_sim_from_msim(fused_trivial, scale='scale0').data)
    pyramid = np.asarray(msi_utils.get_sim_from_msim(fused_pyramid, scale='scale0').data)
    np.testing.assert_array_equal(trivial, pyramid)


def test_fuse_channel_overlay_real_pyramid_matches_trivial_wrap():
    # several extra_metadata channels take fuse()'s own combine-as-channels path: it too must not
    # depend on fusing the real pyramid or a trivial single-level wrap
    with open(os.path.join('resources', 'params_test_2d.yml'), 'r', encoding='utf8') as file:
        params = yaml.safe_load(file)
    params['input_output']['channels_table'] = {'label': [f'ch{index}' for index in range(4)]}

    reg = MVSRegistration()
    reg.init_params(params)
    reg.init_data()

    sims = [msi_utils.get_sim_from_msim(msim, scale='scale0') for msim in reg.msims]
    fused_trivial, _ = reg.fuse(wrap_sims_as_msims(sims), transform_key=reg.source_transform_key)
    fused_pyramid, _ = reg.fuse(reg.msims, transform_key=reg.source_transform_key)

    sim_trivial = msi_utils.get_sim_from_msim(fused_trivial, scale='scale0')
    sim_pyramid = msi_utils.get_sim_from_msim(fused_pyramid, scale='scale0')
    assert sim_trivial.dims == sim_pyramid.dims
    assert sim_trivial.shape == sim_pyramid.shape
    np.testing.assert_array_equal(np.asarray(sim_trivial.data), np.asarray(sim_pyramid.data))


@pytest.mark.parametrize('scale', [2, '2', '0.064um'], ids=['factor', 'factor-text', 'pixel-size'])
def test_preprocess_scale_selects_real_subpyramid_not_a_resize(scale, tmp_path):
    # `scale` selects every native level at or coarser than it as a genuine sub-pyramid,
    # not a resize to one exact resolution
    reg, _ = registration_from_resource('params_test_2d.yml', tmp_path)
    full_scale_keys = msi_utils.get_sorted_scale_keys(reg.msims[0])

    reg.preprocess(reg.msims, scale=scale)

    assert reg.register_msims is not None
    sub_scale_keys = msi_utils.get_sorted_scale_keys(reg.register_msims[0])
    assert len(sub_scale_keys) == len(full_scale_keys) - 1

    # the sub-pyramid's scale0 must be byte-identical to the matching native level (not a resize)
    sub_sim0 = msi_utils.get_sim_from_msim(reg.register_msims[0], scale='scale0')
    matching_native_level = full_scale_keys[len(full_scale_keys) - len(sub_scale_keys)]
    native_sim = msi_utils.get_sim_from_msim(reg.msims[0], scale=matching_native_level)
    assert sub_sim0.shape == native_sim.shape
    np.testing.assert_array_equal(np.asarray(sub_sim0.data), np.asarray(native_sim.data))


@pytest.mark.parametrize('rotation', [None, 30], ids=['plain', 'rotated-source'])
def test_init_progress_resumes_a_registration_of_the_same_files_only(tmp_path, rotation):
    """Reopening a registered project puts the saved transform on every msim, chained onto a rotated source transform
    as registering does, and keeps its mappings; a mappings.json left by another fileset is ignored, not a crash."""
    def registration():
        reg, operation_params = registration_from_resource('params_test_2d.yml', tmp_path)
        if rotation is not None:
            reg.init_data(source_metadata={**reg.source_metadata, 'rotation': rotation})
        return reg, operation_params

    reg, operation_params = registration()
    reg.preprocess(reg.msims)
    reg.register(reg.register_msims,
                 params=dict(operation_params['registration'], method='phase_correlation'))
    output_filename = operation_to_past_participle(operation_params['registration']['operation'])

    resumed, _ = registration()
    resumed.init_progress(output_filename, 'ome.zarr')

    assert resumed.is_global_registered()
    assert len(resumed.msims) == len(reg.msims)
    assert sorted(resumed.mappings) == sorted(reg.mappings)
    for index, mapping in reg.mappings.items():
        np.testing.assert_allclose(np.asarray(resumed.mappings[index]).squeeze(), np.asarray(mapping).squeeze())
    for msim, orig_msim in zip(resumed.msims, reg.msims):
        assert reg.reg_transform_key in get_msim_transform_keys(msim)
        resumed_transform = msi_utils.get_transform_from_msim(msim, reg.reg_transform_key)
        orig_transform = msi_utils.get_transform_from_msim(orig_msim, reg.reg_transform_key)
        assert (resumed_transform.values == orig_transform.values).all()

    other_fileset, _ = registration_from_resource('params_test_2d.yml', tmp_path)
    other_fileset.filenames[0] = 'data/S000/not_in_the_saved_mapping.ome.zarr'
    other_fileset.init_progress(output_filename, 'ome.zarr')

    assert other_fileset.state is RegState.INIT


@pytest.mark.parametrize('fusion_params, expected', [
    ({}, ('', 'native')),
    ({'method': 'average', 'spacing': 'mean'}, ('average', 'mean')),
    # the plugin's empty choice
    ({'method': 'first_view_fusion', 'spacing': ''}, ('first_view_fusion', 'native')),
], ids=['default', 'spacing', 'empty-spacing'])
def test_fusion_settings_take_the_plugins_spacing_and_default_to_native(fusion_params, expected):
    reg = MVSRegistration()
    reg.fusion_params = fusion_params

    assert reg.fusion_settings() == expected


def test_fusion_writes_only_the_chosen_format(tmp_path):
    import numpy as np
    import tifffile
    import zarr

    with open(os.path.join('resources', 'params_test_2d.yml'), 'r', encoding='utf8') as file:
        params = yaml.safe_load(file)
    params['registration']['operation'] = 'fuse'
    for output_format in ['ome.zarr', 'ome.tiff']:
        output = tmp_path / output_format
        params['input_output']['output_path'] = output.as_posix() + '/'
        params['fusion'] = {'format': output_format}
        reg = MVSRegistration()
        reg.init_params(params)
        reg.run()
        # the zarr a tiff is converted from is gone too
        assert sorted(path.name for path in output.glob('fused*')) == ['fused.' + output_format]

    group = zarr.open_group(tmp_path / 'ome.zarr' / 'fused.ome.zarr', mode='r')
    zarr_levels = [np.asarray(group[key]) for key in sorted(group.array_keys(), key=int)]
    with tifffile.TiffFile(tmp_path / 'ome.tiff' / 'fused.ome.tiff') as tif:
        assert tif.pages[0].compression == 1
        tiff_levels = [level.asarray() for level in tif.series[0].levels]
    assert len(tiff_levels) == len(zarr_levels) > 1
    for tiff_level, zarr_level in zip(tiff_levels, zarr_levels):
        np.testing.assert_array_equal(tiff_level, zarr_level.reshape(tiff_level.shape))
