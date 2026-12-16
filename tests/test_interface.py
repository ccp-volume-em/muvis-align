"""Tests of ui/Interface.py; the test project files are loaded by test_project_config_loading."""

import logging
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, patch, call
import pytest
import yaml
import numpy as np
from qtpy.QtWidgets import QMessageBox

from muvis_align._widget import MainWidget
from muvis_align.logging import close_fault_log
from muvis_align.ui.Interface import Interface, ViewMode
import muvis_align.ui.Interface as interface_module
from muvis_align.MVSRegistration import MVSRegistration, RegState
from tests.data_builders import DATA_DIR, TIFF_FILES, ZARR_FILES, prepared_registration


@pytest.fixture(autouse=True)
def suppress_completion_dialogs():
    """Keep workflow completion messages from blocking test execution."""
    with patch(
        'muvis_align.ui.Interface.QMessageBox.information'
    ) as mock_information:
        yield mock_information


@pytest.fixture(autouse=True)
def suppress_confirmation_dialogs():
    """Answer No to a confirmation a test did not patch itself, so none opens a real modal dialog."""
    with patch(
        'muvis_align.ui.Interface.QMessageBox.question',
        return_value=QMessageBox.No,
    ) as mock_question:
        yield mock_question


def get_project_configs():
    """Discover all muvis_align_project*.yml files in tests directory."""
    test_dir = Path(__file__).parent
    configs = sorted(test_dir.glob('muvis_align_project*.yml'))
    if not configs:
        raise FileNotFoundError(
            f"No project config files found in {test_dir}. "
            "Expected muvis_align_project*.yml files."
        )
    return configs


def template_options(name):
    """The dropdown values the plugin's project template offers for a parameter."""
    template_path = Path(__file__).parent.parent / 'src' / 'muvis_align' / 'ui' / 'project_template.yaml'
    with open(template_path, 'r') as file:
        template = yaml.safe_load(file)
    parameter = next(parameter for parameter in template['parameters'] if parameter['name'] == name)
    return [option['value'] for option in parameter['options']]


@pytest.fixture(params=get_project_configs(), ids=lambda path: path.name)
def project_config(request):
    """Fixture that provides path to each discovered project configuration file."""
    config_path = request.param
    assert config_path.exists(), f"Project config not found: {config_path}"
    return config_path


@pytest.fixture
def config_data(project_config):
    """Load and parse project configuration YAML."""
    with open(project_config, 'r') as file:
        return yaml.safe_load(file)


def test_project_config_loading(make_napari_viewer, project_config, tmp_path):
    viewer = make_napari_viewer()
    with patch('muvis_align._widget.ViewerWidget'), patch.object(viewer.window, 'add_dock_widget'):
        interface = MainWidget(viewer).interface
    config_copy = tmp_path / project_config.name
    config_copy.write_text(project_config.read_text())

    interface.project_path(str(config_copy))

    assert interface.params_path == str(config_copy)
    assert {'registration', 'fusion', 'input_output', 'pre_processing'} <= set(interface.params)
    channels_table = interface.params['input_output'].get('channels_table')
    if channels_table:
        assert [channel['label'] for channel in interface.extra_metadata['channels']] == channels_table['label']
    # init_logging() opened a log file in tmp_path: Windows cannot delete it while open
    for handler in logging.getLogger().handlers[:]:
        handler.close()
        logging.getLogger().removeHandler(handler)
    close_fault_log()


def test_the_registration_tabs_downscale_is_the_pre_processing_setting(make_napari_viewer, tmp_path):
    viewer = make_napari_viewer()
    with patch('muvis_align._widget.ViewerWidget'), patch.object(viewer.window, 'add_dock_widget'):
        interface = MainWidget(viewer).interface
    project = tmp_path / 'project.yml'
    project.write_text(yaml.safe_dump({'pre_processing': {'scale': '2'}}))
    interface.project_path(str(project))
    registration_widget = interface.param_widgets['registration.scale']
    pre_processing_widget = interface.param_widgets['pre_processing.scale']

    loaded = registration_widget.get_value()
    registration_widget.widget.value = '4'
    after_registration_edit = pre_processing_widget.get_value()
    pre_processing_widget.widget.value = '8um'

    assert loaded == '2'
    assert after_registration_edit == '4'
    assert registration_widget.get_value() == '8um'
    stored = yaml.safe_load(project.read_text())
    assert stored['pre_processing']['scale'] == '8um'
    assert 'scale' not in stored['registration']
    for handler in logging.getLogger().handlers[:]:
        handler.close()
        logging.getLogger().removeHandler(handler)
    close_fault_log()


def test_project_configs_hold_only_template_settings(config_data):
    from muvis_align.file.project_yaml import get_unknown_params
    from muvis_align.file.resources import get_project_template
    from muvis_align.ui.bilayers_util import get_section_dict

    template = get_section_dict(get_project_template(), ['inputs', 'parameters', 'display_only', 'outputs'])
    assert get_unknown_params(template, config_data) == []
    assert get_unknown_params(template, {'input_output': {'channel_table': []}}) == ['input_output.channel_table']


def test_project_configs_match_the_template(config_data):
    """The test projects only hold values the plugin's template offers."""
    from muvis_align.util import parse_scale, pixel_size_to_um

    registration = config_data['registration']
    assert registration['method'] in template_options('method')
    assert registration['pairing'] in ['orthogonal', 'all']
    assert registration['transform_type'] in ['rigid', 'affine']
    assert registration['operation'] == 'register'
    assert isinstance(registration['max_keypoints'], int)
    assert isinstance(registration['ransac_iterations'], int)

    fusion = config_data['fusion']
    assert fusion['method'] in ['simple_average_fusion', 'first_view_fusion', 'compose']
    assert fusion['spacing'] in ['mean', 'min']
    assert isinstance(fusion['block_size'], str)
    assert fusion['ome_version'] in ['0.4', '0.5']

    input_output = config_data['input_output']
    assert isinstance(input_output['input_path'], str)
    assert isinstance(input_output['output_path'], str)
    assert isinstance(input_output['overwrite'], bool)

    # a factor (a number, or its text as a text field saves it) or a pixel size such as '10um'
    scale = parse_scale(config_data['pre_processing']['scale'])
    assert scale > 0 if isinstance(scale, (int, float)) else pixel_size_to_um(scale) > 0


def test_interface_reset(make_napari_viewer):
    with patch('muvis_align._widget.ViewerWidget'):
        interface = Interface(make_napari_viewer(), MagicMock(), MagicMock(), MagicMock())
    interface.source_metadata = {'rotation': 1}
    interface.view_mode = ViewMode.PAIRS
    interface._preview_overlap_cache = 'cached'

    interface.reset()

    assert interface.source_metadata == {}
    assert interface.view_mode is None
    assert interface.extra_metadata == {}
    assert interface.output_channels == []
    assert interface._preview_overlap_cache is None
    assert interface.reg.state is RegState.UNINIT


def test_napari_dask_cache_is_sized_to_this_jobs_memory(make_napari_viewer, monkeypatch):
    from napari.utils import resize_dask_cache
    import muvis_align.ui.Interface as interface_module

    cache = resize_dask_cache().cache
    original = cache.available_bytes
    monkeypatch.setattr(interface_module, '_available_memory_bytes', 8 * 1024 ** 3)
    try:
        with patch('muvis_align._widget.ViewerWidget'):
            Interface(make_napari_viewer(), MagicMock(), MagicMock(), MagicMock())
        # a quarter, as napari's default, and kept when napari next asks for its cache without a size
        resize_dask_cache()
        assert cache.available_bytes == 2 * 1024 ** 3
    finally:
        cache.resize(original)


def test_update_registered_refreshes_the_tables_and_the_view(make_napari_viewer):
    with patch('muvis_align._widget.ViewerWidget'):
        interface = Interface(make_napari_viewer(), MagicMock(), MagicMock(), MagicMock())

    with patch.object(interface, 'populate_coordinate_systems') as coordinate_systems,             patch.object(interface, 'populate_metadata_table') as metadata_table,             patch.object(interface, 'populate_metrics_table') as metrics_table,             patch.object(interface, 'update_views') as update_views:
        interface.update_registered()

    assert coordinate_systems.called and metadata_table.called and metrics_table.called
    update_views.assert_called_once_with(transform_key=None, progress_factory=None)


@pytest.fixture
def bare_interface():
    interface = Interface.__new__(Interface)
    interface.reg = MagicMock()
    # a mock reg has no geometry to estimate a fusion from
    interface.reg.estimate_fusion_size.return_value = None
    interface.verbose = False
    interface.enable_plugin_widget = None
    interface.extra_metadata = {}
    interface.params = {}
    interface.metrics_methods = ['ncc', 'ssim', 'onmi']
    interface.param_widgets = {}
    interface.need_source_reinit = False
    interface._shape_layers = {}
    interface._detached_view = None
    interface.reg.file_labels = ["image-0"]
    interface.view_msims = [
        SimpleNamespace(dims=("z", "y", "x"), sizes={"z": 2})
    ]
    return interface


@pytest.mark.parametrize(
    ("param", "value", "stored"),
    [
        ("registration.method", "phase", "phase"),
        # a file dialog reports an absolute path: stored relative to the project, to stay portable
        ("input_output.input_path", "{project}/data/input", "data/input"),
        ("registration.method", "{project}/not-a-path-param", "{project_posix}/not-a-path-param"),
        # the input path list: each item relativized, one item stored as a plain string
        ("input_output.input_path", ["{project}/tiles", "overviews/*.tif"], ["tiles", "overviews/*.tif"]),
        ("input_output.input_path", ["{project}/tiles"], "tiles"),
    ],
    ids=["value", "path-relativized", "other-param-as-is", "list", "list-of-one"],
)
def test_change_param_stores_the_value_and_writes(bare_interface, tmp_path, param, value, stored):
    bare_interface.params = {}
    bare_interface.write_params = MagicMock()
    bare_interface.params_path = str(tmp_path / "project.yml")

    if isinstance(value, list):
        value = [item.format(project=str(tmp_path)) for item in value]
    else:
        value = value.format(project=str(tmp_path))
    bare_interface.change_param(param, value)

    section, name = param.split(".")
    if isinstance(stored, str):
        stored = stored.format(project_posix=tmp_path.as_posix())
    assert bare_interface.params == {section: {name: stored}}
    bare_interface.write_params.assert_called_once_with()


def test_get_project_dir_returns_none_before_project_loaded(bare_interface):
    assert not hasattr(bare_interface, "params_path")
    assert bare_interface.get_project_dir() is None


@pytest.mark.parametrize(
    ("input_path", "shown"),
    [
        ("data/input", "data/input"),
        # several globs are one valid path value, and were left blank
        ("tiles/**/*.tif, overviews/**/*.tif", "tiles/**/*.tif, overviews/**/*.tif"),
        (["tiles/**/*.tif", "overviews/**/*.tif"], "tiles/**/*.tif, overviews/**/*.tif"),
    ],
    ids=["relative", "globs", "yaml-list"],
)
def test_update_input_output_path_displays_stored_value_as_is(bare_interface, tmp_path, input_path, shown):
    """Shown as stored (relative to the project directory): FileEdit.set_value() would force it
    absolute, so the text goes straight into the widget's inner line edit."""
    bare_interface.params_path = str(tmp_path / "project.yml")
    bare_interface.params = {
        "input_output": {"input_path": input_path, "output_path": "results"}
    }
    input_widget = MagicMock()
    output_widget = MagicMock()
    bare_interface.param_widgets = {
        "input_output.input_path": input_widget,
        "input_output.output_path": output_widget,
    }

    bare_interface.update_input_output_path()

    assert input_widget.widget.line_edit.value == shown
    assert output_widget.widget.line_edit.value == "results"
    input_widget.set_value.assert_not_called()
    output_widget.set_value.assert_not_called()


def test_update_input_output_path_falls_back_to_set_value_without_line_edit(bare_interface, tmp_path):
    """A widget without an inner line_edit (e.g. not a FileEdit) falls back to the normal
    set_value() path instead of erroring."""
    bare_interface.params_path = str(tmp_path / "project.yml")
    bare_interface.params = {
        "input_output": {"input_path": "data/input", "output_path": ""}
    }
    input_widget = MagicMock()
    input_widget.widget = SimpleNamespace()  # no line_edit attribute
    bare_interface.param_widgets = {
        "input_output.input_path": input_widget,
        "input_output.output_path": MagicMock(),
    }

    bare_interface.update_input_output_path()

    input_widget.set_value.assert_called_once_with("data/input")


def test_input_output_process_resolves_relative_paths_before_reg_init(
    bare_interface, tmp_path, mocked_activity_contexts
):
    """input_path/output_path are stored relative to the project directory - MVSRegistration
    resolves a relative path against the process's cwd (not the project dir), so
    input_output_process() must resolve them to absolute paths before calling reg.init()."""
    bare_interface.viewer = MagicMock()
    bare_interface.params_path = str(tmp_path / "project.yml")
    bare_interface.params = {
        "input_output": {
            "input_path": "data/input",
            "output_path": "results",
            "overwrite": True,
        },
        "registration": {"pairing": "stack"},
    }
    bare_interface.reg.is_initialised.return_value = False
    bare_interface.need_source_reinit = False
    bare_interface.reg.init.return_value = True
    bare_interface.reg.middle_section_indices.return_value = None
    bare_interface.reg.missing_metadata_summary = ''
    bare_interface.update_metadata_source = MagicMock(return_value=True)
    bare_interface.populate_image_selection = MagicMock()
    bare_interface._load_saved_progress = MagicMock()
    bare_interface._show_loaded_project = MagicMock()

    bare_interface.input_output_process()

    expected_input = str(tmp_path / "data" / "input").replace('\\', '/')
    expected_output = str(tmp_path / "results").replace('\\', '/') + '/'
    bare_interface.reg.init.assert_called_once_with(
        input_path=expected_input,
        output_path=expected_output,
        overwrite=True,
        # is_stack is read from the pairing, so reg has to be initialised with it
        pairing="stack",
        verbose=False,
    )


@pytest.mark.parametrize("missing, message", [("input_path", "No input data"), ("output_path", "No output folder")])
def test_input_output_process_says_what_is_missing_instead_of_reading(bare_interface, tmp_path, missing, message):
    bare_interface.params_path = str(tmp_path / "project.yml")
    bare_interface.params = {"input_output": {"input_path": "data/input", "output_path": "results"},
                             "registration": {}}
    # an emptied list or field leaves no value at all
    del bare_interface.params["input_output"][missing]
    bare_interface.reg.is_initialised.return_value = False
    bare_interface.update_input_output_path = MagicMock()

    with patch.object(interface_module, "show_warning") as show_warning:
        bare_interface._input_output_process()

    assert show_warning.call_args.args[0].startswith(message)
    bare_interface.reg.init.assert_not_called()


def test_input_output_process_cancelled_while_reading_sources_reads_them_again_next_time(
    bare_interface, tmp_path, mocked_activity_contexts
):
    from muvis_align.util import OperationCancelled
    bare_interface.viewer = MagicMock()
    bare_interface.params_path = str(tmp_path / "project.yml")
    bare_interface.params = {
        "input_output": {"input_path": "data/input", "output_path": "results", "overwrite": True},
        "registration": {"pairing": "orthogonal"},
    }
    bare_interface.reg.is_initialised.return_value = False
    bare_interface.need_source_reinit = False
    bare_interface.reg.init.return_value = True
    bare_interface.reg.middle_section_indices.return_value = None
    bare_interface.update_metadata_source = MagicMock(side_effect=OperationCancelled('Cancelled'))
    bare_interface._show_loaded_project = MagicMock()

    with patch.object(interface_module, 'show_info') as show_info:
        bare_interface.input_output_process()

    show_info.assert_called_once_with('Cancelled')
    bare_interface._show_loaded_project.assert_not_called()
    assert bare_interface.need_source_reinit
    assert bare_interface.reg.state is RegState.UNINIT


def test_get_all_widgets_excludes_widgets_on_disabled_tabs(bare_interface):
    """A widget on a currently disabled tab always reads .enabled == False, so if
    modify_pair_registration snapshotted and restored it via get_all_widgets, it would stay
    disabled even after its tab becomes enabled later. get_all_widgets must exclude it instead."""
    bare_interface.param_widgets = {
        "registration.method": SimpleNamespace(widget="reg-widget"),
        "fusion.method": SimpleNamespace(widget="fusion-widget"),
    }
    bare_interface.is_tab_enabled = lambda section_id: section_id != "fusion"

    all_widgets = bare_interface.get_all_widgets()

    assert all_widgets == {"registration.method": "reg-widget"}


@pytest.mark.parametrize("store", [True, False], ids=["store", "discard"])
def test_modify_pair_registration_disables_other_tabs_and_restores_them(
    bare_interface, monkeypatch, store
):
    """Entering pair-modification mode disables every other tab (registration's own widgets are
    disabled via get_all_widgets) and leaving restores them, saving the pair only when asked to."""
    import xarray as xr

    bare_interface.view_mode = None
    bare_interface.viewer = MagicMock()
    bare_interface.template = {
        "input_output": [], "pre_processing": [], "registration": [], "fusion": []
    }
    tab_states = {
        "project": True, "input_output": True, "pre_processing": True,
        "registration": True, "fusion": False,
    }
    bare_interface.is_tab_enabled = lambda section_id: tab_states[section_id]
    bare_interface.enable_tab = MagicMock(
        side_effect=lambda section_id, enabled: tab_states.__setitem__(section_id, enabled)
    )
    bare_interface.get_all_widgets = MagicMock(return_value={})
    bare_interface.param_widgets = {
        "registration.reg_preview_image1": SimpleNamespace(get_value=lambda: "image-0"),
        "registration.reg_preview_image2": SimpleNamespace(get_value=lambda: "image-0"),
    }
    bare_interface.reg.file_labels = ["image-0"]
    bare_interface.reg.register_msims = ["msim"]
    bare_interface.reg.metrics = {}
    transform = xr.DataArray(
        np.eye(3).reshape(1, 3, 3), dims=["t", "x_in", "x_out"], coords={"t": [0]}
    )
    bbox = xr.DataArray([[1, 2], [3, 4]], dims=["x_in", "x_out"])
    monkeypatch.setattr(
        interface_module.nx, "get_edge_attributes",
        lambda _graph, key: {(0, 0): bbox if key == "bbox" else transform}
    )
    monkeypatch.setattr(interface_module.nx, "set_edge_attributes", MagicMock())
    bare_interface._clear_napari_view = MagicMock()
    bare_interface._napari_view_add_image = MagicMock()
    bare_interface.update_pair_metrics = MagicMock()
    bare_interface._restore_view = MagicMock(return_value=True)
    bare_interface._recolor_pair_shapes = MagicMock()
    bare_interface.populate_metrics_table = MagicMock()
    _stub_source_affines(monkeypatch, {"msim": np.eye(3)})

    bare_interface.modify_pair_registration()

    disabled_ids = [call.args[0] for call in bare_interface.enable_tab.call_args_list]
    assert set(disabled_ids) == {"project", "input_output", "pre_processing", "fusion"}
    assert tab_states == {
        "project": False, "input_output": False, "pre_processing": False,
        "registration": True, "fusion": False,
    }

    bare_interface.enable_tab.reset_mock()
    bare_interface.update_registered = MagicMock()
    bare_interface.calc_mod_pair_transform = MagicMock(return_value=transform.sel(t=0))
    reply = interface_module.QMessageBox.Yes if store else interface_module.QMessageBox.No
    monkeypatch.setattr(interface_module.QMessageBox, "question", lambda *_: reply)

    bare_interface.modify_pair_registration()

    assert tab_states == {
        "project": True, "input_output": True, "pre_processing": True,
        "registration": True, "fusion": False,
    }
    assert bare_interface.reg.save_pair_results.called is store
    # the view set aside comes back as it was, not drawn again; only a stored pair is recoloured
    bare_interface.update_registered.assert_not_called()
    assert bare_interface._recolor_pair_shapes.called is store
    # stored or not, the table goes back from the pair's live metrics to every pair's
    bare_interface.populate_metrics_table.assert_called_with(bare_interface.reg.metrics)
    if store:
        # the modified pair's quality set to 1, saved with the rest and shown by its metrics
        assert bare_interface.reg.save_pair_results.call_args.kwargs['qualities'][bare_interface.pair_indices] == 1
        assert bare_interface.reg.metrics['pairs'][(0, 0)] == {interface_module.default_transform_key: {
            interface_module.default_quality_key: 1.0}}
        bare_interface._recolor_pair_shapes.assert_called_once_with((0, 0))


def _stub_source_affines(monkeypatch, affines):
    """Each msim (a plain key here) reads back its own source transform."""
    monkeypatch.setattr(interface_module.msi_utils, "get_transform_from_msim",
                        lambda msim, transform_key=None: affines[msim])


def _rotation(degrees, translation=(0, 0)):
    angle = np.deg2rad(degrees)
    return np.array([[np.cos(angle), -np.sin(angle), translation[0]],
                     [np.sin(angle), np.cos(angle), translation[1]],
                     [0, 0, 1]])


@pytest.mark.parametrize("transform_key", ["source_metadata", "registered", "source_metadata"],
                         ids=["source", "registered", "source-after-registered"])
def test_metadata_table_shows_the_selected_coordinate_systems_pixel_size_and_rotation(
    bare_interface, monkeypatch, transform_key
):
    """The source system shows the metadata; the registered one each source's affine: its position, the
    metadata's pixel size times the affine's scale, and the affine's rotation."""
    import xarray as xr

    table = MagicMock()
    bare_interface.param_widgets["input_output.metadata_table"] = table
    bare_interface.reg.source_transform_key = "source_metadata"
    bare_interface.reg.file_labels = ["image-0"]
    bare_interface.reg.msims = ["msim-0"]
    bare_interface.reg.positions = [{"z": 2.0, "y": 0.0, "x": 24.0}]
    bare_interface.reg.scales = [{"z": 1.0, "y": 0.032, "x": 0.032}]
    bare_interface.reg.rotations = [30.0]
    registered = _rotation(32, (1.0, 25.0))
    registered[:2, :2] *= 1.1
    _stub_source_affines(monkeypatch, {"msim-0": xr.DataArray(
        registered.reshape(1, 3, 3), dims=["t", "x_in", "x_out"],
        coords={"t": [0], "x_in": ["y", "x", "1"], "x_out": ["y", "x", "1"]})})
    monkeypatch.setattr(interface_module, "get_sim_position_final",
                        lambda msim, transform_keys=None: {"y": 1.0, "x": 25.0})

    bare_interface.coordinate_system(transform_key)

    if transform_key == "registered":
        # compared as the table prints them, rounded
        position = {"z": 2.0, "y": 1.0, "x": 25.0, "r": 32.0}
        scale = {"z": 1.0, "y": 0.032 * 1.1, "x": 0.032 * 1.1}
    else:
        position = {"z": 2.0, "y": 0.0, "x": 24.0, "r": 30.0}
        scale = {"z": 1.0, "y": 0.032, "x": 0.032}
    rows, row_labels, columns = table.set_value.call_args.args[0]
    expected = [[interface_module.print_dict_simple(position), interface_module.print_dict_simple(scale)]]
    assert (rows, row_labels, columns) == (expected, ["image-0"], ["position", "pixel size"])
    # the metadata itself is left as it was
    assert bare_interface.reg.positions == [{"z": 2.0, "y": 0.0, "x": 24.0}]


def test_modify_pair_registration_shows_and_reads_back_through_source_transforms(
    bare_interface, monkeypatch
):
    """Each layer carries its source's own (rotated) transform, the fixed one the pair transform
    on top; reading the layers back gives the pair transform alone, unchanged or after a move."""
    import xarray as xr

    _arm_pair_modify_entry(bare_interface, monkeypatch)
    bare_interface.param_widgets["registration.reg_preview_image2"] = SimpleNamespace(
        get_value=lambda: "image-1")
    bare_interface.reg.file_labels = ["image-0", "image-1"]
    bare_interface.reg.register_msims = ["fixed", "moving"]
    source_affines = {"fixed": _rotation(30, (5, 7)), "moving": _rotation(-20, (40, 3))}
    _stub_source_affines(monkeypatch, source_affines)
    pair_transform = _rotation(2, (1.5, -0.5))
    monkeypatch.setattr(interface_module.nx, "get_edge_attributes", lambda *_: {(0, 1): xr.DataArray(
        pair_transform.reshape(1, 3, 3), dims=["t", "x_in", "x_out"], coords={"t": [0]})})

    bare_interface.modify_pair_registration()

    layer_affines = [call.args[3] for call in bare_interface._napari_view_add_image.call_args_list]
    np.testing.assert_allclose(layer_affines[0], pair_transform @ source_affines["fixed"])
    np.testing.assert_allclose(layer_affines[1], source_affines["moving"])

    def read_back(affines):
        bare_interface.viewer.layers = [SimpleNamespace(affine=SimpleNamespace(affine_matrix=affine))
                                        for affine in affines]
        return np.asarray(bare_interface.calc_mod_pair_transform())

    np.testing.assert_allclose(read_back(layer_affines), pair_transform, atol=1e-12)
    # moving the moving layer by a shift is the pair transform moved by the opposite shift
    shift = _rotation(0, (3, 4))
    np.testing.assert_allclose(read_back([layer_affines[0], shift @ layer_affines[1]]),
                               np.linalg.inv(shift) @ pair_transform, atol=1e-12)


def _arm_pair_modify_entry(bare_interface, monkeypatch):
    """Set a bare_interface up so modify_pair_registration() enters pair-modification mode."""
    import xarray as xr

    bare_interface.view_mode = ViewMode.OVERVIEW
    bare_interface.viewer = MagicMock()
    bare_interface.template = {"input_output": [], "registration": [], "fusion": []}
    tab_states = {
        "project": True, "input_output": True, "registration": True, "fusion": True
    }
    bare_interface.is_tab_enabled = lambda section_id: tab_states[section_id]
    bare_interface.enable_tab = MagicMock(
        side_effect=lambda section_id, enabled: tab_states.__setitem__(section_id, enabled)
    )
    widget = SimpleNamespace(enabled=True)
    bare_interface.get_all_widgets = MagicMock(
        return_value={"registration.metrics": widget}
    )
    bare_interface.param_widgets = {
        "registration.reg_preview_image1": SimpleNamespace(get_value=lambda: "image-0"),
        "registration.reg_preview_image2": SimpleNamespace(get_value=lambda: "image-0"),
    }
    bare_interface.reg.file_labels = ["image-0"]
    bare_interface._clear_napari_view = MagicMock()
    bare_interface._napari_view_add_image = MagicMock()
    bare_interface.update_pair_metrics = MagicMock()
    transform = xr.DataArray(
        np.eye(3).reshape(1, 3, 3), dims=["t", "x_in", "x_out"], coords={"t": [0]}
    )
    monkeypatch.setattr(
        interface_module.nx, "get_edge_attributes", lambda *_: {(0, 0): transform}
    )
    return widget, tab_states


def test_modify_pair_registration_restores_state_when_pre_processing_fails(
    bare_interface, monkeypatch
):
    """Bailing out of entering pair-modification mode has to undo the disabling applied on the
    way in - leaving it in place would strand the user with every widget and tab dead."""
    widget, tab_states = _arm_pair_modify_entry(bare_interface, monkeypatch)
    bare_interface.reg.register_msims = []
    bare_interface.run_pre_processing = MagicMock(return_value=None)

    bare_interface.modify_pair_registration()

    assert widget.enabled is True
    assert tab_states == {
        "project": True, "input_output": True, "registration": True, "fusion": True
    }
    assert bare_interface.view_mode is ViewMode.OVERVIEW


@pytest.mark.parametrize(('registered', 'message'), [
    (False, 'Run pair registration first: a preview registration is not stored'),
    (True, 'No pair registration for image-0 and image-0: choose a registered pair'),
], ids=['none', 'not-this-pair'])
def test_modify_pair_registration_without_pair_registration_shows_nothing(
        bare_interface, monkeypatch, registered, message):
    """A pair graph kept from a discarded registration must not place the pair, and the warning says what is missing."""
    widget, tab_states = _arm_pair_modify_entry(bare_interface, monkeypatch)
    bare_interface.reg.is_pairs_registered.return_value = registered
    if registered:
        monkeypatch.setattr(interface_module.nx, 'get_edge_attributes', lambda *_: {})
    else:
        bare_interface.reg.pairs_graph = None
    bare_interface._napari_view_add_image = MagicMock()

    with patch.object(interface_module, 'show_warning') as show_warning:
        bare_interface.modify_pair_registration()

    show_warning.assert_called_once_with(message)
    bare_interface._napari_view_add_image.assert_not_called()
    assert bare_interface.view_mode is ViewMode.OVERVIEW


def test_modify_pair_registration_restores_state_when_entering_raises(
    bare_interface, monkeypatch
):
    """The same applies to a failure part-way through building the pair view."""
    widget, tab_states = _arm_pair_modify_entry(bare_interface, monkeypatch)
    bare_interface.reg.register_msims = ["msim"]
    _stub_source_affines(monkeypatch, {"msim": np.eye(3)})
    bare_interface._napari_view_add_image = MagicMock(side_effect=ValueError("boom"))

    with pytest.raises(ValueError):
        bare_interface.modify_pair_registration()

    assert widget.enabled is True
    assert tab_states == {
        "project": True, "input_output": True, "registration": True, "fusion": True
    }
    assert bare_interface.view_mode is ViewMode.OVERVIEW


def test_tab_changed_puts_back_the_view_a_feature_view_set_aside(make_napari_viewer):
    with patch('muvis_align._widget.ViewerWidget'):
        interface = Interface(make_napari_viewer(), MagicMock(), MagicMock(), MagicMock())
    image = interface.viewer.add_image(np.zeros((4, 4)))
    shapes = interface.viewer.add_shapes([np.zeros((4, 2))])
    interface.view_mode = ViewMode.FUSED

    interface._detach_view(interface.view_mode)
    interface.viewer.add_image(np.ones((2, 2)), name='features')
    interface.view_mode = ViewMode.FEATURES
    interface.tab_changed("fusion")

    assert list(interface.viewer.layers) == [image, shapes]
    assert interface.view_mode is ViewMode.FUSED


def test_tab_changed_clears_feature_view_and_stops_timer(bare_interface):
    bare_interface.viewer = MagicMock()
    bare_interface.view_mode = ViewMode.FEATURES
    bare_interface.pair_metrics_timer = MagicMock()
    bare_interface._clear_napari_view = MagicMock()

    bare_interface.tab_changed("fusion")

    bare_interface._clear_napari_view.assert_called_once_with(
        bare_interface.viewer
    )
    bare_interface.pair_metrics_timer.stop.assert_called_once_with()
    assert bare_interface.view_mode is None


@pytest.mark.parametrize(
    ("method_name", "expected", "cleared"),
    [
        ("source_position_z", {"position": {"z": 2.5}}, {"position": {}}),
        ("source_position_y", {"position": {"y": 2.5}}, {"position": {}}),
        ("source_position_x", {"position": {"x": 2.5}}, {"position": {}}),
        ("source_scale_z", {"scale": {"z": 2.5}}, {"scale": {}}),
        ("source_scale_y", {"scale": {"y": 2.5}}, {"scale": {}}),
        ("source_scale_x", {"scale": {"x": 2.5}}, {"scale": {}}),
        ("source_rotation", {"rotation": 2.5}, {}),
    ],
)
def test_source_metadata_setters(bare_interface, method_name, expected, cleared):
    bare_interface.source_metadata = {}

    getattr(bare_interface, method_name)(2.5)
    assert bare_interface.source_metadata == expected

    # emptying the field drops the override rather than keeping the last value
    bare_interface.need_source_reinit = False
    getattr(bare_interface, method_name)('')
    assert bare_interface.source_metadata == cleared
    assert bare_interface.need_source_reinit is True


@pytest.mark.parametrize("exists", [True, False], ids=["existing", "new"])
def test_project_path_handles_existing_and_new_projects(
    bare_interface, monkeypatch, exists
):
    bare_interface.template = {"template": True}
    bare_interface.reset = MagicMock()
    bare_interface.update_widgets = MagicMock()
    bare_interface.write_params = MagicMock()
    bare_interface.update_input_output_path = MagicMock()
    bare_interface.resolve_output_settings = MagicMock()
    monkeypatch.setattr(interface_module.os.path, "exists", lambda _: exists)
    monkeypatch.setattr(
        interface_module,
        "get_template_params",
        lambda _: {"input_output": {}},
    )
    monkeypatch.setattr(interface_module, "get_unknown_params", lambda *_: [])
    monkeypatch.setattr(
        interface_module, "read_params",
        lambda _: {"registration": {}, "pre_processing": {"scale": 2}}
    )
    monkeypatch.setattr(
        interface_module,
        "update_params",
        lambda defaults, loaded: defaults | loaded,
    )

    bare_interface.project_path("project.yml")

    bare_interface.reset.assert_called_once_with()
    assert bare_interface.params_path == "project.yml"
    assert bare_interface.params.get("pre_processing", {}) == ({"scale": 2} if exists else {})
    # for both: it shows the stored relative paths, which update_widgets() skips
    bare_interface.update_input_output_path.assert_called_once_with()
    bare_interface.resolve_output_settings.assert_called_once_with()
    if exists:
        bare_interface.update_widgets.assert_called_once_with()
        bare_interface.write_params.assert_not_called()
    else:
        bare_interface.write_params.assert_called_once_with()
        bare_interface.update_widgets.assert_not_called()


@pytest.mark.parametrize(("saved", "expected"), [
    ({"tile_size": "2048"}, {"block_size": "2048", "method": ""}),
    ({"tile_size": "2048", "block_size": "1024"}, {"block_size": "1024", "method": ""}),
    ({"method": "exclusive"}, {"block_size": "", "method": "first_view_fusion"}),
    ({"method": "additive"}, {"block_size": "", "method": "simple_average_fusion"}),
], ids=["old-key", "both-keys", "old-method", "old-additive"])
def test_project_path_reads_old_fusion_settings_by_their_current_names(bare_interface, tmp_path, caplog, saved, expected):
    path = tmp_path / "project.yml"
    path.write_text(yaml.safe_dump({"fusion": saved}))
    bare_interface.template = {"fusion": [{"name": "block_size", "label": "Block size", "default": ""},
                                          {"name": "method", "label": "Method", "default": ""}]}
    for method in ("reset", "update_widgets", "update_input_output_path", "resolve_output_settings"):
        setattr(bare_interface, method, MagicMock())

    with caplog.at_level(logging.WARNING):
        bare_interface.project_path(str(path))

    assert bare_interface.params["fusion"] == expected
    assert "not used by the plugin" not in caplog.text


@pytest.mark.parametrize(
    "previous_norm, discard, expect_question, expect_norm, expect_saved",
    [
        (False, False, False, False, True),
        (True, False, True, True, True),
        (True, True, True, False, False),
    ],
    ids=["unchanged", "changed-reload", "changed-discard"],
)
def test_resolve_output_settings_reloads_or_discards_on_changed_source_metadata(
    bare_interface, tmp_path, previous_norm, discard, expect_question, expect_norm, expect_saved
):
    from muvis_align.file.project_yaml import read_params, write_params
    from muvis_align.MVSRegistration import MVSRegistration
    output = tmp_path / "output"
    output.mkdir()
    for name in ("pair_mappings.json", "mappings.json", "metrics.csv"):
        (output / name).write_text("{}")
    (output / "registered.ome.zarr").mkdir()
    bare_interface.reg = MVSRegistration()
    bare_interface.update_widgets = MagicMock()
    bare_interface.params_path = str(tmp_path / "project.yml")
    bare_interface.params = {
        "input_output": {"output_path": "output", "normalise_rotated_positions": False,
                         "source_position_x": "fn[-2]*24"},
        "registration": {"operation": "register"},
    }
    write_params(bare_interface.params_path, bare_interface.params)
    previous = {"input_output": dict(bare_interface.params["input_output"], normalise_rotated_positions=previous_norm),
                "registration": {"operation": "register"}}
    write_params(str(output / "project.yml"), previous)

    bare_interface._ask_discard_output = MagicMock(return_value=discard)

    bare_interface.prepare_action()

    assert bare_interface._ask_discard_output.called is expect_question
    assert read_params(bare_interface.params_path)["input_output"]["normalise_rotated_positions"] is expect_norm
    assert (output / "mappings.json").exists() is expect_saved
    assert (output / "registered.ome.zarr").exists() is expect_saved
    # either way the settings now match the output, so the question is not asked again
    assert read_params(str(output / "project.yml"))["input_output"] == \
        read_params(bare_interface.params_path)["input_output"]


@pytest.mark.parametrize("changed, initialised, expect_read", [
    (True, True, True), (True, False, False), (False, True, False)],
    ids=["changed", "changed-before-open", "unchanged"])
def test_an_action_reads_sources_again_once_their_settings_changed(
    bare_interface, changed, initialised, expect_read
):
    bare_interface.resolve_output_settings = MagicMock()
    bare_interface.copy_params_to_output = MagicMock()
    bare_interface.need_source_reinit = changed
    bare_interface.reg.is_initialised.return_value = initialised
    bare_interface._input_output_process = MagicMock()

    assert bare_interface.prepare_action() is expect_read

    assert bare_interface._input_output_process.called is expect_read
    bare_interface.copy_params_to_output.assert_called_once_with()


@pytest.mark.parametrize("read_by_prepare", [True, False])
def test_input_output_process_reads_sources_once(bare_interface, read_by_prepare):
    bare_interface.prepare_action = MagicMock(return_value=read_by_prepare)
    bare_interface._input_output_process = MagicMock()

    bare_interface.input_output_process()

    assert bare_interface._input_output_process.called is not read_by_prepare


def test_populate_choices_and_image_selection(bare_interface):
    channel_widget = MagicMock()
    coordinate_widget = MagicMock()
    image1_widget = MagicMock()
    image2_widget = MagicMock()
    bare_interface.param_widgets = {
        "registration.channel": channel_widget,
        "input_output.coordinate_system": coordinate_widget,
        "registration.reg_preview_image1": image1_widget,
        "registration.reg_preview_image2": image2_widget,
    }
    bare_interface.reg.sources = [
        SimpleNamespace(
            get_channels=lambda: [{"label": "red"}, {"label": "green"}]
        )
    ]
    bare_interface.reg.file_labels = ["b", "a", "c"]
    bare_interface.reg.positions = [{"z": 0, "y": 5, "x": 0}, {"z": 0, "y": 0, "x": 0}, {"z": 1, "y": 0, "x": 0}]

    bare_interface.populate_channels()
    bare_interface.populate_coordinate_systems(
        ["source_metadata", "registered"]
    )
    bare_interface.populate_image_selection()

    assert channel_widget.set_choices.call_args.args[0] == {
        "red": "red",
        "green": "green",
    }
    assert coordinate_widget.set_choices.call_args.args[0] == {
        "source_metadata": "Source metadata",
        "registered": "Registered",
    }
    # sorted by position (z, y, x), as the metadata and metrics tables are, not by file order
    image1_widget.set_value.assert_called_once_with("a", choices=["a", "b", "c"])
    image2_widget.set_value.assert_called_once_with("b", choices=["a", "b", "c"])


@pytest.mark.parametrize(("global_registered", "expected"), [(False, "source_metadata"), (True, "registered")])
def test_get_best_transform_key(bare_interface, global_registered, expected):
    """From the state: reading the keys off the msims would build every one."""
    bare_interface.reg.reg_transform_key = "registered"
    bare_interface.reg.source_transform_key = "source_metadata"
    bare_interface.reg.is_global_registered.return_value = global_registered

    assert bare_interface.get_best_transform_key() == expected


def test_update_views_adds_enabled_preview_layers(
    bare_interface, monkeypatch
):
    bare_interface.viewer = MagicMock()
    bare_interface.overview = MagicMock()
    bare_interface.reg.sources = [SimpleNamespace(get_size=lambda: {"z": 2})]
    bare_interface.reg.positions = [{"z": 0}]
    bare_interface.reg.fileset_label = "sample"
    bare_interface.get_best_transform_key = MagicMock(
        return_value="registered"
    )
    bare_interface._clear_napari_view = MagicMock()
    shapes = [np.zeros((4, 2))]
    shape_data = (shapes, ["0"], ["image-0"], [(1, 1, 1)])
    image_data = object()
    # no overview built: what this checks happens around it
    bare_interface._create_lazy_overview = MagicMock(return_value=None)
    bare_interface._create_napari_shapes = MagicMock(
        return_value=shape_data
    )
    bare_interface._create_napari_data = MagicMock(
        return_value=image_data
    )
    bare_interface._napari_view_add_fused_data = MagicMock()
    bare_interface._update_view_add_shapes = MagicMock()
    monkeypatch.setattr(
        interface_module.si_utils,
        "get_origin_from_sim",
        lambda _: {"z": 0},
    )
    monkeypatch.setattr(
        interface_module, "get_msim_image0", lambda msim: msim
    )

    bare_interface.update_views(show_preprocessed=True)

    # nothing drawn before: the view is replaced whole
    assert bare_interface._clear_napari_view.call_args_list == [call(bare_interface.viewer, keep=None)]
    # the viewer's shapes are built off the Qt thread, reporting per source into the refresh's
    # own bar; the overview's are rebuilt flattened (see _refresh_view_shapes)
    assert bare_interface._create_napari_shapes.call_args_list == [
        call("registered", force_2d=False, progress_factory=ANY, weight=3),
        call("registered", force_2d=True, progress_factory=ANY, weight=3),
    ]
    assert bare_interface._create_napari_data.call_count == 1
    args, kwargs = bare_interface._create_napari_data.call_args
    assert args == ("registered",)
    assert kwargs["show_preprocessed"] is True
    # the longest step of a refresh reports from the inside rather than being one silent block,
    # so it is handed the operation's progress factory and the share of the bar it is worth
    assert kwargs["progress_factory"] is not None
    assert kwargs["weight"] > 1
    bare_interface._napari_view_add_fused_data.assert_called_once_with(
        bare_interface.viewer, image_data, "sample data", cheap=True
    )
    expected_shape_call = (
        shapes, ["0"], ["image-0"], [(1, 1, 1)], "sample shapes"
    )
    bare_interface._update_view_add_shapes.assert_any_call(
        bare_interface.viewer,
        *expected_shape_call,
        show_labels=True,
    )
    # the overview reuses the viewer's own shapes, drawn much smaller - a label per shape is
    # unreadable there and covers the layout it is there to show
    bare_interface._update_view_add_shapes.assert_any_call(
        bare_interface.overview,
        *expected_shape_call,
        show_labels=False,
    )
    assert bare_interface._update_view_add_shapes.call_count == 2
    assert bare_interface.view_mode is ViewMode.OVERVIEW


def test_update_views_detects_multi_z_from_view_msims(
    bare_interface, monkeypatch
):
    bare_interface.viewer = MagicMock()
    bare_interface.overview = MagicMock()
    bare_interface.reg.sources = [SimpleNamespace(get_size=lambda: {"y": 10, "x": 10})]
    bare_interface.reg.positions = [{"z": 0}, {"z": 1}]
    # no overview built: what this checks happens around it
    bare_interface._create_lazy_overview = MagicMock(return_value=None)
    bare_interface._create_napari_shapes = MagicMock(
        return_value=([], [], [], [])
    )
    bare_interface._clear_napari_view = MagicMock()
    bare_interface._update_view_add_shapes = MagicMock()

    bare_interface.update_views(transform_key="source_metadata", show_images=False)

    bare_interface._create_napari_shapes.assert_called_once_with(
        "source_metadata", force_2d=True, progress_factory=ANY, weight=3
    )
    # shapes only: no overview reads the sources, rotated or not
    bare_interface._create_lazy_overview.assert_not_called()


@pytest.mark.parametrize(("size", "expected_force_2d"), [({"y": 10, "x": 10}, [True]),
                                                          ({"z": 4, "y": 10, "x": 10}, [False, True])],
                         ids=["2d", "3d"])
def test_both_viewers_share_one_shape_set_unless_the_main_view_is_3d(bare_interface, size, expected_force_2d):
    bare_interface.viewer = MagicMock()
    bare_interface.overview = MagicMock()
    bare_interface.reg.sources = [SimpleNamespace(get_size=lambda: size)]
    bare_interface.reg.positions = [{"z": 0}, {"z": 1}]
    bare_interface._current_shape_layer = MagicMock(return_value=None)
    shape_sets = {force_2d: ([force_2d], ["0"], ["a"], [(1, 1, 1)]) for force_2d in (False, True)}
    bare_interface._create_napari_shapes = MagicMock(side_effect=lambda _, force_2d, **__: shape_sets[force_2d])
    bare_interface._update_view_add_shapes = MagicMock()

    bare_interface._refresh_view_shapes("registered")

    assert [kwargs["force_2d"] for _, kwargs in bare_interface._create_napari_shapes.call_args_list] == \
           expected_force_2d
    assert [(args[0], args[1]) for args, _ in bare_interface._update_view_add_shapes.call_args_list] == [
        (bare_interface.viewer, [expected_force_2d[0]]), (bare_interface.overview, [True])]


def test_registered_shapes_come_from_source_geometry_at_their_sections_z(bare_interface):
    """No msim built for them: the registration's source geometry, promoted to each section's z."""
    bare_interface.reg.positions = [{"z": 0.0}, {"z": 5.0}]
    bare_interface.reg.sources = [SimpleNamespace(), SimpleNamespace()]
    bare_interface.reg.is_pairs_registered.return_value = False
    bare_interface.reg.file_labels = ["a", "b"]
    bare_interface.reg._msim_z_scale = None
    bare_interface.reg.source_geometry.return_value = ([{}, {}], [
        {"shape": {"z": 1, "y": 8, "x": 8}, "spacing": {"z": 1.0, "y": 1.0, "x": 1.0},
         "origin": {"z": z, "y": 0.0, "x": x}} for z, x in ((0.0, 0.0), (5.0, 4.0))])

    shapes, _, _, _ = bare_interface._create_napari_shapes("registered", force_2d=True)

    bare_interface.reg.source_geometry.assert_called_once_with("registered", promote_z=True, z_scale=None,
                                                               progress=None)
    assert [sorted({point[0] for point in shape}) for shape in shapes] == [[0.0], [5.0]]
    assert min(point[2] for point in shapes[1]) == 4.0


def test_sections_closer_than_one_unit_get_a_z_step_each(bare_interface):
    """napari steps an unscaled layer's z by 1: sections 0.1 apart are shown a step each by the layer's z scale."""
    viewer = MagicMock()
    bare_interface.reg.sources = [SimpleNamespace(get_size=lambda: {"z": 1})] * 2
    bare_interface.reg.positions = [{"z": 0.0}, {"z": 0.1}]
    bare_interface.reg.fusion_z_geometry.return_value = (0.1, 2, True)
    square = [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]]
    shapes = [[[z] + corner for corner in square] for z in (0.0, 0.1)]

    bare_interface._update_view_add_shapes(viewer, shapes, ["a", "b"], ["a", "b"], [(1, 1, 1)] * 2, "sources")

    args, kwargs = viewer.add_shapes.call_args
    assert kwargs["scale"] == [0.1, 1, 1]
    # whole steps in the layer, its sections' z in the world
    np.testing.assert_allclose(args[0][:, :, 0], [[0] * 4, [1] * 4])
    np.testing.assert_allclose(args[0][:, :, 0] * kwargs["scale"][0], [[0] * 4, [0.1] * 4])


def test_update_napari_shapes_adds_3d_box_with_overlap_metadata(
    bare_interface, monkeypatch
):
    """A 3D box is 6 quality-colored quad faces plus an edge-only 'path' wireframe; distinct
    per-corner values so a face/wire indexing mistake is caught."""
    viewer = MagicMock()
    image_shape = np.arange(24, dtype=float).reshape(8, 3)
    overlap_shape = np.arange(24, 48, dtype=float).reshape(8, 3)
    bare_interface.reg.sources = [SimpleNamespace(get_size=lambda: {"z": 2})]
    bare_interface.reg.positions = [{"z": 0}]
    bare_interface.reg.get_metrics.return_value = 0.75
    bare_interface.reg.source_geometry.return_value = ([{}], ["props"])
    create_shapes = MagicMock(return_value=[image_shape])
    create_overlaps = MagicMock(
        return_value=([overlap_shape], [np.array([0, 0])])
    )
    monkeypatch.setattr(
        interface_module.si_utils,
        "get_origin_from_sim",
        lambda _: {"z": 0},
    )
    monkeypatch.setattr(
        interface_module, "get_msim_image0", lambda msim: msim
    )
    monkeypatch.setattr(interface_module, "create_image_shapes", create_shapes)
    monkeypatch.setattr(
        interface_module, "create_overlap_shapes", create_overlaps
    )
    monkeypatch.setattr(
        interface_module, "metric_to_rgb", lambda *_, **__: (0.1, 0.2, 0.3)
    )

    shape_data = bare_interface._create_napari_shapes("registered")
    bare_interface._update_view_add_shapes(viewer, *shape_data, "boxes")

    assert viewer.add_shapes.call_count == 1
    args, kwargs = viewer.add_shapes.call_args
    shape_data_out = args[0]
    edge_path = [0, 1, 2, 3, 0, 4, 7, 3, 2, 6, 7, 4, 5, 6, 2, 1, 5]
    expected_wire_width = np.ptp(
        np.concatenate([image_shape, overlap_shape]), axis=0
    ).max() * 0.005

    assert kwargs["shape_type"] == ["polygon"] * 12 + ["path"] * 2
    # napari/napari#6860: faces come from each box's axis-aligned bounding box, so check their extent
    image_faces = np.concatenate([np.asarray(quad) for quad in shape_data_out[:6]])
    overlap_faces = np.concatenate([np.asarray(quad) for quad in shape_data_out[6:12]])
    np.testing.assert_allclose(image_faces.min(axis=0), image_shape.min(axis=0))
    np.testing.assert_allclose(image_faces.max(axis=0), image_shape.max(axis=0))
    np.testing.assert_allclose(overlap_faces.min(axis=0), overlap_shape.min(axis=0))
    np.testing.assert_allclose(overlap_faces.max(axis=0), overlap_shape.max(axis=0))
    # the wireframe keeps the true corners: edges render in 3D whatever their orientation
    np.testing.assert_allclose(shape_data_out[12], image_shape[edge_path])
    np.testing.assert_allclose(shape_data_out[13], overlap_shape[edge_path])

    # each box's quality color is on all its faces; a 'path' has no face, so gets a placeholder
    face_color = kwargs["face_color"]
    for face in range(6):
        np.testing.assert_allclose(face_color[face], (1, 1, 1))
        np.testing.assert_allclose(face_color[6 + face], (0.1, 0.2, 0.3))
    np.testing.assert_allclose(face_color[12], (0, 0, 0))
    np.testing.assert_allclose(face_color[13], (0, 0, 0))
    # mixed 3- and 4-tuples make napari fall back to plain white for the whole layer
    assert len({len(color) for color in face_color}) == 1
    edge_color = kwargs["edge_color"]
    assert edge_color == ['#000000'] * 12 + ['#ff00ff'] * 2
    np.testing.assert_allclose(
        kwargs["edge_width"], [0] * 12 + [expected_wire_width] * 2
    )
    assert kwargs["features"]["refs"] == ["0"] * 6 + ["0 0"] * 6 + ["0", "0 0"]
    assert kwargs["features"]["labels"] == [""] * 12 + ["image-0", ""]
    # in the sources' physical unit, as the images under them are
    assert kwargs["units"] == "micrometer"


def test_update_napari_shapes_3d_faces_are_axis_aligned_and_wind_outward(
    bare_interface, monkeypatch
):
    """napari/napari#6860: a 3D face only fills when axis-orthogonal, so a rotated box's faces come
    from its axis-aligned bounding box - and each must wind outward, or it is backface-culled."""
    viewer = MagicMock()
    bare_interface.reg.sources = [SimpleNamespace(get_size=lambda: {"z": 2})]
    bare_interface.reg.positions = [{"z": 0}]
    unit_cube = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ], dtype=float)
    theta = np.pi / 6
    cosine, sine = np.cos(theta), np.sin(theta)
    rotation = np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])
    rotated_box = unit_cube @ rotation.T + np.array([10.0, 20.0, 30.0])
    bare_interface.reg.source_geometry.return_value = ([{}], ["props"])

    monkeypatch.setattr(
        interface_module.si_utils, "get_origin_from_sim", lambda _: {"z": 0}
    )
    monkeypatch.setattr(
        interface_module, "get_msim_image0", lambda msim: msim
    )
    monkeypatch.setattr(
        interface_module, "create_image_shapes", lambda *_, **__: [rotated_box]
    )
    monkeypatch.setattr(
        interface_module, "create_overlap_shapes", lambda *_, **__: ([], [])
    )

    shape_data = bare_interface._create_napari_shapes("registered")
    bare_interface._update_view_add_shapes(viewer, *shape_data, "boxes")

    assert viewer.add_shapes.call_count == 1
    args, kwargs = viewer.add_shapes.call_args
    shape_data_out = args[0]
    face_quads = [np.asarray(shape) for shape, shape_type in zip(shape_data_out, kwargs["shape_type"])
                  if shape_type == "polygon"]
    assert len(face_quads) == 6

    box_min, box_max = rotated_box.min(axis=0), rotated_box.max(axis=0)
    box_center = (box_min + box_max) / 2
    for quad in face_quads:
        normal = np.cross(quad[1] - quad[0], quad[2] - quad[0])
        nonzero_axes = np.sum(~np.isclose(normal, 0))
        assert nonzero_axes == 1, f"face normal {normal} is not axis-orthogonal"
        outward = quad.mean(axis=0) - box_center
        assert np.dot(normal, outward) >= 0, "face wound inward - would be backface-culled"

    # the fill's overall extent must still bound the true (rotated) box, not some
    # unrelated or degenerate region
    all_face_points = np.concatenate(face_quads)
    np.testing.assert_allclose(all_face_points.min(axis=0), box_min)
    np.testing.assert_allclose(all_face_points.max(axis=0), box_max)


def test_update_napari_shapes_labels_only_where_asked(
    bare_interface, monkeypatch
):
    """The overview shows the viewer's own shapes at a fraction of the size, where one label
    per shape is unreadable and covers the layout the overview is there to show - so it takes
    the same shapes untexted, and without the per-shape column only that text ever read."""
    bare_interface.reg.sources = [SimpleNamespace(get_size=lambda: {"y": 10, "x": 10})]
    bare_interface.reg.positions = [{"z": 0}]
    monkeypatch.setattr(
        interface_module.si_utils, "get_origin_from_sim", lambda _: {}
    )
    monkeypatch.setattr(
        interface_module, "get_msim_image0", lambda msim: msim
    )
    shapes = [np.zeros((4, 2))]

    viewer = MagicMock()
    bare_interface._update_view_add_shapes(
        viewer, shapes, ["0"], ["image-0"], [(1, 1, 1)], "boxes"
    )
    _, kwargs = viewer.add_shapes.call_args
    assert kwargs["shape_type"] == "polygon"
    assert kwargs["edge_width"] == 0.1
    assert kwargs["text"] == {"string": "{labels}", "size": 6, "color": '#ff00ff'}
    assert kwargs["features"]["labels"] == ["image-0"]

    overview = MagicMock()
    bare_interface._update_view_add_shapes(
        overview, shapes, ["0"], ["image-0"], [(1, 1, 1)], "boxes", show_labels=False
    )
    args, kwargs = overview.add_shapes.call_args
    assert kwargs["text"] is None
    assert "labels" not in kwargs["features"]
    assert kwargs["features"]["refs"] == ["0"]
    # the shapes themselves are unchanged - the same ones the viewer was given
    np.testing.assert_allclose(args[0], [shapes[0]])


def test_update_napari_features_dispatches_all_layer_types(
    bare_interface, monkeypatch
):
    viewer = MagicMock()
    viewer.layers.__len__.return_value = 1
    layers = [
        ("image", {"name": "image"}, "image"),
        ("points", {"name": "points"}, "points"),
        ("shapes", {"name": "shapes"}, "shapes"),
    ]
    monkeypatch.setattr(
        interface_module,
        "draw_keypoints_matches_napari",
        lambda *_, **__: layers,
    )

    bare_interface._napari_view_show_features(
        viewer, None, None, None, None, None, None, scale=[2, 3]
    )

    viewer.layers.clear.assert_called_once_with()
    scaled = {"scale": [2, 3], "units": interface_module.spatial_unit}
    viewer.add_image.assert_called_once_with("image", name="image", **scaled)
    viewer.add_points.assert_called_once_with("points", name="points", **scaled)
    viewer.add_shapes.assert_called_once_with("shapes", name="shapes", **scaled)


def test_add_napari_image_applies_color_and_affine_callback(
    bare_interface, monkeypatch
):
    viewer = MagicMock()
    layer = viewer.add_image.return_value
    data = object()
    monkeypatch.setattr(
        interface_module.si_utils,
        "get_spacing_from_sim",
        lambda *_args, **_kwargs: [2, 3],
    )
    monkeypatch.setattr(
        interface_module.si_utils,
        "get_origin_from_sim",
        lambda *_args, **_kwargs: [4, 5],
    )

    result = bare_interface._napari_view_add_image(
        viewer,
        data,
        "image",
        transform="affine",
        color="red",
        affine_event=True,
    )

    assert result is layer
    assert layer.colormap == "red"
    layer.events.affine.connect.assert_called_once_with(
        bare_interface.on_image_data_changed
    )


def test_on_image_data_changed_restarts_metrics_timer(bare_interface):
    bare_interface.pair_metrics_timer = MagicMock()

    bare_interface.on_image_data_changed(object())

    bare_interface.pair_metrics_timer.stop.assert_called_once_with()
    bare_interface.pair_metrics_timer.start.assert_called_once_with()


def test_pair_metrics_are_measured_off_the_qt_thread_one_at_a_time(bare_interface, monkeypatch):
    workers = []

    def create_worker(function, _start_thread, _connect):
        workers.append(SimpleNamespace(function=function, connect=_connect, start=MagicMock()))
        return workers[-1]

    monkeypatch.setattr(interface_module, 'QApplication', SimpleNamespace(instance=object))
    monkeypatch.setattr(interface_module, 'create_worker', create_worker)
    monkeypatch.setattr(interface_module, 'calc_msims_metrics', lambda *_, **__: {'pairs': {(0, 1): 'value'}})
    bare_interface.view_mode = ViewMode.PAIRS
    bare_interface.pair_indices = (3, 5)
    bare_interface.reg.register_msims = [f'msim-{index}' for index in range(6)]
    bare_interface.calc_mod_pair_transform = MagicMock(return_value='transform')
    bare_interface.metrics_methods = 'all'
    bare_interface.populate_metrics_table = MagicMock()
    bare_interface._pair_metrics_worker, bare_interface._pair_metrics_pending = None, False

    bare_interface.update_pair_metrics()
    bare_interface.update_pair_metrics()  # moved again while the first one measures

    assert len(workers) == 1 and workers[0].start.called
    workers[0].connect['returned'](workers[0].function())
    bare_interface.populate_metrics_table.assert_called_once_with({'pairs': {(3, 5): 'value'}})
    workers[0].connect['finished']()
    assert len(workers) == 2 and not bare_interface._pair_metrics_pending

    # a result for a pair no longer shown is dropped, and nothing is measured outside pair modify
    bare_interface.pair_indices = (1, 2)
    workers[1].connect['returned'](workers[1].function())
    workers[1].connect['finished']()
    assert bare_interface.populate_metrics_table.call_count == 1
    bare_interface.view_mode = ViewMode.OVERVIEW
    bare_interface.update_pair_metrics()
    assert len(workers) == 2


@pytest.fixture
def mocked_activity_contexts(monkeypatch):
    monkeypatch.setattr(
        interface_module, "NapariMVSProgress", lambda **_: nullcontext()
    )
    monkeypatch.setattr(
        interface_module, "NapariDaskProgress", lambda **_: nullcontext()
    )
    monkeypatch.setattr(
        Interface,
        "_operation_widgets",
        lambda _: nullcontext(),
    )
    monkeypatch.setattr(
        interface_module, "VisibleActivityDock", lambda _: nullcontext()
    )


def test_run_pair_registration_saves_the_pairs_with_their_metrics(
    bare_interface, monkeypatch, mocked_activity_contexts
):
    bare_interface.viewer = MagicMock()
    bare_interface.params = {"registration": {"method": "phase"}, "pre_processing": {}}
    bare_interface.metrics_methods = ["ncc"]
    bare_interface.get_all_widgets = MagicMock(return_value={})
    bare_interface.reg.register_msims = ["register-msim"]
    bare_interface.reg.register_msims_current.return_value = True
    bare_interface.reg.pairs_graph = object()
    results = {
        "pair_mappings": {(0, 1): "mapping"},
        "metrics": {
            "pairs": {
                (0, 1): {
                    interface_module.default_transform_key: {
                        interface_module.default_quality_key: 0.9
                    }
                }
            }
        },
    }
    bare_interface.reg.register_pairs.return_value = results

    actual = bare_interface.run_pair_registration()

    assert actual is results
    bare_interface.reg.register_pairs.assert_called_once_with(
        ["register-msim"],
        params={"method": "phase", "metrics": ["ncc"]},
        progress_factory=ANY,
    )
    bare_interface.reg.save_pair_results.assert_called_once_with({(0, 1): "mapping"}, metrics=results["metrics"])


@pytest.mark.parametrize("preprocessed", [True, False], ids=["pre-processing done", "pre-processing fails"])
def test_global_registration_after_an_open_pre_processes_its_pairs_msims_first(bare_interface, preprocessed):
    """An open leaves the pre-processed msims unbuilt: the pairs were registered on them, so they come first."""
    bare_interface.params = {"input_output": {}, "registration": {}}
    bare_interface.reg.pair_msims = None
    bare_interface.reg.register_msims = None

    def run_pre_processing(**_):
        bare_interface.reg.register_msims = ["pre-processed"]
        return preprocessed

    bare_interface.run_pre_processing = MagicMock(side_effect=run_pre_processing)
    bare_interface._operation_progress = MagicMock(side_effect=RuntimeError("registration started"))

    if preprocessed:
        with pytest.raises(RuntimeError, match="registration started"):
            bare_interface.run_global_registration.__wrapped__(bare_interface)
        assert bare_interface.reg.pair_msims == ["pre-processed"]
    else:
        assert bare_interface.run_global_registration.__wrapped__(bare_interface) is None
        assert bare_interface.reg.pair_msims is None
    bare_interface.run_pre_processing.assert_called_once()


def test_run_global_registration_persists_all_results(
    bare_interface, mocked_activity_contexts, monkeypatch
):
    # the sources here are stand-ins with no transforms to snapshot
    monkeypatch.setattr(interface_module, 'snapshot_msims_transform', lambda msims, key: None)
    bare_interface.viewer = MagicMock()
    bare_interface.params = {"registration": {"method": "phase"}}
    bare_interface.get_all_widgets = MagicMock(return_value={})
    bare_interface.reg.pair_msims = ["msim"]
    results = {
        "mappings": {"image-0": "mapping"},
        "metrics": {"summary": {}},
        "residual_errors": {(0, 1): 0.5},
    }
    bare_interface.reg.register_global.return_value = results

    actual = bare_interface.run_global_registration()

    assert actual is results
    _, global_kwargs = bare_interface.reg.register_global.call_args
    # the table's image metrics, as pair registration measures them
    assert global_kwargs["params"] == {"method": "phase", "metrics": bare_interface.metrics_methods}
    # register_global() reports its own stage boundaries: most of it is one blocking call, so
    # without them the bar would not move until dask work near the end
    assert global_kwargs["progress_factory"] is not None
    bare_interface.reg.save_mappings.assert_called_once_with(
        results["mappings"]
    )
    bare_interface.reg.save_mappings_csv.assert_called_once_with(
        results["mappings"]
    )
    bare_interface.reg.save_metrics.assert_called_once_with(
        results["metrics"]
    )
    bare_interface.reg.save_residuals.assert_called_once_with(results["residual_errors"])
    # the run crate describes the saved registration before any fusion rewrites it
    bare_interface.reg.write_ro_crates.assert_called_once_with([], bare_interface.params)


def _stub_preview_registration_deps(bare_interface, monkeypatch, label1="image-0", label2="image-1"):
    bare_interface.viewer = MagicMock()
    bare_interface.param_widgets = {
        "registration.reg_preview_image1": SimpleNamespace(get_value=lambda: label1),
        "registration.reg_preview_image2": SimpleNamespace(get_value=lambda: label2),
    }
    bare_interface.reg.file_labels = ["image-0", "image-1", "image-2"]
    bare_interface.reg.register_msims = ["msim-0", "msim-1", "msim-2"]
    bare_interface.metrics_methods = []
    bare_interface._preview_overlap_cache = None
    overlap1 = SimpleNamespace(compute=lambda: "overlap1-computed")
    overlap2 = SimpleNamespace(compute=lambda: "overlap2-computed")
    bare_interface.reg.select_pair_overlap.return_value = (overlap1, overlap2, "pixel-space")
    bare_interface.reg.register_overlap.return_value = ("transform", 0.5, {"fixed_points": []})
    monkeypatch.setattr(interface_module, "calc_msims_metrics", lambda *a, **k: {"metrics": True})
    bare_interface.params = {"registration": {"method": "orb"}, "pre_processing": {}}
    bare_interface.reg.preprocess_settings = MVSRegistration.preprocess_settings
    bare_interface.reg.register_msims_current.return_value = True
    bare_interface.reg.preprocess_sources.return_value = ["pair-msim-0", "pair-msim-1"]
    bare_interface.run_pre_processing = MagicMock(return_value=True)


@pytest.mark.parametrize(("change", "selections"),
                         [("method", 1), ("pair", 2), ("pre_processing", 2), ("overlap_margin", 2)])
def test_run_preview_registration_reuses_the_overlap_until_its_data_or_pair_changes(
    bare_interface, monkeypatch, mocked_activity_contexts, change, selections
):
    """The overlap crop depends only on the pre-processing settings, the selected pair and the overlap margin,
    never on the registration method."""
    _stub_preview_registration_deps(bare_interface, monkeypatch)
    assert bare_interface.run_preview_registration() is not None

    if change == "method":
        bare_interface.params["registration"] = {"method": "sift"}
    elif change == "overlap_margin":
        bare_interface.params["registration"] = {"method": "orb", "overlap_margin": 0.1}
    elif change == "pair":
        bare_interface.param_widgets["registration.reg_preview_image2"] = SimpleNamespace(get_value=lambda: "image-2")
    else:
        bare_interface.params["pre_processing"] = {"scale": "2"}
    assert bare_interface.run_preview_registration() is not None

    assert bare_interface.reg.select_pair_overlap.call_count == selections
    assert bare_interface.reg.register_overlap.call_count == 2


@pytest.mark.parametrize(("current", "pair_msims"), [
    (True, ("msim-0", "msim-1")),
    (False, ("pair-msim-0", "pair-msim-1")),
], ids=["pre-processed", "pair-alone"])
def test_run_preview_registration_pre_processes_only_its_pair(
    bare_interface, monkeypatch, mocked_activity_contexts, current, pair_msims
):
    _stub_preview_registration_deps(bare_interface, monkeypatch)
    bare_interface.params["pre_processing"] = {"scale": "2"}
    bare_interface.reg.register_msims_current.return_value = current

    assert bare_interface.run_preview_registration() is not None

    bare_interface.run_pre_processing.assert_not_called()
    if current:
        bare_interface.reg.preprocess_sources.assert_not_called()
    else:
        bare_interface.reg.preprocess_sources.assert_called_once_with((0, 1), {"scale": "2"})
    assert bare_interface.reg.select_pair_overlap.call_args.args[:2] == pair_msims


@pytest.mark.parametrize("overlaps", [True, False], ids=["failure", "no-overlap"])
def test_a_failed_preview_registration_returns_none(bare_interface, monkeypatch, mocked_activity_contexts, overlaps):
    """None lets preview_registration() bail out; two images that do not overlap are a warning
    naming them rather than a failure."""
    from muvis_align.image.util import NoOverlapError

    _stub_preview_registration_deps(bare_interface, monkeypatch)
    bare_interface.reg.select_pair_overlap.side_effect = (
        ValueError("boom") if overlaps else NoOverlapError("the images do not overlap"))
    report_failure = MagicMock()
    monkeypatch.setattr("muvis_align.ui._utils.report_failure", report_failure)

    with patch.object(interface_module, "show_warning") as show_warning:
        assert bare_interface.run_preview_registration() is None

    assert report_failure.called is overlaps
    if overlaps:
        show_warning.assert_not_called()
    else:
        show_warning.assert_called_once_with("image-0 and image-1 do not overlap: choose two images that do")


@pytest.mark.parametrize(
    ("global_registered", "pairs_registered", "reply", "runs", "prefix"),
    [
        (True, False, "Yes", True, "Global registration was already performed. "),
        (True, False, "No", False, "Global registration was already performed. "),
        (False, True, "Yes", True, "Pair registration was already performed. "),
        (False, False, "Yes", True, ""),
        (False, False, "No", False, ""),
    ],
)
def test_pair_registration_confirmation_paths(
    bare_interface,
    monkeypatch,
    mocked_activity_contexts,
    global_registered,
    pairs_registered,
    reply,
    runs,
    prefix,
):
    """Pair registration is offered whatever has run before: an earlier global (or pair)
    registration only prepends a note to the confirmation, it no longer blocks the operation."""
    bare_interface.viewer = MagicMock()
    bare_interface.reg.is_global_registered.return_value = global_registered
    bare_interface.reg.is_pairs_registered.return_value = pairs_registered
    bare_interface.reg.source_transform_key = "source_metadata"
    bare_interface.run_pair_registration = MagicMock()
    bare_interface.update_registered = MagicMock()
    messages = []

    def question(_parent, _title, message, *_):
        messages.append(message)
        return getattr(interface_module.QMessageBox, reply)

    monkeypatch.setattr(interface_module.QMessageBox, "question", question)

    bare_interface.pair_registration()

    assert messages == [prefix + "Run pair registration?"]
    assert bare_interface.run_pair_registration.called is runs
    assert bare_interface.update_registered.called is runs


def test_registration_process_merge_goes_to_fusion_without_registering(
    bare_interface, monkeypatch
):
    """merge fuses at the source positions, so there is nothing to register or ask here."""
    bare_interface.params = {"registration": {"operation": "merge"}}
    bare_interface.run_pair_registration = MagicMock()
    bare_interface.run_global_registration = MagicMock()
    bare_interface.select_tab = MagicMock()
    question = MagicMock()
    monkeypatch.setattr(interface_module.QMessageBox, "question", question)

    bare_interface.registration_process()

    assert not question.called
    assert not bare_interface.run_pair_registration.called
    assert not bare_interface.run_global_registration.called
    bare_interface.select_tab.assert_called_once_with(4)


def test_run_fusion_fuses_by_best_transform_key(bare_interface, monkeypatch, tmp_path):
    """A merge never writes a 'registered' transform, so fusion must not assume one."""
    bare_interface.reg.output = str(tmp_path) + "/"
    (tmp_path / ("merged" + interface_module.zarr_extension)).mkdir()
    bare_interface.params_path = str(tmp_path / "project.yml")
    bare_interface.params = {
        "registration": {"operation": "merge"},
        "fusion": {"method": "average", "spacing": "mean",
                   "block_size": "", "ome_version": "0.5"},
        "input_output": {"registration_dimension": "space"},
    }
    bare_interface.reg.reg_transform_key = "registered"
    bare_interface.get_best_transform_key = MagicMock(
        return_value="source_metadata"
    )
    bare_interface.reg.fuse.return_value = ("fused", True)
    bare_interface.reg.save_fused.side_effect = lambda filename, fused, is_saved, **_: fused
    bare_interface._run_off_thread = lambda func, factory: func(MagicMock())
    monkeypatch.setattr(
        interface_module, "NapariMVSProgress", lambda **_: nullcontext()
    )
    bare_interface._operation_progress = lambda *a, **k: nullcontext(MagicMock())

    assert bare_interface.run_fusion() == "fused"

    _, fuse_kwargs = bare_interface.reg.fuse.call_args
    assert fuse_kwargs["transform_key"] == "source_metadata"
    # what fuse() wrote is handed on as written
    assert bare_interface.reg.save_fused.call_args.args == ("merged", "fused", True)
    bare_interface.reg.write_ro_crates.assert_called_once_with(
        ["merged" + interface_module.zarr_extension], bare_interface.params)


@pytest.mark.parametrize(
    ("pairs_registered", "reply", "run_pair", "run_global"),
    [
        (False, "No", False, False),
        (False, "Yes", True, True),
        (True, "Yes", False, True),
    ],
)
def test_registration_process_confirmation_and_prerequisites(
    bare_interface,
    monkeypatch,
    mocked_activity_contexts,
    pairs_registered,
    reply,
    run_pair,
    run_global,
):
    bare_interface.viewer = MagicMock()
    bare_interface.params = {"registration": {"operation": "register"}}
    bare_interface.reg.is_global_registered.return_value = False
    bare_interface.reg.is_pairs_registered.return_value = pairs_registered
    bare_interface.reg.msims = ["sim"]
    bare_interface.reg.reg_transform_key = "registered"
    bare_interface.view_msims = ["preview"]
    bare_interface.run_pair_registration = MagicMock()
    bare_interface.run_global_registration = MagicMock()
    bare_interface.enable_tabs = MagicMock()
    bare_interface.update_registered = MagicMock()
    copy = MagicMock()
    monkeypatch.setattr(interface_module, "copy_transforms_to_msims", copy)
    monkeypatch.setattr(
        interface_module.QMessageBox,
        "question",
        lambda *_: getattr(interface_module.QMessageBox, reply),
    )

    bare_interface.registration_process()

    assert bare_interface.run_pair_registration.called is run_pair
    assert bare_interface.run_global_registration.called is run_global
    if run_global:
        bare_interface.run_global_registration.assert_called_once_with()
        if run_pair:
            bare_interface.run_pair_registration.assert_called_once_with()
        # the view comes from source geometry and the mappings: no view msims built or given the new transforms
        assert not copy.called
        _, refresh_kwargs = bare_interface.update_registered.call_args
        assert refresh_kwargs['view_transform_key'] == "registered"


@pytest.mark.parametrize(
    ("block_size", "expected", "reply"),
    [("1024", 1024, "Yes"), ("512, 1024", [512, 1024], "Yes"), ("1024", None, "No")],
)
def test_fusion_process_parses_block_size_and_updates_state(
    bare_interface,
    monkeypatch,
    mocked_activity_contexts,
    block_size,
    expected,
    reply,
):
    bare_interface.viewer = MagicMock()
    bare_interface.params = {
        "registration": {"operation": "register"},
        "input_output": {"registration_dimension": "all"},
        "fusion": {
            "method": "average",
            "spacing": "mean",
            "block_size": block_size,
            "ome_version": "0.5",
        },
    }
    bare_interface.reg.is_fused.return_value = False
    bare_interface.reg.fuse.return_value = ("fused", None)
    bare_interface.reg.save_fused.side_effect = lambda filename, fused, is_saved, **_: fused
    bare_interface.get_all_widgets = MagicMock(return_value={})
    bare_interface._show_view_image = MagicMock()
    bare_interface._refresh_view_shapes = MagicMock()
    bare_interface.reg.estimate_fusion_size.return_value = {
        "levels": [{"spacing": 0.01, "bytes": 1500}, {"spacing": 0.02, "bytes": 500}], "bytes": 2000, "native": True}
    messages = []

    def question(_parent, _title, message, *_):
        messages.append(message)
        return getattr(interface_module.QMessageBox, reply)

    monkeypatch.setattr(interface_module.QMessageBox, "question", question)

    bare_interface.fusion_process()

    # the question carries the estimate, made for the fusion about to run
    assert messages[0].endswith("Estimated output: 2.0 KB")
    if reply == "No":
        assert not bare_interface.reg.fuse.called
        assert not bare_interface._show_view_image.called
        return
    assert bare_interface.reg.estimate_fusion_size.call_args.kwargs["block_size"] == expected
    assert bare_interface.reg.fuse.call_args.kwargs["block_size"] == expected
    assert (
        bare_interface.reg.fuse.call_args.kwargs["output_filename"]
        == "registered"
    )
    bare_interface._show_view_image.assert_called_once_with(
        bare_interface.viewer, "fused", "Fused"
    )
    # registration may have run straight into the fusion: the shapes follow its geometry
    bare_interface._refresh_view_shapes.assert_called_once_with(bare_interface.get_best_transform_key(),
                                                                progress_factory=ANY)
    assert bare_interface.reg.state is RegState.FUSED
    assert bare_interface.view_mode is ViewMode.FUSED


@pytest.mark.parametrize(
    ("operation", "method", "pairs_registered", "global_registered", "prefix", "run_pair", "run_global"),
    [
        ("register", "average", False, False, "Registration not performed yet. ", True, True),
        ("register", "average", True, False, "Global registration not performed yet. ", False, True),
        ("register", "average", True, True, "", False, False),
        ("register", "compose", True, True, "", False, False),
        ("merge", "average", False, False, "", False, False),
    ],
)
def test_fusion_process_runs_missing_registration_first(
    bare_interface, monkeypatch, mocked_activity_contexts,
    operation, method, pairs_registered, global_registered, prefix, run_pair, run_global,
):
    bare_interface.viewer = MagicMock()
    bare_interface.params = {"registration": {"operation": operation}, "fusion": {"method": method},
                             "input_output": {"registration_dimension": None}}
    bare_interface.reg.is_channel_overlay.return_value = False
    bare_interface.reg.is_fused.return_value = False
    bare_interface.reg.is_pairs_registered.return_value = pairs_registered
    bare_interface.reg.is_global_registered.return_value = global_registered
    bare_interface._fusion_size_text = MagicMock(return_value="")
    bare_interface._show_view_image = MagicMock()
    bare_interface._refresh_view_shapes = MagicMock()
    calls = []
    bare_interface.run_pair_registration = MagicMock(side_effect=lambda: calls.append("pair") or {"pairs": 1})
    bare_interface.run_global_registration = MagicMock(side_effect=lambda: calls.append("global") or {"global": 1})
    # compose returns its sources, shown as read back from the file
    fused = ["source0", "source1"] if method == "compose" else "fused"
    bare_interface.run_fusion = MagicMock(side_effect=lambda: calls.append("fusion") or fused)
    bare_interface.reg.output = "output/"
    read = MagicMock(return_value=["read0", "read1"])
    monkeypatch.setattr(interface_module, "read_composed_msims", read)
    monkeypatch.setattr(interface_module, "read_ome_zarr_scene", MagicMock(return_value="scene"))
    messages = []

    def question(_parent, _title, message, *_):
        messages.append(message)
        return interface_module.QMessageBox.Yes

    monkeypatch.setattr(interface_module.QMessageBox, "question", question)
    monkeypatch.setattr(interface_module.QMessageBox, "information", MagicMock())

    bare_interface.fusion_process()

    assert messages[0].startswith(prefix)
    assert ("composed data" if method == "compose" else "fused data") in messages[0]
    shown = bare_interface._show_view_image.call_args.args[1]
    assert shown == (["read0", "read1"] if method == "compose" else "fused")
    if method == "compose":
        assert read.call_args.args[0] == "output/registered.ome.zarr"
    assert calls == ["pair"] * run_pair + ["global"] * run_global + ["fusion"]


def test_fusion_process_stops_when_registration_fails(bare_interface, monkeypatch):
    bare_interface.params = {"registration": {"operation": "register"}, "fusion": {"method": "average"},
                             "input_output": {"registration_dimension": None}}
    bare_interface.reg.is_fused.return_value = False
    bare_interface.reg.is_pairs_registered.return_value = False
    bare_interface.reg.is_global_registered.return_value = False
    bare_interface._fusion_size_text = MagicMock(return_value="")
    bare_interface.run_pair_registration = MagicMock(return_value=None)
    bare_interface.run_global_registration = MagicMock()
    bare_interface.run_fusion = MagicMock()
    monkeypatch.setattr(interface_module.QMessageBox, "question",
                        lambda *_: interface_module.QMessageBox.Yes)

    bare_interface.fusion_process()

    assert not bare_interface.run_global_registration.called
    assert not bare_interface.run_fusion.called


@pytest.mark.parametrize(
    ("operation", "global_registered", "enabled"),
    [("register", False, False), ("register", True, True), ("merge", False, True)],
)
def test_fusion_preview_enabled_only_with_something_to_fuse(
    bare_interface, operation, global_registered, enabled
):
    """Unregistered, only a merge has positions worth previewing a fusion at."""
    bare_interface.params = {"registration": {"operation": "register"}}
    bare_interface.write_params = MagicMock()
    bare_interface.reg.is_global_registered.return_value = global_registered
    preview = SimpleNamespace(param_name="fusion.preview_fusion", widget=SimpleNamespace(enabled=None))
    bare_interface.param_widgets = {"fusion.preview_fusion": preview}

    bare_interface.change_param("registration.operation", operation)

    assert preview.widget.enabled is enabled


@pytest.mark.parametrize(
    ("method", "enabled_params"),
    [
        ("phase_correlation", set()),
        ("elastix", set()),
        ("cpd", {"normalisation", "gaussian_sigma", "max_keypoints"}),
        ("sift", set(interface_module.registration_method_params)),
        ("orb", set(interface_module.registration_method_params)),
    ],
)
def test_method_params_enabled_only_for_the_methods_reading_them(bare_interface, method, enabled_params):
    bare_interface.params = {"registration": {}}
    bare_interface.write_params = MagicMock()
    bare_interface.param_widgets = {
        f"registration.{param_name}": SimpleNamespace(param_name=f"registration.{param_name}",
                                                      widget=SimpleNamespace(enabled=None))
        for param_name in interface_module.registration_method_params
    }
    bare_interface.param_widgets["registration.method"] = SimpleNamespace(param_name="registration.method",
                                                                          get_value=lambda: method)

    bare_interface.change_param("registration.method", method)

    assert {param_name for param_name in interface_module.registration_method_params
            if bare_interface.param_widgets[f"registration.{param_name}"].widget.enabled} == enabled_params


@pytest.mark.parametrize(
    ("pairs_registered", "selected"), [(False, None), (True, 3)],
)
def test_show_loaded_project_opens_every_tab(bare_interface, pairs_registered, selected):
    """Every step is reachable once the sources are read: a later one runs what it needs first."""
    bare_interface.reg.is_fused.return_value = False
    bare_interface.reg.is_global_registered.return_value = False
    bare_interface.reg.is_pairs_registered.return_value = pairs_registered
    bare_interface.update_views = MagicMock()
    bare_interface.update_registered = MagicMock()
    bare_interface.enable_tabs = MagicMock()
    bare_interface.select_tab = MagicMock()

    bare_interface._show_loaded_project()

    bare_interface.enable_tabs.assert_called_once_with(True, 4)
    if selected is None:
        assert not bare_interface.select_tab.called
    else:
        bare_interface.select_tab.assert_called_once_with(selected)


@pytest.mark.parametrize("fused_path", ["output/registered.ome.zarr", None], ids=["current", "older than registration"])
def test_a_fused_project_opens_its_export_unless_registered_since(bare_interface, fused_path, mocked_activity_contexts):
    """The export is read as it was written; only one older than the saved registration is previewed again.
    The saved metrics fill the tables either way, as the fused view skips update_registered()."""
    bare_interface.viewer = MagicMock()
    bare_interface.params = {"registration": {"operation": "register"}}
    bare_interface.reg.is_fused.return_value = True
    bare_interface.populate_registered_tables = MagicMock()
    bare_interface.reg.current_fused_output.return_value = fused_path
    bare_interface._copy_transforms_to_view_msims = MagicMock()
    bare_interface._show_fused_output = MagicMock()
    bare_interface.preview_fusion = MagicMock()
    bare_interface.enable_tabs = MagicMock()
    bare_interface.select_tab = MagicMock()

    bare_interface._show_loaded_project()

    bare_interface.reg.current_fused_output.assert_called_once_with("registered")
    assert bare_interface._show_fused_output.called is (fused_path is not None)
    assert bare_interface.preview_fusion.called is (fused_path is None)
    bare_interface.select_tab.assert_called_once_with(4)
    bare_interface.populate_registered_tables.assert_called_once_with()


def test_the_fused_output_is_read_and_shown_as_after_an_export(bare_interface, monkeypatch):
    bare_interface.viewer = MagicMock()
    bare_interface.get_best_transform_key = MagicMock(return_value="registered")
    bare_interface._show_view_image = MagicMock()
    bare_interface._refresh_view_shapes = MagicMock()
    read = MagicMock(return_value="fused-msim")
    monkeypatch.setattr(interface_module.ngff_utils, "read_msim_from_ome_zarr", read)

    bare_interface._show_fused_output("output/registered.ome.zarr")

    read.assert_called_once_with("output/registered.ome.zarr", transform_key="registered", array_backend="dask")
    bare_interface._show_view_image.assert_called_once_with(bare_interface.viewer, "fused-msim", "Fused")
    assert bare_interface.view_mode == interface_module.ViewMode.FUSED
    bare_interface._refresh_view_shapes.assert_called_once_with("registered", progress_factory=None)


def test_a_composed_output_is_shown_as_its_sources_at_full_resolution(tmp_path):
    """Each source read back from the scene with every level written, its finest the source's own pixels."""
    from multiview_stitcher import msi_utils
    from muvis_align.image.util import get_msim_image0
    reg = prepared_registration([(DATA_DIR / name).as_posix() for name in ZARR_FILES[:2]], tmp_path,
                                preprocess=False)
    transform_key = reg.source_transform_key
    reg.fuse(reg.msims, fusion_method='compose', transform_key=transform_key, output_filename='composed',
             ome_version='0.6')
    interface = Interface.__new__(Interface)
    interface.reg = reg
    interface.viewer = MagicMock()
    interface.get_best_transform_key = lambda: transform_key
    interface._timing_verbose = lambda: False
    interface._show_view_image = MagicMock()
    interface._refresh_view_shapes = MagicMock()

    interface._show_fused_output(str(tmp_path / 'composed.ome.zarr'))

    shown = interface._show_view_image.call_args.args[1]
    assert len(shown) == len(reg.msims)
    for read, msim in zip(shown, reg.msims):
        assert len(msi_utils.get_sorted_scale_keys(read)) >= len(msi_utils.get_sorted_scale_keys(msim))
        assert np.array_equal(np.asarray(get_msim_image0(read).data), np.asarray(get_msim_image0(msim).data))


def test_build_view_msims_downscales_large_single_resolution_source():
    """A single-resolution source (no native pyramid to pick a coarser level from) larger than
    1000px on its largest spatial dimension must be downscaled by one constant factor so that
    dimension becomes ~1000px; a source already at or under 1000px is left untouched."""
    from multiview_stitcher import spatial_image_utils as si_utils
    from muvis_align.image.util import get_msim_image0, wrap_sims_as_msims

    def make_source_and_msim(size):
        sim = si_utils.get_sim_from_array(
            np.zeros((size, size), dtype=np.uint8),
            dims=['y', 'x'],
            scale={'y': 1, 'x': 1},
            translation={'y': 0, 'x': 0},
            transform_key='source_metadata',
        )
        msim = wrap_sims_as_msims([sim])[0]
        source = SimpleNamespace(
            shapes=[(size, size)],
            scale_factors=[{'y': 1.0, 'x': 1.0}],
            get_pixel_size=lambda: {'y': 1.0, 'x': 1.0},
        )
        return source, msim

    large_source, large_msim = make_source_and_msim(2000)
    small_source, small_msim = make_source_and_msim(500)

    interface = Interface.__new__(Interface)
    interface.reg = SimpleNamespace(
        sources=[large_source, small_source],
        msims=[large_msim, small_msim],
        source_transform_key='source_metadata',
    )

    view_msims = interface._build_view_msims()

    large_image0 = get_msim_image0(view_msims[0])
    assert large_image0.sizes['x'] == 1000
    assert large_image0.sizes['y'] == 1000

    small_image0 = get_msim_image0(view_msims[1])
    assert small_image0.sizes['x'] == 500
    assert small_image0.sizes['y'] == 500


def test_the_preprocessed_preview_is_3d_without_building_or_changing_the_msims(tmp_path):
    """fuse() promotes 2D msims at several z positions to 3D itself, so the chunk size it is handed
    must already have z. The preview must neither build the full-resolution msims nor write into
    reg.register_msims, which the steps in between hand on as they are when they change nothing."""
    from multiview_stitcher import msi_utils
    from muvis_align.MVSRegistration import MVSRegistration

    source_metadata = {
        'position': {'z': 'fn[-2]', 'y': 0.0, 'x': 'fn[-2]*30'},
        'scale': {'z': '1', 'y': '0.032', 'x': '0.032'},
    }
    reg = MVSRegistration()
    reg.init(
        operation='register',
        input_path=[(DATA_DIR / name).as_posix() for name in TIFF_FILES[:2]],
        output_path=tmp_path.as_posix() + '/',
        source_metadata=source_metadata,
    )
    reg.init_data(source_metadata=source_metadata)
    assert len(set(position.get('z') for position in reg.positions)) > 1
    reg.preprocess(reg.msims, scale=None, flatfield_quantiles='', normalisation='none')
    assert 'z' not in reg.register_msims[0]['scale0'].ds['image'].dims
    # deferred, as in a real run: pre-processing works off msims built for its own scale
    reg._msims = None

    def stored_transforms():
        return [np.asarray(msi_utils.get_transform_from_msim(msim, reg.source_transform_key))
                for msim in reg.register_msims]

    before = stored_transforms()
    interface = Interface.__new__(Interface)
    interface.reg = reg
    interface.params = {'input_output': {'registration_dimension': 'space'}}
    interface.extra_metadata = {}

    fused_msim = interface._create_napari_data(reg.source_transform_key, show_preprocessed=True)

    assert fused_msim['scale0'].ds['image'].sizes['z'] == 2
    assert reg._msims is None
    for original, current in zip(before, stored_transforms()):
        np.testing.assert_array_equal(original, current)


@pytest.mark.parametrize(('limits', 'cheap', 'expected'), [
    ([[1, 2], [3, 4]], True, [[1, 2], [3, 4]]),
    (None, False, [[5.0, 6.0], [9.0, 10.0]]),
    (None, True, [[0, 65535], [0, 65535]]),
], ids=['overview-own', 'computed', 'cheap'])
def test_each_channel_layer_gets_its_own_contrast_limits(bare_interface, limits, cheap, expected):
    from multiview_stitcher import spatial_image_utils as si_utils
    from muvis_align.image.util import wrap_sims_as_msims

    data = np.stack([np.full((1, 4, 4), 5, dtype=np.uint16), np.full((1, 4, 4), 9, dtype=np.uint16)])
    msim = wrap_sims_as_msims([si_utils.get_sim_from_array(data, dims=['c', 'z', 'y', 'x'])])[0]
    if limits is not None:
        msim.attrs['contrast_limits'] = limits
    bare_interface.extra_metadata = {'channels': [{'label': 'a'}, {'label': 'b'}]}
    viewer = MagicMock()

    bare_interface._napari_view_add_fused_data(viewer, msim, 'data', cheap=cheap)

    assert viewer.add_image.call_args.kwargs['contrast_limits'] == expected


def test_each_composed_source_is_a_layer_placed_by_its_registered_transform(bare_interface):
    from types import SimpleNamespace
    from multiview_stitcher import msi_utils, param_utils
    from tests.data_builders import make_msim

    msims = [make_msim(np.zeros((4, 4), dtype=np.uint16)) for _ in range(2)]
    shifts = [(0.0, 0.0), (1.5, -2.0)]
    for msim, shift in zip(msims, shifts):
        source = msi_utils.get_transform_from_msim(msim, 'source_metadata')
        msi_utils.set_affine_transform(msim, source.copy(data=np.asarray(param_utils.affine_from_translation(shift))),
                                       transform_key='registered')
    bare_interface.extra_metadata = {'channels': [{'label': 'grey', 'color': None}]}
    bare_interface.reg = SimpleNamespace(file_labels=['a', 'b'])
    bare_interface.get_best_transform_key = lambda: 'registered'
    viewer = MagicMock()

    bare_interface._napari_view_add_fused_data(viewer, msims, 'data', cheap=True)

    calls = viewer.add_image.call_args_list
    assert [call.kwargs['name'] for call in calls] == ['a', 'b']
    assert all(call.kwargs['colormap'] == (1, 1, 1, 1) for call in calls)
    for call, shift in zip(calls, shifts):
        assert np.array_equal(call.kwargs['affine'], np.asarray(param_utils.affine_from_translation(shift)))


def test_preview_data_layer_is_real_multiscale_pyramid(make_napari_viewer, tmp_path):
    """The preview's data layer (_create_napari_data -> _napari_view_add_fused_data) is a genuine
    napari multiscale layer from msims end to end, as the fused export's is."""
    from multiview_stitcher import msi_utils

    reg = prepared_registration([(DATA_DIR / name).as_posix() for name in ZARR_FILES[:2]], tmp_path,
                                preprocess=False)

    interface = Interface.__new__(Interface)
    interface.reg = reg
    interface.params = {'input_output': {'registration_dimension': 'all'}}
    interface.extra_metadata = {}
    interface.view_msims = interface._build_view_msims()

    fused_msim = interface._create_napari_data(reg.source_transform_key, fusion_method='')
    n_levels = len(msi_utils.get_sorted_scale_keys(fused_msim))
    assert n_levels > 1  # sanity check: fusion produced a real multiscale pyramid, not one level

    viewer = make_napari_viewer()
    interface._napari_view_add_fused_data(viewer, fused_msim, 'data')

    assert len(viewer.layers) == 1
    layer = viewer.layers[0]
    assert layer.multiscale is True
    assert len(layer.data) == n_levels
    for level_data, next_level_data in zip(layer.data, layer.data[1:]):
        assert next_level_data.shape[-1] <= level_data.shape[-1]
        assert next_level_data.shape[-2] <= level_data.shape[-2]


def test_build_view_msims_keeps_native_pyramids():
    """A source with a native pyramid is shown as it is."""
    interface = Interface.__new__(Interface)
    interface.reg = MagicMock()
    interface.reg.sources = [SimpleNamespace(shapes=[0, 1]), SimpleNamespace(shapes=[0, 1])]
    interface.reg.msims = ['msim-0', 'msim-1']

    assert interface._build_view_msims() == ['msim-0', 'msim-1']


def test_pre_processing_after_registration_views_without_the_registration(bare_interface):
    """The pre-processed msims have no registered transform, so the registration is undone
    before the view picks its transform key, not after."""
    bare_interface.viewer = MagicMock()
    bare_interface.run_pre_processing = MagicMock(return_value=True)
    bare_interface.enable_tabs = MagicMock()
    bare_interface.enable_modify_pair_registration = MagicMock()
    bare_interface.select_tab = MagicMock()
    bare_interface.reg.state = RegState.PAIRS_REG
    bare_interface.reg.is_pairs_registered.side_effect = (
        lambda: bare_interface.reg.state.value >= RegState.PAIRS_REG.value)
    states_viewed = []
    bare_interface.update_views = MagicMock(
        side_effect=lambda **kwargs: states_viewed.append(bare_interface.reg.state))

    bare_interface.pre_processing_process()

    assert states_viewed == [RegState.SIMS_INIT]


def test_run_off_thread_runs_the_work_elsewhere_and_keeps_qt_free(make_napari_viewer):
    """The heavy calls must not run on the Qt thread: that is what froze the window for as long
    as a registration or fusion took. _run_off_thread() runs them on a worker while a nested
    event loop keeps Qt going, and hands back what they returned."""
    import threading

    viewer = make_napari_viewer()
    interface = Interface.__new__(Interface)
    interface.viewer = viewer
    interface.enable_plugin_widget = None

    ticks = []
    timer = interface_module.QTimer()
    timer.setInterval(5)
    timer.timeout.connect(lambda: ticks.append(1))

    qt_thread = threading.current_thread().ident
    work_thread = {}

    def work(worker_factory):
        work_thread['ident'] = threading.current_thread().ident
        with worker_factory(total=4) as pbar:
            for _ in range(4):
                pbar.update(1)
                time.sleep(0.02)
        return 'result'

    with interface._operation_progress('Work') as factory:
        timer.start()
        result = interface._run_off_thread(work, factory)
        timer.stop()

    assert result == 'result'
    assert work_thread['ident'] != qt_thread
    # the event loop kept running while the work did - a frozen window ticks not at all
    assert ticks


def test_run_off_thread_returns_work_done_before_the_loop_starts(make_napari_viewer):
    """Instant work can finish before the nested loop runs, which hung the Qt thread on macOS: repeated to meet it."""
    viewer = make_napari_viewer()
    interface = Interface.__new__(Interface)
    interface.viewer = viewer
    interface.enable_plugin_widget = None

    with interface._operation_progress('Work') as factory:
        results = [interface._run_off_thread(lambda _, index=index: index, factory) for index in range(20)]

    assert results == list(range(20))


def test_run_off_thread_propagates_failures_to_the_caller(make_napari_viewer):
    """A failure on the worker must surface where the call was made (and so reach
    @catch_run_errors), not be re-raised inside the Qt event loop where nothing catches it."""
    viewer = make_napari_viewer()
    interface = Interface.__new__(Interface)
    interface.viewer = viewer
    interface.enable_plugin_widget = None

    def work(_):
        raise ValueError('boom')

    with interface._operation_progress('Work') as factory:
        with pytest.raises(ValueError, match='boom'):
            interface._run_off_thread(work, factory)


def test_run_off_thread_runs_inline_without_a_qt_application(bare_interface, monkeypatch):
    """Headless (tests, any non-GUI caller): there is no event loop to keep alive, so the work
    simply runs here rather than going near a worker."""
    monkeypatch.setattr(interface_module.QApplication, 'instance', staticmethod(lambda: None))

    assert bare_interface._run_off_thread(lambda factory: (factory, 'ran'), 'the-factory') == (
        'the-factory', 'ran')


def _registered_view_interface(bare_interface, lazy_overview):
    bare_interface.viewer = MagicMock()
    bare_interface.overview = MagicMock()
    bare_interface.reg.sources = [SimpleNamespace(get_size=lambda: {"y": 10, "x": 10})]
    bare_interface.reg.positions = [{"z": 0}]
    bare_interface.reg.fileset_label = "sample"
    bare_interface._create_napari_shapes = MagicMock(return_value=([], [], [], []))
    bare_interface._create_lazy_overview = MagicMock(return_value=lazy_overview)
    bare_interface._create_napari_data = MagicMock(return_value="overview")
    bare_interface._clear_napari_view = MagicMock()
    bare_interface._update_view_add_shapes = MagicMock()
    bare_interface._napari_view_add_fused_data = MagicMock()


def test_update_views_draws_the_registered_sections_lazily(bare_interface):
    """After registration the main view reads each section when viewed, as before it, rather than pasting every source."""
    _registered_view_interface(bare_interface, lazy_overview="lazy")

    bare_interface.update_views(transform_key="registered")

    assert bare_interface._create_lazy_overview.call_args.args == ("registered",)
    bare_interface._create_napari_data.assert_not_called()
    assert bare_interface._napari_view_add_fused_data.call_args.args[1] == "lazy"


@pytest.mark.parametrize('running, reply, expect_process, expect_cancel', [
    (False, None, True, False),
    (True, QMessageBox.Yes, False, True),
    (True, QMessageBox.No, False, False),
])
def test_process_button_runs_or_after_confirmation_cancels(bare_interface, monkeypatch, running, reply,
                                                             expect_process, expect_cancel):
    """While an operation runs the Process button reads Cancel: it asks first, and cancels only on yes."""
    process = MagicMock()
    cancelled = MagicMock()
    monkeypatch.setattr(interface_module, 'request_cancel', cancelled)
    monkeypatch.setattr(interface_module.QMessageBox, 'question', MagicMock(return_value=reply))
    bare_interface._running_operation = SimpleNamespace(desc='Pair registration') if running else None

    bare_interface.process_or_cancel(process)

    assert process.called == expect_process
    assert cancelled.called == expect_cancel


def test_a_process_failure_is_logged_and_reported(bare_interface, monkeypatch, caplog):
    """A failure outside the run_*() steps (e.g. refreshing the view after registration) still reaches the log."""
    reported = MagicMock()
    monkeypatch.setattr(interface_module, 'report_failure', reported)
    bare_interface._running_operation = None
    process = MagicMock(side_effect=KeyError('missing'), __name__='registration_process')

    with caplog.at_level(logging.ERROR):
        bare_interface.process_or_cancel(process)

    assert 'registration_process failed' in caplog.text
    assert reported.call_args.args[0] == 'Registration process'
    assert isinstance(reported.call_args.args[1], KeyError)


def test_a_cancelled_global_registration_puts_back_the_sources_transforms(bare_interface, monkeypatch,
                                                                           mocked_activity_contexts):
    """It writes the registered transform onto the sources before its metrics: cancelled, they get back
    what they had, and nothing is saved."""
    from muvis_align.util import OperationCancelled

    bare_interface.viewer = MagicMock()
    bare_interface.params = {"registration": {"method": "phase"}}
    bare_interface.reg.reg_transform_key = 'registered'
    bare_interface.reg.pair_msims = ['pair-msim']
    bare_interface.reg.msims = ['msim']
    monkeypatch.setattr(interface_module, 'snapshot_msims_transform', lambda msims, key: f'snapshot of {msims}')
    restored = []
    monkeypatch.setattr(interface_module, 'restore_msims_transform',
                        lambda msims, key, snapshot: restored.append((msims, key, snapshot)))
    bare_interface.reg.register_global.side_effect = OperationCancelled('Cancelled')

    assert bare_interface.run_global_registration() is None
    assert restored == [(['pair-msim'], 'registered', "snapshot of ['pair-msim']"),
                        (['msim'], 'registered', "snapshot of ['msim']")]
    bare_interface.reg.save_mappings.assert_not_called()


def test_a_cancelled_fusion_removes_its_partial_output(bare_interface, monkeypatch, mocked_activity_contexts,
                                                        tmp_path):
    from muvis_align.util import OperationCancelled

    bare_interface.viewer = MagicMock()
    bare_interface.params = {'registration': {'operation': 'register'},
                             'fusion': {'block_size': '', 'method': 'average', 'spacing': 'mean', 'ome_version': '0.5'},
                             'input_output': {'registration_dimension': 'space'}}
    bare_interface.reg.output = str(tmp_path) + '/'
    partial = tmp_path / ('registered' + interface_module.zarr_extension)
    partial.mkdir()
    (partial / 'chunk').write_text('partial')
    bare_interface.get_best_transform_key = MagicMock(return_value='registered')
    bare_interface.reg.fuse.side_effect = OperationCancelled('Cancelled')

    assert bare_interface.run_fusion() is None
    assert not partial.exists()


def test_metrics_table_lists_split_group_pairs_after_the_tile_pairs(bare_interface):
    bare_interface.reg.file_labels = ['S000_000', 'S000_001']
    bare_interface.reg.positions = [{'y': 0, 'x': 0}, {'y': 0, 'x': 1}]
    table = MagicMock()
    bare_interface.param_widgets = {'registration.metrics_table': table}
    metrics = {'summary': {'registered': {'quality': 0.5, 'ncc': 0.4}},
               'pairs': {(0, 1): {'registered': {'quality': 0.9, 'ncc': 0.8}}},
               'group_pairs': {('S000', 'S001'): {'registered': {'quality': 0.3}}}}

    bare_interface.populate_metrics_table(metrics)

    values, rows, columns = table.set_value.call_args[0][0]
    assert rows == ['summary', 'S000_000 - S000_001', 'S000 - S001']
    assert columns == ['quality', 'ncc']
    assert values[2] == [0.3, None]


def test_metrics_table_orders_pairs_as_the_metadata_table_does(bare_interface):
    """Channel first in a channel overlay, then position; each pair's earlier source first."""
    bare_interface.params = {'input_output': {'registration_dimension': 'c'}}
    bare_interface.reg.is_channel_overlay.return_value = True
    bare_interface.reg.channel_groups.return_value = [1, 1, 0, 0]
    bare_interface.reg.file_labels = ['fl_0', 'fl_1', 'refl_0', 'refl_1']
    bare_interface.reg.positions = [{'y': 0, 'x': 0}, {'y': 0, 'x': 1}, {'y': 0, 'x': 0}, {'y': 0, 'x': 1}]
    table = MagicMock()
    bare_interface.param_widgets = {'registration.metrics_table': table}
    pair_metrics = {'registered': {'quality': 0.9}}

    bare_interface.populate_metrics_table({'pairs': {(1, 0): pair_metrics, (3, 1): pair_metrics,
                                                     (3, 2): pair_metrics}})

    _, rows, _ = table.set_value.call_args[0][0]
    assert rows == ['refl_0 - refl_1', 'refl_1 - fl_1', 'fl_0 - fl_1']


@pytest.mark.parametrize(("method", "quality_zero_fraction"), [("phase_correlation", 0.5), ("sift", 0.0)])
def test_metrics_table_colours_each_metric_over_its_own_range(bare_interface, method, quality_zero_fraction):
    """ncc and ssim run -1..1, onmi 0..1, quality as the registration method scores it: 0 is mid-scale only for -1..1."""
    from qtpy.QtGui import QColor
    bare_interface.reg.file_labels = ['S000_000', 'S000_001']
    bare_interface.reg.positions = [{'y': 0, 'x': 0}, {'y': 0, 'x': 1}]
    bare_interface.params = {'registration': {'method': method}}
    table = MagicMock()
    bare_interface.param_widgets = {'registration.metrics_table': table}
    bare_interface.populate_metrics_table(
        {'pairs': {(0, 1): {'registered': {'quality': 0.0, 'ncc': 0.0, 'ssim': 0.0, 'onmi': 0.0}}}})
    background = table.widget.native.set_background.call_args[0][0]

    def colour(fraction):
        return QColor(*interface_module.metric_to_rgb(fraction, max_light=0.5, output_range=255))

    assert background(0.0, 'ncc') == colour(0.5) and background(0.0, 'ssim') == colour(0.5)
    assert background(0.0, 'onmi') == colour(0.0)
    assert background(0.0, 'quality') == colour(quality_zero_fraction)
    # out of range clipped to the scale's ends
    assert background(-2.0, 'ncc') == colour(0.0) and background(1.5, 'onmi') == colour(1.0)


@pytest.mark.parametrize(("source_metrics", "columns", "summary_row"), [
    ({}, ['quality'], [0.5]),
    ({'ncc': 0.2}, ['source', 'registered'], [0.2, 0.4]),
], ids=["quality only", "image metrics"])
def test_metrics_table_has_a_column_only_for_a_transform_with_values(bare_interface, source_metrics, columns,
                                                                      summary_row):
    """Without image metrics a global registration has only the registered pairs' quality: no empty source column."""
    bare_interface.reg.file_labels = ['S000_000', 'S000_001']
    bare_interface.reg.positions = [{'y': 0, 'x': 0}, {'y': 0, 'x': 1}]
    table = MagicMock()
    bare_interface.param_widgets = {'registration.metrics_table': table}
    registered = {'quality': 0.5} if not source_metrics else {'ncc': 0.4}
    metrics = {'summary': {'source': dict(source_metrics), 'registered': registered},
               'pairs': {(0, 1): {'source': dict(source_metrics), 'registered': registered}}}

    bare_interface.populate_metrics_table(metrics)

    values, _, table_columns = table.set_value.call_args[0][0]
    assert table_columns == columns
    assert values[0] == summary_row


@pytest.mark.parametrize(("row", "selected"), [(0, None), (1, ('S000_000', 'S000_001')), (2, None), (-1, None)],
                         ids=["summary", "tile-pair", "group-pair", "none"])
def test_selecting_a_metrics_row_picks_its_pair_for_preview(bare_interface, row, selected):
    """Only a tile pair row names two images; the summary and section pair rows leave the selection."""
    bare_interface.reg.file_labels = ['S000_000', 'S000_001']
    bare_interface.reg.positions = [{'y': 0, 'x': 0}, {'y': 0, 'x': 1}]
    table = MagicMock()
    image1, image2 = MagicMock(), MagicMock()
    bare_interface.param_widgets = {'registration.metrics_table': table,
                                    'registration.reg_preview_image1': image1,
                                    'registration.reg_preview_image2': image2}
    bare_interface.populate_metrics_table(
        {'summary': {'registered': {'quality': 0.5}},
         'pairs': {(1, 0): {'registered': {'quality': 0.9}}},
         'group_pairs': {('S000', 'S001'): {'registered': {'quality': 0.3}}}})
    _, rows, _ = table.set_value.call_args[0][0]
    table.widget.native.currentRow.return_value = row
    table.widget.native.row_label.side_effect = lambda index: rows[index] if index >= 0 else None

    bare_interface.metrics_table_selected()

    if selected is None:
        assert not image1.set_value.called and not image2.set_value.called
    else:
        image1.set_value.assert_called_once_with(selected[0])
        image2.set_value.assert_called_once_with(selected[1])


@pytest.mark.parametrize(("metrics_row_pairs", "row_label", "selected"), [
    ({'S000_001 - S000_000': (1, 0)}, 'S000_001 - S000_000', ('S000_001', 'S000_000')),
    ({}, None, ('S000_000', 'S000_001')),
], ids=["metrics-row", "no-metrics"])
def test_clicking_an_overlap_selects_its_metrics_row_and_preview(bare_interface, metrics_row_pairs, row_label,
                                                                 selected):
    bare_interface.reg.file_labels = ['S000_000', 'S000_001']
    bare_interface.metrics_row_pairs = metrics_row_pairs
    table, image1, image2 = MagicMock(), MagicMock(), MagicMock()
    bare_interface.param_widgets = {'registration.metrics_table': table,
                                    'registration.reg_preview_image1': image1,
                                    'registration.reg_preview_image2': image2}

    bare_interface.select_pair_preview('0 1')

    if row_label is None:
        assert not table.widget.native.select_row_label.called
    else:
        table.widget.native.select_row_label.assert_called_once_with(row_label)
    image1.set_value.assert_called_once_with(selected[0])
    image2.set_value.assert_called_once_with(selected[1])


@pytest.mark.parametrize(("release_pos", "picked"), [((11, 10), True), ((40, 10), False)],
                         ids=["click", "drag"])
def test_a_click_on_the_view_picks_a_shape_but_a_drag_does_not(bare_interface, release_pos, picked):
    view_model, other_model = MagicMock(), MagicMock()
    layer, other_layer = (MagicMock(visible=True, features={'refs': ['0', '0 1']}) for _ in range(2))
    layer.get_value.return_value = (1, None)
    bare_interface._shape_layers = {1: (None, other_layer), 2: (None, layer)}
    shown = {id(view_model): layer, id(other_model): other_layer}
    bare_interface.select_pair_preview = MagicMock()
    event = SimpleNamespace(button=1, pos=(10, 10), position=(5, 5), view_direction=None,
                            dims_displayed=[0, 1], type='mouse_press')

    with patch('muvis_align.ui.Interface.has_layer',
               side_effect=lambda viewer, drawn: shown[id(viewer)] is drawn):
        click = bare_interface._on_view_click(view_model, event)
        next(click)
        event.type, event.pos = 'mouse_move', release_pos
        next(click)
        event.type = 'mouse_release'
        with pytest.raises(StopIteration):
            next(click)

    if picked:
        layer.get_value.assert_called_once_with(position=(5, 5), view_direction=None, dims_displayed=[0, 1],
                                                world=True)
        bare_interface.select_pair_preview.assert_called_once_with('0 1')
    else:
        assert not bare_interface.select_pair_preview.called


def test_the_project_file_is_copied_into_the_output_folder_as_an_action_starts(bare_interface, tmp_path):
    project = tmp_path / "project.yml"
    project.write_text("input_output:\n  output_path: output\n")
    bare_interface.params_path = str(project)
    bare_interface.params = {"input_output": {"output_path": "output"}}

    bare_interface.copy_params_to_output()

    assert (tmp_path / "output" / "project.yml").read_text() == project.read_text()


@pytest.mark.parametrize(
    ("size", "positions", "shown", "expected_z"),
    [
        ({'y': 10, 'x': 10}, [0.0, 2.5, 2.5], [1, 2], 2.5),
        ({'y': 10, 'x': 10}, [0.0, 2.5, 2.5], None, None),
        ({'z': 5, 'y': 10, 'x': 10}, [2.5], [0], None),
    ],
    ids=["section-shown", "no-section-shown", "z-stack"],
)
def test_the_view_stays_on_the_section_shown_while_the_rest_were_read(bare_interface, size, positions, shown,
                                                                      expected_z):
    """Without a section shown, or for z-stacks, the view is left where napari put it."""
    bare_interface.viewer = MagicMock()
    bare_interface.viewer.dims.ndim = 3
    bare_interface.reg.sources = [MagicMock()] * len(positions)
    bare_interface.reg.sources[0].get_size.return_value = size
    bare_interface.reg.positions = [{'z': z_position} for z_position in positions]
    bare_interface._shown_section_indices = shown

    bare_interface._go_to_shown_section()

    if expected_z is None:
        bare_interface.viewer.dims.set_point.assert_not_called()
    else:
        bare_interface.viewer.dims.set_point.assert_called_once_with(0, expected_z)


def test_replacing_the_main_view_clears_napari_dask_cache_but_the_overview_does_not(bare_interface):
    bare_interface.viewer = MagicMock()
    bare_interface.viewer.layers = [object()]
    overview = MagicMock()
    overview.layers = [object()]

    with patch.object(interface_module, 'clear_napari_dask_cache') as clear_cache:
        bare_interface._clear_napari_view(overview)
        clear_cache.assert_not_called()
        bare_interface._clear_napari_view(bare_interface.viewer)
        clear_cache.assert_called_once_with()
    assert not bare_interface.viewer.layers


@pytest.mark.parametrize("ndisplay", [2, 3])
def test_the_main_views_background_is_its_typical_level_whether_shown_in_2d_or_3d(bare_interface, ndisplay):
    bare_interface.viewer = MagicMock()
    bare_interface.viewer.dims.ndisplay = ndisplay
    bare_interface._view_levels = ([0.1], [(1, 1, 1)])

    assert bare_interface._view_background_luminance(bare_interface.viewer) == pytest.approx(0.1)
    assert bare_interface._view_background_luminance(MagicMock()) is None


def test_overlap_shapes_are_reused_while_the_geometry_they_came_from_holds(bare_interface, monkeypatch):
    """Pair registration moves no source: its refresh takes the overlaps the one before found, until positions change."""
    bare_interface.reg.sources = [SimpleNamespace(), SimpleNamespace(), SimpleNamespace()]
    bare_interface.reg.positions = [{"z": 0}] * 3
    bare_interface.reg._msim_transforms = [None] * 3
    bare_interface.reg._msim_z_scale = None
    bare_interface.reg.file_labels = ["a", "b", "c"]
    bare_interface.reg.source_transform_key = "source_metadata"
    bare_interface.reg.reg_transform_key = "registered"
    bare_interface.reg.source_geometry.return_value = ([{}] * 3, ["props"] * 3)
    bare_interface.reg.get_metrics.return_value = 0.5
    monkeypatch.setattr(interface_module, "create_image_shapes", lambda msims, **__: [np.zeros((4, 2)) for _ in msims])
    computed = []

    def create_overlaps(_, pairs=None, **__):
        computed.append(pairs)
        found = [(0, 1), (1, 2)] if pairs is None else pairs
        return [np.full((4, 2), sum(pair)) for pair in found], found

    monkeypatch.setattr(interface_module, "create_overlap_shapes", create_overlaps)
    bare_interface.reg.is_pairs_registered.return_value = False
    bare_interface.reg.get_metrics.return_value = None
    _, _, _, face_colors = bare_interface._create_napari_shapes("source_metadata")
    # an overlap without a quality is grey, not black over the image
    np.testing.assert_allclose(face_colors[3:], [(0.5, 0.5, 0.5)] * 2)

    bare_interface.reg.get_metrics.return_value = 0.5
    bare_interface.reg.is_pairs_registered.return_value = True
    # (0, 2) was not found by the pass over all pairs: it has no overlap
    bare_interface.reg.pairs_graph.edges.return_value = [(2, 1), (0, 2)]
    shapes, refs, _, _ = bare_interface._create_napari_shapes("source_metadata")

    assert computed == [None]
    assert refs[3:] == ["2 1"] and np.all(shapes[-1] == 3)

    bare_interface.reg.positions = [{"z": 0}] * 3
    computed_pairs = []
    monkeypatch.setattr(interface_module, "create_overlap_shapes", lambda _, pairs=None, **__: (
        computed_pairs.append(pairs) or ([np.full((4, 2), 3)], [(2, 1)])))
    bare_interface._create_napari_shapes("source_metadata")
    # a registered pair checked without an overlap found is not checked again
    _, refs, _, _ = bare_interface._create_napari_shapes("source_metadata")
    assert computed_pairs == [[(2, 1), (0, 2)]]
    assert refs[3:] == ["2 1"]


def _three_tile_interface(make_napari_viewer):
    """An Interface on three side-by-side 2D tiles (metadata only), its overview a second napari viewer."""
    from napari.utils._proxies import PublicOnlyProxy

    # a plugin is handed its viewer behind this proxy, which wraps each layer anew at every access
    with patch('muvis_align._widget.ViewerWidget'):
        interface = Interface(PublicOnlyProxy(make_napari_viewer()), make_napari_viewer(), MagicMock(), MagicMock())
    reg = interface.reg
    reg.sources = [SimpleNamespace(get_size=lambda: {"y": 10, "x": 10}) for _ in range(3)]
    reg.positions = [{"y": 0, "x": index * 8} for index in range(3)]
    reg.file_labels = ["a", "b", "c"]
    reg.fileset_label = "tiles"
    reg._msim_transforms, reg._msim_z_scale = [None] * 3, None
    reg.source_geometry = MagicMock(return_value=([{}] * 3, ["props"] * 3))
    interface._create_lazy_overview = MagicMock(return_value=None)
    interface._create_napari_data = MagicMock(return_value=None)
    return interface


def _tile_shapes(_, pairs=None, **__):
    found = [(0, 1), (1, 2)] if pairs is None else pairs
    return [np.array([[0, 8 * min(pair)], [0, 10 + 8 * min(pair)], [10, 10 + 8 * min(pair)], [10, 8 * min(pair)]])
            for pair in found], found


def test_shape_layers_are_kept_while_their_geometry_pairs_and_qualities_hold(make_napari_viewer, monkeypatch):
    """Pre-processing and fusion keep the drawn shapes, only the image under them replaced; a pair registration
    (new pairs graph and metrics) draws them again; a stored modified pair recolours only its own overlap."""
    import networkx as nx

    interface = _three_tile_interface(make_napari_viewer)
    monkeypatch.setattr(interface_module, "create_image_shapes", lambda msims, **__: [
        np.array([[0, 8 * index], [0, 10 + 8 * index], [10, 10 + 8 * index], [10, 8 * index]])
        for index in range(len(msims))])
    monkeypatch.setattr(interface_module, "create_overlap_shapes", _tile_shapes)
    created = []
    create_shapes = interface._create_napari_shapes
    monkeypatch.setattr(interface, "_create_napari_shapes",
                        lambda *args, **kwargs: created.append(kwargs.get("force_2d")) or create_shapes(*args, **kwargs))
    interface.viewer.add_image(np.zeros((10, 26)), name="old data")

    interface.update_views(show_images=False)
    shapes = interface.viewer.layers["tiles shapes"]
    overview_shapes = interface.overview.layers["tiles shapes"]
    assert created == [False]
    # an image read since (pre-processed, or a fusion): the same shape layers, over it
    interface._show_view_image(interface.viewer, None, "data")
    interface.viewer.add_image(np.zeros((10, 26)), name="new data")
    interface.update_views(show_images=False)
    assert created == [False]
    assert interface.viewer.layers["tiles shapes"].__wrapped__ is shapes.__wrapped__
    assert interface.overview.layers["tiles shapes"] is overview_shapes
    assert "old data" not in interface.viewer.layers

    interface.reg.state = RegState.PAIRS_REG
    interface.reg.pairs_graph = nx.Graph([(0, 1), (1, 2)])
    interface.reg.metrics = {"pairs": {(0, 1): {interface_module.default_transform_key: {
        interface_module.default_quality_key: 0.0}}}}
    interface.update_views(show_images=False)
    assert created == [False, False]
    shapes = interface.viewer.layers["tiles shapes"]
    assert list(shapes.features["refs"]) == ["0", "1", "2", "0 1", "1 2"]
    assert len(interface.overview.layers) == 1

    face_colors = np.array(shapes.face_color)
    interface.reg.metrics["pairs"][(0, 1)][interface_module.default_transform_key][
        interface_module.default_quality_key] = 1.0
    interface._recolor_pair_shapes((1, 0))
    changed = np.any(np.array(shapes.face_color) != face_colors, axis=1)
    assert list(changed) == [False, False, False, True, False]
    np.testing.assert_allclose(np.array(interface.overview.layers["tiles shapes"].face_color)[3],
                               np.array(shapes.face_color)[3])


def test_a_kept_shape_layer_takes_the_line_colour_of_the_image_now_under_it(make_napari_viewer):
    with patch('muvis_align._widget.ViewerWidget'):
        interface = Interface(make_napari_viewer(), MagicMock(), MagicMock(), MagicMock())
    interface.reg.sources = [SimpleNamespace(get_size=lambda: {"y": 10, "x": 10})]
    interface.reg.positions = [{}]
    layer = interface._update_view_add_shapes(interface.viewer, [np.zeros((4, 2))], ["0"], ["a"], [(1, 1, 1)], "s")
    interface._shape_layers[id(interface.viewer)] = ("signature", layer)
    # a bright image: a dark line
    interface._napari_view_add_fused_data = MagicMock(
        side_effect=lambda *_, **__: setattr(interface, "_view_levels", ([0.9], [(1, 1, 1)])))

    interface._show_view_image(interface.viewer, "bright", "data")

    expected = interface_module.transform_color(interface_module.contrasting_color(0.9))[0]
    np.testing.assert_allclose(np.array(layer.edge_color)[0], expected)
    assert layer.metadata["line_color"] == interface_module.contrasting_color(0.9)


# a tile size saved as text or a list before it became a dropdown: its listed size where every dim agrees
@pytest.mark.parametrize("saved, expected, warns", [
    ("", "", False),
    (4096, "4096", False),
    ("4096,4096", "4096", False),
    ([2048, 2048], "2048", False),
    ([], "", False),
    ("1024,2048", "", True),
    (3000, "", True),
])
def test_a_loaded_value_no_dropdown_lists_maps_to_a_listed_one(bare_interface, qapp, caplog, saved, expected, warns):
    from magicgui.widgets import ComboBox
    from muvis_align.ui.ParamWidget import ParamWidget

    widget = ComboBox(choices=["", "1024", "2048", "4096", "8192"], value="")
    param_widget = ParamWidget("fusion.block_size", widget, bare_interface)
    # a dropdown filled only later keeps its saved value, as it is empty at load
    channel_widget = ComboBox(choices=[])
    bare_interface.param_widgets = {"fusion.block_size": param_widget,
                                    "registration.channel": ParamWidget("registration.channel", channel_widget,
                                                                        bare_interface)}
    bare_interface.template = {"fusion": [{"name": "block_size", "options": [{"value": ""}]}],
                               "registration": [{"name": "channel"}]}
    bare_interface.params = {"fusion": {"block_size": saved}, "registration": {"channel": "channel 0"}}

    with caplog.at_level(logging.WARNING):
        bare_interface.update_widgets()

    assert widget.value == expected
    assert bare_interface.params["fusion"]["block_size"] == expected
    assert any("fusion.block_size" in record.getMessage() for record in caplog.records) == warns
    assert bare_interface.params["registration"]["channel"] == "channel 0"


@pytest.mark.parametrize("multiscale", [False, True])
def test_an_image_layer_reads_in_micrometres(bare_interface, make_napari_viewer, multiscale):
    """napari shows sizes and the cursor position in pixels unless a layer has units."""
    from tests.data_builders import make_msim, make_sim

    data = np.zeros((32, 32), dtype=np.uint8)
    kwargs = dict(scale={"y": 0.5, "x": 0.5}, translation={"y": 0.0, "x": 0.0})
    image = make_msim(data, scale_factors=[2], **kwargs) if multiscale else make_sim(data, **kwargs)

    layer = bare_interface._napari_view_add_image(make_napari_viewer(), image, "image-0")

    assert {str(unit) for unit in layer.units} == {"micrometer"}
    np.testing.assert_allclose(layer.scale[-2:], [0.5, 0.5])


def test_a_channel_registration_derives_one_output_channel_per_channel_group(bare_interface):
    from types import SimpleNamespace

    colors = [(0, 0, 1), (0, 1, 0), (0, 0, 1)]
    bare_interface.reg.sources = [SimpleNamespace(get_channels=lambda color=color: [{'label': '', 'color': color}])
                                  for color in colors]
    bare_interface.reg.channel_groups.return_value = [0, 1, 0]
    bare_interface.reg.channel_labels.return_value = ['tiles', 'overviews']
    bare_interface.params = {'input_output': {'registration_dimension': 'c'}}

    assert bare_interface.update_output_channels()

    assert bare_interface.extra_metadata['channels'] == [{'label': 'tiles', 'color': (0, 0, 1)},
                                                         {'label': 'overviews', 'color': (0, 1, 0)}]


def test_the_metadata_table_shows_each_sources_channel_first_in_a_channel_overlay(bare_interface):
    table = MagicMock()
    bare_interface.param_widgets = {'input_output.metadata_table': table}
    bare_interface.params = {'input_output': {'registration_dimension': 'c'}}
    bare_interface.reg.positions = [{'y': 0.0, 'x': 0.0}, {'y': 0.0, 'x': 0.0}]
    bare_interface.reg.scales = [{'y': 1.0, 'x': 1.0}] * 2
    bare_interface.reg.rotations = [None, None]
    bare_interface.reg.file_labels = ['fluorescence_0_0', 'reflection_0_0']
    bare_interface.reg.is_channel_overlay.return_value = True
    bare_interface.reg.channel_groups.return_value = [1, 0]

    bare_interface.populate_metadata_table()

    data, row_headers, _ = table.set_value.call_args.args[0]
    assert row_headers == ['reflection_0_0', 'fluorescence_0_0']
    assert [row[0] for row in data] == ['c: 0 y: 0 x: 0', 'c: 1 y: 0 x: 0']
