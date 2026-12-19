import json
import os
import warnings
from pathlib import Path

import yaml

from muvis_align.MVSRegistration import MVSRegistration
from muvis_align.constants import MUVIS_ALIGN_URL


class StubSource:
    def __init__(self, metadata):
        self.metadata = metadata


def make_registration(tmp_path, metrics=None):
    output_dir = tmp_path / 'output'
    store = output_dir / 'registered.ome.zarr'
    store.mkdir(parents=True)
    (store / 'zarr.json').write_text(json.dumps({'zarr_format': 3, 'node_type': 'group',
                                                 'attributes': {'ome': {'version': '0.5'}}}))
    (output_dir / 'mappings.json').write_text('{}')
    reg = MVSRegistration()
    reg.output = str(output_dir) + '/'
    reg.input_output_params = {}
    reg.filenames = [str(tmp_path / f'tile{index}.tiff') for index in range(3)]
    reg.sources = [StubSource({'index': index}) for index in range(3)]
    reg.start_time = None
    reg.summary_metrics = lambda: metrics or {}
    return reg, output_dir


def test_write_ro_crates_passes_the_run_to_fair_metadata_integration(tmp_path, monkeypatch):
    import muvis_align.MVSRegistration as registration_module
    calls = {}
    monkeypatch.setattr(registration_module, 'create_zarr_ro_crate',
                        lambda path, **kwargs: calls.setdefault('zarr', []).append((path, kwargs)))
    monkeypatch.setattr(registration_module, 'create_ro_crate',
                        lambda *args, **kwargs: calls.setdefault('run', []).append((args, kwargs)))
    reg, output_dir = make_registration(tmp_path, metrics={'ncc': 0.75})
    (output_dir / 'residuals.csv').write_text('label1,label2,filename1,filename2,residual\n'
                                              'a,b,a.tif,b.tif,0.5\nb,c,b.tif,c.tif,1.5\nc,d,c.tif,d.tif,nan\n')
    params = {'registration': {'method': 'orb', 'transform_type': 'rigid',
                               'groupwise_resolution_method': 'robust_linear'},
              'fusion': {'license': 'https://spdx.org/licenses/CC0-1.0'}}

    reg.write_ro_crates(['registered.ome.zarr', 'registered.ome.tiff'], params)

    # only the zarr gets its own crate
    [(zarr_path, zarr_kwargs)] = calls['zarr']
    assert zarr_path == reg.output + 'registered.ome.zarr'
    sources = {'name': 'Source images', 'paths': reg.filenames, 'list_file': 'source-images.csv',
               'description': 'The 3 source images registered by muvis-align'}
    assert zarr_kwargs['source_paths'] == [sources]
    assert zarr_kwargs['acquisition_metadata'] == [{'index': 0}, {'index': 2}]
    assert zarr_kwargs['measurements'] == {'ncc': {
        'value': 0.75, 'description': 'Registration ncc, over the overlaps of all registered pairs',
        'unit': 'dimensionless', 'unit_code': 'http://purl.obolibrary.org/obo/UO_0000186'}}
    assert zarr_kwargs['description'] == 'OME-Zarr image fused by muvis-align from 3 sources'
    derivation = zarr_kwargs['derivation']
    assert derivation['name'] == 'Fusion to OME-Zarr'
    assert derivation['software']['name'] == 'muvis-align' and derivation['software']['url'] == MUVIS_ALIGN_URL
    assert zarr_kwargs['correlation'] == {
        'name': 'Registration', 'images': {'sources': sources}, 'software': derivation['software'],
        'transform': reg.output + 'mappings.json',
        'method': 'orb pair registration, rigid, robust_linear global resolution',
        'error': {'name': 'mean residual', 'value': 1.0, 'unit': 'µm',
                  'unit_code': 'http://purl.obolibrary.org/obo/UO_0000017',
                  'description': 'Mean RMS distance of the registered pairs from the global solution'}}

    [(run_args, run_kwargs)] = calls['run']
    dest, template_path, input_paths, result_paths = run_args
    assert dest == str(output_dir)
    assert template_path.endswith('project_template.yaml')
    assert input_paths == [sources]
    assert result_paths == [reg.output + 'registered.ome.zarr', reg.output + 'registered.ome.tiff',
                            reg.output + 'mappings.json', reg.output + 'residuals.csv']
    assert run_kwargs['parameters'] is params
    assert run_kwargs['name'] == 'muvis-align run: output'
    assert run_kwargs['end_time'] == derivation['end_time']
    assert run_kwargs['software'] == derivation['software']
    assert run_kwargs['license'] == zarr_kwargs['license'] == 'https://spdx.org/licenses/CC0-1.0'


def test_license_choices_are_fair_metadata_integrations():
    import importlib.resources
    from fair_metadata_integration import license_entry
    from muvis_align.constants import NAPARI_PROJECT_TEMPLATE
    template = importlib.resources.files('muvis_align').joinpath(NAPARI_PROJECT_TEMPLATE)
    [entry] = [entry for entry in yaml.safe_load(template.read_text(encoding='utf-8'))['parameters']
               if entry['name'] == 'license']
    expected = license_entry(section='fusion')
    assert {key: entry[key] for key in ('type', 'options', 'default', 'section_id')} == \
           {key: expected[key] for key in ('type', 'options', 'default', 'section_id')}


def test_project_parameters_fit_the_template(tmp_path):
    """The crates are written from muvis-align's own template and a project's values, all kept, without warning
    about any value the template has."""
    reg, output_dir = make_registration(tmp_path)
    with open(os.path.join(os.path.dirname(__file__), 'muvis_align_project.yml'), encoding='utf-8') as file:
        params = yaml.safe_load(file)

    (output_dir / 'residuals.csv').write_text('label1,label2,filename1,filename2,residual\na,b,a.tif,b.tif,0.5\n')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        reg.write_ro_crates(['registered.ome.zarr'], params)

    assert yaml.safe_load((output_dir / 'parameters.yaml').read_text(encoding='utf-8')) == params
    with open(output_dir / 'ro-crate-metadata.json', encoding='utf-8') as file:
        graph = {entity['@id']: entity for entity in json.load(file)['@graph']}
    assert graph['./']['mainEntity'] == {'@id': 'project_template.yaml'}
    assert graph['parameters.yaml']['about'] == {'@id': '#run'}
    # the sources stay outside the crate: a local id, with where they are relative to it
    sources_id = '#dataset-Source%20images'
    assert graph['#run']['object'] == {'@id': sources_id}
    assert graph[sources_id]['name'] == 'Source images'
    assert graph[sources_id]['localPath'] == Path(os.path.relpath(tmp_path, output_dir)).as_posix()
    assert graph['source-images.csv']['about'] == {'@id': sources_id}
    with open(output_dir / 'registered.ome.zarr' / 'ro-crate-metadata.json', encoding='utf-8') as file:
        store_graph = {entity['@id']: entity for entity in json.load(file)['@graph']}
    assert store_graph['#correlation']['@type'] == 'CreateAction'
    assert store_graph['#correlation-error']['unitCode'] == 'http://purl.obolibrary.org/obo/UO_0000017'
