import os

import numcodecs
import numpy as np
import pytest
import zarr

from merlin.analysis import checkrawdata
from merlin.analysis import testtask
from merlin.util import imagereader
from merlin.util import snakewriter


def _write_hal_zarr(path, frameCount=4):
    """A zarr v2 array laid out as HAL writes it: group with array
    'data', '.' separator, blosc, fill_value 0, one frame per chunk."""
    group = zarr.open_group(str(path), mode='w', zarr_format=2)
    array = group.create_array(
        'data', shape=(frameCount, 16, 16), chunks=(1, 16, 16),
        dtype='uint16', fill_value=0,
        compressors=numcodecs.Blosc(cname='lz4'))
    rng = np.random.default_rng(0)
    array[:] = rng.integers(1, 1000, size=(frameCount, 16, 16))
    return str(path)


def test_check_zarr_chunks_ok(tmp_path):
    path = _write_hal_zarr(tmp_path / 'a.zarr')
    result = checkrawdata.check_zarr_chunks(path)
    assert result['zarr_status'] == 'ok'
    assert result['n_frames'] == 4
    assert result['missing_chunks'] == []
    assert result['truncated_chunks'] == []


def test_check_zarr_chunks_missing_chunk_reads_as_zeros(tmp_path):
    path = _write_hal_zarr(tmp_path / 'a.zarr')
    os.remove(os.path.join(path, 'data', '2.0.0'))
    # What the check guards against: the reader gives zeros, no error.
    reader = imagereader.ZarrReader(path)
    assert not reader.load_frame(2).any()

    result = checkrawdata.check_zarr_chunks(path)
    assert result['zarr_status'] == 'missing_chunks'
    assert result['missing_chunks'] == ['2.0.0']


def test_check_zarr_chunks_truncated_chunk(tmp_path):
    path = _write_hal_zarr(tmp_path / 'a.zarr')
    chunk = os.path.join(path, 'data', '1.0.0')
    with open(chunk, 'r+b') as f:
        f.truncate(40)
    result = checkrawdata.check_zarr_chunks(path)
    assert result['zarr_status'] == 'truncated_chunks'
    key, declared, actual = result['truncated_chunks'][0]
    assert key == '1.0.0' and actual == 40 and declared > 40

    with open(chunk, 'r+b') as f:
        f.truncate(8)
    result = checkrawdata.check_zarr_chunks(path)
    assert result['truncated_chunks'] == [('1.0.0', -1, 8)]


def test_check_zarr_chunks_missing_file_and_no_array(tmp_path):
    result = checkrawdata.check_zarr_chunks(str(tmp_path / 'none.zarr'))
    assert result['zarr_status'] == 'missing_file'
    os.makedirs(tmp_path / 'empty.zarr')
    result = checkrawdata.check_zarr_chunks(str(tmp_path / 'empty.zarr'))
    assert result['zarr_status'] == 'no_array'


def test_check_raw_file_other_formats(tmp_path):
    path = tmp_path / 'a.dax'
    assert checkrawdata.check_raw_file(str(path))['zarr_status'] \
        == 'missing_file'
    path.write_bytes(b'')
    assert checkrawdata.check_raw_file(str(path))['zarr_status'] \
        == 'empty_file'
    path.write_bytes(b'\x00' * 10)
    assert checkrawdata.check_raw_file(str(path))['zarr_status'] == 'ok'


def test_check_raw_data_task(simple_merfish_data):
    task = checkrawdata.CheckRawData(simple_merfish_data,
                                     analysisName='testCheckRawData')
    task.run()
    assert task.is_complete()
    fovCheck = task.get_fov_check(0)
    assert (fovCheck['complete'] == 'yes').all()
    assert len(fovCheck) == len(task._expected_images())
    summary = task.get_summary()
    assert len(summary) == len(fovCheck) * task.fragment_count()


def test_check_raw_data_task_fails_on_incomplete_fov(simple_merfish_data,
                                                     monkeypatch):
    task = checkrawdata.CheckRawData(simple_merfish_data,
                                     analysisName='testCheckRawDataBad')
    monkeypatch.setattr(
        checkrawdata, 'check_raw_file',
        lambda path: {'zarr_status': 'missing_chunks', 'n_frames': 4,
                      'missing_chunks': ['2.0.0'], 'truncated_chunks': []})
    with pytest.raises(checkrawdata.RawDataIncompleteError,
                       match='1 missing chunk'):
        task.run(0)
    assert not task.is_complete(0)
    assert task.is_error(0)
    assert (task.get_fov_check(0)['complete'] == 'no').all()


def test_resources_pinned_small(simple_merfish_data):
    task = checkrawdata.CheckRawData(simple_merfish_data)
    clusterConfig = {'__default__': {'mem': 64000, 'time': '12:00:00'}}
    resources = snakewriter.SnakemakeRule(
        task, clusterConfig=clusterConfig)._cluster_resources_for_rule(
            'CheckRawData', useComputedEstimate=True)
    assert int(resources['mem_mb']) == 1000
    assert int(resources['runtime']) < 60


def test_raw_data_check_task_parameter_adds_dependency(simple_merfish_data):
    task = testtask.SimpleParallelAnalysisTask(
        simple_merfish_data,
        {'dependencies': ['Other'], 'raw_data_check_task': 'CheckRawData'},
        analysisName='testReadsRaw')
    assert task.get_all_dependencies() == ['Other', 'CheckRawData']
    plain = testtask.SimpleParallelAnalysisTask(
        simple_merfish_data, {'dependencies': ['Other']},
        analysisName='testReadsRawPlain')
    assert plain.get_all_dependencies() == ['Other']


def test_workflow_waits_for_raw_data_check(simple_merfish_data):
    taskDict = {'analysis_tasks': [
        {'task': 'CheckRawData',
         'module': 'merlin.analysis.checkrawdata',
         'analysis_name': 'WorkflowCheckRawData',
         'parameters': {}},
        {'task': 'SimpleParallelAnalysisTask',
         'module': 'merlin.analysis.testtask',
         'analysis_name': 'WorkflowReadsRaw',
         'parameters': {'raw_data_check_task': 'WorkflowCheckRawData'}}
    ]}
    generator = snakewriter.SnakefileGenerator(taskDict, simple_merfish_data)
    with open(generator.generate_workflow()) as f:
        workflow = f.read()
    rule = workflow.split('rule WorkflowReadsRaw:')[1].split('output:')[0]
    checkTask = simple_merfish_data.load_analysis_task('WorkflowCheckRawData')
    assert simple_merfish_data.analysis_done_filename(checkTask)\
        .replace('\\', '/') in rule
