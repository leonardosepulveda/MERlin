import os

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt

from merlin.analysis import acquisitionqc
from merlin.plots import acquisitionplots
from merlin.util import imagereader


def test_frame_statistics_match_numpy():
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 3000, size=(64, 64)).astype(np.uint16)
    frame[0, 0] = 65535
    statistics, histogram = acquisitionqc.frame_statistics(frame)

    assert statistics['mean'] == pytest.approx(frame.mean())
    assert statistics['min'] == frame.min()
    assert statistics['max'] == 65535
    assert statistics['p50'] == np.percentile(frame, 50,
                                              method='inverted_cdf')
    assert np.array_equal(histogram, np.bincount(frame.ravel()))


@pytest.fixture(scope='module')
def qc_task(simple_merfish_data):
    task = acquisitionqc.AcquisitionQC(simple_merfish_data,
                                       analysisName='testAcquisitionQC')
    task.run()
    yield task
    acquisitionplots._load.cache_clear()


def test_acquisition_qc_measures_every_frame(qc_task):
    dataSet = qc_task.dataSet
    dataOrganization = dataSet.get_data_organization()
    fov = dataSet.get_fovs()[0]
    statistics = qc_task.get_frame_statistics(0)
    counts = qc_task.get_pixel_value_counts(0)

    images = dataOrganization.fileMap[dataOrganization.fileMap['fov'] == fov]
    path = dataOrganization._get_image_path(
        images['imageType'].iloc[0], fov, images['imagingRound'].iloc[0])
    with imagereader.infer_reader(dataSet.rawDataPortal.open_file(path)) \
            as reader:
        frameCount = reader.film_size()[2]
        firstFrame = reader.load_frame(0)
    assert len(statistics) == len(images) * frameCount
    assert counts.shape == (len(statistics), statistics['max'].max() + 1)
    first = statistics.iloc[0]
    assert first['mean'] == pytest.approx(firstFrame.mean())
    assert np.array_equal(
        counts[0], np.bincount(firstFrame.ravel(), minlength=counts.shape[1]))
    # No .off files in the test data: no focus lock columns.
    assert 'stage_z' not in statistics
    # Frames labelled from the data organization.
    data = dataOrganization.data
    bit1 = data[data['channelName'] == 'bit1'].iloc[0]
    row = statistics[(statistics['imagingRound'] == bit1['imagingRound'])
                     & (statistics['frame'] == bit1['frame'][0])].iloc[0]
    assert row['channel'] == 'bit1'
    fiducial = statistics[(statistics['imagingRound']
                           == bit1['fiducialImagingRound'])
                          & (statistics['frame'] == bit1['fiducialFrame'])]
    assert (fiducial['channel'] == 'fiducial').all()


def test_acquisition_figures_on_test_data(qc_task):
    acquisitionplots._load.cache_clear()
    assert acquisitionplots.plot_stage_z_map(qc_task) is None
    # No frame tables in the test data: colours from the data organization.
    mapColours = acquisitionplots.map_colours(qc_task)
    assert mapColours
    assert set(mapColours) <= set(acquisitionplots.round_colours(qc_task))
    for colour in mapColours:
        assert acquisitionplots.plot_intensity_map(qc_task, colour) \
            is not None
        plt.close('all')
    for colour in acquisitionplots.round_colours(qc_task):
        assert acquisitionplots.plot_intensity_by_round(qc_task, colour) \
            is not None
        plt.close('all')


def test_frame_colors_from_the_shutter_frame_table():
    xml = ('<settings><shutters type="string">C:\\hal4000\\'
           'shutter-bits-blkf1_488f1_650f2.xml</shutters></settings>')
    assert acquisitionqc.shutter_stem(xml) == 'bits-blkf1_488f1_650f2'
    assert acquisitionqc.shutter_stem('<settings/>') is None
    table = pd.DataFrame({'color': [488.0, 650.0, 650.0, np.nan],
                          'channel': [2.0, 0.0, 0.0, np.nan],
                          'z': [0.0, 0.5, 1.0, 0.0]})
    assert list(acquisitionqc.frame_table_colors(table)) == \
        ['488', '650', '650', 'blank']


class _StageZTask:
    """Two fovs and rounds 1, 2 and DAPI, one frame each, with stage-z;
    round 2 has no .off file in fov 1."""

    def __init__(self):
        from types import SimpleNamespace
        organization = SimpleNamespace(data=pd.DataFrame({
            'channelName': ['bit1', 'bit2', 'bit3', 'DAPI'],
            'imageType': ['hyb', 'hyb', 'hyb', 'cells'],
            'imagingRound': [1, 1, 2, -1]}))
        self.dataSet = SimpleNamespace(
            get_data_organization=lambda: organization,
            get_fovs=lambda: [0, 1],
            get_fov_offset=lambda fov: (200.0 * fov, 0.0),
            get_image_dimensions=lambda: (100, 100),
            get_microns_per_pixel=lambda: 2.0)
        self.stageZ = {(0, 'hyb', 1): 50.0, (1, 'hyb', 1): 52.0,
                       (0, 'hyb', 2): 51.0, (1, 'hyb', 2): np.nan,
                       (0, 'cells', -1): 49.0, (1, 'cells', -1): 50.5}

    def get_frame_statistics(self, fov):
        return pd.DataFrame([
            {'fov': fov, 'imageType': t, 'imagingRound': r, 'frame': 0,
             'channel': 'fiducial', 'mean': 1.0, 'stage_z': z}
            for (f, t, r), z in self.stageZ.items() if f == fov])

    def get_pixel_value_counts(self, fov):
        return np.ones((len(self.get_frame_statistics(fov)), 10))


def test_stage_z_map_is_each_round_minus_the_first():
    acquisitionplots._load.cache_clear()
    task = _StageZTask()
    stageZ = acquisitionplots._stage_z(task)
    assert acquisitionplots._rounds(stageZ) == ['1', '2', 'DAPI']

    fig = acquisitionplots.plot_stage_z_map(task)
    reference, round2, dapi = [ax.collections[0] for ax in fig.axes
                               if ax.get_title().startswith('round')]
    assert np.allclose(reference.get_array(), [50.0, 52.0])
    assert np.allclose(round2.get_array()[:1], [1.0])
    assert np.allclose(dapi.get_array(), [-1.0, -1.5])
    # Fov 0 is at (0, 0) and 100 px x 2 um wide.
    square = reference.get_paths()[0].vertices
    assert np.allclose(square.min(axis=0), [-100, -100])
    assert np.allclose(square.max(axis=0), [100, 100])
    for draw in (acquisitionplots.plot_stage_z_by_fov,
                 acquisitionplots.plot_stage_z_violin):
        assert draw(task) is not None
    plt.close('all')
    acquisitionplots._load.cache_clear()
