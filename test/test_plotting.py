import numpy as np

from merlin.analysis import testtask
from merlin.plots import testplots


def test_metadata(simple_merfish_data):
    randomTask = testtask.RandomNumberParallelAnalysisTask(simple_merfish_data)
    randomMetadata = testplots.TestPlotMetadata(randomTask,
                                                {'test_task': randomTask})
    assert not randomTask.is_complete()
    assert not randomMetadata.is_complete()
    assert randomMetadata.metadata_name() == 'testplots/TestPlotMetadata'

    for i in range(randomTask.fragment_count()-1):
        randomTask.run(i)
        randomMetadata.update()
        assert not randomTask.is_complete()
        assert not randomMetadata.is_complete()

    randomTask.run(randomTask.fragment_count()-1)
    randomMetadata.update()
    assert np.isclose(
        randomMetadata.get_mean_values(),
        np.array([np.mean(randomTask.get_random_result(i))
                  for i in range(randomTask.fragment_count())])).all()
    assert randomTask.is_complete()
    assert randomMetadata.is_complete()
    simple_merfish_data.delete_analysis(randomTask)


def test_radial_distribution_matches_per_row_distances():
    """The vectorized _radial_distribution must bin exactly like the old
    per-row (iterrows) loop, on float32 x/y as stored in the barcode
    database."""
    import pandas
    from merlin.plots.filterplots import FOVSpatialDistributionMetadata

    m = FOVSpatialDistributionMetadata.__new__(FOVSpatialDistributionMetadata)
    m._width, m._height = 2048, 2048
    m.radialBins = np.arange(0, 1024, 1024 / 200)
    rng = np.random.default_rng(0)
    barcodes = pandas.DataFrame({
        'barcode_id': rng.integers(0, 10, 100000).astype(np.uint16),
        'x': rng.uniform(0, 2048, 100000).astype(np.float32),
        'y': rng.uniform(0, 2048, 100000).astype(np.float32)})
    ids = [1, 3, 5]

    selected = barcodes[barcodes['barcode_id'].isin(ids)]
    expected = np.histogram(
        [m._radial_distance(r['x'], r['y'])
         for _, r in selected.iterrows()], bins=m.radialBins)[0]

    assert np.array_equal(m._radial_distribution(barcodes, ids), expected)


def test_histogram_bars_span_their_own_bins():
    """Bins that do not start at zero must not shift or widen the bars."""
    from matplotlib import pyplot as plt
    from merlin.plots import decodeplots

    binEdges = np.linspace(2.0, 3.0, 11)
    fig = plt.figure()
    decodeplots._bar_histogram(binEdges, np.arange(10))
    bars = fig.axes[0].patches
    plt.close(fig)

    assert np.allclose([b.get_x() for b in bars], binEdges[:-1])
    assert np.allclose([b.get_width() for b in bars], 0.1)


def test_spatial_counts_are_shown_with_x_across_and_y_up():
    """Counts are indexed [x bin, y bin]; a count at high x and low y
    must be drawn at the right and at the bottom."""
    from types import SimpleNamespace
    from matplotlib import pyplot as plt
    from merlin.plots import filterplots

    counts = np.zeros((4, 2))
    counts[3, 0] = 1
    metadata = SimpleNamespace(spatialXBins=np.arange(0, 50, 10),
                               spatialYBins=np.arange(100, 130, 10))
    fig = plt.figure()
    ax = fig.add_subplot(111)
    filterplots._show_spatial_counts(ax, metadata, counts)
    image = ax.images[0]
    shown = image.get_array()
    plt.close(fig)

    assert shown.shape == (2, 4)
    assert shown[0, 3] == 1
    assert image.origin == 'lower'
    assert list(image.get_extent()) == [0, 40, 100, 120]


def test_segmentation_zoom_skips_empty_fovs():
    from merlin.plots.segmentationplots import SegmentationBoundaryPlot

    assert SegmentationBoundaryPlot._typical_fov(
        {0: 0, 1: 5, 2: 0, 3: 90, 4: 40}) == 4
    assert SegmentationBoundaryPlot._typical_fov({0: 0, 1: 0}) is None


class _StageZDataSet:
    """Two fovs, imaged in hybridization rounds 1 and 2 and in a DAPI
    round; the .off file of fov 1 in round 2 is missing."""

    def __init__(self):
        import pandas as pd
        from types import SimpleNamespace
        data = pd.DataFrame({
            'channelName': ['bit1', 'bit2', 'bit3', 'DAPI'],
            'fiducialImageType': ['hyb', 'hyb', 'hyb', 'cells'],
            'fiducialImagingRound': [1, 1, 2, -1]})
        self._organization = SimpleNamespace(
            data=data, get_data_channels=lambda: data.index.to_numpy(),
            get_fiducial_filename=lambda dc, fov: (
                data.at[dc, 'fiducialImageType'],
                data.at[dc, 'fiducialImagingRound'], fov))
        self.stageZ = {('hyb', 1, 0): 50.0, ('hyb', 1, 1): 52.0,
                       ('hyb', 2, 0): 51.0, ('cells', -1, 0): 49.0,
                       ('cells', -1, 1): 50.5}

    def get_data_organization(self):
        return self._organization

    def get_fovs(self):
        return [0, 1]

    def get_fov_offset(self, fov):
        return 200.0 * fov, 0.0

    def get_image_stagez_from_off(self, path):
        return self.stageZ[path]

    def get_image_dimensions(self):
        return 100, 100

    def get_microns_per_pixel(self):
        return 2.0


def test_stage_z_is_read_once_per_round_and_drawn():
    from types import SimpleNamespace
    from matplotlib import pyplot as plt
    from merlin.plots import acquisitionplots

    warpTask = SimpleNamespace(dataSet=_StageZDataSet())
    stageZ = acquisitionplots._load_stage_z(warpTask.dataSet)
    table = stageZ.pivot_table(index='fov', columns='round',
                               values='stage_z', dropna=False)

    assert acquisitionplots._rounds(stageZ) == ['1', '2', 'DAPI']
    assert table.at[0, '2'] == 51.0
    assert np.isnan(table.at[1, '2'])
    assert table.at[1, 'DAPI'] == 50.5

    for draw in (acquisitionplots.plot_stage_z_by_fov,
                 acquisitionplots.plot_stage_z_violin):
        assert draw(warpTask) is not None
        plt.close('all')

    fig = acquisitionplots.plot_stage_z_map(warpTask)
    reference, round2, dapi = [ax.collections[0] for ax in fig.axes
                               if ax.get_title().startswith('round')]
    assert np.allclose(reference.get_array(), [50.0, 52.0])
    assert np.allclose(round2.get_array()[:1], [1.0])
    assert np.allclose(dapi.get_array(), [-1.0, -1.5])
    # The fov squares are centred on the stage positions, one fov wide.
    # Fov 0 is at (0, 0) and 100 px x 2 um wide.
    square = reference.get_paths()[0].vertices
    assert np.allclose(square.min(axis=0), [-100, -100])
    assert np.allclose(square.max(axis=0), [100, 100])
    plt.close('all')


def test_no_stage_z_draws_nothing():
    from types import SimpleNamespace
    from merlin.plots import acquisitionplots

    dataSet = _StageZDataSet()
    dataSet.stageZ = {}
    warpTask = SimpleNamespace(dataSet=dataSet)
    assert acquisitionplots.plot_stage_z_map(warpTask) is None
