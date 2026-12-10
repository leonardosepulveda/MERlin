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



def test_drift_figures_span_1_2_times_the_largest_value(monkeypatch):
    import pytest
    import numpy as np
    import pandas as pd
    from matplotlib import pyplot as plt
    from merlin.plots import warpplots
    drift = pd.DataFrame({'fov': [0, 1, 0, 1], 'round': ['1', '1', '2', '2'],
                          'roundIndex': [0, 0, 1, 1],
                          'x_shift': [1.0, 2.0, -3.0, 250.0],
                          'y_shift': [0.5, -1.0, 4.0, -100.0]})
    drift['distance'] = np.hypot(drift['x_shift'], drift['y_shift'])
    monkeypatch.setattr(warpplots, '_load_drift_dataframe',
                        lambda task: drift)

    ax = warpplots.plot_shift_vectors(None).axes[0]
    assert ax.get_xlim() == pytest.approx((-300, 300))
    assert ax.get_ylim() == pytest.approx((-300, 300))
    ax = warpplots.plot_shift_distance_histogram(None).axes[0]
    assert ax.get_xlim() == pytest.approx((0, 1.2 * drift['distance'].max()))
    tallest = max(p.get_height() for p in ax.patches)
    assert ax.get_ylim() == pytest.approx((0, 1.2 * tallest))
    assert warpplots.plot_shift_deviation_heatmap(None) is not None
    plt.close('all')
