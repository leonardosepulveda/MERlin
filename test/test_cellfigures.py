from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt

from merlin.plots import cellplots
from merlin.plots import partitionplots
from merlin.plots import registrationplots


class _DepthTask:
    """depth = z + 0.01 x + 1 for every fov."""

    def get_tissue_depth(self, fov, x, y, z):
        return np.asarray(z) + 0.01 * np.asarray(x) + 1.0

    def get_focal_tilt(self):
        return pd.Series({'gx_um_per_mm': 10.0, 'gy_um_per_mm': 3.0})


def _export_task(withZ=True):
    rng = np.random.default_rng(0)
    n = 4000
    z = rng.uniform(0, 50, n)
    x = rng.uniform(0, 400, n)
    cells = pd.DataFrame({'fov': (x // 200).astype(int),
                          'volume': 10 ** rng.normal(2.8, 0.3, n),
                          'center_x': x, 'center_y': rng.uniform(0, 400, n),
                          'depth': z + 0.01 * x + 1.0},
                         index=['c%d' % i for i in range(n)])
    if withZ:
        cells['z'] = z
    depthTask = _DepthTask()
    task = SimpleNamespace(
        parameters={'depth_task': 'depth'},
        get_analysis_name=lambda: 'export%s' % withZ,
        dataSet=SimpleNamespace(
            load_analysis_task=lambda name: depthTask,
            get_image_dimensions=lambda: (100, 100),
            get_microns_per_pixel=lambda: 2.0,
            load_dataframe_from_csv=lambda *a, **k: cells.copy()))
    return task, z


def test_cell_z_is_recovered_from_the_depth_when_not_saved():
    cellplots._cellTables.clear()
    task, z = _export_task(withZ=False)
    assert np.allclose(cellplots._cell_z(task).to_numpy(), z)
    cellplots._cellTables.clear()


def test_cell_figures_by_z_and_depth():
    cellplots._cellTables.clear()
    task, _ = _export_task()
    for draw in (cellplots.plot_volume_by_z_violin,
                 cellplots.plot_volume_histograms_by_z,
                 cellplots.plot_z_corrected_vs_z,
                 cellplots.plot_z_corrected_minus_z_map,
                 cellplots.plot_cells_per_z_corrected):
        assert draw(task) is not None
        plt.close('all')
    # Volume against z (left) and z-corrected (right), sharing y.
    fig = cellplots.plot_volume_vs_z(task)
    assert [ax.get_xlabel().split()[0] for ax in fig.axes] \
        == ['z', 'z-corrected']
    plt.close('all')
    # Each histogram line spans its bin's 5th to 95th percentile only.
    fig = cellplots.plot_volume_histograms_by_z(task)
    cells = cellplots._cells(task)
    first = fig.axes[0].lines[0].get_xdata()
    values = np.log10(cells.loc[cells['z'] < 1, 'volume'])
    low, high = np.percentile(values, [5, 95])
    assert first.min() >= low and first.max() <= high
    plt.close('all')
    cellplots._cellTables.clear()


def test_barcode_counts_leave_out_blanks():
    partitionplots.cell_counts.cache_clear()
    counts = pd.DataFrame({'GeneA': [3, 0, 1], 'GeneB': [1, 0, 0],
                           'Blank-1': [5, 2, 0]},
                          index=['c0', 'c1', 'c2'])
    codebook = SimpleNamespace(
        get_blank_indexes=lambda: [2],
        get_name_for_barcode_index=lambda i: ['GeneA', 'GeneB',
                                              'Blank-1'][i])
    class PartitionTask:
        # hashable, as cell_counts caches by task
        parameters = {'codebook_index': 0}
        dataSet = SimpleNamespace(get_codebook=lambda i: codebook,
                                  get_fovs=lambda: [0])

        def get_partitioned_barcodes(self, fov):
            return counts

    task = PartitionTask()
    cells = partitionplots.cell_counts(task)
    assert list(cells['barcodes']) == [4, 0, 1]
    assert list(cells['genes']) == [2, 0, 1]
    for kind in ('scatter', 'heatmap'):
        assert partitionplots.plot_genes_vs_barcodes(task, kind) is not None
        plt.close('all')
    cellplots._cellTables.clear()
    exportTask, _ = _export_task()
    volume = pd.DataFrame({'volume': [100.0, 200.0, 300.0]},
                          index=['c0', 'c1', 'c2'])
    exportTask.dataSet.load_dataframe_from_csv = lambda *a, **k: volume
    assert partitionplots.plot_volume_vs_barcodes(task, exportTask) \
        is not None
    plt.close('all')
    partitionplots.cell_counts.cache_clear()
    cellplots._cellTables.clear()


def test_registration_check_figures_put_this_run_beside_the_schematic():
    rounds = pd.DataFrame({
        'variant': ['raw', 'template'] * 3, 'same_peak': 0.3,
        'unrelated_peak': 0.01, 'first_dy_px': [1.0, 1.0, 2.0, 2.0, 3, 3],
        'first_dx_px': 0.5, 'last_dy_px': [1.1, 1.0, 2.0, 2.1, 3, 3],
        'last_dx_px': 0.5})
    bands = pd.DataFrame({'variant': ['raw', 'raw', 'template', 'template'],
                          'kind': ['no_overlap', 'real'] * 2,
                          'perpendicular_px': [200.0, 5.0, 150.0, 4.0]})
    report = {'recommendation': {
        'FiducialCorrelationWarp': {},
        'FiducialCorrelationWarp_reasons': ['check 1 passed: no template',
                                            'check 2: frames agree'],
        'RegisterFovNeighbors': {},
        'RegisterFovNeighbors_reasons': ['check 3 passed: beads']},
        'warnings': []}
    tables = {'round_measurements': rounds, 'band_measurements': bands}
    task = SimpleNamespace(dataSet=SimpleNamespace(
        load_dataframe_from_csv=lambda name, task: tables[name],
        load_json_analysis_result=lambda name, task: report,
        get_microns_per_pixel=lambda: 0.1))
    for check in (1, 2, 3):
        fig = registrationplots.plot_registration_check(task, check)
        # pass and fail schematics, this run, and the recommendation
        assert len(fig.axes) == 4
        assert fig.axes[2].get_title(loc='left') == 'This run'
        text = fig.axes[3].texts[0].get_text()
        assert 'check %d' % check in text
        assert 'check %d' % (check % 3 + 1) not in text
        plt.close(fig)
