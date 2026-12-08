"""Figures of the segmented cells, drawn from the cell table that
merlin.analysis.segment's ExportCellMetadata saves (one row per cell:
fov, volume, centre, and tissue depth if it has a depth_task). Each
function returns a matplotlib figure (or None if there is nothing to
draw); merlin.plots.registry lists them and MakeFigures saves them.
"""

import numpy as np
import pandas
from matplotlib import pyplot as plt
from scipy import stats

from merlin.plots import _style

#: width of the tissue-depth bins, in microns
DEPTH_BIN_UM = 1.0
#: a depth bin with fewer cells is left out of the volume-vs-depth plot
MIN_CELLS_PER_DEPTH_BIN = 10
#: the whole-sample maps split each fov into this many bins per side
BINS_PER_FOV = 8

_cellTables = {}


def _cells(exportTask) -> pandas.DataFrame:
    """The cell table of exportTask, read once per task."""
    name = exportTask.get_analysis_name()
    if name not in _cellTables:
        _cellTables.clear()
        _cellTables[name] = exportTask.dataSet.load_dataframe_from_csv(
            'feature_metadata', exportTask, index_col=0)
    return _cellTables[name]


def plot_volume_distribution(exportTask):
    """Histogram of cell volume, on log-spaced bins."""
    volume = _cells(exportTask)['volume']
    volume = volume[volume > 0]
    if volume.empty:
        return None
    fig, ax = plt.subplots(figsize=(7, 5))
    bins = np.logspace(np.log10(volume.min()), np.log10(volume.max()), 80)
    ax.hist(volume, bins=bins, color='slategray')
    median = volume.median()
    ax.axvline(median, color='crimson', ls='--',
               label='median %.0f um$^3$' % median)
    ax.set_xscale('log')
    ax.set_xlabel('Cell volume (um$^3$)')
    ax.set_ylabel('Number of cells')
    ax.set_title('Cell volume (%i cells)' % len(volume))
    ax.legend()
    return fig


def _depth_bins(cells: pandas.DataFrame):
    """Each cell's depth bin, as the bin's centre, or None without
    depth."""
    if 'depth' not in cells or cells['depth'].isna().all():
        return None
    return (np.floor(cells['depth'] / DEPTH_BIN_UM) + 0.5) * DEPTH_BIN_UM


def plot_volume_vs_depth(exportTask):
    """Median cell volume in each tissue-depth bin, with the 25th to
    75th percentile."""
    cells = _cells(exportTask)
    depthBin = _depth_bins(cells)
    if depthBin is None:
        return None
    grouped = cells['volume'].groupby(depthBin)
    summary = grouped.quantile([0.25, 0.5, 0.75]).unstack()
    summary = summary[grouped.size() >= MIN_CELLS_PER_DEPTH_BIN]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.fill_between(summary.index, summary[0.25], summary[0.75],
                    color='tab:blue', alpha=0.25, lw=0,
                    label='25th to 75th percentile')
    ax.plot(summary.index, summary[0.5], color='tab:blue', label='median')
    ax.set_xlabel('Tissue depth (um)')
    ax.set_ylabel('Cell volume (um$^3$)')
    ax.set_ylim(bottom=0)
    ax.set_title('Cell volume against tissue depth (%g um bins with at '
                 'least %i cells)' % (DEPTH_BIN_UM, MIN_CELLS_PER_DEPTH_BIN))
    ax.legend()
    return fig


def plot_cells_per_depth(exportTask):
    """Number of cells in each tissue-depth bin."""
    cells = _cells(exportTask)
    depthBin = _depth_bins(cells)
    if depthBin is None:
        return None
    counts = depthBin.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(counts.index, counts.values, width=DEPTH_BIN_UM,
           color='slategray')
    ax.set_xlabel('Tissue depth (um)')
    ax.set_ylabel('Number of cells')
    ax.set_title('Cells per %g um of tissue depth (%i cells)'
                 % (DEPTH_BIN_UM, counts.sum()))
    return fig


def _spatial_map(exportTask, values, statistic, label, title, cmap):
    """Whole-sample map of the cells' values in square bins of 1 /
    BINS_PER_FOV of a fov, y up as in the segmentation overview."""
    cells = _cells(exportTask)
    if cells.empty:
        return None
    dataSet = exportTask.dataSet
    binUm = dataSet.get_image_dimensions()[0] \
        * dataSet.get_microns_per_pixel() / BINS_PER_FOV
    x, y = cells['center_x'].to_numpy(), cells['center_y'].to_numpy()
    xEdges = np.arange(x.min(), x.max() + binUm, binUm)
    yEdges = np.arange(y.min(), y.max() + binUm, binUm)
    result = stats.binned_statistic_2d(
        x, y, values(cells), statistic=statistic, bins=[xEdges, yEdges])
    grid = result.statistic.T
    if statistic == 'count':
        grid = np.where(grid > 0, grid, np.nan)
    # A few bins of one or two odd cells must not set the colour scale.
    low, high = np.nanpercentile(grid, [2, 98])
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(grid, origin='lower', cmap=cmap, vmin=low, vmax=high,
                      extent=(xEdges[0], xEdges[-1], yEdges[0], yEdges[-1]),
                      interpolation='nearest')
    _style.colorbar(image, ax, label)
    ax.set_aspect('equal')
    ax.set_xlabel('x (microns)')
    ax.set_ylabel('y (microns)')
    ax.set_title('%s, in %.0f x %.0f um bins (1/%i of a fov); colours '
                 'span the 2nd to 98th percentile of the bins'
                 % (title, binUm, binUm, BINS_PER_FOV))
    return fig


def plot_volume_map(exportTask):
    """Median cell volume over the whole sample."""
    return _spatial_map(exportTask, lambda c: c['volume'].to_numpy(),
                        'median', 'Median cell volume (um$^3$)',
                        'Median cell volume', 'viridis')


def plot_cell_count_map(exportTask):
    """Number of cells over the whole sample."""
    return _spatial_map(exportTask, lambda c: c['volume'].to_numpy(),
                        'count', 'Number of cells', 'Number of cells',
                        'magma')


def _example_fovs(cells: pandas.DataFrame) -> dict:
    """The fovs whose number of cells is the 25th, 50th and 75th
    percentile of the fovs that have cells."""
    counts = cells['fov'].value_counts().sort_values(kind='stable')
    if counts.empty:
        return {}
    chosen = {}
    for percentile in (25, 50, 75):
        index = int(round(percentile / 100 * (len(counts) - 1)))
        chosen[percentile] = (int(counts.index[index]),
                              int(counts.iloc[index]))
    return chosen


def _image_task(segmentTask):
    """The task that segmented the images: segmentTask itself, or the
    segment_task it refined (e.g. RefineCellDatabases)."""
    task = segmentTask
    while not hasattr(task, 'read_image_plane'):
        name = task.parameters.get('segment_task')
        if name is None:
            return None
        task = task.dataSet.load_analysis_task(name)
    return task


def plot_fov_examples(exportTask):
    """DAPI of three fovs, at the middle z plane, with the cells of that
    plane filled and outlined: the fovs with the 25th, 50th and 75th
    percentile of the number of cells per fov. The image is the one
    cellpose segmented (flat-field corrected and warped)."""
    cells = _cells(exportTask)
    examples = _example_fovs(cells)
    segmentTask = exportTask.segmentTask
    imageTask = _image_task(segmentTask)
    if not examples or imageTask is None:
        return None
    dataSet = exportTask.dataSet
    channel = dataSet.get_data_organization().get_data_channel_index(
        imageTask.parameters['channel_1_name'])
    alignTask = dataSet.load_analysis_task(
        imageTask.parameters['global_align_task'])
    featureDB = segmentTask.get_feature_database()
    micronsPerPixel = dataSet.get_microns_per_pixel()
    rng = np.random.default_rng(0)

    fig, axes = plt.subplots(1, len(examples),
                             figsize=(6 * len(examples), 6.5))
    for ax, (percentile, (fov, count)) in zip(np.atleast_1d(axes),
                                              examples.items()):
        # The feature z indexes are the fov's z positions the
        # segmentation channel also has (CellPoseSegmentSAM).
        zPositions = np.array(dataSet.get_z_positions(fov))
        zSegment = np.array(dataSet.get_z_positions_segmentation(fov))
        retained = zSegment[np.isin(zSegment, zPositions)]
        zIndex = len(retained) // 2
        image = imageTask.read_image_plane(fov, channel, retained[zIndex])
        low, high = np.percentile(image, [1, 99.8])
        x0, y0 = alignTask.fov_coordinates_to_global(fov, (0, 0))
        height, width = image.shape
        x1, y1 = x0 + width * micronsPerPixel, y0 + height * micronsPerPixel
        # Row 0 at the top: pixel rows grow with y.
        ax.imshow(image, cmap='gray', vmin=low, vmax=high,
                  extent=(x0, x1, y1, y0), interpolation='nearest')
        nCells = 0
        for polygons in featureDB.read_feature_boundaries_at_z(zIndex, fov):
            polygons = [p for p in polygons if not p.is_empty]
            if not polygons:
                continue
            nCells += 1
            color = rng.uniform(0.2, 1, 3)
            for polygon in polygons:
                px, py = polygon.exterior.xy
                ax.fill(px, py, color=color, alpha=0.2, lw=0)
                ax.plot(px, py, color=color, lw=0.6)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title('fov %i, %ith percentile (%i cells); z %.1f um, %i '
                     'cells in this plane'
                     % (fov, percentile, count, retained[zIndex], nCells))
    return fig


#: bins per side of the in-fov volume maps, one figure each
IN_FOV_BINS = (16, 32, 64, 100)


def _in_fov_positions(exportTask):
    """Each cell's (column, row) in its fov, in pixels, its volume and
    depth, for the cells whose centre falls inside their fov. A cell's
    position in the fov is its centre minus the fov's position in the
    global alignment the segmentation used."""
    cells = _cells(exportTask)
    imageTask = _image_task(exportTask.segmentTask)
    if cells.empty or imageTask is None:
        return None
    dataSet = exportTask.dataSet
    alignTask = dataSet.load_analysis_task(
        imageTask.parameters['global_align_task'])
    micronsPerPixel = dataSet.get_microns_per_pixel()
    width, height = dataSet.get_image_dimensions()
    origins = {fov: alignTask.fov_coordinates_to_global(fov, (0, 0))
               for fov in cells['fov'].unique()}
    origin = np.array([origins[f] for f in cells['fov']])
    col = (cells['center_x'].to_numpy() - origin[:, 0]) / micronsPerPixel
    row = (cells['center_y'].to_numpy() - origin[:, 1]) / micronsPerPixel
    inside = (col >= 0) & (col < width) & (row >= 0) & (row < height)
    depth = cells['depth'].to_numpy() if 'depth' in cells \
        else np.full(len(cells), np.nan)
    return (col[inside], row[inside], cells['volume'].to_numpy()[inside],
            depth[inside], width, height)


def _overlap_px(dataSet) -> float:
    """Width, in pixels, of the band a fov shares with each neighbour."""
    from merlin.analysis.globalalign import _nominal_positions_and_overlap

    overlapFraction = _nominal_positions_and_overlap(dataSet, None)[4]
    return overlapFraction * dataSet.get_image_dimensions()[0]


def plot_volume_within_fov(exportTask, nBins: int):
    """Median cell volume by where the cell's centre falls in its fov,
    all fovs pooled, in nBins x nBins bins, with the area no neighbour
    overlaps outlined. Beside it, the median volume against tissue depth
    along x (below) and along y (right), as side views of the fov."""
    positions = _in_fov_positions(exportTask)
    if positions is None:
        return None
    col, row, volume, depth, width, height = positions
    colEdges = np.linspace(0, width, nBins + 1)
    rowEdges = np.linspace(0, height, nBins + 1)
    top = stats.binned_statistic_2d(row, col, volume, 'median',
                                    bins=[rowEdges, colEdges]).statistic
    hasDepth = np.isfinite(depth).any()
    if hasDepth:
        known = np.isfinite(depth)
        depthEdges = np.arange(np.floor(depth[known].min()),
                               np.ceil(depth[known].max()) + DEPTH_BIN_UM,
                               DEPTH_BIN_UM)
        side = {
            'x': stats.binned_statistic_2d(
                depth[known], col[known], volume[known], 'median',
                bins=[depthEdges, colEdges]).statistic,
            'y': stats.binned_statistic_2d(
                row[known], depth[known], volume[known], 'median',
                bins=[rowEdges, depthEdges]).statistic}
    # One colour scale for all panels, from the bins inside the area no
    # neighbour overlaps: cells cut by the frame edge are small and would
    # otherwise set the scale (they saturate dark instead).
    overlap = _overlap_px(exportTask.dataSet)
    colCentres = (colEdges[:-1] + colEdges[1:]) / 2
    rowCentres = (rowEdges[:-1] + rowEdges[1:]) / 2
    inner = np.ix_((rowCentres > overlap) & (rowCentres < height - overlap),
                   (colCentres > overlap) & (colCentres < width - overlap))
    low, high = np.nanpercentile(top[inner], [2, 98])
    imageArgs = dict(cmap='viridis', vmin=low, vmax=high, aspect='auto',
                     interpolation='nearest')

    fig = plt.figure(figsize=(9, 9))
    grid = fig.add_gridspec(2, 2, width_ratios=[4, 1],
                            height_ratios=[4, 1], wspace=0.05, hspace=0.05)
    topAx = fig.add_subplot(grid[0, 0])
    # Row 0 at the top, as the camera image.
    image = topAx.imshow(top, extent=(0, width, height, 0), **imageArgs)
    topAx.add_patch(plt.Rectangle(
        (overlap, overlap), width - 2 * overlap, height - 2 * overlap,
        fill=False, edgecolor='w', lw=1.5, ls='--',
        label='not overlapped by a neighbour'))
    topAx.legend(loc='upper left', fontsize=8, framealpha=0.6)
    topAx.set_ylabel('Row (pixels)')
    topAx.set_title('Median cell volume by position in the fov, all fovs '
                    'pooled (%i x %i bins, %.0f cells per bin); colours '
                    'span the 2nd to 98th percentile inside the dashed area'
                    % (nBins, nBins, len(volume) / nBins ** 2))
    if hasDepth:
        xAx = fig.add_subplot(grid[1, 0], sharex=topAx)
        xAx.imshow(side['x'], extent=(0, width, depthEdges[-1],
                                      depthEdges[0]), **imageArgs)
        xAx.set_xlabel('Column (pixels)')
        xAx.set_ylabel('Depth (um)')
        yAx = fig.add_subplot(grid[0, 1], sharey=topAx)
        yAx.imshow(side['y'], extent=(depthEdges[0], depthEdges[-1],
                                      height, 0), **imageArgs)
        yAx.set_xlabel('Depth (um)')
        yAx.tick_params(labelleft=False)
        plt.setp(topAx.get_xticklabels(), visible=False)
        _style.colorbar(image, yAx, 'Median cell volume (um$^3$)')
    else:
        topAx.set_xlabel('Column (pixels)')
        _style.colorbar(image, topAx, 'Median cell volume (um$^3$)')
    return fig
