"""Figures of the segmented cells, drawn from the cell table that
merlin.analysis.segment's ExportCellMetadata saves (one row per cell:
fov, volume, centre, z, and z-corrected if it has a depth_task: the
z corrected for the focal tilt and fov offsets, saved as depth). Each
function returns a matplotlib figure (or None if there is nothing to
draw); merlin.plots.registry lists them and MakeFigures saves them.
"""

import zlib

import numpy as np
import pandas
from matplotlib import patches as mpatches
from matplotlib import pyplot as plt
from scipy import stats
from mpl_toolkits.axes_grid1 import axes_size, make_axes_locatable
from shapely import geometry
from shapely.ops import unary_union

from merlin.plots import _style

#: width of the z and z-corrected bins, in microns
DEPTH_BIN_UM = 1.0
#: a z bin with fewer cells is left out of the volume-vs-z plot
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
    """Each cell's z-corrected bin, as the bin's centre, or None without
    z-corrected."""
    if 'depth' not in cells or cells['depth'].isna().all():
        return None
    return (np.floor(cells['depth'] / DEPTH_BIN_UM) + 0.5) * DEPTH_BIN_UM


def _median_band(ax, values, volume):
    """Median cell volume in each 1 um bin of values, with the 25th to
    75th percentile, for bins with at least MIN_CELLS_PER_DEPTH_BIN
    cells."""
    valueBin = (np.floor(values / DEPTH_BIN_UM) + 0.5) * DEPTH_BIN_UM
    grouped = volume.groupby(valueBin)
    summary = grouped.quantile([0.25, 0.5, 0.75]).unstack()
    summary = summary[grouped.size() >= MIN_CELLS_PER_DEPTH_BIN]
    ax.fill_between(summary.index, summary[0.25], summary[0.75],
                    color='tab:blue', alpha=0.25, lw=0,
                    label='25th to 75th percentile')
    ax.plot(summary.index, summary[0.5], color='tab:blue', label='median')


def plot_volume_vs_z(exportTask):
    """Median cell volume against the z of the cell centre (left) and
    against its z-corrected (right, when the export has it), with the
    25th to 75th percentile."""
    cells = _cells(exportTask)
    z = _cell_z(exportTask)
    hasCorrected = 'depth' in cells and cells['depth'].notna().any()
    if z is None and not hasCorrected:
        return None
    panels = ([('z of the cell centre in the stack (um)', z)]
              if z is not None else [])
    if hasCorrected:
        panels.append(('z-corrected of the cell centre (um)',
                       cells['depth']))
    fig, axes = plt.subplots(1, len(panels), figsize=(7 * len(panels), 5),
                             sharey=True, squeeze=False)
    for ax, (label, values) in zip(axes[0], panels):
        _median_band(ax, values, cells['volume'])
        ax.set_xlabel(label)
        ax.set_ylim(bottom=0)
    axes[0, 0].set_ylabel('Cell volume (um$^3$)')
    axes[0, 0].legend()
    fig.suptitle('Cell volume against z and z-corrected (%g um bins with '
                 'at least %i cells)' % (DEPTH_BIN_UM,
                                         MIN_CELLS_PER_DEPTH_BIN))
    return fig


def plot_cells_per_z_corrected(exportTask):
    """Number of cells in each z-corrected bin."""
    cells = _cells(exportTask)
    depthBin = _depth_bins(cells)
    if depthBin is None:
        return None
    counts = depthBin.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(counts.index, counts.values, width=DEPTH_BIN_UM,
           color='slategray')
    ax.set_xlabel('z-corrected (um)')
    ax.set_ylabel('Number of cells')
    ax.set_title('Cells per %g um of z-corrected (%i cells)'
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


#: percentiles of cells per fov of the example fovs, one figure each
EXAMPLE_PERCENTILES = (25, 50, 75)


def _example_fovs(cells: pandas.DataFrame) -> dict:
    """The fovs whose number of cells is at each of EXAMPLE_PERCENTILES
    of the fovs that have cells."""
    counts = cells['fov'].value_counts().sort_values(kind='stable')
    if counts.empty:
        return {}
    chosen = {}
    for percentile in EXAMPLE_PERCENTILES:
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


def _feature_color(featureId) -> tuple:
    """A colour for a cell, the same in every panel and every run."""
    rng = np.random.default_rng(zlib.crc32(str(featureId).encode()))
    return tuple(rng.uniform(0.2, 1, 3))


def _cut_segments(polygons, line) -> list:
    """The (start, end) stretches, along the line, where it crosses the
    polygons."""
    segments = []
    for polygon in polygons:
        cut = polygon.intersection(line)
        for part in getattr(cut, 'geoms', [cut]):
            if isinstance(part, geometry.LineString) and not part.is_empty:
                segments.append((part.coords[0], part.coords[-1]))
    return segments


def plot_fov_example(exportTask, percentile: int):
    """DAPI of the fov at the given percentile of cells per fov, at the
    z plane with the most cells, with the cells of that plane filled and
    outlined. Below it, the z stack cut along the middle row (x-z), and
    right of it, along the middle column (z-y), with the stretch of each
    cell that crosses that line drawn in every plane, in the cell's
    colour. Dotted: the area no neighbour overlaps. The image is the one
    cellpose segmented (flat-field corrected and warped)."""
    cells = _cells(exportTask)
    examples = _example_fovs(cells)
    segmentTask = exportTask.segmentTask
    imageTask = _image_task(segmentTask)
    if percentile not in examples or imageTask is None:
        return None
    fov, count = examples[percentile]
    dataSet = exportTask.dataSet
    channel = dataSet.get_data_organization().get_data_channel_index(
        imageTask.parameters['channel_1_name'])
    alignTask = dataSet.load_analysis_task(
        imageTask.parameters['global_align_task'])
    featureDB = segmentTask.get_feature_database()
    micronsPerPixel = dataSet.get_microns_per_pixel()

    # The feature z indexes are the fov's z positions the segmentation
    # channel also has (CellPoseSegmentSAM).
    zPositions = np.array(dataSet.get_z_positions(fov))
    zSegment = np.array(dataSet.get_z_positions_segmentation(fov))
    keep = np.isin(zSegment, zPositions)
    retained = zSegment[keep]
    stack = imageTask._read_image_stack(fov, channel)[keep]
    planes = [featureDB.read_feature_ids_and_boundaries_at_z(z, fov)
              for z in range(len(retained))]
    planes = [[(i, [p for p in polygons if not p.is_empty])
               for i, polygons in zip(*plane)] for plane in planes]
    planes = [[(i, polygons) for i, polygons in plane if polygons]
              for plane in planes]
    zIndex = int(np.argmax([len(plane) for plane in planes]))

    nZ, height, width = stack.shape
    x0, y0 = alignTask.fov_coordinates_to_global(fov, (0, 0))
    x1, y1 = x0 + width * micronsPerPixel, y0 + height * micronsPerPixel
    xMid, yMid = (x0 + x1) / 2, (y0 + y1) / 2
    # Plane edges halfway between z positions, so uneven steps show.
    zEdges = np.concatenate([
        [retained[0] - (retained[1] - retained[0]) / 2 if nZ > 1
         else retained[0] - 0.5],
        (retained[1:] + retained[:-1]) / 2,
        [retained[-1] + (retained[-1] - retained[-2]) / 2 if nZ > 1
         else retained[-1] + 0.5]])
    low, high = np.percentile(stack, [1, 99.8])
    grayArgs = dict(cmap='gray', vmin=low, vmax=high)
    overlapUm = _overlap_px(dataSet) * micronsPerPixel
    zSpan = zEdges[-1] - zEdges[0]

    # The side views hang off the top view, sized in microns, so all
    # three are at the same scale and their edges line up.
    sizeXY = x1 - x0
    fig = plt.figure(figsize=(10, 10 * (y1 - y0 + zSpan) / (sizeXY + zSpan)
                              + 1))
    topAx = fig.add_subplot(1, 1, 1)
    topAx.set_aspect('equal')
    divider = make_axes_locatable(topAx)
    xzAx = divider.append_axes('bottom', size=axes_size.Scaled(zSpan),
                               pad=0.1, sharex=topAx)
    zyAx = divider.append_axes('right', size=axes_size.Scaled(zSpan),
                               pad=0.1, sharey=topAx)

    # Top view. Row 0 at the top: pixel rows grow with y.
    topAx.imshow(stack[zIndex], extent=(x0, x1, y1, y0),
                 interpolation='nearest', **grayArgs)
    for featureId, polygons in planes[zIndex]:
        color = _feature_color(featureId)
        for polygon in polygons:
            px, py = polygon.exterior.xy
            topAx.fill(px, py, color=color, alpha=0.2, lw=0)
            topAx.plot(px, py, color=color, lw=0.6)
    # Side views, z growing down (x-z) and right (z-y).
    xzAx.pcolormesh(np.linspace(x0, x1, width + 1), zEdges,
                    stack[:, height // 2, :], shading='flat', **grayArgs)
    zyAx.pcolormesh(zEdges, np.linspace(y0, y1, height + 1),
                    stack[:, :, width // 2].T, shading='flat', **grayArgs)
    rowLine = geometry.LineString([(x0, yMid), (x1, yMid)])
    columnLine = geometry.LineString([(xMid, y0), (xMid, y1)])
    # Each cell as one outline in each side view: the union of its
    # stretches along the cut line, one per plane, each plane's height.
    sideCells = {'xz': {}, 'zy': {}}
    for z, plane in enumerate(planes):
        for featureId, polygons in plane:
            for (a, _), (b, _) in _cut_segments(polygons, rowLine):
                sideCells['xz'].setdefault(featureId, []).append(
                    geometry.box(min(a, b), zEdges[z], max(a, b),
                                 zEdges[z + 1]))
            for (_, a), (_, b) in _cut_segments(polygons, columnLine):
                sideCells['zy'].setdefault(featureId, []).append(
                    geometry.box(zEdges[z], min(a, b), zEdges[z + 1],
                                 max(a, b)))
    for ax, view in ((xzAx, 'xz'), (zyAx, 'zy')):
        for featureId, boxes in sideCells[view].items():
            color = _feature_color(featureId)
            shape = unary_union(boxes)
            for polygon in getattr(shape, 'geoms', [shape]):
                px, py = polygon.exterior.xy
                ax.fill(px, py, color=color, alpha=0.2, lw=0)
                ax.plot(px, py, color=color, lw=0.6)

    # Where the side views cut, and the plane the top view shows.
    lineArgs = dict(color='w', lw=0.8, alpha=0.8)
    topAx.axhline(yMid, **lineArgs)
    topAx.axvline(xMid, **lineArgs)
    xzAx.axhline(retained[zIndex], **lineArgs)
    zyAx.axvline(retained[zIndex], **lineArgs)
    # The area no neighbour overlaps, in all three views.
    dotted = dict(color='w', lw=1.5, ls=':')
    topAx.add_patch(mpatches.Rectangle(
        (x0 + overlapUm, y0 + overlapUm), sizeXY - 2 * overlapUm,
        y1 - y0 - 2 * overlapUm, fill=False, **dotted))
    for x in (x0 + overlapUm, x1 - overlapUm):
        xzAx.axvline(x, **dotted)
    for y in (y0 + overlapUm, y1 - overlapUm):
        zyAx.axhline(y, **dotted)

    topAx.set_xlim(x0, x1)
    topAx.set_ylim(y1, y0)
    xzAx.set_ylim(zEdges[-1], zEdges[0])
    zyAx.set_xlim(zEdges[0], zEdges[-1])
    topAx.tick_params(labelbottom=False, labelleft=False, left=False,
                      bottom=False)
    zyAx.tick_params(labelleft=False, left=False)
    xzAx.tick_params(left=True, labelbottom=False, bottom=False)
    xzAx.set_ylabel('z (um)')
    zyAx.set_xlabel('z (um)')
    topAx.set_title('Fov %i, %ith percentile of cells per fov (%i cells); '
                    'z %.1f um, %i cells in this plane'
                    % (fov, percentile, count, retained[zIndex],
                       len(planes[zIndex])))
    return fig


#: bins per side of the in-fov volume maps, one figure each
IN_FOV_BINS = (32, 64, 100)


def _in_fov_positions(exportTask):
    """Each cell's (column, row) in its fov, in pixels, its volume and
    z-corrected, for the cells whose centre falls inside their fov. A cell's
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
    overlaps outlined. Beside it, the median volume against z-corrected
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
        xAx.set_ylabel('z-corrected (um)')
        yAx = fig.add_subplot(grid[0, 1], sharey=topAx)
        yAx.imshow(side['y'], extent=(depthEdges[0], depthEdges[-1],
                                      height, 0), **imageArgs)
        yAx.set_xlabel('z-corrected (um)')
        yAx.tick_params(labelleft=False)
        plt.setp(topAx.get_xticklabels(), visible=False)
        _style.colorbar(image, yAx, 'Median cell volume (um$^3$)')
    else:
        topAx.set_xlabel('Column (pixels)')
        _style.colorbar(image, topAx, 'Median cell volume (um$^3$)')
    return fig


#: bin width of the cell z (stack z of the cell centre), in microns
Z_BIN_UM = 1.0
#: the histogram lines of plot_volume_histograms_by_z span these
#: percentiles of each z bin's volumes
LINE_PERCENTILES = (5, 95)


def _depth_task(exportTask):
    name = exportTask.parameters.get('depth_task')
    return exportTask.dataSet.load_analysis_task(name) if name else None


def _cell_z(exportTask):
    """The z of each cell's centre in its fov's z stack (microns), or None.
    Exports from before the z column was saved: recovered from the depth,
    which is the z plus a term of the cell's fov and x, y
    (CombineCleanedBoundaries.get_tissue_depth)."""
    cells = _cells(exportTask)
    if 'z' in cells:
        return cells['z']
    depthTask = _depth_task(exportTask)
    if depthTask is None or 'depth' not in cells:
        return None
    return cells['depth'] - depthTask.get_tissue_depth(
        cells['fov'].to_numpy(), cells['center_x'].to_numpy(),
        cells['center_y'].to_numpy(), np.zeros(len(cells)))


def _volume_by_z(exportTask):
    """(bin centres, log10 volumes per bin) of the z bins with at least
    MIN_CELLS_PER_DEPTH_BIN cells, or None."""
    z = _cell_z(exportTask)
    if z is None:
        return None
    volume = _cells(exportTask)['volume']
    keep = z.notna() & (volume > 0)
    zBin = (np.floor(z[keep] / Z_BIN_UM) + 0.5) * Z_BIN_UM
    groups = [(c, np.log10(v.to_numpy()))
              for c, v in volume[keep].groupby(zBin)
              if len(v) >= MIN_CELLS_PER_DEPTH_BIN]
    return groups or None


def _log_volume_ticks(axis):
    ticks = [10, 30, 100, 300, 1000, 3000, 10000]
    axis.set_ticks(np.log10(ticks))
    axis.set_ticklabels([str(t) for t in ticks])


def plot_volume_by_z_violin(exportTask):
    """Cell volume against the z of the cell centre, one violin per z
    bin."""
    groups = _volume_by_z(exportTask)
    if groups is None:
        return None
    centres = [c for c, _ in groups]
    fig, ax = plt.subplots(figsize=(max(8, 0.22 * len(groups) + 2), 5))
    parts = ax.violinplot([v for _, v in groups], centres,
                          widths=0.85 * Z_BIN_UM, showmedians=True,
                          showextrema=False)
    for body in parts['bodies']:
        body.set_facecolor('tab:blue')
        body.set_alpha(0.5)
    parts['cmedians'].set_color('tab:blue')
    _log_volume_ticks(ax.yaxis)
    ax.set_xlabel('z of the cell centre in the stack (um)')
    ax.set_ylabel('Cell volume (um$^3$, log scale)')
    ax.set_title('Cell volume by z (%g um bins with at least %i cells; '
                 'line: median)' % (Z_BIN_UM, MIN_CELLS_PER_DEPTH_BIN))
    return fig


def plot_volume_histograms_by_z(exportTask):
    """The histogram of cell volume in each z bin as a line drawn at its
    z, between that bin's LINE_PERCENTILES."""
    groups = _volume_by_z(exportTask)
    if groups is None:
        return None
    allValues = np.concatenate([v for _, v in groups])
    edges = np.linspace(*np.percentile(allValues, [0.5, 99.5]), 61)
    centresX = (edges[:-1] + edges[1:]) / 2
    densities = [np.histogram(v, edges, density=True)[0] for _, v in groups]
    height = 2.5 * Z_BIN_UM / max(d.max() for d in densities)
    cmap = plt.get_cmap('viridis')
    zs = [c for c, _ in groups]
    fig, ax = plt.subplots(figsize=(8, 9))
    for (z, values), density in zip(groups, densities):
        low, high = np.percentile(values, LINE_PERCENTILES)
        inside = (centresX >= low) & (centresX <= high)
        ax.plot(centresX[inside], z + height * density[inside], lw=1,
                color=cmap((z - zs[0]) / max(zs[-1] - zs[0], 1)))
    _log_volume_ticks(ax.xaxis)
    ax.set_xlabel('Cell volume (um$^3$, log scale)')
    ax.set_ylabel('z of the cell centre in the stack (um)')
    ax.set_title('Histogram of cell volume in each %g um z bin, drawn at '
                 'its z,\nfrom its %ith to its %ith percentile'
                 % ((Z_BIN_UM,) + LINE_PERCENTILES))
    return fig


def plot_z_corrected_vs_z(exportTask):
    """Schematic of what z and z-corrected are (left), then z-corrected
    against z of every cell, and the histogram of their difference."""
    z = _cell_z(exportTask)
    cells = _cells(exportTask)
    if z is None or 'depth' not in cells or cells['depth'].isna().all():
        return None
    keep = z.notna() & cells['depth'].notna()
    z, depth = z[keep].to_numpy(), cells['depth'][keep].to_numpy()
    difference = depth - z
    fig, (sx, ax, bx) = plt.subplots(
        1, 3, figsize=(22, 6.5), gridspec_kw={'width_ratios': [1.6, 1, 1]})
    if _depth_task(exportTask) is not None:
        _side_view(sx, exportTask)
    else:
        sx.axis('off')
    span = [min(z.min(), depth.min()), max(z.max(), depth.max())]
    _, _, _, image = ax.hist2d(z, depth, bins=100, range=[span, span],
                               cmap='viridis', norm='log')
    ax.plot(span, span, 'w--', lw=1, label='z-corrected = z')
    _style.colorbar(image, ax, 'Number of cells')
    ax.set_aspect('equal')
    ax.set_xlabel('z of the cell centre in the stack (um)')
    ax.set_ylabel('z-corrected of the cell centre (um)')
    ax.set_title('z-corrected against z (%i cells)' % len(z))
    ax.legend(loc='upper left')
    low, median, high = np.percentile(difference, [1, 50, 99])
    bx.hist(difference, bins=np.linspace(*np.percentile(difference,
                                                        [0.1, 99.9]), 101),
            color='slategray')
    for value, style in ((low, ':'), (median, '--'), (high, ':')):
        bx.axvline(value, color='crimson', ls=style, lw=1)
    bx.set_xlabel('z-corrected - z (um)')
    bx.set_ylabel('Number of cells')
    bx.set_title('z-corrected - z: median %.2f um; 98%% of cells within %.2f '
                 'to %.2f um' % (median, low, high))
    return fig


def plot_z_corrected_minus_z_map(exportTask):
    """Median z-corrected minus z over the whole sample."""
    z = _cell_z(exportTask)
    if z is None or 'depth' not in _cells(exportTask):
        return None
    return _spatial_map(exportTask,
                        lambda c: (c['depth'] - z).to_numpy(), 'median',
                        'z-corrected - z (um)', 'Median z-corrected minus '
                        'z of the cells', 'RdBu_r')


def _side_view(ax, exportTask):
    """Schematic of z against z-corrected: three neighbouring fovs
    seen from the side, with the run's fitted tilt (x component). The
    section is drawn flat and each fov's image planes tilted against it,
    each stack centred at the same tissue height, without the small
    residual offset of each fov."""
    depthTask = _depth_task(exportTask)
    tiltPerMm = depthTask.get_focal_tilt()['gx_um_per_mm']
    slope = tiltPerMm / 1000
    dataSet = exportTask.dataSet
    fovUm = dataSet.get_image_dimensions()[0] \
        * dataSet.get_microns_per_pixel()
    planes = np.arange(0, 51, 10)

    def depth(x, zPlane, centre):
        return zPlane + slope * (x - centre)

    ax.set_facecolor('#f4f4f4')
    ax.axhspan(0, 50, color='#f3d9c4', zorder=0)
    ax.text(5, 51, 'tissue section (drawn flat)', fontsize=9, va='bottom')
    colours = ['tab:blue', 'tab:orange', 'tab:green']
    for i, colour in enumerate(colours):
        left = i * fovUm
        centre = left + fovUm / 2
        x = np.array([left, left + fovUm])
        for zPlane in planes:
            ax.plot(x, depth(x, zPlane, centre), color=colour, lw=1.2)
        ax.text(centre, -6, 'fov %d' % (i + 1), color=colour, ha='center')
        ax.axvline(left, color='0.6', lw=0.6, ls=':')
    for zPlane in planes:
        ax.text(-4, depth(0, zPlane, fovUm / 2), 'z = %d' % zPlane,
                ha='right', va='center', fontsize=8, color=colours[0])
    centre2 = 1.5 * fovUm
    for x in (fovUm + 15, 2 * fovUm - 15):
        d = depth(x, 25, centre2)
        ax.plot(x, d, 'o', ms=10, mfc='none', mec='k', mew=1.8)
        ax.annotate('z = 25 um\nz-corrected = %.1f um' % d, (x, d),
                    xytext=(0, 28), textcoords='offset points',
                    ha='center', fontsize=9,
                    arrowprops=dict(arrowstyle='-', color='k'))
    seam = 2 * fovUm
    d = depth(seam, 25, centre2)
    ax.plot(seam, d, 's', ms=7, color='k')
    ax.annotate('same point at the seam:\nz = 25.0 in fov 2,\nz = %.1f in '
                'fov 3' % (d - slope * (seam - 2.5 * fovUm)), (seam, d),
                xytext=(20, -60), textcoords='offset points', fontsize=9,
                arrowprops=dict(arrowstyle='->', color='k'))
    ax.set_xlim(-45, 3 * fovUm + 10)
    ax.set_ylim(-9, 60)
    ax.set_xlabel('x across three fovs (um)')
    ax.set_ylabel('z-corrected (um)')
    ax.set_title('Schematic, side view: the image planes (lines, stack z) '
                 'are\ntilted against the section by %.1f um per mm (this '
                 'run\'s fit),\n%.1f um across a fov; heights stretched'
                 % (tiltPerMm, slope * fovUm), fontsize=10, loc='left')
