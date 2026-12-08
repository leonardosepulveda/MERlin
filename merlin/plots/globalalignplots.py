"""Figures for merlin.analysis.globalalign's LeastSquaresGlobalAlignment.
Each function returns a matplotlib figure (or None if there is nothing
to draw); merlin.plots.registry lists them and MakeFigures saves them.
"""

import numpy as np
import pandas as pd
import matplotlib.patches as mpatches
from matplotlib import pyplot as plt

from merlin.plots import _style


def plot_direction_reliability(alignTask):
    """Per-direction deviation scatter -- ``measured_xy - nominal_xy``
    for every KEPT correspondence, colored by direction. A tight cluster
    for a direction means that direction's registration is reproducible;
    mirrors the real-data comparison in the sibling MERci project's
    `notebooks/tests/compare_stitching_correction_methods.ipynb` (section
    7), which is what first showed this dataset's error is a real,
    per-direction bias rather than noise.
    """
    correspondenceDF = alignTask.dataSet.load_dataframe_from_csv(
        'neighbor_correspondences', alignTask)
    kept = correspondenceDF[correspondenceDF['kept']]
    if kept.empty:
        return

    dx = kept['measured_x'] - kept['nominal_x']
    dy = kept['measured_y'] - kept['nominal_y']
    directionColors = {'+x': 'tab:orange', '-x': 'tab:green',
                       '+y': 'tab:blue', '-y': 'tab:red'}

    fig, ax = plt.subplots(figsize=(6, 6))
    for direction, color in directionColors.items():
        mask = (kept['direction'] == direction).to_numpy()
        if mask.any():
            ax.scatter(dx[mask], dy[mask], s=14, alpha=0.6, color=color,
                      label=direction)
    ax.axhline(0, color='0.85', lw=0.8, zorder=0)
    ax.axvline(0, color='0.85', lw=0.8, zorder=0)
    # Same span on both axes, so the plot is square.
    limit = 1.05 * max(dx.abs().max(), dy.abs().max())
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect('equal')
    ax.set_xlabel('dx = measured - nominal (microns)')
    ax.set_ylabel('dy = measured - nominal (microns)')
    ax.set_title('Per-direction deviation (%i kept correspondences)'
                 % len(kept))
    ax.legend()
    return fig


def _frame_width_um(dataSet) -> float:
    return dataSet.get_image_dimensions()[0] * dataSet.get_microns_per_pixel()


def _boundary_rings(cornerXY, frameWidthUm) -> list:
    """The outer rings and the holes of the union of the fov boxes whose
    lower corners (pixel 0, 0) are cornerXY, as (n, 2) arrays."""
    from shapely.geometry import box
    from shapely.ops import unary_union

    union = unary_union([box(x, y, x + frameWidthUm, y + frameWidthUm)
                         for x, y in cornerXY])
    return [np.asarray(ring.coords)
            for polygon in getattr(union, 'geoms', [union])
            for ring in [polygon.exterior, *polygon.interiors]]


def plot_grid_overlay(alignTask):
    """Outline of the whole fov grid, nominal and corrected: the outer
    boundary of each grid and its holes. Same figure as the whole-grid
    slide of the stitching redesign (sibling PL004 project,
    `iteration_07_slides/make_slide_figures.ipynb`). A fov's position is
    its pixel (0, 0), as in `SimpleGlobalAlignment.fov_coordinates_to_global`.
    """
    fovs = alignTask.dataSet.get_fovs()
    frameWidthUm = _frame_width_um(alignTask.dataSet)
    nominalXY = np.array([alignTask.dataSet.get_fov_offset(f) for f in fovs])
    correctedPositions = alignTask._load_corrected_positions()
    correctedXY = np.array([correctedPositions[f] for f in fovs])
    shiftUm = np.hypot(*(correctedXY - nominalXY).T)

    fig, ax = plt.subplots(figsize=(8, 8))
    for xy, color, label in ((nominalXY, '0.6', 'nominal'),
                             (correctedXY, '#c0392b', 'corrected')):
        for i, ring in enumerate(_boundary_rings(xy, frameWidthUm)):
            ax.plot(*ring.T, color=color, lw=1.8,
                    label=label if i == 0 else None)
    allXY = np.vstack([nominalXY, correctedXY])
    margin = frameWidthUm
    ax.set_xlim(allXY[:, 0].min() - margin,
                allXY[:, 0].max() + frameWidthUm + margin)
    # Inverted, image-like (smallest y at the top), as the other grid
    # figures of this task.
    ax.set_ylim(allXY[:, 1].max() + frameWidthUm + margin,
                allXY[:, 1].min() - margin)
    ax.set_aspect('equal')
    ax.set_xlabel('x (microns)')
    ax.set_ylabel('y (microns)')
    ax.legend(loc='upper right')
    ax.set_title('Grid outline, nominal vs corrected (fov shift: mean '
                 '%.1f um, max %.1f um)' % (shiftUm.mean(), shiftUm.max()))
    return fig


def _load_overlap_correlation_edges(alignTask) -> pd.DataFrame:
    """Kept correspondences' `correlation` column, collapsed to one row
    per physical edge. An interior fov's edge is measured -- and
    correlated -- once from each side (see
    `globalpositions.sample_neighbor_correspondences`'s own docstring),
    so without this collapse the same edge would be drawn/counted
    twice; averaging the (usually 2, occasionally 1) directions'
    correlation for a shared edge keeps one value per physical overlap.
    """
    correspondenceDF = alignTask.dataSet.load_dataframe_from_csv(
        'neighbor_correspondences', alignTask)
    # correlation is NaN for every row when the task's
    # overlap_correlations parameter is off
    kept = correspondenceDF[correspondenceDF['kept']
                            & correspondenceDF['correlation'].notna()]
    if kept.empty:
        return kept
    fovA = np.minimum(kept['anchor_fov'], kept['neighbor_fov'])
    fovB = np.maximum(kept['anchor_fov'], kept['neighbor_fov'])
    edgeDF = kept.assign(fov_a=fovA, fov_b=fovB)
    return edgeDF.groupby(['fov_a', 'fov_b'], as_index=False)['correlation'].mean()


def plot_overlap_correlation_grid(alignTask):
    """The corrected grid only (no nominal comparison, unlike
    `grid_overlay`), with a line between every pair of neighbouring
    fovs colored by the Pearson correlation of their overlap region AT
    the corrected positions -- a low-correlation edge is a direct,
    visual flag that the correction (or the underlying registration)
    may be wrong there, independent of the shift-magnitude diagnostics
    the other two figures show.
    """
    edgeDF = _load_overlap_correlation_edges(alignTask)
    if edgeDF.empty:
        return

    correctedPositions = alignTask._load_corrected_positions()
    fovs = alignTask.dataSet.get_fovs()
    micronsPerPixel = alignTask.dataSet.get_microns_per_pixel()
    frameWidthUm = alignTask.dataSet.get_image_dimensions()[0] * micronsPerPixel
    half = frameWidthUm / 2
    correctedXY = np.array([correctedPositions[f] for f in fovs])
    margin = frameWidthUm * 2

    fig, ax = plt.subplots(figsize=(8, 8))
    for x, y in correctedXY:
        ax.add_patch(mpatches.Rectangle(
            (x - half, y - half), frameWidthUm, frameWidthUm,
            fill=False, edgecolor='0.75', linewidth=0.6, zorder=1))

    cmap = plt.get_cmap('RdYlGn')
    norm = plt.Normalize(vmin=min(0.0, edgeDF['correlation'].min()), vmax=1.0)
    for row in edgeDF.itertuples():
        xa, ya = correctedPositions[row.fov_a]
        xb, yb = correctedPositions[row.fov_b]
        ax.plot([xa, xb], [ya, yb], color=cmap(norm(row.correlation)),
                linewidth=1.5, zorder=2)

    ax.set_xlim(correctedXY[:, 0].min() - margin, correctedXY[:, 0].max() + margin)
    # Same inverted-y, image-like display convention as grid_overlay.
    ax.set_ylim(correctedXY[:, 1].max() + margin, correctedXY[:, 1].min() - margin)
    ax.set_aspect('equal')
    ax.set_xlabel('x (microns)')
    ax.set_ylabel('y (microns)')
    ax.set_title('Corrected grid, neighbour overlap correlation (%i edges)'
                 % len(edgeDF))
    scalarMappable = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    scalarMappable.set_array([])
    _style.colorbar(scalarMappable, ax, 'overlap correlation')
    return fig


def plot_overlap_correlation_histogram(alignTask):
    """Histogram of the same per-edge overlap correlations drawn as
    lines in `overlap_correlation_grid` -- summarizes the whole grid's
    overlap agreement into one distribution.
    """
    edgeDF = _load_overlap_correlation_edges(alignTask)
    if edgeDF.empty:
        return

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(edgeDF['correlation'], bins=30, color='tab:blue', edgecolor='white')
    ax.set_xlabel('overlap correlation')
    ax.set_ylabel('number of neighbor edges')
    ax.set_title('Overlap correlation (%i edges, mean %.3f)'
                 % (len(edgeDF), edgeDF['correlation'].mean()))
    return fig


#: half the side of each corner zoom, in microns
CORNER_HALF_UM = 20.0


def _corner_blocks(alignTask):
    """Every 2x2 block of neighbouring fovs, as (fovs, score): fovs is
    (a, a's +x, a's +y, the fov +x of a's +y) and score the mean overlap
    correlation of the block's four edges. Blocks missing an edge are
    left out."""
    from merlin.analysis.globalalign import _nominal_positions_and_overlap
    from merlin.util import globalpositions

    edgeDF = _load_overlap_correlation_edges(alignTask)
    if edgeDF.empty:
        return []
    correlation = {(r.fov_a, r.fov_b): r.correlation
                   for r in edgeDF.itertuples()}
    fovs, nominal, _, _, _ = _nominal_positions_and_overlap(
        alignTask.dataSet, alignTask.parameters['overlap_fraction'])

    def neighbor(fov, dx, dy):
        return globalpositions.find_grid_neighbor(fov, nominal, dx, dy)

    blocks = []
    for a in fovs:
        b, c = neighbor(a, 1, 0), neighbor(a, 0, 1)
        if b is None or c is None:
            continue
        d = neighbor(c, 1, 0)
        if d is None or neighbor(b, 0, 1) != d:
            continue
        pairs = [(a, b), (a, c), (b, d), (c, d)]
        scores = [correlation.get((min(p), max(p))) for p in pairs]
        if all(s is not None for s in scores):
            blocks.append(((a, b, c, d), float(np.mean(scores))))
    return blocks


def _corner_loaders(alignTask) -> dict:
    """Loaders of a fov's image by name: 'DAPI' (max projection, hot
    pixels removed), if the data set has a DAPI channel, and 'beads',
    the image the fovs were stitched and scored on."""
    from merlin.analysis.globalalign import _load_registration_image

    dataSet = alignTask.dataSet
    registration = alignTask.registrationTask
    loaders = {}
    names = dataSet.get_data_organization().data['channelName']
    if names.astype(str).str.lower().eq('dapi').any():
        dapiParameters = dict(registration.parameters)
        dapiParameters['max_projection_data_channel'] = 'DAPI'
        loaders['DAPI'] = lambda fov: _load_registration_image(
            dataSet, dapiParameters, fov)
    template = registration._fiducial_template()
    loaders['beads'] = lambda fov: _load_registration_image(
        dataSet, registration.parameters, fov, template)
    return loaders


def _render_corner(images, cornerXY, window, micronsPerPixel):
    """RGB of the window (x0, y0, x1, y1, microns): fovs a and d in
    magenta, b and c in green, added, so tiles that agree turn white.
    Each image is placed at its corner position, rounded to a pixel."""
    x0, y0, x1, y1 = window
    n = int(round((x1 - x0) / micronsPerPixel))
    channels = np.zeros((2, n, n))
    for i, (image, (x, y)) in enumerate(zip(images, cornerXY)):
        col, row = (int(round((x - x0) / micronsPerPixel)),
                    int(round((y - y0) / micronsPerPixel)))
        h, w = image.shape
        r0, r1 = max(0, row), min(n, row + h)
        c0, c1 = max(0, col), min(n, col + w)
        if r1 <= r0 or c1 <= c0:
            continue
        crop = image[r0 - row:r1 - row, c0 - col:c1 - col].astype(float)
        low, high = np.percentile(crop, [1, 99.8])
        crop = np.clip((crop - low) / max(high - low, 1e-9), 0, 1)
        target = channels[0 if i in (0, 3) else 1, r0:r1, c0:c1]
        np.maximum(target, crop, out=target)
    magenta, green = channels
    return np.clip(np.dstack([magenta, green, magenta]), 0, 1)


def plot_corner_zooms(alignTask):
    """The best and the worst corner of the grid, where four fovs
    overlap, at nominal and at corrected positions: DAPI (max
    projection) and the beads the fovs were stitched on, of the four
    fovs placed at those positions, so a nucleus or a bead seen twice is
    a misplaced tile. Ranked by the mean bead overlap correlation of the
    four edges, which measures how many and how bright the beads in the
    overlap are as much as how well the tiles agree. Each set of
    positions is taken relative to the block's first fov, as only the
    fovs' relative positions matter here. Same figure as the corner
    slide of the stitching redesign (sibling PL004 project,
    `iteration_07_slides/make_slide_figures.ipynb`)."""
    blocks = _corner_blocks(alignTask)
    if not blocks:
        return None
    blocks.sort(key=lambda block: block[1])
    chosen = {'best': blocks[-1], 'worst': blocks[0]}

    dataSet = alignTask.dataSet
    micronsPerPixel = dataSet.get_microns_per_pixel()
    frameWidthUm = _frame_width_um(dataSet)
    loaders = _corner_loaders(alignTask)
    corrected = alignTask._load_corrected_positions()
    rows = [(imageName, positionName) for imageName in loaders
            for positionName in ('nominal', 'corrected')]

    fig, axes = plt.subplots(len(rows), 2, figsize=(9, 4.6 * len(rows)),
                             squeeze=False)
    for column, (label, (blockFovs, score)) in enumerate(chosen.items()):
        images = {name: [load(f) for f in blockFovs]
                  for name, load in loaders.items()}
        nominalXY = np.array([dataSet.get_fov_offset(f) for f in blockFovs])
        correctedXY = np.array([corrected[f] for f in blockFovs])
        positions = {'nominal': nominalXY,
                     'corrected': correctedXY - correctedXY[0] + nominalXY[0]}
        # Centre of the area all four nominal tiles cover.
        centre = (nominalXY.max(0) + nominalXY.min(0) + frameWidthUm) / 2
        window = (*(centre - CORNER_HALF_UM), *(centre + CORNER_HALF_UM))
        for row, (imageName, positionName) in enumerate(rows):
            ax = axes[row, column]
            xy = positions[positionName]
            ax.imshow(_render_corner(images[imageName], xy, window,
                                     micronsPerPixel),
                      extent=(window[0], window[2], window[3], window[1]),
                      interpolation='nearest')
            for x, y in xy:
                ax.add_patch(mpatches.Rectangle(
                    (x, y), frameWidthUm, frameWidthUm, fill=False,
                    edgecolor='w', lw=1.5, ls='--'))
            ax.set_xlim(window[0], window[2])
            ax.set_ylim(window[3], window[1])
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title('%s corner: fovs %s, bead overlap '
                             'correlation %.2f'
                             % (label, ', '.join(map(str, blockFovs)), score))
            if column == 0:
                ax.set_ylabel('%s, %s' % (imageName, positionName))
    fig.suptitle('%i x %i um around the corner of four fovs'
                 % (2 * CORNER_HALF_UM, 2 * CORNER_HALF_UM))
    return fig
