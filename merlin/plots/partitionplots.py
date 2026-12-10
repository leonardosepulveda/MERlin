"""Figures of the barcodes assigned to cells, from the cell by barcode
counts that merlin.analysis.partition's PartitionBarcodes saves for each
fov. Only gene barcodes are counted: blank barcodes are left out. Each
function returns a matplotlib figure (or None if there is nothing to
draw); merlin.plots.registry lists them and MakeFigures saves them.
"""

import functools

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from merlin.plots import _style
from merlin.plots import cellplots


@functools.lru_cache(maxsize=1)
def cell_counts(partitionTask) -> pd.DataFrame:
    """Per cell (index: cell id): fov, barcodes (gene barcodes assigned
    to it) and genes (genes with at least one barcode). Read once."""
    codebook = partitionTask.dataSet.get_codebook(
        partitionTask.parameters.get('codebook_index', 0))
    blanks = {codebook.get_name_for_barcode_index(i)
              for i in codebook.get_blank_indexes()}
    tables = []
    for fov in partitionTask.dataSet.get_fovs():
        counts = partitionTask.get_partitioned_barcodes(fov)
        genes = counts[[c for c in counts.columns if c not in blanks]]
        tables.append(pd.DataFrame({'fov': fov,
                                    'barcodes': genes.sum(axis=1),
                                    'genes': (genes > 0).sum(axis=1)},
                                   index=counts.index))
    return pd.concat(tables) if tables else pd.DataFrame()


def _marginal_axes(fig):
    """The central axes and the histograms above and to its right."""
    grid = fig.add_gridspec(2, 2, width_ratios=[4, 1], height_ratios=[1, 4],
                            wspace=0.05, hspace=0.05)
    centre = fig.add_subplot(grid[1, 0])
    top = fig.add_subplot(grid[0, 0], sharex=centre)
    right = fig.add_subplot(grid[1, 1], sharey=centre)
    top.tick_params(labelbottom=False)
    right.tick_params(labelleft=False)
    return centre, top, right


def plot_genes_vs_barcodes(partitionTask, kind: str):
    """Genes per cell against gene barcodes per cell, as a scatter
    (kind 'scatter') or a 2D histogram (kind 'heatmap'), with the
    distribution of each above and to the right. Both axes log10(n + 1)."""
    cells = cell_counts(partitionTask)
    if cells.empty:
        return None
    x = np.log10(cells['barcodes'].to_numpy() + 1)
    y = np.log10(cells['genes'].to_numpy() + 1)
    fig = plt.figure(figsize=(9, 9))
    centre, top, right = _marginal_axes(fig)
    xEdges = np.linspace(0, x.max() * 1.02, 101)
    yEdges = np.linspace(0, y.max() * 1.02, 101)
    if kind == 'scatter':
        # Up to 200,000 cells, so the points stay readable.
        rng = np.random.default_rng(0)
        shown = rng.choice(len(x), min(len(x), 200000), replace=False)
        centre.scatter(x[shown], y[shown], s=1, alpha=0.1, color='tab:blue',
                       edgecolors='none', rasterized=True)
        note = '%i of %i cells shown' % (len(shown), len(x))
    else:
        _, _, _, image = centre.hist2d(x, y, bins=[xEdges, yEdges],
                                       cmap='viridis', norm='log')
        _style.colorbar(image, right, 'Number of cells')
        note = '%i cells' % len(x)
    top.hist(x, bins=xEdges, color='slategray')
    right.hist(y, bins=yEdges, color='slategray', orientation='horizontal')
    top.axvline(np.log10(cells['barcodes'].median() + 1), color='crimson',
                ls='--')
    right.axhline(np.log10(cells['genes'].median() + 1), color='crimson',
                  ls='--')
    top.set_ylabel('Cells')
    right.set_xlabel('Cells')
    centre.set_xlabel('Gene barcodes per cell, log10(n + 1)')
    centre.set_ylabel('Genes per cell, log10(n + 1)')
    top.set_title('Genes against gene barcodes per cell (%s); dashed: '
                  'medians %.0f barcodes, %.0f genes'
                  % (note, cells['barcodes'].median(),
                     cells['genes'].median()))
    return fig


def plot_volume_vs_barcodes(partitionTask, exportTask):
    """Gene barcodes per cell against cell volume, as a 2D histogram,
    with the median number of barcodes in volume bins."""
    cells = cell_counts(partitionTask)
    volume = cellplots._cells(exportTask)['volume']
    joined = cells.join(volume, how='inner')
    joined = joined[joined['volume'] > 0]
    if joined.empty:
        return None
    x = np.log10(joined['volume'].to_numpy())
    y = np.log10(joined['barcodes'].to_numpy() + 1)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    xEdges = np.linspace(*np.percentile(x, [0.1, 99.9]), 81)
    yEdges = np.linspace(0, y.max() * 1.02, 81)
    _, _, _, image = ax.hist2d(x, y, bins=[xEdges, yEdges], cmap='viridis',
                               norm='log')
    _style.colorbar(image, ax, 'Number of cells')
    binOf = np.digitize(x, xEdges)
    medians = pd.Series(y).groupby(binOf).median()
    sizes = pd.Series(y).groupby(binOf).size()
    inside = (medians.index > 0) & (medians.index < len(xEdges)) \
        & (sizes >= cellplots.MIN_CELLS_PER_DEPTH_BIN).to_numpy()
    centres = (xEdges[:-1] + xEdges[1:]) / 2
    ax.plot(centres[medians.index[inside] - 1], medians[inside], 'w-',
            lw=1.5, label='median per volume bin')
    cellplots._log_volume_ticks(ax.xaxis)
    ax.set_xlabel('Cell volume (um$^3$, log scale)')
    ax.set_ylabel('Gene barcodes per cell, log10(n + 1)')
    ax.set_title('Gene barcodes per cell against cell volume (%i cells)'
                 % len(joined))
    ax.legend(loc='upper left')
    return fig
