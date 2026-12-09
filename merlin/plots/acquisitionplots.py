"""Figures of how the sample was imaged, from what AcquisitionQC
(merlin.analysis.acquisitionqc) measured on the raw data. Each function
returns a matplotlib figure (or None if there is nothing to draw);
merlin.plots.registry lists them and MakeFigures saves them.

The stage-z figures are adapted from the stage-z drift notebook of the
sibling MERci project (notebooks/during_imaging/stage_z_drift.ipynb),
which draws the same three views while the sample is being imaged.
"""

import functools

import numpy as np
import pandas as pd
from matplotlib import collections
from matplotlib import patches
from matplotlib import pyplot as plt

from merlin.analysis import acquisitionqc
from merlin.plots import _style
from merlin.plots import warpplots


def _image_labels(dataOrganization) -> dict:
    """A label for each image (imageType, imagingRound): the round number
    for images of the main type, else the names of the channels it holds
    (e.g. DAPI), else its type."""
    data = dataOrganization.data
    mainType = data['imageType'].mode()[0]
    labels = {}
    for (imageType, imagingRound), rows in data.groupby(
            ['imageType', 'imagingRound'], sort=False):
        labels[(imageType, imagingRound)] = (
            str(imagingRound) if imageType == mainType
            else '/'.join(rows['channelName'].astype(str)))
    return labels


@functools.lru_cache(maxsize=1)
def _load(qcTask):
    """Every fov's frame statistics in one table, with the image label
    and the fov's stage position, and the pixel value counts summed by
    (image label, channel). Read once for all the figures."""
    dataSet = qcTask.dataSet
    labelOf = _image_labels(dataSet.get_data_organization())
    tables = []
    histograms = {}
    for fragment, fov in enumerate(dataSet.get_fovs()):
        statistics = qcTask.get_frame_statistics(fragment)
        counts = qcTask.get_pixel_value_counts(fragment)
        statistics['label'] = [
            labelOf.get((t, r), '%s %s' % (t, r)) for t, r in
            zip(statistics['imageType'], statistics['imagingRound'])]
        statistics['channel'] = statistics['channel'].fillna('')
        x, y = dataSet.get_fov_offset(fov)
        statistics['x'], statistics['y'] = x, y
        for key, index in statistics.groupby(
                ['label', 'channel'], sort=False).indices.items():
            summed = np.zeros(acquisitionqc.VALUE_COUNT, dtype=np.int64)
            summed[:counts.shape[1]] = counts[index].sum(axis=0)
            histograms[key] = histograms.get(key, 0) + summed
        tables.append(statistics)
    frames = pd.concat(tables, ignore_index=True) if tables \
        else pd.DataFrame()
    return frames, histograms


def _label_order(frames) -> list:
    """Image labels in the order of the data organization's rounds."""
    order = frames.drop_duplicates('label')
    numeric = pd.to_numeric(order['label'], errors='coerce')
    return list(order.assign(n=numeric).sort_values(
        ['n', 'label'], na_position='last')['label'])


def _stage_z(qcTask) -> pd.DataFrame:
    """Stage-z at the first frame of each (fov, image), with the image
    label as 'round' and its place in _label_order as 'roundIndex'."""
    frames, _ = _load(qcTask)
    if frames.empty or 'stage_z' not in frames \
            or frames['stage_z'].isna().all():
        return pd.DataFrame()
    first = frames[frames['frame'] == 0]
    order = {label: i for i, label in enumerate(_label_order(frames))}
    return pd.DataFrame({'fov': first['fov'], 'round': first['label'],
                         'roundIndex': first['label'].map(order),
                         'stage_z': first['stage_z'],
                         'x': first['x'], 'y': first['y']})


def _round_colors(rounds) -> dict:
    cmap = plt.get_cmap('turbo')
    return {r: cmap(i / max(len(rounds) - 1, 1))
            for i, r in enumerate(rounds)}


def _rounds(stageZ) -> list:
    return list(stageZ.sort_values('roundIndex')['round'].unique())


def _fov_tiles(ax, dataSet, x, y, values, cmap, vmin=None, vmax=None):
    """One square per fov, centred on its stage position, as large as the
    fov, coloured by values; returns the collection."""
    fovUm = dataSet.get_image_dimensions()[0] \
        * dataSet.get_microns_per_pixel()
    tiles = collections.PatchCollection(
        [patches.Rectangle((xi - fovUm / 2, yi - fovUm / 2), fovUm, fovUm)
         for xi, yi in zip(x, y)], cmap=cmap, linewidths=0)
    tiles.set_array(np.asarray(values, dtype=float))
    tiles.set_clim(vmin, vmax)
    ax.add_collection(tiles)
    ax.autoscale_view()
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    return tiles


def _panels(count, width=4.2, height=4):
    nCols = min(4, count)
    nRows = int(np.ceil(count / nCols))
    fig, axes = plt.subplots(nRows, nCols, figsize=(width * nCols,
                                                    height * nRows),
                             squeeze=False)
    for ax in axes.ravel()[count:]:
        ax.set_visible(False)
    return fig, axes.ravel()[:count]


def plot_stage_z_by_fov(qcTask):
    """Stage-z of every fov, one line per round."""
    stageZ = _stage_z(qcTask)
    if stageZ.empty:
        return None
    rounds = _rounds(stageZ)
    colors = _round_colors(rounds)
    fig, ax = plt.subplots(figsize=(12, 5))
    for label in rounds:
        sub = stageZ[stageZ['round'] == label].sort_values('fov')
        ax.plot(sub['fov'], sub['stage_z'], '-o', ms=1, lw=0.5, alpha=0.8,
                color=colors[label], label=label)
    ax.set_xlabel('fov')
    ax.set_ylabel('stage-z at the first frame (um)')
    ax.set_title('Stage-z held by the focus lock at the start of each fov, '
                 'one line per round')
    ax.legend(title='round', fontsize=8, loc='upper left',
              bbox_to_anchor=(1.01, 1), borderaxespad=0)
    return fig


def plot_stage_z_violin(qcTask):
    """Distribution of stage-z over the fovs, per round."""
    stageZ = _stage_z(qcTask)
    if stageZ.empty:
        return None
    rounds = _rounds(stageZ)
    colors = _round_colors(rounds)
    values = [stageZ.loc[stageZ['round'] == r, 'stage_z'].dropna()
              .to_numpy() for r in rounds]
    present = [i for i, v in enumerate(values) if len(v)]
    fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(rounds)), 5))
    parts = ax.violinplot([values[i] for i in present], positions=present,
                          showmedians=True)
    for body, i in zip(parts['bodies'], present):
        body.set_facecolor(colors[rounds[i]])
        body.set_alpha(0.8)
    ax.set_xticks(range(len(rounds)))
    ax.set_xticklabels(rounds, rotation=90)
    ax.set_xlabel('round')
    ax.set_ylabel('stage-z at the first frame (um)')
    ax.set_title('Stage-z over all fovs, per round (line: median)')
    return fig


def plot_stage_z_map(qcTask):
    """Stage-z over the sample: the first round as it is, every other
    round as its difference from the first, on one colour scale."""
    stageZ = _stage_z(qcTask)
    if stageZ.empty:
        return None
    rounds = _rounds(stageZ)
    table = stageZ.pivot_table(index='fov', columns='round',
                               values='stage_z')[rounds]
    positions = stageZ.groupby('fov')[['x', 'y']].first().loc[table.index]
    reference = table[rounds[0]]
    difference = table.sub(reference, axis=0)
    limit = warpplots._robust_max(difference[rounds[1:]].to_numpy().ravel(),
                                  floor=0.5)
    fig, axes = _panels(len(rounds))
    for ax, label in zip(axes, rounds):
        isReference = label == rounds[0]
        tiles = _fov_tiles(
            ax, qcTask.dataSet, positions['x'], positions['y'],
            reference if isReference else difference[label],
            'viridis' if isReference else 'RdBu_r',
            None if isReference else -limit,
            None if isReference else limit)
        _style.colorbar(tiles, ax,
                        'stage-z (um)' if isReference
                        else 'minus round %s (um)' % rounds[0])
        ax.set_title('round %s' % label)
    fig.suptitle('Stage-z at the start of each fov over the sample: round '
                 '%s, then each round minus round %s (colours span +/- the '
                 '99th percentile of the differences)'
                 % (rounds[0], rounds[0]))
    return fig


#: bins of the intensity histograms: 0, then a quarter of an octave each
#: from 1 up to the 16-bit maximum
_HISTOGRAM_EDGES = np.concatenate(
    [[0], np.unique(np.round(2 ** (np.arange(64) / 4)).astype(int)),
     [acquisitionqc.VALUE_COUNT]])


def plot_intensity_histograms(qcTask):
    """Pixel intensity histogram of each round, one line per channel,
    over all fovs and frames."""
    frames, histograms = _load(qcTask)
    if frames.empty:
        return None
    labels = _label_order(frames)
    edges = _HISTOGRAM_EDGES
    # Geometric bin centres; the first bin holds only zero.
    centres = np.sqrt(np.maximum(edges[:-1], 0.5) * edges[1:])
    fig, axes = _panels(len(labels), width=4.2, height=3.4)
    for ax, label in zip(axes, labels):
        channels = sorted(c for (l, c) in histograms if l == label)
        for channel in channels:
            counts = np.add.reduceat(histograms[(label, channel)],
                                     edges[:-1])
            fraction = counts / max(counts.sum(), 1)
            style = ({'color': '0.5', 'ls': '--'} if channel == 'fiducial'
                     else {'color': '0.75', 'ls': ':'} if channel == ''
                     else {})
            ax.plot(centres, np.where(fraction > 0, fraction, np.nan),
                    lw=1, label=channel or 'unlisted frames', **style)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('intensity')
        ax.set_ylabel('fraction of pixels')
        ax.set_title('round %s' % label)
        ax.legend(fontsize=7)
    fig.suptitle('Pixel intensity of every frame of every fov, per round '
                 'and channel (bins of a quarter octave)')
    return fig


def plot_fov_intensity_map(qcTask):
    """Mean intensity of each fov over the sample, one panel per data
    channel: the median over the channel's z planes of the frame mean."""
    frames, _ = _load(qcTask)
    if frames.empty:
        return None
    data = frames[~frames['channel'].isin(['', 'fiducial'])]
    if data.empty:
        return None
    perFov = data.groupby(['channel', 'fov']).agg(
        mean=('mean', 'median'), x=('x', 'first'), y=('y', 'first'))
    channels = list(dict.fromkeys(data['channel']))
    fig, axes = _panels(len(channels), width=4.2, height=3.6)
    for ax, channel in zip(axes, channels):
        values = perFov.loc[channel]
        # A few odd fovs must not set the colour scale.
        low, high = np.nanpercentile(values['mean'], [2, 98])
        tiles = _fov_tiles(ax, qcTask.dataSet, values['x'], values['y'],
                           values['mean'], 'magma', low, high)
        _style.colorbar(tiles, ax, 'mean intensity')
        ax.set_title(channel)
    fig.suptitle('Mean intensity of each fov: the median over its z planes '
                 'of the frame mean (colours span the 2nd to 98th '
                 'percentile of the fovs)')
    return fig
