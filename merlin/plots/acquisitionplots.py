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
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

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
    """Every fov's frame statistics in one table, with the image label,
    the colour of the frame (as text: '650', 'blank', or 'unknown' when
    neither the frame table nor the data organization gives one) and the
    fov's stage position. Read once for all the figures."""
    dataSet = qcTask.dataSet
    dataOrganization = dataSet.get_data_organization()
    labelOf = _image_labels(dataOrganization)
    mainType = dataOrganization.data['imageType'].mode()[0]
    frameColors = qcTask.get_frame_colors() \
        if hasattr(qcTask, 'get_frame_colors') else None
    tables = []
    for fragment, fov in enumerate(dataSet.get_fovs()):
        statistics = qcTask.get_frame_statistics(fragment)
        statistics['label'] = [
            labelOf.get((t, r), str(r) if t == mainType else '%s %s' % (t, r))
            for t, r in zip(statistics['imageType'],
                            statistics['imagingRound'])]
        statistics['channel'] = statistics['channel'].fillna('')
        x, y = dataSet.get_fov_offset(fov)
        statistics['x'], statistics['y'] = x, y
        tables.append(statistics)
    if not tables:
        return pd.DataFrame()
    frames = pd.concat(tables, ignore_index=True)
    listed = frames['color'].map(
        lambda c: '' if pd.isna(c) or c == '' else '%g' % float(c)) \
        if 'color' in frames else pd.Series('', index=frames.index)
    if frameColors is not None and len(frameColors):
        fromTable = frames[['imageType', 'imagingRound', 'frame']].merge(
            frameColors, how='left',
            on=['imageType', 'imagingRound', 'frame'])['color']
        fromTable.index = frames.index
    else:
        fromTable = pd.Series(np.nan, index=frames.index)
    frames['colour'] = fromTable.fillna(listed).replace('', 'unknown')
    return frames


def _label_order(frames) -> list:
    """Image labels in the order of the data organization's rounds."""
    order = frames.drop_duplicates('label')
    numeric = pd.to_numeric(order['label'], errors='coerce')
    return list(order.assign(n=numeric).sort_values(
        ['n', 'label'], na_position='last')['label'])


def _stage_z(qcTask) -> pd.DataFrame:
    """Stage-z at the first frame of each (fov, image), with the image
    label as 'round' and its place in _label_order as 'roundIndex'."""
    frames = _load(qcTask)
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


#: line colour of each frame colour in the per-round plots
_COLOUR_STYLE = {'405': 'tab:purple', '488': 'tab:blue', '560': 'tab:green',
                 '650': 'tab:red', '750': 'tab:brown', 'blank': '0.35',
                 'unknown': '0.65'}


def _colour_name(colour) -> str:
    return colour if colour in ('blank', 'unknown') else '%s nm' % colour


def _colour_order(colours) -> list:
    """Wavelengths in increasing order, then blank, then unknown."""
    return sorted(colours, key=lambda c: (
        c == 'unknown', c == 'blank',
        float(c) if c not in ('blank', 'unknown') else 0))


def _statistic(colour):
    """The frame statistic shown for a colour, and its name: the median
    pixel intensity, but the mean for blank frames, whose median is the
    camera offset in every frame."""
    return ('mean', 'mean intensity') if colour == 'blank' \
        else ('p50', 'median intensity')


def _fov_values(qcTask, colour) -> pd.DataFrame:
    """One value per (image label, fov) for the frames of this colour: the
    frame statistic of _statistic (its median, or mean), at the middle
    plane of the z stack for frames that hold data at a z, else the
    median over all of the image's frames of this colour (bead and blank
    frames).
    Columns label, fov, value, x, y, channel, z."""
    frames = _load(qcTask)
    parts = []
    for label, sub in frames[frames['colour'] == colour].groupby(
            'label', sort=False):
        withZ = sub[sub['z'].notna()]
        z = np.nan
        if len(withZ):
            planes = np.sort(withZ['z'].unique())
            z = planes[len(planes) // 2]
            sub = withZ[withZ['z'] == z]
        perFov = sub.groupby('fov').agg(
            value=(_statistic(colour)[0], 'median'), x=('x', 'first'),
            y=('y', 'first'))
        channels = [c for c in dict.fromkeys(sub['channel']) if c]
        parts.append(perFov.reset_index().assign(
            label=label, channel='/'.join(channels), z=z))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def map_colours(qcTask) -> list:
    """The colours drawn as intensity maps: the ones of the data channels
    (frames the data organization lists at a z)."""
    frames = _load(qcTask)
    if frames.empty:
        return []
    data = frames[frames['z'].notna() & (frames['colour'] != 'unknown')]
    return _colour_order(data['colour'].unique())


def round_colours(qcTask) -> list:
    """Every colour of the frames, for the per-round plots."""
    frames = _load(qcTask)
    return [] if frames.empty else _colour_order(frames['colour'].unique())


def _violins(ax, values, labels, colour):
    """One violin per image label of the fovs' values; its median as a
    line."""
    groups = [values.loc[values['label'] == l, 'value'].to_numpy()
              for l in labels]
    style = _COLOUR_STYLE.get(colour, 'tab:gray')
    parts = ax.violinplot(groups, range(len(labels)), widths=0.8,
                          showmedians=True, showextrema=False)
    for body in parts['bodies']:
        body.set_facecolor(style)
        body.set_alpha(0.5)
    parts['cmedians'].set_color(style)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90 if len(labels) > 15 else 0)
    ax.set_xlabel('round')
    ax.set_ylabel('%s per fov' % _statistic(colour)[1])


def _scale_bar(ax, widthUm):
    """A scale bar of a round length, about a fifth of the width."""
    lengths = [l for l in (100, 200, 500, 1000, 2000, 5000)
               if l <= widthUm / 5] or [100]
    length = lengths[-1]
    ax.add_artist(AnchoredSizeBar(
        ax.transData, length, '%g mm' % (length / 1000), 'lower left',
        frameon=False, label_top=True, size_vertical=length / 40))


#: most panels in a row of an intensity map
MAP_COLUMNS = 5


def plot_intensity_map(qcTask, colour):
    """Median intensity of each fov over the sample at the middle plane,
    one panel per round of this colour, on one colour scale, at most
    MAP_COLUMNS panels per row."""
    values = _fov_values(qcTask, colour)
    if values.empty:
        return None
    labels = [l for l in _label_order(_load(qcTask))
              if l in set(values['label'])]
    nCols = min(MAP_COLUMNS, len(labels))
    nRows = int(np.ceil(len(labels) / nCols))
    fig, axes = plt.subplots(nRows, nCols, figsize=(3 * nCols, 3.4 * nRows),
                             squeeze=False,
                             gridspec_kw={'hspace': 0.05, 'wspace': 0.05})
    axes = axes.ravel()
    low, high = np.nanpercentile(values['value'], [1, 99])
    for ax, label in zip(axes, labels):
        sub = values[values['label'] == label]
        tiles = _fov_tiles(ax, qcTask.dataSet, sub['x'], sub['y'],
                           sub['value'], 'viridis', low, high)
        ax.axis('off')
        name = 'R%s' % label if label[0].isdigit() else label
        ax.text(0.02, 0.98, '%s\n%s' % (name, sub['channel'].iloc[0]),
                transform=ax.transAxes, ha='left', va='top', fontsize=11,
                bbox=dict(facecolor='white', alpha=0.8, lw=0, pad=1))
    _scale_bar(axes[0], np.ptp(axes[0].get_xlim()))
    for ax in axes[len(labels):]:
        ax.set_visible(False)
    fig.colorbar(tiles, ax=list(axes[:len(labels)]), location='bottom',
                 shrink=0.35, aspect=30, pad=0.03,
                 label='median intensity per fov')
    z = values['z'].dropna()
    fig.suptitle('%s%s: median intensity of each fov, one panel per round'
                 % (_colour_name(colour),
                    ', z = %g um' % z.iloc[0] if len(z) else ''))
    return fig


def plot_intensity_by_round(qcTask, colour):
    """Distribution over the fovs of the median (blank frames: mean)
    intensity of the frames of this colour, one violin per round."""
    values = _fov_values(qcTask, colour)
    if values.empty:
        return None
    labels = [l for l in _label_order(_load(qcTask))
              if l in set(values['label'])]
    fig, ax = plt.subplots(figsize=(max(4, 0.45 * len(labels) + 1.5), 4))
    _violins(ax, values, labels, colour)
    z = values['z'].dropna()
    ax.set_title('%s%s' % (_colour_name(colour),
                           ', z = %g um' % z.iloc[0] if len(z) else ''))
    return fig
