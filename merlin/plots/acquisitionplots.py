"""Figures of how the sample was imaged, read from the raw data rather
than from a task's results: the stage-z the focus lock held at the start
of each fov's stack, in every round. Each function returns a matplotlib
figure (or None if there is nothing to draw); merlin.plots.registry lists
them and MakeFigures saves them.

Adapted from the stage-z drift notebook of the sibling MERci project
(notebooks/during_imaging/stage_z_drift.ipynb), which draws the same
three views while the sample is being imaged.
"""

import functools

import numpy as np
import pandas as pd
from matplotlib import collections
from matplotlib import patches
from matplotlib import pyplot as plt

from merlin.plots import _style
from merlin.plots import warpplots


@functools.lru_cache(maxsize=1)
def _load_stage_z(dataSet) -> pd.DataFrame:
    """Stage-z (um) at the first frame of every (fov, round), from the
    .off file HAL writes beside each movie, with the fov's stage position.
    The round is that of warpplots._round_labels, read from the round's
    fiducial movie. Reading every .off file takes minutes, so the three
    figures share one read."""
    dataOrganization = dataSet.get_data_organization()
    roundOf = warpplots._round_labels(dataOrganization)
    firstChannel = {}
    for dataChannel in dataOrganization.get_data_channels():
        firstChannel.setdefault(roundOf[dataChannel], dataChannel)
    rows = []
    for fov in dataSet.get_fovs():
        x, y = dataSet.get_fov_offset(fov)
        for roundIndex, (label, dataChannel) in enumerate(
                firstChannel.items()):
            try:
                stageZ = dataSet.get_image_stagez_from_off(
                    dataOrganization.get_fiducial_filename(dataChannel, fov))
            except Exception:
                stageZ = np.nan
            rows.append({'fov': fov, 'round': label,
                         'roundIndex': roundIndex, 'stage_z': stageZ,
                         'x': x, 'y': y})
    stageZ = pd.DataFrame(rows)
    return stageZ if stageZ['stage_z'].notna().any() else pd.DataFrame()


def _round_colors(rounds) -> dict:
    cmap = plt.get_cmap('turbo')
    return {r: cmap(i / max(len(rounds) - 1, 1))
            for i, r in enumerate(rounds)}


def _rounds(stageZ) -> list:
    return list(stageZ.sort_values('roundIndex')['round'].unique())


def plot_stage_z_by_fov(warpTask):
    """Stage-z of every fov, one line per round."""
    stageZ = _load_stage_z(warpTask.dataSet)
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


def plot_stage_z_violin(warpTask):
    """Distribution of stage-z over the fovs, per round."""
    stageZ = _load_stage_z(warpTask.dataSet)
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


def plot_stage_z_map(warpTask):
    """Stage-z over the sample: the first round as it is, every other
    round as its difference from the first, on one colour scale."""
    stageZ = _load_stage_z(warpTask.dataSet)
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

    dataSet = warpTask.dataSet
    fovUm = dataSet.get_image_dimensions()[0] \
        * dataSet.get_microns_per_pixel()
    nCols = min(4, len(rounds))
    nRows = int(np.ceil(len(rounds) / nCols))
    fig, axes = plt.subplots(nRows, nCols, figsize=(4.2 * nCols, 4 * nRows),
                             squeeze=False)
    for ax in axes.ravel()[len(rounds):]:
        ax.set_visible(False)
    for ax, label in zip(axes.ravel(), rounds):
        isReference = label == rounds[0]
        values = reference if isReference else difference[label]
        # One square per fov, centred on its stage position, as large as
        # the fov.
        tiles = collections.PatchCollection(
            [patches.Rectangle((x - fovUm / 2, y - fovUm / 2), fovUm, fovUm)
             for x, y in zip(positions['x'], positions['y'])],
            cmap='viridis' if isReference else 'RdBu_r', linewidths=0)
        tiles.set_array(values.to_numpy())
        if not isReference:
            tiles.set_clim(-limit, limit)
        ax.add_collection(tiles)
        ax.autoscale_view()
        _style.colorbar(tiles, ax,
                        'stage-z (um)' if isReference
                        else 'minus round %s (um)' % rounds[0])
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title('round %s' % label)
    fig.suptitle('Stage-z at the start of each fov over the sample: round '
                 '%s, then each round minus round %s (colours span +/- the '
                 '99th percentile of the differences)'
                 % (rounds[0], rounds[0]))
    return fig
