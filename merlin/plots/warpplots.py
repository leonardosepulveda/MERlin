"""Figures for merlin.analysis.warp's FiducialCorrelationWarp. Each
function returns a matplotlib figure (or None if there is nothing to
draw); merlin.plots.registry lists them and MakeFigures saves them.
"""

import math
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from merlin.plots import _style


def _robust_max(values, pct: float = 99, floor: float = 10.0) -> float:
    """Outlier-resistant upper bound: the pct-th percentile of |values|,
    rounded up to a clean 1/2/5 x 10^k number. Adapted from the sibling
    fishtank project's `plot-drift` QC figure (`fishtank.pl.plot_drift`,
    PR jweissmanlab/fishtank#14), used there to keep a stray outlier from
    setting the axis scale for the whole figure.
    """
    v = np.abs(np.asarray(values, dtype=float))
    v = v[np.isfinite(v)]
    if v.size == 0:
        return floor
    hi = float(np.percentile(v, pct))
    if hi <= 0:
        return floor
    magnitude = 10 ** math.floor(math.log10(hi))
    for m in (1, 2, 5, 10):
        if hi <= m * magnitude:
            return float(m * magnitude)
    return float(10 * magnitude)


def _round_labels(dataOrganization) -> dict:
    """The hybridization round of each data channel, as a label: the
    fiducial imaging round number, or the channel names for a round of
    another image type (e.g. DAPI). Data channels imaged in the same
    round share one fiducial image, so they share one shift."""
    data = dataOrganization.data
    mainType = data['fiducialImageType'].mode()[0]
    keys = list(zip(data['fiducialImageType'], data['fiducialImagingRound']))
    labels = {}
    for key in dict.fromkeys(keys):
        inRound = [k == key for k in keys]
        labels[key] = (str(key[1]) if key[0] == mainType else
                       '/'.join(data.loc[inRound, 'channelName'].astype(str)))
    return {dc: labels[k] for dc, k in zip(data.index, keys)}


def _load_drift_dataframe(warpTask) -> pd.DataFrame:
    """Per-(fov, hybridization round) fiducial registration shift, in
    pixels, read back from the transformations warpTask already saved
    (the mean over the round's data channels, which share it).
    """
    dataOrganization = warpTask.dataSet.get_data_organization()
    dataChannels = dataOrganization.get_data_channels()
    roundOf = _round_labels(dataOrganization)
    rows = [{'fov': fov, 'round': roundOf[dc],
             'x_shift': t.translation[0], 'y_shift': t.translation[1]}
            for fov in warpTask.dataSet.get_fovs()
            for dc, t in zip(dataChannels, warpTask.get_transformation(fov))]
    if not rows:
        return pd.DataFrame()
    order = list(dict.fromkeys(roundOf[dc] for dc in dataChannels))
    driftDF = pd.DataFrame(rows).groupby(['fov', 'round'], as_index=False,
                                         sort=False).mean()
    driftDF['roundIndex'] = driftDF['round'].map(
        {r: i for i, r in enumerate(order)})
    driftDF['distance'] = np.hypot(driftDF['x_shift'], driftDF['y_shift'])
    return driftDF


def _round_ticks(setTicks, setLabels, rounds) -> None:
    """At most 14 round labels, evenly spaced."""
    index = np.linspace(0, len(rounds) - 1, min(len(rounds), 14)).astype(int)
    setTicks(index)
    setLabels(np.asarray(rounds)[index])


#: axis limits are this times the largest value shown
AXIS_MARGIN = 1.2


def plot_shift_vectors(warpTask):
    """Bead shift of each (fov, hybridization round) against the
    reference round, as x vs y, coloured by round, on square axes
    spanning AXIS_MARGIN x the largest shift. Adapted, with the next two,
    from the sibling fishtank project's `plot-drift` QC figure
    (`fishtank.pl.plot_drift`, PR jweissmanlab/fishtank#14)."""
    driftDF = _load_drift_dataframe(warpTask)
    if driftDF.empty:
        return None
    rounds = driftDF.sort_values('roundIndex')['round'].unique()
    limit = AXIS_MARGIN * max(driftDF['x_shift'].abs().max(),
                              driftDF['y_shift'].abs().max(), 1.0)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    sc = ax.scatter(driftDF['x_shift'], driftDF['y_shift'],
                    c=driftDF['roundIndex'], cmap='viridis',
                    s=14, alpha=0.7, edgecolors='none')
    ax.axhline(0, color='k', lw=0.6, ls=':')
    ax.axvline(0, color='k', lw=0.6, ls=':')
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect('equal')
    ax.set_xlabel('x shift (px)')
    ax.set_ylabel('y shift (px)')
    ax.set_title('Registration shift vectors')
    cbar = _style.colorbar(sc, ax, 'hybridization round')
    _round_ticks(cbar.set_ticks, cbar.set_ticklabels, rounds)
    return fig


def plot_shift_distance_histogram(warpTask):
    """Histogram of the shift distance of each (fov, hybridization round),
    median marked; both axes span AXIS_MARGIN x their largest value."""
    driftDF = _load_drift_dataframe(warpTask)
    if driftDF.empty:
        return None
    distance = driftDF['distance']
    median = distance.median()
    xMax = AXIS_MARGIN * max(distance.max(), 1.0)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    counts, _, _ = ax.hist(distance, bins=np.linspace(0, xMax, 101),
                           color='slategray', edgecolor='white', lw=0.4)
    ax.axvline(median, color='crimson', lw=1.6, ls='--',
               label='median = %.2f' % median)
    ax.set_xlim(0, xMax)
    ax.set_ylim(0, AXIS_MARGIN * max(counts.max(), 1))
    ax.set_xlabel('shift distance (px)')
    ax.set_ylabel('count (fov x hybridization round)')
    ax.set_title('Shift distance')
    ax.legend(loc='best')
    return fig


def plot_shift_deviation_heatmap(warpTask):
    """Shift distance minus its median, for every fov (x) and
    hybridization round (y)."""
    driftDF = _load_drift_dataframe(warpTask)
    if driftDF.empty:
        return None
    rounds = driftDF.sort_values('roundIndex')['round'].unique()
    median = driftDF['distance'].median()
    pivot = driftDF.pivot_table(index='roundIndex', columns='fov',
                                values='distance', aggfunc='mean')
    pivot = pivot.reindex(sorted(pivot.columns), axis=1).sort_index()
    deviation = pivot.to_numpy() - median
    heatmapLimit = _robust_max(deviation, floor=1.0)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(deviation, aspect='auto', origin='lower', cmap='coolwarm',
                   vmin=-heatmapLimit, vmax=heatmapLimit,
                   interpolation='nearest')
    ax.set_xlabel('fov')
    ax.set_ylabel('hybridization round')
    ax.set_title('Shift distance - median (%.1f px)' % median)
    fovValues = pivot.columns.to_numpy()
    xTickIndex = np.linspace(0, len(fovValues) - 1,
                             min(len(fovValues), 12)).astype(int)
    ax.set_xticks(xTickIndex)
    ax.set_xticklabels(fovValues[xTickIndex])
    _round_ticks(ax.set_yticks, ax.set_yticklabels, rounds)
    _style.colorbar(im, ax, 'distance - median (px)')
    return fig
