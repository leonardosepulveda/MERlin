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


def generate_drift_qc(warpTask):
    """Fiducial registration shift QC figure -- mirrors the sibling
    fishtank project's `plot-drift` QC figure (`fishtank.pl.plot_drift`,
    PR jweissmanlab/fishtank#14), built for the same kind of per-round
    fiducial registration.
    """
    driftDF = _load_drift_dataframe(warpTask)
    if driftDF.empty:
        return None

    rounds = driftDF.sort_values('roundIndex')['round'].unique()
    median = driftDF['distance'].median()

    scatterMax = _robust_max(np.concatenate(
        [driftDF['x_shift'].to_numpy(), driftDF['y_shift'].to_numpy()]))
    distanceMax = _robust_max(driftDF['distance'].to_numpy())

    fig, ax = plt.subplots(1, 3, figsize=(21, 6.5))

    # (1) x vs y shift scatter, one point per (fov, hybridization round),
    # colored by hybridization round, on square symmetric axes so an outlier
    # does not set the scale for the whole panel.
    nOffScale = int(((driftDF['x_shift'].abs() > scatterMax)
                     | (driftDF['y_shift'].abs() > scatterMax)).sum())
    sc = ax[0].scatter(
        driftDF['x_shift'], driftDF['y_shift'],
        c=driftDF['roundIndex'], cmap='viridis',
        s=14, alpha=0.7, edgecolors='none')
    ax[0].axhline(0, color='k', lw=0.6, ls=':')
    ax[0].axvline(0, color='k', lw=0.6, ls=':')
    ax[0].set_xlim(-scatterMax, scatterMax)
    ax[0].set_ylim(-scatterMax, scatterMax)
    ax[0].set_aspect('equal')
    ax[0].set_xlabel('x shift (px)')
    ax[0].set_ylabel('y shift (px)')
    off = '  (%i outliers)' % nOffScale if nOffScale else ''
    ax[0].set_title('(1) registration shift vectors%s' % off)
    cbar = _style.colorbar(sc, ax[0], 'hybridization round')
    _round_ticks(cbar.set_ticks, cbar.set_ticklabels, rounds)

    # (2) histogram of shift distance over [0, distanceMax], median marked.
    nBins = 100
    bins = np.linspace(0, distanceMax, nBins + 1)
    inRange = driftDF['distance'][driftDF['distance'] <= distanceMax]
    nOverMax = int((driftDF['distance'] > distanceMax).sum())
    ax[1].hist(inRange, bins=bins, color='slategray', edgecolor='white', lw=0.4)
    ax[1].axvline(median, color='crimson', lw=1.6, ls='--',
                  label='median = %.2f' % median)
    ax[1].set_xlim(0, distanceMax)
    ax[1].set_xlabel('shift distance (px)')
    ax[1].set_ylabel('count (fov x hybridization round)')
    over = '  (%i outliers)' % nOverMax if nOverMax else ''
    ax[1].set_title('(2) shift distance%s' % over)
    ax[1].legend(loc='best')

    # (3) heatmap of (shift distance - median): x = fov, y = round.
    pivot = driftDF.pivot_table(index='roundIndex', columns='fov',
                                values='distance', aggfunc='mean')
    pivot = pivot.reindex(sorted(pivot.columns), axis=1).sort_index()
    deviation = pivot.to_numpy() - median
    heatmapLimit = _robust_max(deviation, floor=1.0)
    im = ax[2].imshow(deviation, aspect='auto', origin='lower', cmap='coolwarm',
                      vmin=-heatmapLimit, vmax=heatmapLimit, interpolation='nearest')
    ax[2].set_xlabel('fov')
    ax[2].set_ylabel('hybridization round')
    ax[2].set_title('(3) shift distance - median (%.1f px)' % median)
    fovValues = pivot.columns.to_numpy()
    xTickIndex = np.linspace(0, len(fovValues) - 1, min(len(fovValues), 12)).astype(int)
    ax[2].set_xticks(xTickIndex)
    ax[2].set_xticklabels(fovValues[xTickIndex])
    _round_ticks(ax[2].set_yticks, ax[2].set_yticklabels, rounds)
    _style.colorbar(im, ax[2], 'distance - median (px)')

    fig.tight_layout()
    return fig
