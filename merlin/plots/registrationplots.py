"""Figure for merlin.analysis.registrationdiagnostics' RegistrationDiagnostics,
drawn from the tables that task saves. The function returns a matplotlib
figure; merlin.plots.registry lists it and MakeFigures saves it.
"""

import numpy as np
from matplotlib import pyplot as plt

from merlin.analysis.registrationdiagnostics import NULL_BAND_LOCK_PX
from merlin.analysis.registrationdiagnostics import PATTERN_LOCK_RATIO


def _recommendation_text(report) -> str:
    """The report's recommended parameters for each task, with the
    reasons the checks gave."""
    recommendation = report.get('recommendation', {})
    lines = []
    for taskName in ('FiducialCorrelationWarp', 'RegisterFovNeighbors'):
        block = recommendation.get(taskName, {})
        lines.append('%s: %s' % (taskName, ', '.join(
            '%s = %s' % item for item in block.items())
            if block else 'keep the default parameters'))
        lines += ['    %s' % r
                  for r in recommendation.get(taskName + '_reasons', [])]
    lines += ['Warning: %s' % w for w in report.get('warnings', [])]
    return '\n'.join(lines)


def plot_registration_diagnostics(diagnosticsTask):
    """The camera template of the reference round, the registration peak
    of the same and of an unrelated fov (check 1), the round shift
    measured from the first and from the last bead frames (check 2), the
    perpendicular shift of the stitching bands (check 3), and below them
    the parameters the report recommends, with its reasons.
    """
    dataSet = diagnosticsTask.dataSet
    rounds = dataSet.load_dataframe_from_csv(
        'round_measurements', diagnosticsTask)
    bands = dataSet.load_dataframe_from_csv(
        'band_measurements', diagnosticsTask)
    template = dataSet.load_numpy_analysis_result_if_available(
        'reference_template', diagnosticsTask, None)
    report = dataSet.load_json_analysis_result(
        'registration_diagnostics', diagnosticsTask)
    micronsPerPixel = dataSet.get_microns_per_pixel()

    # Runs from before the template was saved have none: no panel then.
    nPanels = 4 if template is not None else 3
    fig = plt.figure(figsize=(6 * nPanels, 8.5))
    grid = fig.add_gridspec(2, nPanels, height_ratios=[6, 1.6])
    axes = [fig.add_subplot(grid[0, i]) for i in range(nPanels)]
    if template is not None:
        low, high = np.percentile(template, [1, 99])
        axes[0].imshow(template, cmap='gray', vmin=low, vmax=high)
        axes[0].set_title('Camera template of the reference round')
    patternAx, roundAx, bandAx = axes[-3], axes[-2], axes[-1]
    variantNames = {'raw': 'raw', 'template': 'template subtracted'}

    rng = np.random.default_rng(0)
    columns = [(v, k) for v in ('raw', 'template')
               for k in ('same_peak', 'unrelated_peak')]
    for x, (variant, column) in enumerate(columns):
        g = rounds[rounds.variant == variant]
        patternAx.scatter(np.full(len(g), x) + rng.uniform(-0.2, 0.2, len(g)),
                          g[column], s=12, alpha=0.7)
    sameRaw = rounds.loc[rounds.variant == 'raw', 'same_peak'].median()
    patternAx.axhline(PATTERN_LOCK_RATIO * sameRaw, color='#c0392b', ls='--',
                      lw=1)
    patternAx.set_yscale('log')
    patternAx.set_xticks(range(4))
    patternAx.set_xticklabels(['raw,\nsame fov', 'raw,\nunrelated fov',
                               'template\nsubtracted,\nsame fov',
                               'template\nsubtracted,\nunrelated fov'])
    patternAx.set_ylabel('registration peak height')
    patternAx.set_title('Check 1: is the camera pattern registered?\nPeak '
                        'of the same and of an unrelated fov')
    if 'last_dy_px' in rounds:
        for (variant, g), marker in zip(rounds.groupby('variant'), 'os'):
            for axis, color in (('dy', '#eb6834'), ('dx', '#2a78d6')):
                roundAx.scatter(g['first_%s_px' % axis] * micronsPerPixel,
                                g['last_%s_px' % axis] * micronsPerPixel,
                                s=20, marker=marker, color=color, alpha=0.7,
                                label='%s, %s' % (axis,
                                                  variantNames[variant]))
        roundAx.axline((0, 0), slope=1, color='k', lw=1, ls='--')
        roundAx.legend()
    roundAx.set_xlabel('shift from first bead frames (um)')
    roundAx.set_ylabel('shift from last bead frames (um)')
    roundAx.set_title('Check 2: round shift,\nmeasured twice')
    for x, (variant, kind) in enumerate(
            [(v, k) for v in ('raw', 'template') for k in ('no_overlap', 'real')]):
        g = bands[(bands.variant == variant) & (bands.kind == kind)]
        bandAx.scatter(np.full(len(g), x) + np.random.default_rng(0).uniform(
            -0.2, 0.2, len(g)), g.perpendicular_px.abs().clip(lower=1e-2),
            s=12, alpha=0.7)
    bandAx.set_yscale('log')
    bandAx.set_xticks(range(4))
    bandAx.set_xticklabels(['raw,\nno overlap', 'raw,\nneighbours',
                            'template\nsubtracted,\nno overlap',
                            'template\nsubtracted,\nneighbours'])
    bandAx.axhline(NULL_BAND_LOCK_PX, color='#c0392b', ls='--', lw=1)
    bandAx.set_ylabel('|perpendicular band shift| (px)')
    bandAx.set_title('Check 3: can the beads stitch?\nBand shift of fovs '
                     'with and without overlap')

    textAx = fig.add_subplot(grid[1, :])
    textAx.axis('off')
    textAx.text(0, 1, 'Recommendation\n' + _recommendation_text(report),
                va='top', ha='left', fontsize=12, family='monospace',
                transform=textAx.transAxes)
    return fig
