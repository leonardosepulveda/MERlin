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


def _guide_check1(ax, locked):
    rng = np.random.default_rng(1)
    same, unrelated = 0.3, (0.25 if locked else 0.008)
    for x, centre in enumerate((same, unrelated)):
        ax.scatter(np.full(25, x) + rng.uniform(-0.2, 0.2, 25),
                   centre * np.exp(rng.normal(0, 0.15, 25)), s=12,
                   color='C%d' % x)
    ax.axhline(PATTERN_LOCK_RATIO * same, color='#c0392b', ls='--', lw=1)
    ax.set_yscale('log')
    ax.set_ylim(2e-3, 1)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['same fov', 'unrelated fov'])
    ax.set_ylabel('registration peak')


def _guide_check2(ax, confirmed):
    rng = np.random.default_rng(2)
    first = rng.uniform(-0.1, 0.45, 40)
    last = first + rng.normal(0, 0.01 if confirmed else 0.12, 40)
    ax.scatter(first, last, s=12, color='#2a78d6')
    ax.axline((0, 0), slope=1, color='k', lw=1, ls='--')
    ax.set_xlabel('shift, first bead frame (um)')
    ax.set_ylabel('shift, last bead frame (um)')


def _guide_check3(ax, locked):
    rng = np.random.default_rng(3)
    for x, (centre, spread) in enumerate(
            ((0.3, 0.5) if locked else (250, 0.6), (8, 0.5))):
        ax.scatter(np.full(30, x) + rng.uniform(-0.2, 0.2, 30),
                   centre * np.exp(rng.normal(0, spread, 30)), s=12,
                   color='C%d' % x)
    ax.axhline(NULL_BAND_LOCK_PX, color='#c0392b', ls='--', lw=1)
    ax.set_yscale('log')
    ax.set_ylim(0.03, 2000)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['no overlap', 'neighbours'])
    ax.set_ylabel('|band shift| (px)')


def guide_registration_diagnostics(diagnosticsTask=None):
    """Schematic, with made-up points, of what each check's panel looks
    like when it passes and when it fails, and what the report then
    recommends."""
    rows = [
        ('Check 1: does an unrelated fov register?', _guide_check1,
         ('Passes: unrelated fovs far below the red line.\n'
          'The beads drive registration: no camera template.'),
         ('Fails: unrelated fovs near the same-fov peak.\nThe camera '
          'pattern is registered: subtract the\ncamera template '
          '(fiducial_template_task).')),
        ('Check 2: do the first and last bead frames agree?', _guide_check2,
         ('Passes: points on the diagonal (r > 0.95).\nThe round shifts '
          'are real: registration confirmed.'),
         ('Fails: points scatter off the diagonal.\nThe shifts are noise: '
          'bead registration is not\nconfirmed (all points at 0 = locked '
          'by the pattern).')),
        ('Check 3: do bands of fovs that do not overlap stay apart?',
         _guide_check3,
         ('Passes: no-overlap bands far above the red line.\nStitch on the '
          'beads (if real edges correlate,\nPearson >= 0.05; else stitch on '
          'a max projection).'),
         ('Fails: no-overlap bands below the red line (1 px).\nThe camera '
          'rows lock the bands: subtract the\ncamera template for '
          'stitching.')),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(12, 14))
    for row, (title, draw, passText, failText) in enumerate(rows):
        for column, (works, text, colour) in enumerate(
                ((True, passText, '#1e8449'), (False, failText, '#c0392b'))):
            ax = axes[row, column]
            # check 1 and 3 fail when locked, check 2 when not confirmed
            draw(ax, works if draw is _guide_check2 else not works)
            ax.set_title(text, fontsize=10, color=colour, loc='left')
        axes[row, 0].annotate(title, (0, 1), xytext=(0, 52),
                              xycoords='axes fraction',
                              textcoords='offset points', fontsize=13,
                              fontweight='bold')
    fig.suptitle('How to read the registration diagnostics: what each '
                 'panel looks like when the check passes (left) and fails '
                 '(right); made-up points', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=6)
    return fig
