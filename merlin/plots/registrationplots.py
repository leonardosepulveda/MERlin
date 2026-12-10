"""Figures for merlin.analysis.registrationdiagnostics'
RegistrationDiagnostics, drawn from the tables and the report that task
saves: one figure per check, with a schematic of what the check looks
like when it passes and when it fails (made-up points) next to this
run's data, and below them what the report recommends from that check.
merlin.plots.registry lists them and MakeFigures saves them.
"""

import numpy as np
from matplotlib import pyplot as plt

from merlin.analysis.registrationdiagnostics import NULL_BAND_LOCK_PX
from merlin.analysis.registrationdiagnostics import PATTERN_LOCK_RATIO

PASS_COLOUR, FAIL_COLOUR = '#1e8449', '#c0392b'
_VARIANTS = {'raw': 'raw', 'template': 'template subtracted'}


def _load(diagnosticsTask):
    dataSet = diagnosticsTask.dataSet
    return (dataSet.load_dataframe_from_csv('round_measurements',
                                            diagnosticsTask),
            dataSet.load_dataframe_from_csv('band_measurements',
                                            diagnosticsTask),
            dataSet.load_json_analysis_result('registration_diagnostics',
                                              diagnosticsTask))


def _data_check1(ax, rounds, bands, micronsPerPixel):
    rng = np.random.default_rng(0)
    columns = [(v, k) for v in ('raw', 'template')
               for k in ('same_peak', 'unrelated_peak')]
    for x, (variant, column) in enumerate(columns):
        g = rounds[rounds.variant == variant]
        ax.scatter(np.full(len(g), x) + rng.uniform(-0.2, 0.2, len(g)),
                   g[column], s=12, alpha=0.7, color='C%d' % (x % 2))
    sameRaw = rounds.loc[rounds.variant == 'raw', 'same_peak'].median()
    ax.axhline(PATTERN_LOCK_RATIO * sameRaw, color=FAIL_COLOUR, ls='--',
               lw=1)
    ax.set_yscale('log')
    ax.set_xticks(range(4))
    ax.set_xticklabels(['raw,\nsame fov', 'raw,\nunrelated fov',
                        'template\nsubtracted,\nsame fov',
                        'template\nsubtracted,\nunrelated fov'])
    ax.set_ylabel('registration peak')


def _data_check2(ax, rounds, bands, micronsPerPixel):
    if 'last_dy_px' not in rounds:
        ax.text(0.5, 0.5, 'skipped: no second bead frame', ha='center',
                transform=ax.transAxes)
        return
    for (variant, g), marker in zip(rounds.groupby('variant'), 'os'):
        for axis, colour in (('dy', '#eb6834'), ('dx', '#2a78d6')):
            ax.scatter(g['first_%s_px' % axis] * micronsPerPixel,
                       g['last_%s_px' % axis] * micronsPerPixel, s=20,
                       marker=marker, color=colour, alpha=0.7,
                       label='%s, %s' % (axis, _VARIANTS[variant]))
    ax.axline((0, 0), slope=1, color='k', lw=1, ls='--')
    ax.legend(fontsize=8)
    ax.set_xlabel('shift, first bead frame (um)')
    ax.set_ylabel('shift, last bead frame (um)')


def _data_check3(ax, rounds, bands, micronsPerPixel):
    rng = np.random.default_rng(0)
    for x, (variant, kind) in enumerate(
            [(v, k) for v in ('raw', 'template')
             for k in ('no_overlap', 'real')]):
        g = bands[(bands.variant == variant) & (bands.kind == kind)]
        ax.scatter(np.full(len(g), x) + rng.uniform(-0.2, 0.2, len(g)),
                   g.perpendicular_px.abs().clip(lower=1e-2), s=12,
                   alpha=0.7, color='C%d' % (x % 2))
    ax.set_yscale('log')
    ax.set_xticks(range(4))
    ax.set_xticklabels(['raw,\nno overlap', 'raw,\nneighbours',
                        'template\nsubtracted,\nno overlap',
                        'template\nsubtracted,\nneighbours'])
    ax.axhline(NULL_BAND_LOCK_PX, color=FAIL_COLOUR, ls='--', lw=1)
    ax.set_ylabel('|band shift| (px)')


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


#: per check: title, schematic, data panel, the task its decision is
#: for, and the schematic's pass and fail texts
CHECKS = {
    1: ('Check 1: does an unrelated fov register?', _guide_check1,
        _data_check1, 'FiducialCorrelationWarp',
        'Passes: unrelated fovs far below the red line\n(half the same-fov '
        'peak). The beads drive\nregistration: no camera template.',
        'Fails: unrelated fovs near the same-fov peak.\nThe camera pattern '
        'is registered: subtract\nthe camera template.'),
    2: ('Check 2: do the first and last bead frames agree?', _guide_check2,
        _data_check2, 'FiducialCorrelationWarp',
        'Passes: points on the diagonal (r > 0.95).\nThe round shifts are '
        'real: registration\nconfirmed.',
        'Fails: points scatter off the diagonal: bead\nregistration is not '
        'confirmed (all points at 0:\nlocked by the camera pattern).'),
    3: ('Check 3: do bands of fovs that do not overlap stay apart?',
        _guide_check3, _data_check3, 'RegisterFovNeighbors',
        'Passes: no-overlap bands far above the red\nline (1 px). Stitch on '
        'the beads (if real\nedges correlate, Pearson >= 0.05; else on a\n'
        'max projection).',
        'Fails: no-overlap bands below the red line.\nThe camera rows lock '
        'the bands: subtract\nthe camera template for stitching.'),
}


def _check_text(report, check: int, taskName: str) -> str:
    """What the report recommends for taskName, and its reasons and
    warnings that come from this check."""
    recommendation = report.get('recommendation', {})
    block = recommendation.get(taskName, {})
    prefix = 'check %d' % check
    lines = ['This run: ' + '; '.join(
        r for r in recommendation.get(taskName + '_reasons', [])
        if r.startswith(prefix))]
    lines += ['Warning: %s' % w for w in report.get('warnings', [])
              if w.startswith(prefix)]
    lines.append('Recommended for %s: %s' % (taskName, ', '.join(
        '%s = %s' % item for item in block.items())
        if block else 'keep the default parameters'))
    return '\n'.join(lines)


def plot_registration_check(diagnosticsTask, check: int):
    """One check: what it looks like when it passes and when it fails
    (made-up points), this run's data to the right, and below, what the
    report recommends from it."""
    rounds, bands, report = _load(diagnosticsTask)
    title, guide, data, taskName, passText, failText = CHECKS[check]
    fig = plt.figure(figsize=(17, 6.8))
    grid = fig.add_gridspec(2, 3, height_ratios=[5, 1])
    passAx, failAx, dataAx = [fig.add_subplot(grid[0, i]) for i in range(3)]
    guide(passAx, check == 2)
    guide(failAx, check != 2)
    passAx.set_title(passText, fontsize=10, color=PASS_COLOUR, loc='left')
    failAx.set_title(failText, fontsize=10, color=FAIL_COLOUR, loc='left')
    for ax in (passAx, failAx):
        ax.set_facecolor('#f4f4f4')
    data(dataAx, rounds, bands,
         diagnosticsTask.dataSet.get_microns_per_pixel())
    dataAx.set_title('This run', fontsize=12, fontweight='bold', loc='left')
    textAx = fig.add_subplot(grid[1, :])
    textAx.axis('off')
    textAx.text(0, 0.9, _check_text(report, check, taskName), va='top',
                ha='left', fontsize=11, family='monospace',
                transform=textAx.transAxes)
    fig.suptitle('%s   (left: schematic, made-up points; right: this run)'
                 % title, fontsize=13, fontweight='bold')
    return fig


def plot_camera_template(diagnosticsTask):
    """The camera template of the reference round, if the run saved it."""
    template = diagnosticsTask.dataSet.load_numpy_analysis_result_if_available(
        'reference_template', diagnosticsTask, None)
    if template is None:
        return None
    fig, ax = plt.subplots(figsize=(7, 7))
    low, high = np.percentile(template, [1, 99])
    ax.imshow(template, cmap='gray', vmin=low, vmax=high)
    ax.set_title('Camera template of the reference round')
    return fig
