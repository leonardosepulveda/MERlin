"""Figure for merlin.analysis.registrationdiagnostics' RegistrationDiagnostics,
drawn from the tables that task saves. The function returns a matplotlib
figure; merlin.plots.registry lists it and MakeFigures saves it.
"""

import numpy as np
from matplotlib import pyplot as plt

from merlin.analysis.registrationdiagnostics import NULL_BAND_LOCK_PX


def plot_registration_diagnostics(diagnosticsTask):
    """The camera template of the reference round, the round shift measured
    from the first and from the last bead frames (check 2), and the
    perpendicular shift of the stitching bands (check 3).
    """
    dataSet = diagnosticsTask.dataSet
    rounds = dataSet.load_dataframe_from_csv(
        'round_measurements', diagnosticsTask)
    bands = dataSet.load_dataframe_from_csv(
        'band_measurements', diagnosticsTask)
    template = dataSet.load_numpy_analysis_result_if_available(
        'reference_template', diagnosticsTask, None)
    micronsPerPixel = dataSet.get_microns_per_pixel()

    # Runs from before the template was saved have none: no panel then.
    nPanels = 3 if template is not None else 2
    fig, axes = plt.subplots(1, nPanels, figsize=(6 * nPanels, 6))
    if template is not None:
        low, high = np.percentile(template, [1, 99])
        axes[0].imshow(template, cmap='gray', vmin=low, vmax=high)
        axes[0].set_title('Camera template of the reference round')
    roundAx, bandAx = axes[-2], axes[-1]
    variantNames = {'raw': 'raw', 'template': 'template subtracted'}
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
    roundAx.set_title('Check 2: round shift, measured twice')
    for x, (variant, kind) in enumerate(
            [(v, k) for v in ('raw', 'template') for k in ('no_overlap', 'real')]):
        g = bands[(bands.variant == variant) & (bands.kind == kind)]
        bandAx.scatter(np.full(len(g), x) + np.random.default_rng(0).uniform(
            -0.2, 0.2, len(g)), g.perpendicular_px.abs().clip(lower=1e-2),
            s=12, alpha=0.7)
    bandAx.set_yscale('log')
    bandAx.set_xticks(range(4))
    bandAx.set_xticklabels(['raw,\nno overlap', 'raw,\nneighbours',
                            'template subtracted,\nno overlap',
                            'template subtracted,\nneighbours'])
    bandAx.axhline(NULL_BAND_LOCK_PX, color='#c0392b', ls='--', lw=1)
    bandAx.set_ylabel('|perpendicular band shift| (px)')
    bandAx.set_title('Check 3: can the beads stitch? Band shift of fovs '
                     'with and without overlap')
    return fig
