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
    # Runs from before the template was saved have no template to show.
    template = dataSet.load_numpy_analysis_result_if_available(
        'reference_template', diagnosticsTask, None)
    micronsPerPixel = dataSet.get_microns_per_pixel()

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    if template is not None:
        low, high = np.percentile(template, [1, 99])
        axes[0].imshow(template, cmap='gray', vmin=low, vmax=high)
    else:
        axes[0].text(0.5, 0.5, 'template not saved by this run',
                     ha='center', va='center', transform=axes[0].transAxes)
        axes[0].set_axis_off()
    axes[0].set_title('reference-round camera template')
    if 'last_dy_px' in rounds:
        for (variant, g), marker in zip(rounds.groupby('variant'), 'os'):
            for axis, color in (('dy', '#eb6834'), ('dx', '#2a78d6')):
                axes[1].scatter(g['first_%s_px' % axis] * micronsPerPixel,
                                g['last_%s_px' % axis] * micronsPerPixel,
                                s=20, marker=marker, color=color, alpha=0.7,
                                label='%s %s' % (variant, axis))
        axes[1].axline((0, 0), slope=1, color='k', lw=1, ls='--')
        axes[1].legend()
    axes[1].set_xlabel('shift from first bead frames (um)')
    axes[1].set_ylabel('shift from last bead frames (um)')
    axes[1].set_title('check 2: round shift, measured twice')
    for x, (variant, kind) in enumerate(
            [(v, k) for v in ('raw', 'template') for k in ('no_overlap', 'real')]):
        g = bands[(bands.variant == variant) & (bands.kind == kind)]
        axes[2].scatter(np.full(len(g), x) + np.random.default_rng(0).uniform(
            -0.2, 0.2, len(g)), g.perpendicular_px.abs().clip(lower=1e-2),
            s=12, alpha=0.7)
    axes[2].set_yscale('log')
    axes[2].set_xticks(range(4))
    axes[2].set_xticklabels(['raw null', 'raw real', 'template null',
                             'template real'])
    axes[2].axhline(NULL_BAND_LOCK_PX, color='#c0392b', ls='--', lw=1)
    axes[2].set_ylabel('|perpendicular band shift| (px)')
    axes[2].set_title('check 3: stitching bands')
    return fig
