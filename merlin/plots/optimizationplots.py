import numpy as np
import seaborn  # noqa: F401 -- registers the 'rocket' colormap
from matplotlib import colors as mcolors
from matplotlib import pyplot as plt

from merlin.plots import _style
from merlin.plots import decodeplots
from merlin.plots._base import AbstractPlot


def _bit_colors(optimizeTask):
    """The colour channel of each bit, and a plot colour for each colour
    channel (the default colour cycle, in sorted order, so every figure
    gives a channel the same colour)."""
    codebook = optimizeTask.get_codebook()
    dataOrganization = optimizeTask.dataSet.get_data_organization()
    channels = [dataOrganization.get_data_channel_color(
        dataOrganization.get_data_channel_for_bit(x))
        for x in codebook.get_bit_names()]
    return channels, {c: 'C%i' % i for i, c in enumerate(sorted(set(channels)))}


def _history_figure(history, itemLabel, valueLabel, lineColors, legend,
                    log: bool):
    """Heatmap of history (iteration x item; iteration on x) on the left,
    the same values as one line per item against iteration on the
    right. itemLabel names the items (y axis of the heatmap)."""
    fig, (heatAx, lineAx) = plt.subplots(1, 2, figsize=(11, 5))
    history = np.asarray(history, dtype=float)
    norm = None
    if log:
        positive = history[history > 0]
        norm = mcolors.LogNorm(vmin=positive.min(), vmax=positive.max())
    # Iteration on x, as in the line plot.
    image = heatAx.imshow(history.T, aspect='auto', interpolation='nearest',
                          cmap='rocket', norm=norm, origin='lower')
    _style.colorbar(image, heatAx, valueLabel)
    heatAx.set_xlabel('Iteration number')
    heatAx.set_ylabel(itemLabel)
    heatAx.set_xticks(range(len(history)))
    iterations = np.arange(len(history))
    for item, color in enumerate(lineColors):
        # Blank barcodes (red) on top of the many coding ones.
        lineAx.plot(iterations, history[:, item], '-', color=color, lw=0.8,
                    alpha=0.6, zorder=3 if color == 'r' else 2)
    if log:
        lineAx.set_yscale('log')
    else:
        lineAx.set_ylim(bottom=0)
    lineAx.set_xticks(iterations)
    lineAx.set_xlabel('Iteration number')
    lineAx.set_ylabel(valueLabel)
    lineAx.legend(handles=[plt.Line2D([], [], color=c, label=l)
                           for l, c in legend.items()])
    return fig, heatAx, lineAx


class OptimizationScaleFactorsPlot(AbstractPlot):

    def __init__(self, analysisTask):
        super().__init__(analysisTask)

    def get_required_tasks(self):
        return {'optimize_task': 'all'}

    def get_required_metadata(self):
        return []

    def _generate_plot(self, inputTasks, inputMetadata):
        optimizeTask = inputTasks['optimize_task']
        channels, channelColors = _bit_colors(optimizeTask)
        fig, heatAx, lineAx = _history_figure(
            optimizeTask.get_scale_factor_history(), 'Bit index',
            'Scale factor', [channelColors[c] for c in channels],
            channelColors, log=False)
        heatAx.set_title('Scale factor of each bit at each iteration')
        lineAx.set_title('Scale factor of each bit against iteration')
        return fig


class ScaleFactorVsBitNumberPlot(AbstractPlot):

    def __init__(self, analysisTask):
        super().__init__(analysisTask)

    def get_required_tasks(self):
        return {'optimize_task': 'all'}

    def get_required_metadata(self):
        return []

    def _generate_plot(self, inputTasks, inputMetadata):
        optimizeTask = inputTasks['optimize_task']
        colors, channelColors = _bit_colors(optimizeTask)

        scaleFactors = optimizeTask.get_scale_factors()
        scaleFactorsByColor = {c: [] for c in sorted(channelColors)}
        for i, s in enumerate(scaleFactors):
            scaleFactorsByColor[colors[i]].append((i, s))

        fig = plt.figure(figsize=(5, 5))
        # Earlier iterations as grey lines, darker towards the last one.
        history = optimizeTask.get_scale_factor_history()
        for i, earlier in enumerate(history[:-1]):
            plt.plot(earlier, '-', color='0.4', lw=0.8,
                     alpha=0.2 + 0.6 * (i + 1) / len(history))
        handles = [plt.plot([x[0] for x in d], [x[1] for x in d], 'o',
                            color=channelColors[c])[0]
                   for c, d in scaleFactorsByColor.items()]

        plt.legend(handles, scaleFactorsByColor.keys())
        plt.ylim(bottom=0)
        plt.xlabel('Bit index')
        plt.ylabel('Scale factor magnitude')
        plt.title('Scale factor magnitude vs bit index\n'
                  '(points: last iteration, grey lines: earlier ones)')
        return fig


class OptimizationBarcodeCountsPlot(AbstractPlot):

    def __init__(self, analysisTask):
        super().__init__(analysisTask)

    def get_required_tasks(self):
        return {'optimize_task': 'all'}

    def get_required_metadata(self):
        return []

    def _generate_plot(self, inputTasks, inputMetadata):
        optimizeTask = inputTasks['optimize_task']
        history = optimizeTask.get_barcode_count_history()
        blanks = set(optimizeTask.get_codebook().get_blank_indexes())
        legend = {'coding': '0.35', 'blank': 'r'}
        fig, heatAx, lineAx = _history_figure(
            history, 'Barcode index', 'Barcode count',
            [legend['blank' if i in blanks else 'coding']
             for i in range(np.shape(history)[1])], legend, log=True)
        heatAx.set_title('Count of each barcode at each iteration')
        lineAx.set_title('Count of each barcode against iteration')
        return fig


class OptimizationBarcodeAbundancePlot(AbstractPlot):
    """The barcode abundance plot of decoding, for the last iteration,
    with the earlier iterations behind it in grey."""

    def __init__(self, analysisTask):
        super().__init__(analysisTask)

    def get_required_tasks(self):
        return {'optimize_task': 'all'}

    def get_required_metadata(self):
        return []

    def _generate_plot(self, inputTasks, inputMetadata):
        optimizeTask = inputTasks['optimize_task']
        history = np.asarray(optimizeTask.get_barcode_count_history(),
                             dtype=float)
        fig = decodeplots.plot_barcode_abundance(
            history[-1], optimizeTask.get_codebook(), history[:-1])
        fig.axes[0].set_title('Barcode abundances, last iteration (grey: '
                              'earlier iterations)')
        return fig
