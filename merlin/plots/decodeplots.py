from matplotlib import pyplot as plt
import numpy as np
import pandas

from merlin.plots._base import AbstractPlot, PlotMetadata
from merlin.analysis import filterbarcodes


def _bar_histogram(binEdges, counts) -> None:
    """Draw counts as bars that each span their own bin."""
    plt.bar(binEdges[:-1], counts, width=np.diff(binEdges), align='edge')


def plot_barcode_abundance(barcodeCounts, codebook, earlierCounts=None):
    """Count of each barcode, sorted, coding then blank, and on the right
    a narrow beeswarm of the same counts, one column each for coding and
    blank barcodes. earlierCounts (e.g. the earlier iterations of an
    optimization, one row each) are drawn behind in grey, each barcode
    at its place in the sorted order of barcodeCounts."""
    import seaborn

    counts = pandas.Series(np.asarray(barcodeCounts, dtype=float))
    coding = counts[counts.index.isin(codebook.get_coding_indexes())]\
        .sort_values(ascending=False)
    blank = counts[counts.index.isin(codebook.get_blank_indexes())]\
        .sort_values(ascending=False)
    colors = {'Coding': 'C0', 'Blank': 'C1'}

    fig, (rankAx, swarmAx) = plt.subplots(
        1, 2, figsize=(11, 5), sharey=True,
        gridspec_kw={'width_ratios': [4, 1]})
    order = np.concatenate([coding.index, blank.index])
    with np.errstate(divide='ignore'):
        for earlier in ([] if earlierCounts is None else earlierCounts):
            rankAx.plot(np.arange(len(order)),
                        np.log10(np.asarray(earlier, dtype=float)[order]),
                        '.', color='0.5', alpha=0.1, zorder=1)
    rankAx.plot(np.arange(len(coding)), np.log10(coding), '.',
                color=colors['Coding'], label='Coding', zorder=2)
    rankAx.plot(np.arange(len(coding), len(coding) + len(blank)),
                np.log10(blank), '.', color=colors['Blank'], label='Blank',
                zorder=2)
    rankAx.set_xlabel('Sorted barcode index')
    rankAx.set_ylabel('Count (log10)')
    rankAx.set_title('Barcode abundances')
    rankAx.legend()

    swarmDF = pandas.concat([
        pandas.DataFrame({'kind': kind, 'count': np.log10(values)})
        for kind, values in (('Coding', coding), ('Blank', blank))])
    seaborn.swarmplot(data=swarmDF, x='kind', y='count', hue='kind',
                      palette=colors, size=3, legend=False, ax=swarmAx)
    swarmAx.set_xlabel('')
    swarmAx.set_ylabel('')
    return fig


class MinimumDistanceDistributionPlot(AbstractPlot):

    def __init__(self, analysisTask):
        super().__init__(analysisTask)

    def get_required_tasks(self):
        return {'decode_task': 'all'}

    def get_required_metadata(self):
        return [DecodedBarcodesMetadata]

    def _generate_plot(self, inputTasks, inputMetadata):
        decodeMetadata = inputMetadata[
            'decodeplots/DecodedBarcodesMetadata']

        fig = plt.figure(figsize=(4, 4))
        _bar_histogram(decodeMetadata.distanceBins,
                       decodeMetadata.distanceCounts)
        plt.xlabel('Barcode distance')
        plt.ylabel('Count')
        plt.title('Distance distribution for all barcodes')

        return fig


class AreaDistributionPlot(AbstractPlot):

    def __init__(self, analysisTask):
        super().__init__(analysisTask)

    def get_required_tasks(self):
        return {'decode_task': 'all'}

    def get_required_metadata(self):
        return [DecodedBarcodesMetadata]

    def _generate_plot(self, inputTasks, inputMetadata):
        decodeMetadata = inputMetadata[
            'decodeplots/DecodedBarcodesMetadata']
        fig = plt.figure(figsize=(4, 4))
        _bar_histogram(decodeMetadata.areaBins, decodeMetadata.areaCounts)
        plt.xlabel('Barcode area (pixels)')
        plt.ylabel('Count')
        plt.title('Area distribution for all barcodes')

        return fig


class MeanIntensityDistributionPlot(AbstractPlot):

    def __init__(self, analysisTask):
        super().__init__(analysisTask)

    def get_required_tasks(self):
        return {'decode_task': 'all'}

    def get_required_metadata(self):
        return [DecodedBarcodesMetadata]

    def _generate_plot(self, inputTasks, inputMetadata):
        decodeMetadata = inputMetadata[
            'decodeplots/DecodedBarcodesMetadata']
        fig = plt.figure(figsize=(4, 4))
        _bar_histogram(decodeMetadata.intensityBins,
                       decodeMetadata.intensityCounts)
        plt.xlabel('Mean intensity ($log_{10}$)')
        plt.ylabel('Count')
        plt.title('Intensity distribution for all barcodes')

        return fig


class DecodedBarcodeAbundancePlot(AbstractPlot):

    def __init__(self, analysisTask):
        super().__init__(analysisTask)

    def get_required_tasks(self):
        return {'decode_task': 'all'}

    def get_required_metadata(self):
        return [DecodedBarcodesMetadata]

    def _generate_plot(self, inputTasks, inputMetadata):
        decodeTask = inputTasks['decode_task']
        codebook = decodeTask.get_codebook()
        decodeMetadata = inputMetadata[
            'decodeplots/DecodedBarcodesMetadata']

        return plot_barcode_abundance(decodeMetadata.barcodeCounts, codebook)


class AreaIntensityViolinPlot(AbstractPlot):

    def __init__(self, analysisTask):
        super().__init__(analysisTask)

    def get_required_tasks(self):
        return {'decode_task': 'all'}

    def get_required_metadata(self):
        return [DecodedBarcodesMetadata]

    def _generate_plot(self, inputTasks, inputMetadata):
        decodeTask = inputTasks['decode_task']
        decodeMetadata = inputMetadata[
            'decodeplots/DecodedBarcodesMetadata']

        bins = decodeMetadata.intensityBins[:-1]

        def distribution_dict(countList):
            if np.max(countList) > 0:
                return {'coords': bins,
                        'vals': countList,
                        'mean': np.average(bins, weights=countList),
                        'median': np.average(bins, weights=countList),
                        'min': bins[np.nonzero(countList)[0]],
                        'max': bins[np.nonzero(countList)[-1]]}
            else:
                return {'coords': bins,
                        'vals': countList,
                        'mean': 0,
                        'median': 0,
                        'min': 0,
                        'max': 0}

        vpstats = [distribution_dict(x) for x in 
                   decodeMetadata.intensityCountsByArea]

        fig = plt.figure(figsize=(15, 5))
        ax = plt.subplot(1, 1, 1)
        ax.violin(vpstats, positions=decodeMetadata.areaBins[:-1],
                  showmeans=True, showextrema=False)

        if 'filter_task' in inputTasks and isinstance(
                inputTasks['filter_task'],
                filterbarcodes.FilterBarcodes):
            plt.axvline(
                x=inputTasks['filter_task'].parameters['area_threshold'] - 0.5,
                color='green', linestyle=':')
            plt.axhline(y=np.log10(
                inputTasks['filter_task'].parameters['intensity_threshold']),
                color='green', linestyle=':')

        plt.xlabel('Barcode area (pixels)')
        plt.ylabel('Mean intensity ($log_{10}$)')
        plt.title('Intensity distribution by barcode area')
        plt.xlim([0, 17])

        return fig


class DecodedBarcodesMetadata(PlotMetadata):

    def __init__(self, analysisTask, taskDict):
        super().__init__(analysisTask, taskDict)
        self.decodeTask = self._taskDict['decode_task']
        codebook = self.decodeTask.get_codebook()

        self.completeFragments = self._load_numpy_metadata(
            'complete_fragments', [False]*self.decodeTask.fragment_count())
        self.areaBins = np.arange(25)
        self.areaCounts = self._load_numpy_metadata(
            'area_counts', np.zeros(len(self.areaBins)-1))

        self.barcodeCounts = self._load_numpy_metadata(
            'barcode_counts', np.zeros(codebook.get_barcode_count()))
        if np.sum(self.completeFragments) >= min(
                20, self.decodeTask.fragment_count()):
            self.intensityBins = self._load_numpy_metadata('intensity_bins')
            self.intensityCounts = self._load_numpy_metadata(
                'intensity_counts', np.zeros(len(self.intensityBins)-1))
            self.distanceBins = self._load_numpy_metadata('distance_bins')
            self.distanceCounts = self._load_numpy_metadata(
                'distance_counts', np.zeros(len(self.distanceBins)-1))
            self.intensityCountsByArea = self._load_numpy_metadata(
                'intensity_by_area',
                np.zeros((len(self.areaBins)-1, len(self.intensityBins)-1)))
            self.binsDetermined = True

        self.binsDetermined = False
        self.queuedBarcodeData = []

    def _determine_bins(self):
        aggregateDF = pandas.concat(self.queuedBarcodeData)
        minIntensity = np.log10(aggregateDF['mean_intensity'].min())
        maxIntensity = np.log10(aggregateDF['mean_intensity'].max())
        self.intensityBins = np.linspace(minIntensity, maxIntensity, 100)

        minDistance = aggregateDF['min_distance'].min()
        maxDistance = aggregateDF['min_distance'].max()
        self.distanceBins = np.linspace(minDistance, maxDistance, 100)

        self.intensityCountsByArea = \
            np.zeros((len(self.areaBins)-1, len(self.intensityBins)-1))
        self.distanceCounts = np.zeros(len(self.distanceBins)-1)
        self.intensityCounts = np.zeros(len(self.intensityBins)-1)

        self._save_numpy_metadata(self.intensityBins, 'intensity_bins')
        self._save_numpy_metadata(self.distanceBins, 'distance_bins')

        self.binsDetermined = True

    def _extract_from_barcodes(self, barcodes):
        self.barcodeCounts += np.histogram(
            barcodes['barcode_id'],
            bins=np.arange(len(self.barcodeCounts)+1))[0]

        self.areaCounts += np.histogram(barcodes['area'],
                                        bins=self.areaBins)[0]
        self.intensityCounts += np.histogram(
            np.log10(barcodes['mean_intensity']), bins=self.intensityBins)[0]
        # distanceBins are in the units of min_distance itself (see
        # _determine_bins), so the values are binned as they are.
        self.distanceCounts += np.histogram(
            barcodes['min_distance'], bins=self.distanceBins)[0]

        for i, currentArea in enumerate(self.areaBins[:-1]):
            self.intensityCountsByArea[i, :] += np.histogram(
                np.log10(barcodes[barcodes['area'] == currentArea][
                    'mean_intensity']),
                bins=self.intensityBins)[0]

    def update(self) -> None:
        updated = False
        decodeTask = self._taskDict['decode_task']

        for i in range(decodeTask.fragment_count()):
            if not self.completeFragments[i] and decodeTask.is_complete(i):
                self.completeFragments[i] = True

                self.queuedBarcodeData.append(
                    decodeTask.get_barcode_database().get_barcodes(
                        i,
                        columnList=['barcode_id', 'area', 'mean_intensity',
                                    'min_distance']))

                if np.sum(self.completeFragments) \
                        >= min(20, decodeTask.fragment_count()):
                    if not self.binsDetermined:
                        self._determine_bins()

                    for bcData in self.queuedBarcodeData:
                        self._extract_from_barcodes(bcData)
                        updated = True
                    self.queuedBarcodeData = []

        if updated:
            self._save_numpy_metadata(self.completeFragments,
                                      'complete_fragments')
            self._save_numpy_metadata(self.barcodeCounts, 'barcode_counts')
            self._save_numpy_metadata(self.areaCounts, 'area_counts')
            self._save_numpy_metadata(self.intensityCounts, 'intensity_counts')
            self._save_numpy_metadata(self.distanceCounts, 'distance_counts')
            self._save_numpy_metadata(self.intensityCountsByArea,
                                      'intensity_by_area')

    def is_complete(self) -> bool:
        return all(self.completeFragments)
