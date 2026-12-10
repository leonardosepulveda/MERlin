"""The list of every figure MERlin draws: which task each belongs to and
which function draws it. MakeFigures (merlin.analysis.makefigures) walks
this list for every completed task of a data set.

To add a figure, write a function that takes the task and returns a
matplotlib figure (or None if there is nothing to draw), and add a
Figure(...) line to FIGURES below.
"""

from typing import Callable, Dict, List, Optional, Tuple

from merlin.analysis import acquisitionqc
from merlin.analysis import decode
from merlin.analysis import filterbarcodes
from merlin.analysis import globalalign
from merlin.analysis import optimize
from merlin.analysis import partition
from merlin.analysis import registrationdiagnostics
from merlin.analysis import segment
from merlin.analysis import slurmreport
from merlin.analysis import warp
from merlin.plots import acquisitionplots
from merlin.plots import cellplots
from merlin.plots import decodeplots
from merlin.plots import filterplots
from merlin.plots import globalalignplots
from merlin.plots import optimizationplots
from merlin.plots import partitionplots
from merlin.plots import registrationplots
from merlin.plots import resourceplots
from merlin.plots import warpplots

#: figure groups, in the order of the pipeline
GROUPS = ['acquisition', 'registration', 'stitching', 'optimize', 'decode', 'filter',
          'segmentation', 'resources']


class FigureContext:
    """What a figure may need besides its own task."""

    def __init__(self, figureTask, tasks: Dict):
        """
        Args:
            figureTask: the task the figures are drawn for (MakeFigures).
                Anything a figure caches is saved in its folder.
            tasks: every task of the data set, by name.
        """
        self.figureTask = figureTask
        self.tasks = tasks
        #: metadata computed once and shared by the plots that need it
        self.metadata = {}

    def complete_tasks_of_class(self, taskClass) -> List:
        return [t for t in self.tasks.values()
                if isinstance(t, taskClass) and t.is_complete()]


#: one figure to draw: (figure name, caption, function returning the figure)
FigureItem = Tuple[str, str, Callable]


class Figure:
    """A figure drawn from one task by a function draw(task)."""

    def __init__(self, name: str, group: str, caption: str, taskClass,
                 draw: Optional[Callable] = None):
        self.name = name
        self.group = group
        self.caption = caption
        self.taskClass = taskClass
        self._draw = draw

    def items(self, task, context: FigureContext) -> List[FigureItem]:
        """The figures this entry draws for task: usually one, none if it
        does not apply to this task, several if their number depends on
        the data."""
        return [(self.name, self.caption, lambda: self._draw(task))]


class PerColourFigure(Figure):
    """One figure per colour of the frames AcquisitionQC measured:
    name and caption hold %s for the colour, colours(task) lists them
    and draw(task, colour) draws one."""

    def __init__(self, name, group, caption, taskClass, draw, colours):
        super().__init__(name, group, caption, taskClass, draw)
        self._colours = colours

    def items(self, task, context):
        return [(self.name % c, self.caption % acquisitionplots._colour_name(c),
                 lambda c=c: self._draw(task, c))
                for c in self._colours(task)]


class WithCellsFigure(Figure):
    """A figure of a task and the data set's only completed
    ExportCellMetadata: draw(task, exportTask)."""

    def items(self, task, context):
        exports = context.complete_tasks_of_class(segment.ExportCellMetadata)
        if len(exports) != 1:
            return []
        return [(self.name, self.caption,
                 lambda: self._draw(task, exports[0]))]


class PlotClassFigure(Figure):
    """A figure drawn by one of the AbstractPlot classes. The task is
    passed to the plot under the given role (e.g. 'decode_task'). A plot
    that also needs the global alignment gets the data set's only
    completed one."""

    def __init__(self, plotClass, role: str, group: str, caption: str,
                 taskClass):
        super().__init__(plotClass.__name__, group, caption, taskClass)
        self._plotClass = plotClass
        self._role = role

    def _task_dict(self, plot, task, context) -> Optional[Dict]:
        taskDict = {self._role: task}
        if 'global_align_task' in plot.get_required_tasks():
            alignTasks = context.complete_tasks_of_class(
                globalalign.GlobalAlignment)
            if len(alignTasks) != 1:
                return None
            taskDict['global_align_task'] = alignTasks[0]
        return taskDict if plot.is_relevant(taskDict) else None

    def items(self, task, context):
        plot = self._plotClass(context.figureTask)
        taskDict = self._task_dict(plot, task, context)
        if taskDict is None:
            return []
        return [(self.name, self.caption,
                 lambda: self._draw_plot(plot, taskDict, context))]

    @staticmethod
    def _draw_plot(plot, taskDict, context):
        metadataDict = {}
        for metadataClass in plot.get_required_metadata():
            key = (metadataClass,
                   tuple(t.get_analysis_name() for t in taskDict.values()))
            if key not in context.metadata:
                metadata = metadataClass(context.figureTask, taskDict)
                metadata.update()
                if not metadata.is_complete():
                    raise RuntimeError(
                        '%s metadata not complete after a single update'
                        % metadataClass.metadata_name())
                context.metadata[key] = metadata
            metadataDict[metadataClass.metadata_name()] = context.metadata[key]
        fig = plot._generate_plot(taskDict, metadataDict)
        fig.tight_layout(pad=1)
        return fig


class LastIterationFigure(PlotClassFigure):
    """An optimization figure, drawn only for the last iteration: each
    iteration's figure already contains the ones before it."""

    def items(self, task, context):
        isPrevious = any(
            isinstance(t, optimize.OptimizeIteration)
            and t.parameters.get('previous_iteration')
            == task.get_analysis_name()
            for t in context.tasks.values())
        return [] if isPrevious else super().items(task, context)


def _summary(plotFunction) -> Callable:
    return lambda task: plotFunction(resourceplots.load_reports(task))


def _plot_class_figures(plotModule, role, group, taskClass, captions,
                        figureClass=PlotClassFigure) -> List[Figure]:
    return [figureClass(getattr(plotModule, name), role, group, caption,
                        taskClass)
            for name, caption in captions.items()]


FIGURES = [
    *[Figure(name, 'acquisition', caption, acquisitionqc.AcquisitionQC,
             draw) for name, caption, draw in [
        ('stage_z_by_fov',
         'Stage-z the focus lock held at the first frame of each image of '
         'each fov (from its .off file), one line per round. Lines that '
         'separate show drift between rounds.',
         acquisitionplots.plot_stage_z_by_fov),
        ('stage_z_violin',
         'Distribution of the same stage-z over all fovs, one violin '
         'per round.',
         acquisitionplots.plot_stage_z_violin),
        ('stage_z_map',
         'The same stage-z over the sample, one square per fov: the '
         'first round as it is (a tilt of the sample shows as a '
         'gradient), then every other round minus the first (a change '
         'of focus between rounds shows as colour).',
         acquisitionplots.plot_stage_z_map),
    ]],
    PerColourFigure(
        'intensity_map_%s', 'acquisition',
        'Median intensity of each fov at the middle plane of the z stack, '
        '%s, one panel per round, on one colour scale (1st to 99th '
        'percentile of all its fovs), at most 5 panels per row.',
        acquisitionqc.AcquisitionQC, acquisitionplots.plot_intensity_map,
        acquisitionplots.map_colours),
    PerColourFigure(
        'intensity_by_round_%s', 'acquisition',
        'Median intensity per fov of the %s frames (for blank frames the '
        'mean, as their median is the camera offset in every frame), one '
        'violin per round (line: median over the fovs): for data frames at '
        'the middle plane of the z stack, for bead and blank frames the '
        'median over the image\'s frames. Frame colours come from the frame tables of the '
        'shutter files; blank frames have no illumination; unknown: '
        'frames of an image with no frame table that the data '
        'organization does not list.',
        acquisitionqc.AcquisitionQC, acquisitionplots.plot_intensity_by_round,
        acquisitionplots.round_colours),

    Figure('shift_vectors', 'registration',
           'Bead shift of each hybridization round against the reference '
           'round, one point per fov and round, coloured by round. Data '
           'channels imaged in one round share its shift. Axes span 1.2 x '
           'the largest shift.',
           warp.FiducialCorrelationWarp, warpplots.plot_shift_vectors),
    Figure('shift_distance_histogram', 'registration',
           'Histogram of the shift distance over all fovs and rounds, '
           'median dashed. Axes span 1.2 x the largest distance and count.',
           warp.FiducialCorrelationWarp,
           warpplots.plot_shift_distance_histogram),
    Figure('shift_deviation_heatmap', 'registration',
           'Shift distance minus its median for every fov and round: a '
           'round that moved as a whole shows as a band, a single bad fov '
           'as a spot.',
           warp.FiducialCorrelationWarp,
           warpplots.plot_shift_deviation_heatmap),
    *[Figure('registration_check%d' % check, 'registration',
             'RegistrationDiagnostics, run on a subset of fovs before the '
             'full analysis, %s Left: what this check looks like when it '
             'passes and when it fails (a schematic, made-up points); '
             'right: this run. Below: what the report recommends from it. '
             'Raw: bead images as they are; template subtracted: after '
             'subtracting the camera template (the pixel-wise median bead '
             'image of other fovs).' % caption,
             registrationdiagnostics.RegistrationDiagnostics,
             lambda task, check=check:
                 registrationplots.plot_registration_check(task, check))
      for check, caption in [
          (1, 'check 1: the registration peak of a fov against itself in '
              'the comparison round and against an unrelated fov. An '
              'unrelated fov peaking above the red line (half the same-fov '
              'peak) means the camera pattern, not the sample, is '
              'registered.'),
          (2, 'check 2: each round\'s shift measured from the first and '
              'from the last bead frame, which should agree (diagonal).'),
          (3, 'check 3: shift between the facing edge bands of two fovs, '
              'for neighbours and for fovs that do not overlap. '
              'Non-overlapping bands should give large random shifts; '
              'below the red line (1 px), the camera pattern locks them.'),
      ]],
    Figure('camera_template', 'registration',
           'The camera template RegistrationDiagnostics built for the '
           'reference round (pixel-wise median bead image of other fovs), '
           'if the run saved it.',
           registrationdiagnostics.RegistrationDiagnostics,
           registrationplots.plot_camera_template),

    Figure('direction_reliability', 'stitching',
           'Measured minus nominal offset between neighbouring fovs, '
           'coloured by direction.',
           globalalign.LeastSquaresGlobalAlignment,
           globalalignplots.plot_direction_reliability),
    Figure('grid_overlay', 'stitching',
           'Outline of the whole fov grid (outer boundary and holes), '
           'nominal and corrected.',
           globalalign.LeastSquaresGlobalAlignment,
           globalalignplots.plot_grid_overlay),
    *[Figure('corner_zoom_%s' % which, 'stitching',
             '40 x 40 um around the shared corner of four fovs, for the '
             'corner with the %s mean bead overlap correlation. Rows: DAPI '
             '(max projection) and the beads the fovs were stitched on, '
             'each placed at the nominal and at the corrected positions. '
             'Fovs in magenta and green; where they agree they add to '
             'white. Dashed: fov borders. The bead correlation also '
             'reflects how many and how bright the beads are, not only '
             'the alignment.' % word,
             globalalign.LeastSquaresGlobalAlignment,
             lambda task, which=which: globalalignplots.plot_corner_zoom(
                 task, which))
      for which, word in (('best', 'highest'), ('median', 'median'),
                          ('worst', 'lowest'))],
    Figure('overlap_correlation_grid', 'stitching',
           'Corrected fov grid, each neighbour edge coloured by the '
           'correlation of the bead images in the overlap, at the '
           'corrected positions.',
           globalalign.LeastSquaresGlobalAlignment,
           globalalignplots.plot_overlap_correlation_grid),
    Figure('overlap_correlation_histogram', 'stitching',
           'Histogram of the bead overlap correlation over all neighbour '
           'edges, at the corrected positions.',
           globalalign.LeastSquaresGlobalAlignment,
           globalalignplots.plot_overlap_correlation_histogram),

    *_plot_class_figures(
        optimizationplots, 'optimize_task', 'optimize',
        optimize.OptimizeIteration, {
            'OptimizationScaleFactorsPlot':
                'Scale factor of each bit at each iteration: as a heatmap '
                '(left) and as one line per bit, coloured by colour '
                'channel (right).',
            'ScaleFactorVsBitNumberPlot':
                'Scale factor of each bit: the last iteration as points '
                'coloured by colour channel, earlier iterations as grey '
                'lines.',
            'OptimizationBarcodeCountsPlot':
                'Count of each barcode at each iteration, log scale: as a '
                'heatmap (left) and as one line per barcode, coding and '
                'blank (right).',
            'OptimizationBarcodeAbundancePlot':
                'Count of each barcode at the last iteration, sorted, '
                'coding then blank, as in the decode abundance plot; '
                'behind it in grey, the same barcodes at the earlier '
                'iterations. Right, the last iteration as a beeswarm.',
        }, figureClass=LastIterationFigure),

    *_plot_class_figures(
        decodeplots, 'decode_task', 'decode', decode.Decode, {
            'DecodedBarcodeAbundancePlot':
                'Count of each barcode before filtering, sorted, coding '
                'and blank; right, the same counts as a beeswarm.',
            'AreaDistributionPlot':
                'Histogram of barcode area in pixels.',
            'MeanIntensityDistributionPlot':
                'Histogram of barcode mean intensity (log10).',
            'AreaIntensityViolinPlot':
                'Mean intensity (log10) of the barcodes of each area.',
            'MinimumDistanceDistributionPlot':
                'Histogram of the distance from each barcode to the '
                'nearest codebook entry.',
        }),

    *_plot_class_figures(
        filterplots, 'filter_task', 'filter',
        filterbarcodes.AbstractFilterBarcodes, {
            'FilteredBarcodeAbundancePlot':
                'Count of each barcode after filtering, sorted, coding '
                'and blank; right, the same counts as a beeswarm.',
            'CodingBarcodeSpatialDistribution':
                'Density of coding barcodes over the whole sample.',
            'BlankBarcodeSpatialDistribution':
                'Density of blank barcodes over the whole sample.',
            'CodingBarcodeFOVDistributionPlot':
                'Where coding barcodes fall inside the fov, summed over '
                'all fovs.',
            'BlankBarcodeFOVDistributionPlot':
                'Where blank barcodes fall inside the fov, summed over '
                'all fovs.',
            'BarcodeRadialDensityPlot':
                'Barcode density against distance from the fov centre, '
                'single-colour and multi-colour barcodes.',
            'AdaptiveFilterMisidentificationVsAbundance':
                'Barcodes kept against misidentification rate, with the '
                'chosen threshold circled.',
            'AdaptiveFilterCountsPerArea':
                'Barcode count per area, all and passed filtering.',
            'AdaptiveFilterBarcodeDistributionPlots':
                'For each area: intensity against minimum distance for '
                'all barcodes, blank barcodes, the blank fraction and '
                'the accepted bins.',
        }),

    Figure('z_corrected_vs_z', 'segmentation',
           'z-corrected against z of every cell centre (middle), and '
           'their difference (right; dashed: median, dotted: 1st and 99th '
           'percentile). z is the cell centre\'s position in its fov\'s '
           'z stack. Left, a schematic: the image planes are tilted '
           'against the section, so z-corrected = z + the tilt times the '
           'distance from the fov centre + the fov\'s residual offset, on '
           'one scale for all fovs (the export\'s depth column, from its '
           'depth task).',
           segment.ExportCellMetadata, cellplots.plot_z_corrected_vs_z),
    Figure('z_corrected_minus_z_map', 'segmentation',
           'Median z-corrected minus z of the cells over the whole '
           'sample, in bins of 1/8 of a fov.',
           segment.ExportCellMetadata, cellplots.plot_z_corrected_minus_z_map),
    *[Figure(name, 'segmentation', caption, segment.ExportCellMetadata,
             draw) for name, caption, draw in [
        ('cell_volume_distribution',
         'Histogram of cell volume (log-spaced bins), median marked.',
         cellplots.plot_volume_distribution),
        ('cell_volume_vs_z',
         'Median cell volume in each 1 um bin of the z of the cell centre '
         '(left) and of its z-corrected (right: corrected for the fov z '
         'offsets and the focal tilt), with the 25th to 75th percentile.',
         cellplots.plot_volume_vs_z),
        ('cells_per_z_corrected',
         'Number of cells in each 1 um bin of z-corrected.',
         cellplots.plot_cells_per_z_corrected),
        ('cell_volume_by_z_violin',
         'Cell volume against the z of the cell centre in its fov\'s z '
         'stack, one violin per 1 um bin of z (bins with at least 10 '
         'cells; line: median), log scale.',
         cellplots.plot_volume_by_z_violin),
        ('cell_volume_histograms_by_z',
         'Histogram of cell volume in each 1 um bin of z, drawn as a line '
         'at its z, from the bin\'s 5th to its 95th percentile: how the '
         'distribution of cell size changes through the stack.',
         cellplots.plot_volume_histograms_by_z),
        *[('fov_example_p%i' % p,
           'DAPI of the fov at the %ith percentile of cells per fov, at '
           'the z plane with the most cells, with the cells of that plane '
           'filled and outlined; below and right, the z stack cut along '
           'the middle row and the middle column (marked), with the cells '
           'that cross it. Dotted: the area no neighbour overlaps. The '
           'image is the one cellpose segmented (flat-field corrected and '
           'warped).' % p,
           lambda task, p=p: cellplots.plot_fov_example(task, p))
          for p in cellplots.EXAMPLE_PERCENTILES],
        ('cell_volume_map',
         'Median cell volume over the whole sample, in bins of 1/8 of a '
         'fov.',
         cellplots.plot_volume_map),
        ('cell_count_map',
         'Number of cells over the whole sample, in bins of 1/8 of a fov.',
         cellplots.plot_cell_count_map),
        *[('cell_volume_within_fov_%i' % n,
           'Median cell volume by where the cell centre falls in its fov, '
           'all fovs pooled, %i x %i bins; dashed: the area no neighbour '
           'overlaps. Below and right: median volume against z-corrected '
           'along x and along y. A vignetting effect on segmentation shows '
           'as a gradient towards the edges.' % (n, n),
           lambda task, n=n: cellplots.plot_volume_within_fov(task, n))
          for n in cellplots.IN_FOV_BINS],
    ]],

    *[Figure('genes_vs_barcodes_%s' % kind, 'segmentation',
             'Genes per cell against gene barcodes per cell (blank barcodes '
             'left out), both log10(n + 1), as a %s; above and right, the '
             'distribution of each, median dashed.' % description,
             partition.PartitionBarcodes,
             lambda task, kind=kind: partitionplots.plot_genes_vs_barcodes(
                 task, kind))
      for kind, description in [('scatter', 'scatter of up to 200,000 '
                                 'cells'), ('heatmap', '2D histogram')]],
    WithCellsFigure(
        'volume_vs_barcodes', 'segmentation',
        'Gene barcodes per cell (blank barcodes left out) against cell '
        'volume (from ExportCellMetadata), as a 2D histogram; white: the '
        'median number of barcodes in each volume bin.',
        partition.PartitionBarcodes, partitionplots.plot_volume_vs_barcodes),

    Figure('memory_summary', 'resources',
           'Memory used and requested per job, for every task.',
           slurmreport.SlurmReport,
           _summary(resourceplots.plot_memory_summary)),
    Figure('time_summary', 'resources',
           'Time used, requested and queued per job, for every task.',
           slurmreport.SlurmReport,
           _summary(resourceplots.plot_time_summary)),
]


def figures_for_task(task) -> List[Figure]:
    """The entries of FIGURES that belong to task, in order."""
    return [f for f in FIGURES if isinstance(task, f.taskClass)]
