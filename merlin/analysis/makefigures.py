import datetime
import json
import logging
import os
import shutil
from typing import Dict, List, Optional

from matplotlib import pyplot as plt

import merlin
from merlin.core import analysistask
from merlin.plots import _style

plt.style.use(
        os.sep.join([os.path.dirname(merlin.__file__),
                     'ext', 'default.mplstyle']))

#: the list of the figures in the figures folder, written by MakeFigures
MANIFEST_NAME = 'figures.json'


class MakeFigures(analysistask.AnalysisTask):

    """
    An analysis task that draws the figures of every completed task of the
    data set, as listed in merlin.plots.registry.

    All figures are saved in the data set's figures folder, as
    'merlin.<task>.<figure>.png', with a list of them in figures.json
    (file, task, group, caption). A figure that is newer than its task's
    results is not drawn again, so the task can be run at any time, also
    while other tasks are still running ('merlin --figures-only').

    SnakefileGenerator adds this task to every workflow, to run after all
    the other tasks, unless the analysis parameters already list one.

    Parameters:
        run_after_tasks: the tasks to wait for (default: none).
        tasks: the tasks to draw figures for (default: all).
    """

    def __init__(self, dataSet, parameters=None, analysisName=None):
        super().__init__(dataSet, parameters, analysisName)

        if 'run_after_tasks' not in self.parameters:
            self.parameters['run_after_tasks'] = []

    # Measured on a sample of 2.2 million cells: 3.3 GB at the peak and
    # 4 h on one cpu, most of it the Decode and segmentation figures.
    def get_estimated_memory(self):
        return 8000

    def get_estimated_time(self):
        return 480

    def get_dependencies(self):
        return self.parameters['run_after_tasks']

    def _run_analysis(self):
        self.make_figures(self.parameters.get('tasks'))

    def _load_tasks(self) -> Dict[str, analysistask.AnalysisTask]:
        tasks = {}
        for taskName in self.dataSet.get_analysis_tasks():
            try:
                task = self.dataSet.load_analysis_task(taskName)
            except Exception:
                continue
            if not isinstance(task, MakeFigures):
                tasks[taskName] = task
        return tasks

    def _is_up_to_date(self, figurePath: str, task) -> bool:
        """True if the figure was drawn after task finished."""
        return os.path.exists(figurePath) \
            and os.path.getmtime(figurePath) >= os.path.getmtime(
                self.dataSet.analysis_done_filename(task))

    def _clear_cache(self, task) -> None:
        """Delete what earlier figures of task cached (the summaries the
        AbstractPlot classes save, see PlotMetadata) if it is older than
        task's results: it describes the results task had then, and task
        has finished again since. A cache made after task finished is
        kept, so drawing one missing figure again does not read all the
        results again."""
        cacheDirectory = self.dataSet.get_analysis_subdirectory(
            self, 'cache', create=False)
        if not os.path.isdir(cacheDirectory):
            return
        doneTime = os.path.getmtime(
            self.dataSet.analysis_done_filename(task))
        for name in os.listdir(cacheDirectory):
            if task.get_analysis_name() not in name.split('+'):
                continue
            path = os.path.join(cacheDirectory, name)
            fileTimes = [os.path.getmtime(os.path.join(root, f))
                         for root, _, files in os.walk(path) for f in files]
            if fileTimes and min(fileTimes) < doneTime:
                shutil.rmtree(path)

    def make_figures(self, taskNames: Optional[List[str]] = None) -> None:
        """Draw every figure that is missing or older than its task, and
        write the list of all current figures.

        A figure that fails is logged and the others are still drawn:
        a figure must never fail the pipeline it is meant to check.

        Args:
            taskNames: only draw the figures of these tasks. Figures of
                the other tasks are still listed if they exist.
        """
        # Imported here: the registry imports the analysis modules.
        from merlin.plots import registry

        logger = logging.getLogger(self.get_analysis_name())
        tasks = self._load_tasks()
        context = registry.FigureContext(self, tasks)
        manifest = []
        redrawnTasks = set()
        for figure in registry.FIGURES:
            for taskName, task in tasks.items():
                if not isinstance(task, figure.taskClass) \
                        or not task.is_complete():
                    continue
                try:
                    items = figure.items(task, context)
                except Exception:
                    logger.exception('Failed to list the %s figures of %s'
                                     % (figure.name, taskName))
                    continue
                for figureName, caption, draw in items:
                    figurePath = self.dataSet.task_figure_path(
                        task, figureName)
                    # The figure, then its schematic of how to read it.
                    drawings = [(figureName, figurePath, draw)]
                    if figure.guide is not None:
                        guideName = figureName + '_guide'
                        guidePath = self.dataSet.task_figure_path(
                            task, guideName)
                        drawings.append((guideName, guidePath,
                                         lambda: figure.guide(task)))
                    for name, path, drawOne in drawings:
                        if (taskNames is None or taskName in taskNames) \
                                and not self._is_up_to_date(path, task):
                            if taskName not in redrawnTasks:
                                redrawnTasks.add(taskName)
                                self._clear_cache(task)
                            try:
                                fig = drawOne()
                                if fig is not None:
                                    _style.finish_figure(fig)
                                    self.dataSet.save_task_figure(
                                        task, fig, name)
                            except Exception:
                                logger.exception('Failed to draw %s of %s'
                                                 % (name, taskName))
                            plt.close('all')
                    if self._is_up_to_date(figurePath, task):
                        entry = {
                            'file': os.path.basename(figurePath),
                            'task': taskName,
                            'figure': figureName,
                            'group': figure.group,
                            'caption': caption,
                            'drawn': datetime.datetime.fromtimestamp(
                                os.path.getmtime(figurePath)).isoformat(
                                    timespec='seconds')}
                        if figure.guide is not None \
                                and self._is_up_to_date(guidePath, task):
                            entry['guide'] = os.path.basename(guidePath)
                        manifest.append(entry)

        os.makedirs(self.dataSet.figuresPath, exist_ok=True)
        with open(os.path.join(self.dataSet.figuresPath, MANIFEST_NAME),
                  'w') as f:
            json.dump({'dataset': self.dataSet.dataSetName,
                       'groups': registry.GROUPS,
                       'figures': manifest}, f, indent=1)


def load_or_create(dataSet) -> MakeFigures:
    """The data set's MakeFigures task, created with the default
    parameters if the data set has none yet."""
    for taskName in dataSet.get_analysis_tasks():
        try:
            task = dataSet.load_analysis_task(taskName)
        except Exception:
            continue
        if isinstance(task, MakeFigures):
            return task
    task = MakeFigures(dataSet)
    task.save()
    return task
