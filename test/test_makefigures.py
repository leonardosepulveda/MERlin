import json
import os

import pytest
from matplotlib import pyplot as plt

from merlin.analysis import makefigures
from merlin.analysis import testtask
from merlin.plots import registry


class FigureTask(testtask.SimpleAnalysisTask):
    """A plain task with one registered figure."""


class FailingFigureTask(testtask.SimpleAnalysisTask):
    """A plain task whose registered figure always raises."""


class FigureParallelTask(testtask.SimpleParallelAnalysisTask):
    """A parallel task with one registered figure."""


def _draw_line(task):
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    return fig


def _draw_failure(task):
    raise ValueError('deliberate failure in figure generation')


@pytest.fixture
def test_figures(monkeypatch):
    """Replace the registry by figures of the test tasks above, so only
    those are drawn in the shared test data set."""
    monkeypatch.setattr(registry, 'FIGURES', [
        registry.Figure('a_figure', 'decode', 'A line.', FigureTask,
                        _draw_line),
        registry.Figure('a_failure', 'decode', 'Never drawn.',
                        FailingFigureTask, _draw_failure),
        registry.Figure('a_parallel_figure', 'filter', 'A line.',
                        FigureParallelTask, _draw_line)])


def _figure_path(dataSet, taskName, figureName):
    return os.sep.join([dataSet.figuresPath,
                        '.'.join(['merlin', taskName, figureName]) + '.png'])


def _manifest(dataSet):
    with open(os.path.join(dataSet.figuresPath,
                           makefigures.MANIFEST_NAME)) as f:
        return json.load(f)['figures']


def _make_figures(dataSet, taskNames=None):
    figureTask = makefigures.MakeFigures(
        dataSet, analysisName='makeFiguresTest')
    figureTask.save()
    figureTask.make_figures(taskNames)
    return figureTask


def test_running_a_task_does_not_draw_figures(simple_merfish_data,
                                              test_figures):
    task = FigureTask(simple_merfish_data, analysisName='runNoFigureTask')
    task.save()
    task.run()
    assert task.is_complete()
    assert not os.path.exists(
        _figure_path(simple_merfish_data, 'runNoFigureTask', 'a_figure'))


def test_make_figures_draws_and_lists(simple_merfish_data, test_figures):
    task = FigureTask(simple_merfish_data, analysisName='figureTask')
    task.save()
    task.run()
    _make_figures(simple_merfish_data)

    assert os.path.exists(
        _figure_path(simple_merfish_data, 'figureTask', 'a_figure'))
    entry = [e for e in _manifest(simple_merfish_data)
             if e['task'] == 'figureTask']
    assert len(entry) == 1
    assert entry[0]['file'] == 'merlin.figureTask.a_figure.png'
    assert entry[0]['group'] == 'decode'
    assert entry[0]['caption'] == 'A line.'


def test_make_figures_skips_incomplete_tasks(simple_merfish_data,
                                             test_figures):
    task = FigureParallelTask(
        simple_merfish_data, analysisName='figureParallelTask')
    task.save()
    figurePath = _figure_path(
        simple_merfish_data, 'figureParallelTask', 'a_parallel_figure')

    task.run(0)
    _make_figures(simple_merfish_data)
    assert not os.path.exists(figurePath)

    for i in range(1, task.fragment_count()):
        task.run(i)
    _make_figures(simple_merfish_data)
    assert os.path.exists(figurePath)


def test_up_to_date_figure_is_not_redrawn(simple_merfish_data, test_figures):
    task = FigureTask(simple_merfish_data, analysisName='upToDateTask')
    task.save()
    task.run()
    figurePath = _figure_path(simple_merfish_data, 'upToDateTask', 'a_figure')

    _make_figures(simple_merfish_data)
    firstDrawn = os.path.getmtime(figurePath)
    _make_figures(simple_merfish_data)
    assert os.path.getmtime(figurePath) == firstDrawn

    # The task finishing again makes its figure out of date.
    doneFile = simple_merfish_data.analysis_done_filename(task)
    os.utime(doneFile, (firstDrawn + 10, firstDrawn + 10))
    _make_figures(simple_merfish_data)
    assert os.path.getmtime(figurePath) > firstDrawn


def test_only_named_tasks_are_drawn(simple_merfish_data, test_figures):
    for name in ('namedTask', 'unnamedTask'):
        task = FigureTask(simple_merfish_data, analysisName=name)
        task.save()
        task.run()
    _make_figures(simple_merfish_data, ['namedTask'])
    assert os.path.exists(
        _figure_path(simple_merfish_data, 'namedTask', 'a_figure'))
    assert not os.path.exists(
        _figure_path(simple_merfish_data, 'unnamedTask', 'a_figure'))


def test_failing_figure_does_not_stop_the_others(simple_merfish_data,
                                                 test_figures):
    failing = FailingFigureTask(
        simple_merfish_data, analysisName='failingFigureTask')
    failing.save()
    failing.run()
    task = FigureTask(simple_merfish_data, analysisName='afterFailureTask')
    task.save()
    task.run()

    figureTask = _make_figures(simple_merfish_data)  # must not raise
    assert not figureTask.is_error()
    assert os.path.exists(
        _figure_path(simple_merfish_data, 'afterFailureTask', 'a_figure'))
    assert not any(e['task'] == 'failingFigureTask'
                   for e in _manifest(simple_merfish_data))


def test_run_draws_figures_and_completes(simple_merfish_data, test_figures):
    task = FigureTask(simple_merfish_data, analysisName='runFigureTask')
    task.save()
    task.run()
    figureTask = makefigures.MakeFigures(
        simple_merfish_data, analysisName='makeFiguresRunTest')
    figureTask.save()
    figureTask.run()
    assert figureTask.is_complete()
    assert os.path.exists(
        _figure_path(simple_merfish_data, 'runFigureTask', 'a_figure'))


def test_custom_figures_path_is_used_as_is(custom_figures_merfish_data,
                                           test_figures):
    task = FigureTask(custom_figures_merfish_data,
                      analysisName='customFiguresPathTask')
    task.save()
    task.run()
    _make_figures(custom_figures_merfish_data)

    # figuresPath is used exactly as given, not nested under analysisPath.
    assert custom_figures_merfish_data.figuresPath \
        != os.sep.join([custom_figures_merfish_data.analysisPath, 'figures'])
    assert os.path.exists(_figure_path(
        custom_figures_merfish_data, 'customFiguresPathTask', 'a_figure'))


def test_last_iteration_figure_only_for_the_last_iteration():
    """An optimization figure is listed for the iteration no other
    iteration continues from."""
    from merlin.analysis import optimize

    class Iteration(optimize.OptimizeIteration):
        def __init__(self, name, previous=None):
            self.analysisName = name
            self.parameters = {} if previous is None \
                else {'previous_iteration': previous}

    first, last = Iteration('Optimize1'), Iteration('Optimize2', 'Optimize1')
    context = registry.FigureContext(
        None, {'Optimize1': first, 'Optimize2': last})
    figure = [f for f in registry.FIGURES
              if f.name == 'OptimizationScaleFactorsPlot'][0]
    assert figure.items(first, context) == []
    assert len(figure.items(last, context)) == 1


def test_every_registered_group_is_known():
    assert {f.group for f in registry.FIGURES} <= set(registry.GROUPS)
    names = [(f.taskClass, f.name) for f in registry.FIGURES]
    assert len(names) == len(set(names))


def test_cache_is_cleared_only_when_older_than_its_task(
        simple_merfish_data, test_figures):
    task = FigureTask(simple_merfish_data, analysisName='cacheTask')
    task.save()
    task.run()
    figureTask = _make_figures(simple_merfish_data)
    cachePath = os.path.join(
        simple_merfish_data.get_analysis_subdirectory(figureTask, 'cache'),
        'cacheTask')
    os.makedirs(cachePath)
    cachedFile = os.path.join(cachePath, 'summary.npy')
    open(cachedFile, 'w').close()
    doneTime = os.path.getmtime(
        simple_merfish_data.analysis_done_filename(task))

    os.utime(cachedFile, (doneTime + 10, doneTime + 10))
    figureTask._clear_cache(task)
    assert os.path.exists(cachedFile)

    os.utime(cachedFile, (doneTime - 10, doneTime - 10))
    figureTask._clear_cache(task)
    assert not os.path.exists(cachePath)


class GuideFigureTask(testtask.SimpleAnalysisTask):
    """A plain task with a figure that has a guide."""


def test_guide_is_drawn_and_listed_with_its_figure(simple_merfish_data,
                                                   monkeypatch):
    monkeypatch.setattr(registry, 'FIGURES', [
        registry.Figure('guided', 'decode', 'A line.', GuideFigureTask,
                        _draw_line, guide=_draw_line)])
    task = GuideFigureTask(simple_merfish_data, analysisName='guideTask')
    task.save()
    task.run()
    _make_figures(simple_merfish_data, ['guideTask'])

    assert os.path.exists(_figure_path(simple_merfish_data, 'guideTask',
                                       'guided_guide'))
    entry = [e for e in _manifest(simple_merfish_data)
             if e['task'] == 'guideTask']
    assert [e['figure'] for e in entry] == ['guided']
    assert entry[0]['guide'] == 'merlin.guideTask.guided_guide.png'
