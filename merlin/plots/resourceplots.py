"""Figures of the cluster resources each task used, drawn from the
per-task tables SlurmReport saves (one row per SLURM job). Each plot
function returns a matplotlib figure; merlin.plots.registry lists them
and MakeFigures saves them.
"""

import glob
import os
from typing import Dict, List

import numpy as np
import pandas
from matplotlib import pyplot as plt

_REPORT_SUFFIX = '_reports.csv'
_TIME_COLUMNS = ('Elapsed', 'Timelimit', 'Queued')


def _report_paths(slurmTask) -> Dict[str, str]:
    reportDirectory = slurmTask.dataSet.get_analysis_subdirectory(
        slurmTask, create=False)
    return {os.path.basename(path)[:-len(_REPORT_SUFFIX)]: path
            for path in sorted(glob.glob(
                os.path.join(reportDirectory, '*' + _REPORT_SUFFIX)))}


def report_names(slurmTask) -> List[str]:
    """The tasks slurmTask saved a table for."""
    return list(_report_paths(slurmTask))


def load_reports(slurmTask) -> Dict[str, pandas.DataFrame]:
    """Read every per-task table slurmTask saved, keyed by task name, with
    the time columns as timedeltas (as SlurmReport computed them).
    """
    reports = {}
    for taskName, path in _report_paths(slurmTask).items():
        report = pandas.read_csv(path)
        for column in _TIME_COLUMNS:
            report[column] = pandas.to_timedelta(report[column])
        reports[taskName] = report
    return reports


def _megabytes(column: pandas.Series) -> pandas.Series:
    """sacct sizes in megabytes such as '6053.09M' (or '11000Mn' from
    older SLURM versions) as floats, without the missing values."""
    return column.dropna().astype(str).str.rstrip('BKMGnc').astype(float)


def _minutes(column: pandas.Series) -> pandas.Series:
    return column.dropna() / np.timedelta64(1, 'm')


def plot_task_report(slurmDF: pandas.DataFrame, analysisName: str):
    """Memory, time and disk use of the jobs of one task."""
    fig = plt.figure(figsize=(15, 4))

    plt.subplot(1, 4, 1)
    plt.boxplot([_megabytes(slurmDF['MaxRSS']),
                 _megabytes(slurmDF['ReqMem'])], widths=0.5)
    plt.xticks([1, 2], ['Max used', 'Requested'])
    plt.ylabel('Memory (mb)')
    plt.title('RAM')
    plt.subplot(1, 4, 2)
    plt.boxplot([_minutes(slurmDF['Queued']), _minutes(slurmDF['Elapsed']),
                 _minutes(slurmDF['Timelimit'])], widths=0.5)
    plt.xticks([1, 2, 3], ['Queued', 'Elapsed', 'Requested'])
    plt.ylabel('Time (min)')
    plt.title('Run time')
    plt.subplot(1, 4, 3)
    plt.boxplot([_megabytes(slurmDF['MaxDiskRead'])], widths=0.25)
    plt.xticks([1], ['MaxDiskRead'])
    plt.ylabel('Number of mb read')
    plt.title('Disk usage')
    plt.subplot(1, 4, 4)
    plt.boxplot([_megabytes(slurmDF['MaxDiskWrite'])], widths=0.25)
    plt.xticks([1], ['MaxDiskWrite'])
    plt.ylabel('Number of mb written')
    plt.suptitle(analysisName)
    return fig


def _set_box_colors(boxPlot, color) -> None:
    for element in ['boxes', 'whiskers', 'fliers', 'means', 'medians',
                    'caps']:
        plt.setp(boxPlot[element], color=color)


def _summary_boxes(reportDict, seriesList) -> None:
    """Side-by-side box plots, one group per task. seriesList holds
    (function from a task's table to its values, colour, label)."""
    offsets = np.linspace(-0.25, 0.25, len(seriesList))
    handles = []
    for (extract, color, label), offset in zip(seriesList, offsets):
        boxPlot = plt.boxplot(
            [extract(d) for d in reportDict.values()],
            positions=np.arange(len(reportDict)) + offset,
            widths=0.5 / len(seriesList))
        _set_box_colors(boxPlot, color)
        handle, = plt.plot([], [], '-', color=color, label=label)
        handles.append(handle)
    plt.xticks(np.arange(len(reportDict)), list(reportDict.keys()),
               rotation='vertical')
    plt.yscale('log')
    plt.legend(handles=handles)
    plt.xlim([-0.5, len(reportDict) - 0.5])
    plt.vlines(np.arange(0.5, len(reportDict)), ymin=plt.ylim()[0],
               ymax=plt.ylim()[1], linestyles='dashed')


def plot_memory_summary(reportDict: Dict[str, pandas.DataFrame]):
    """Memory requested and used per job, for every task."""
    fig = plt.figure(figsize=(15, 12))
    _summary_boxes(reportDict, [
        (lambda d: _megabytes(d['MaxRSS']), 'r', 'Max used'),
        (lambda d: _megabytes(d['ReqMem']), 'b', 'Requested')])
    plt.ylabel('Memory per job (mb)')
    plt.title('Memory summary')
    return fig


def plot_time_summary(reportDict: Dict[str, pandas.DataFrame]):
    """Time used, requested and queued per job, for every task."""
    fig = plt.figure(figsize=(15, 12))
    _summary_boxes(reportDict, [
        (lambda d: _minutes(d['Elapsed']), 'r', 'Used'),
        (lambda d: _minutes(d['Timelimit']), 'b', 'Requested'),
        (lambda d: _minutes(d['Queued']), 'g', 'Queued')])
    plt.ylabel('Time per job (min)')
    plt.title('Time summary')
    return fig
