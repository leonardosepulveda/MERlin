"""Figures of the cluster resources each task used, drawn from the
per-task tables SlurmReport saves (one row per SLURM job). Each plot
function returns a matplotlib figure; merlin.plots.registry lists them
and MakeFigures saves them.
"""

import glob
import os
from typing import Dict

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


def _set_box_colors(boxPlot, color) -> None:
    for element in ['boxes', 'whiskers', 'fliers', 'means', 'medians',
                    'caps']:
        plt.setp(boxPlot[element], color=color)


def _summary_boxes(reportDict, seriesList):
    """Side-by-side horizontal box plots, one group per task, the first
    task at the top. seriesList holds (function from a task's table to
    its values, colour, label)."""
    fig, ax = plt.subplots(
        figsize=(12, (0.45 * len(reportDict) + 2) * 2 / 3))
    rows = np.arange(len(reportDict))[::-1]
    offsets = np.linspace(0.25, -0.25, len(seriesList))
    handles = []
    for (extract, color, label), offset in zip(seriesList, offsets):
        boxPlot = ax.boxplot(
            [extract(d) for d in reportDict.values()],
            positions=rows + offset, widths=0.5 / len(seriesList),
            vert=False)
        _set_box_colors(boxPlot, color)
        handle, = ax.plot([], [], '-', color=color, label=label)
        handles.append(handle)
    ax.set_yticks(rows)
    ax.set_yticklabels(list(reportDict.keys()), fontsize=12)
    ax.tick_params(axis='x', labelsize=12)
    ax.set_xscale('log')
    ax.set_ylim(-0.5, len(reportDict) - 0.5)
    for y in np.arange(0.5, len(reportDict) - 1):
        ax.axhline(y, color='0.8', lw=0.8, ls='--')
    ax.legend(handles=handles, fontsize=11, loc='upper left',
              bbox_to_anchor=(1.01, 1))
    return fig, ax


def plot_memory_summary(reportDict: Dict[str, pandas.DataFrame]):
    """Memory requested and used per job, for every task."""
    fig, ax = _summary_boxes(reportDict, [
        (lambda d: _megabytes(d['MaxRSS']), 'r', 'Max used'),
        (lambda d: _megabytes(d['ReqMem']), 'b', 'Requested')])
    ax.set_xlabel('Memory per job (mb)')
    ax.set_title('Memory summary')
    return fig


def plot_time_summary(reportDict: Dict[str, pandas.DataFrame]):
    """Time used, requested and queued per job, for every task."""
    fig, ax = _summary_boxes(reportDict, [
        (lambda d: _minutes(d['Elapsed']), 'r', 'Used'),
        (lambda d: _minutes(d['Timelimit']), 'b', 'Requested'),
        (lambda d: _minutes(d['Queued']), 'g', 'Queued')])
    ax.set_xlabel('Time per job (min)')
    ax.set_title('Time summary')
    return fig
