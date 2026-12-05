import subprocess

import pandas
import pytest

from merlin.analysis import slurmreport
from merlin.analysis import testtask


_SACCT_HEADER = slurmreport.SlurmReport._SACCT_FORMAT
_SACCT_COLUMNS = _SACCT_HEADER.split(',')


def _fake_sacct_row(jobId, maxRss, elapsed, submit='2026-08-30T10:00:00',
                     start='2026-08-30T10:01:00'):
    """One pipe-separated sacct output row, in _SACCT_FORMAT column order,
    with placeholder values for every column _clean_slurm_dataframe
    doesn't read."""
    values = {
        'AssocID': '1', 'Account': 'zhuang_lab', 'Cluster': 'test',
        'User': 'test', 'JobID': jobId, 'JobName': 'test',
        'NodeList': 'node1', 'AveCPU': '00:00:01', 'AveCPUFreq': '1G',
        'MaxPages': '0', 'MaxDiskRead': '1M', 'MaxDiskWrite': '1M',
        'MaxRSS': maxRss, 'ReqMem': '8000Mn', 'CPUTime': elapsed,
        'Elapsed': elapsed, 'Submit': submit, 'Start': start,
        'End': start, 'Timelimit': '3:00:00',
    }
    return '|'.join(values[c] for c in _SACCT_COLUMNS)


def _fake_sacct_output(rows):
    return '|'.join(_SACCT_COLUMNS) + '\n' + '\n'.join(rows) + '\n'


@pytest.fixture
def slurm_report_task(simple_data):
    return slurmreport.SlurmReport(simple_data, parameters={})


@pytest.fixture
def upstream_task(simple_data):
    # fragment_count() == 5, independent of simple_data's own fovs
    return testtask.SimpleParallelAnalysisTask(simple_data, parameters={})


def test_fragment_slurm_job_ids_skips_incomplete(
        monkeypatch, slurm_report_task, simple_data, upstream_task):
    # fragments 0 and 2 completed with a recorded environment; 1, 3, 4
    # never ran (still pending, or permanently failed) -- no
    # SLURM_JOB_ID recorded for those.
    envByFragment = {
        0: {'SLURM_JOB_ID': '1001'},
        2: {'SLURM_JOB_ID': '1002'},
    }

    def fake_get_analysis_environment(self, task, fragmentIndex=None):
        return envByFragment.get(fragmentIndex)

    monkeypatch.setattr(
        type(simple_data), 'get_analysis_environment',
        fake_get_analysis_environment)

    result = slurm_report_task._fragment_slurm_job_ids(upstream_task)
    assert result == {0: '1001', 2: '1002'}


def test_generate_per_fov_slurm_usage_empty_when_no_fragments_done(
        monkeypatch, slurm_report_task, simple_data, upstream_task):
    monkeypatch.setattr(
        type(simple_data), 'get_analysis_environment',
        lambda self, task, fragmentIndex=None: None)

    def fail_if_called(*args, **kwargs):
        raise AssertionError('sacct should not be queried with no jobs')
    monkeypatch.setattr(subprocess, 'run', fail_if_called)

    usage = slurm_report_task._generate_per_fov_slurm_usage(upstream_task)
    assert usage.empty
    assert list(usage.columns) == ['mem_mb', 'time_min']


def test_generate_per_fov_slurm_usage_parses_sacct_output(
        monkeypatch, slurm_report_task, simple_data, upstream_task):
    envByFragment = {
        0: {'SLURM_JOB_ID': '1001'},
        3: {'SLURM_JOB_ID': '1002'},
    }
    monkeypatch.setattr(
        type(simple_data), 'get_analysis_environment',
        lambda self, task, fragmentIndex=None: envByFragment.get(
            fragmentIndex))

    # real sacct output has one row per job *step* -- MaxRSS is usually
    # only populated on the '.batch' step, not the bare job id row, and
    # this mix of dotted/undotted JobID values is what keeps pandas from
    # inferring JobID as numeric (a bare '1001'/'1002'-only column would,
    # breaking _clean_slurm_dataframe's .str accessor use)
    fakeOutput = _fake_sacct_output([
        _fake_sacct_row('1001', '', '00:05:30'),
        _fake_sacct_row('1001.batch', '512.5M', '00:05:30'),
        _fake_sacct_row('1002', '', '00:10:00'),
        _fake_sacct_row('1002.batch', '1024M', '00:10:00'),
    ])

    class FakeResult:
        stdout = fakeOutput.encode('utf-8')

    recordedArgs = {}

    def fake_run(args, stdout=None):
        recordedArgs['args'] = args
        return FakeResult()

    monkeypatch.setattr(subprocess, 'run', fake_run)

    usage = slurm_report_task._generate_per_fov_slurm_usage(upstream_task)

    assert list(usage.index) == [0, 3]
    assert usage.loc[0, 'mem_mb'] == pytest.approx(512.5)
    assert usage.loc[0, 'time_min'] == pytest.approx(5.5)
    assert usage.loc[3, 'mem_mb'] == pytest.approx(1024)
    assert usage.loc[3, 'time_min'] == pytest.approx(10.0)
    # both job ids were queried in one sacct call
    assert '1001,1002' in recordedArgs['args'][-1] \
        or '1002,1001' in recordedArgs['args'][-1]


def test_generate_per_fov_slurm_usage_takes_max_rss_across_job_steps(
        monkeypatch, slurm_report_task, simple_data, upstream_task):
    # real sacct output for a job that runs 'srun python ...' inside an
    # sbatch script has (at least) a 'batch' step and a numbered srun
    # sub-step -- the actual analysis code runs in the sub-step, which
    # commonly uses far more memory than the outer 'batch' wrapper.
    # Confirmed against a real BC555_sample_05 CellPoseSegmentSAM job:
    # batch=120.53M, the real python step=3452.07M.
    monkeypatch.setattr(
        type(simple_data), 'get_analysis_environment',
        lambda self, task, fragmentIndex=None: (
            {'SLURM_JOB_ID': '1001'} if fragmentIndex == 0 else None))

    fakeOutput = _fake_sacct_output([
        _fake_sacct_row('1001', '', '00:05:00'),
        _fake_sacct_row('1001.batch', '120.53M', '00:05:00'),
        _fake_sacct_row('1001.0', '3452.07M', '00:04:50'),
    ])

    class FakeResult:
        stdout = fakeOutput.encode('utf-8')

    monkeypatch.setattr(subprocess, 'run', lambda *a, **k: FakeResult())

    usage = slurm_report_task._generate_per_fov_slurm_usage(upstream_task)
    assert usage.loc[0, 'mem_mb'] == pytest.approx(3452.07)


def test_save_per_fov_resource_table_combines_tasks_and_skips_others(
        monkeypatch, slurm_report_task, simple_data, upstream_task):
    upstream_task.save()
    otherTask = testtask.SimpleAnalysisTask(
        simple_data, parameters={}, analysisName='NotParallel')
    otherTask.save()

    def fake_load_analysis_task(self, name):
        return {upstream_task.get_analysis_name(): upstream_task,
                'NotParallel': otherTask}[name]

    monkeypatch.setattr(
        type(simple_data), 'load_analysis_task', fake_load_analysis_task)

    fakeUsage = pandas.DataFrame(
        {'mem_mb': [100.0, 200.0], 'time_min': [1.0, 2.0]},
        index=pandas.Index([0, 1], name='fov'))
    monkeypatch.setattr(
        slurmreport.SlurmReport, '_generate_per_fov_slurm_usage',
        lambda self, task: fakeUsage)

    slurm_report_task._save_per_fov_resource_table(
        [upstream_task.get_analysis_name(), 'NotParallel'])

    loaded = simple_data.load_dataframe_from_parquet(
        'per_fov_resource_usage', slurm_report_task, subdirectory='reports')
    taskName = upstream_task.get_analysis_name()
    assert list(loaded.columns) == [
        taskName + '_mem_mb', taskName + '_time_min']
    assert list(loaded.index) == [0, 1]
    assert loaded.loc[0, taskName + '_mem_mb'] == 100.0

    simple_data.delete_analysis(upstream_task)
    simple_data.delete_analysis(otherTask)
    simple_data.delete_analysis(slurm_report_task)


def test_save_per_fov_resource_table_skips_task_missing_task_json(
        monkeypatch, slurm_report_task, simple_data, upstream_task):
    # get_analysis_tasks() lists any output/<name>/ with a tasks/
    # subdirectory, including stray leftovers (e.g. from a renamed or
    # removed analysis module) that never got a task.json written --
    # load_analysis_task raises FileNotFoundError for those, and that
    # must not abort the whole report. Real case: BC555_sample_05 had
    # several such directories (e.g. 'AsignCellFOV'). Not persisted to
    # disk (unlike test_save_per_fov_resource_table_combines_tasks_and_
    # skips_others above) to avoid a second create/delete cycle in the
    # same session-scoped dataset dir, which trips a filesystem teardown
    # race on this repo's shared/NFS test storage.
    def fake_load_analysis_task(self, name):
        if name == 'StrayLeftover':
            raise FileNotFoundError(name)
        return upstream_task

    monkeypatch.setattr(
        type(simple_data), 'load_analysis_task', fake_load_analysis_task)

    fakeUsage = pandas.DataFrame(
        {'mem_mb': [100.0], 'time_min': [1.0]},
        index=pandas.Index([0], name='fov'))
    monkeypatch.setattr(
        slurmreport.SlurmReport, '_generate_per_fov_slurm_usage',
        lambda self, task: fakeUsage)

    savedFrames = {}

    def fake_save_dataframe_to_parquet(self, df, name, task, subdirectory):
        savedFrames[name] = df

    monkeypatch.setattr(
        type(simple_data), 'save_dataframe_to_parquet',
        fake_save_dataframe_to_parquet)

    taskName = upstream_task.get_analysis_name()
    slurm_report_task._save_per_fov_resource_table(
        ['StrayLeftover', taskName])

    wideDF = savedFrames['per_fov_resource_usage']
    assert list(wideDF.columns) == [
        taskName + '_mem_mb', taskName + '_time_min']


def test_resource_figures_are_drawn_from_the_saved_tables(
        simple_merfish_data):
    """The figures read the tables SlurmReport saves, in the format it
    saves them (sizes like '11000M', times like '0 days 03:38:01')."""
    from matplotlib import pyplot as plt
    from merlin.plots import resourceplots

    reportTask = slurmreport.SlurmReport(
        simple_merfish_data, parameters={'run_after_task': 'none'},
        analysisName='slurmReportFigures')
    reportTask.save()
    report = pandas.DataFrame({
        'JobID': [1, 2],
        'MaxDiskRead': ['34.97M', None], 'MaxDiskWrite': ['0.06M', '0.07M'],
        'MaxRSS': ['6053.09M', '6248.27M'], 'ReqMem': ['11000M', '11000M'],
        'Elapsed': ['0 days 03:38:01', '0 days 03:36:59'],
        'Timelimit': ['0 days 06:30:00', '0 days 06:30:00'],
        'Queued': ['0 days 00:00:04', '0 days 00:00:00']}).set_index('JobID')
    for taskName in ('taskA', 'taskB'):
        simple_merfish_data.save_dataframe_to_csv(
            report, taskName, reportTask, 'reports')

    assert resourceplots.report_names(reportTask) == ['taskA', 'taskB']
    reports = resourceplots.load_reports(reportTask)
    assert reports['taskA']['Elapsed'].iloc[0] == pandas.Timedelta(
        hours=3, minutes=38, seconds=1)
    assert list(resourceplots._megabytes(reports['taskA']['ReqMem'])) \
        == [11000, 11000]
    for fig in (resourceplots.plot_task_report(reports['taskA'], 'taskA'),
                resourceplots.plot_memory_summary(reports),
                resourceplots.plot_time_summary(reports)):
        assert fig is not None
        plt.close(fig)
    simple_merfish_data.delete_analysis(reportTask)
