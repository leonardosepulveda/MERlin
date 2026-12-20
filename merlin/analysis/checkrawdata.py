import itertools
import json
import math
import os
import struct

import pandas as pd

from merlin.core import analysistask

#: a blosc chunk starts with a 16-byte header: version, versionlz, flags,
#: typesize (1 byte each), then nbytes, blocksize, cbytes (4 bytes each).
BLOSC_HEADER_SIZE = 16

#: the most chunk keys of one file named in the error message
MAX_KEYS_REPORTED = 20


def blosc_declared_size(chunkPath: str):
    """The compressed size (cbytes, header included) that a blosc chunk's
    own header declares, or None if the file is too short to hold a
    header."""
    with open(chunkPath, 'rb') as f:
        header = f.read(BLOSC_HEADER_SIZE)
    if len(header) < BLOSC_HEADER_SIZE:
        return None
    _, _, cbytes = struct.unpack('<III', header[4:16])
    return cbytes


def check_zarr_chunks(zarrPath: str, arrayName: str = 'data') -> dict:
    """Check that every chunk of a zarr v2 array is on disk and, for a
    blosc array, that no chunk is shorter than its blosc header declares.
    Reads only each chunk's header and size, never decompresses.

    Ported from MERci (MERci.analysis.completeness.
    check_zarr_chunk_integrity), with the same logic. Unlike MERci it
    reads the array metadata from .zarray directly, and it checks a
    non-blosc array for missing chunks only, instead of refusing it.

    A chunk that is not on disk is read by zarr as an all-fill_value
    (zero) frame without any error, so this is the only way to see it.

    Args:
        zarrPath: the .zarr folder
        arrayName: the array inside it, 'data' as HAL writes it (and as
            merlin.util.imagereader.ZarrReader reads it)
    Returns:
        a dict: zarr_status (ok, missing_file, no_array, missing_chunks
            or truncated_chunks), n_frames, missing_chunks (keys) and
            truncated_chunks ((key, declared bytes, actual bytes); declared
            is -1 for a chunk too short to hold a header).
    """
    result = {'zarr_status': 'ok', 'n_frames': None,
              'missing_chunks': [], 'truncated_chunks': []}
    if not os.path.exists(zarrPath):
        result['zarr_status'] = 'missing_file'
        return result
    arrayPath = os.path.join(zarrPath, arrayName)
    try:
        with open(os.path.join(arrayPath, '.zarray')) as f:
            meta = json.load(f)
    except (OSError, ValueError):
        result['zarr_status'] = 'no_array'
        return result

    shape, chunks = meta['shape'], meta['chunks']
    separator = meta.get('dimension_separator') or '.'
    isBlosc = (meta.get('compressor') or {}).get('id') == 'blosc'
    result['n_frames'] = shape[0]

    chunkCounts = [math.ceil(s / c) for s, c in zip(shape, chunks)]
    for coord in itertools.product(*(range(n) for n in chunkCounts)):
        key = separator.join(str(i) for i in coord)
        chunkPath = os.path.join(arrayPath, key)
        if not os.path.exists(chunkPath):
            result['missing_chunks'].append(key)
            continue
        if not isBlosc:
            continue
        declared = blosc_declared_size(chunkPath)
        actual = os.path.getsize(chunkPath)
        if declared is None or actual < declared:
            result['truncated_chunks'].append(
                (key, -1 if declared is None else declared, actual))

    if result['missing_chunks']:
        result['zarr_status'] = 'missing_chunks'
    elif result['truncated_chunks']:
        result['zarr_status'] = 'truncated_chunks'
    return result


def check_raw_file(path: str) -> dict:
    """check_zarr_chunks for a .zarr file. For any other format (.dax,
    .tif) only that the file exists and is not empty (zarr_status ok,
    missing_file or empty_file; n_frames None)."""
    if path.endswith('.zarr'):
        return check_zarr_chunks(path)
    result = {'zarr_status': 'ok', 'n_frames': None,
              'missing_chunks': [], 'truncated_chunks': []}
    if not os.path.exists(path):
        result['zarr_status'] = 'missing_file'
    elif os.path.getsize(path) == 0:
        result['zarr_status'] = 'empty_file'
    return result


class RawDataIncompleteError(Exception):
    pass


class CheckRawData(analysistask.ParallelAnalysisTask):

    """
    An analysis task that checks, for each fov, that every raw image file
    the data organization maps to it is complete before any task reads
    it. A zarr chunk missing from disk is read as an all-zero frame with
    no error, which silently changes the decoding of that bit; a
    truncated chunk fails only in the task that reads it, deep in a run.

    For each fov it checks each data channel's image file and its
    fiducial (and fiducial 3D) files: the file exists; for a zarr v2
    array, every chunk of its shape and chunk grid is on disk and, for
    blosc, none is shorter than its header declares (check_zarr_chunks);
    for other formats, the file is not empty.

    A fov with an incomplete file fails, and its error names the files and
    chunk keys, so it gets no .done file. Tasks that read raw images wait
    for this whole task when their parameters name it
    ('raw_data_check_task', see AnalysisTask.get_all_dependencies), so one
    incomplete fov stops them all, before any raw image is read.

    A file with no raw file mapped is not an error when the dataset allows
    missing channels (allowMissingChannels). Each file's own frame count
    sets its expected chunks, so fovs with fewer z planes
    (allowRaggedZStacks) pass too.

    Results: one table per fov ('raw_data_check', one row per file), and
    'raw_data_check_summary', all fovs' tables together, written when
    every fov is complete.
    """

    def __init__(self, dataSet, parameters=None, analysisName=None):
        super().__init__(dataSet, parameters, analysisName)

    def fragment_count(self):
        return len(self.dataSet.get_fovs())

    # Reads only chunk headers and file sizes. LT095 checked a round of
    # 941 fovs in 10-19 min with 16 threads (0.6 GB), about 15 s per
    # file: one minute per file leaves room for a slow file system.
    providesMemoryEstimate = True
    providesTimeEstimate = True

    def get_estimated_memory(self):
        return 200

    def get_estimated_time(self):
        return len(self._expected_images())

    def get_dependencies(self):
        return []

    def _expected_images(self):
        """The (imageType, imagingRound) of every raw file a fov needs:
        each data channel's image, fiducial and fiducial 3D files."""
        data = self.dataSet.get_data_organization().data
        pairs = [('imageType', 'imagingRound'),
                 ('fiducialImageType', 'fiducialImagingRound'),
                 ('fiducial3DImageType', 'fiducial3DImagingRound')]
        images = set()
        for typeColumn, roundColumn in pairs:
            if typeColumn not in data.columns:
                continue
            for imageType, imagingRound in zip(data[typeColumn],
                                               data[roundColumn]):
                if pd.isna(imageType) or str(imageType) == 'nan' \
                        or pd.isna(imagingRound):
                    continue
                images.add((str(imageType), int(imagingRound)))
        return sorted(images)

    def _run_analysis(self, fragmentIndex):
        fov = self.dataSet.get_fovs()[fragmentIndex]
        dataOrganization = self.dataSet.get_data_organization()
        allowMissing = getattr(self.dataSet, 'allowMissingChannels', False)
        rows = []
        problems = []
        for imageType, imagingRound in self._expected_images():
            try:
                path = dataOrganization._get_image_path(
                    imageType, fov, imagingRound)
            except IndexError:
                path = ''
                check = {'zarr_status': 'missing_file', 'n_frames': None,
                         'missing_chunks': [], 'truncated_chunks': []}
            else:
                check = check_raw_file(path)
            complete = check['zarr_status'] == 'ok'
            allowed = not complete and allowMissing \
                and check['zarr_status'] == 'missing_file'
            rows.append({
                'fov': fov, 'image_type': imageType,
                'imaging_round': imagingRound, 'path': path,
                'zarr_status': check['zarr_status'],
                'n_frames': check['n_frames'],
                'n_missing_chunks': len(check['missing_chunks']),
                'n_truncated_chunks': len(check['truncated_chunks']),
                'complete': 'yes' if complete else 'no',
                'allowed_missing': 'yes' if allowed else 'no'})
            if not complete and not allowed:
                problems.append(self._describe_problem(
                    imageType, imagingRound, path, check))

        self.dataSet.save_dataframe_to_csv(
            pd.DataFrame(rows), 'raw_data_check', self, fragmentIndex,
            index=False)
        if problems:
            raise RawDataIncompleteError(
                'Raw data of fov %i is incomplete:\n' % fov
                + '\n'.join(problems))

    @staticmethod
    def _describe_problem(imageType, imagingRound, path, check) -> str:
        where = path or ('%s round %i (no file mapped)'
                         % (imageType, imagingRound))
        status = check['zarr_status']
        if status == 'missing_chunks':
            keys = check['missing_chunks']
            detail = '%i missing chunk(s): %s' % (
                len(keys), ', '.join(keys[:MAX_KEYS_REPORTED]))
        elif status == 'truncated_chunks':
            chunks = check['truncated_chunks']
            detail = '%i truncated chunk(s): %s' % (
                len(chunks), ', '.join(
                    '%s (%i of %i bytes)' % (k, actual, declared)
                    for k, declared, actual in chunks[:MAX_KEYS_REPORTED]))
        else:
            detail = status
        if status in ('missing_chunks', 'truncated_chunks') \
                and len(check[status]) > MAX_KEYS_REPORTED:
            detail += ', ...'
        return '  %s: %s' % (where, detail)

    def get_fov_check(self, fragmentIndex: int) -> pd.DataFrame:
        """The check of one fov's raw files, one row per file."""
        return self.dataSet.load_dataframe_from_csv(
            'raw_data_check', self, fragmentIndex)

    def is_complete(self, fragmentIndex=None):
        complete = super().is_complete(fragmentIndex)
        if complete and fragmentIndex is None \
                and self.get_summary() is None:
            self.dataSet.save_dataframe_to_csv(
                pd.concat([self.get_fov_check(i)
                           for i in range(self.fragment_count())],
                          ignore_index=True),
                'raw_data_check_summary', self, index=False)
        return complete

    def get_summary(self):
        """Every fov's check, one row per file, or None before every fov
        is complete."""
        try:
            return self.dataSet.load_dataframe_from_csv(
                'raw_data_check_summary', self)
        except FileNotFoundError:
            return None
