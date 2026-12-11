import os
import re

import numpy as np
import pandas as pd

from merlin.core import analysistask
from merlin.util import imagereader

#: number of possible pixel values (16-bit images)
VALUE_COUNT = 65536

#: percentiles of the pixel intensities saved for every frame
PERCENTILES = (1, 5, 50, 95, 99, 99.9)


def frame_statistics(frame: np.ndarray):
    """Mean, minimum, maximum and PERCENTILES of the frame's pixels, and
    the number of pixels of each value from 0 to the frame's maximum."""
    counts = np.bincount(frame.ravel())
    total = counts.sum()
    values = np.arange(len(counts))
    cumulative = np.cumsum(counts)
    statistics = {
        'mean': float(counts @ values / total),
        'min': int(np.flatnonzero(counts)[0]),
        'max': int(np.flatnonzero(counts)[-1])}
    for p in PERCENTILES:
        statistics['p%g' % p] = int(
            np.searchsorted(cumulative, p / 100 * total))
    return statistics, counts.astype(np.uint32)


def shutter_stem(halXml: str):
    """The stem of the shutter file a HAL movie .xml names (<shutters>,
    e.g. 'bits-blkf11_488f2_560f101_650f101' for
    shutter-bits-blkf11_488f2_560f101_650f101.xml), or None."""
    match = re.search(r'<shutters[^>]*>([^<]+)</shutters>', halXml)
    if not match:
        return None
    name = re.split(r'[\\/]', match.group(1).strip())[-1]
    stem = os.path.splitext(name)[0]
    return stem[len('shutter-'):] if stem.startswith('shutter-') else stem


def frame_table_colors(frameTable: pd.DataFrame) -> pd.Series:
    """The colour of each frame of a frame table (index: frame), as text
    ('650'); 'blank' where the table gives none (no illumination)."""
    return frameTable['color'].map(
        lambda c: 'blank' if pd.isna(c) else '%g' % c)


class AcquisitionQC(analysistask.ParallelAnalysisTask):

    """
    An analysis task that measures how each fov was imaged, from the raw
    data alone: it needs no other task, so it also runs on samples that
    are not MERFISH (e.g. lineage imaging) given a data organization.

    For every frame of every image of the fov it saves the number of
    pixels of each value (a frames x (maximum value + 1) matrix, saved
    compressed: about 2 kB per frame on LT066), the intensity statistics derived from it (mean,
    minimum, maximum and PERCENTILES), and the focus lock record of the frame (stage-z,
    lock offset and good-offset, from the .off file HAL writes, when
    there is one). Each frame is labelled with the data channel it holds
    (channel, colour and z, or 'fiducial'), from the data organization;
    frames it does not list are measured with an empty channel.

    The colour of every frame, including the ones the data organization
    does not list (blank frames, extra bead frames), comes from the frame
    tables the shutter files were made from (get_frame_colors).

    MakeFigures draws its figures (merlin.plots.acquisitionplots).

    Parameters:
        frame_table_path: folder of the frame tables
            (frame-table-<stem>.csv, as MERci writes them); default: the
            folder 'metadata' beside the raw data folder.
    """

    def __init__(self, dataSet, parameters=None, analysisName=None):
        super().__init__(dataSet, parameters, analysisName)

    def fragment_count(self):
        return len(self.dataSet.get_fovs())

    # Measured on LT066 (2304 x 2304 lz4 zarr): 0.1-0.2 s per frame to
    # read and count, about 3000 frames per fov; one frame in memory.
    def get_estimated_memory(self):
        return 2000

    def get_estimated_time(self):
        return 30

    def get_dependencies(self):
        return []

    def _frame_labels(self, imageType: str, imagingRound: int) -> dict:
        """The channel, colour and z of each frame of the image of this
        type and round, by frame index, as the data organization lists
        them."""
        dataOrganization = self.dataSet.get_data_organization()
        data = dataOrganization.data
        labels = {}
        for channel, row in data.iterrows():
            if row['fiducialImageType'] == imageType \
                    and row['fiducialImagingRound'] == imagingRound:
                for frame in dataOrganization.get_fiducial_frame_indexes(
                        channel):
                    labels[frame] = (
                        'fiducial', str(row['fiducialColor']), np.nan)
        for _, row in data.iterrows():
            if row['imageType'] == imageType \
                    and row['imagingRound'] == imagingRound:
                for frame, z in zip(row['frame'], row['zPos']):
                    labels[int(frame)] = (
                        str(row['channelName']), str(row['color']), z)
        return labels

    def _off_table(self, imagePath: str):
        try:
            return self.dataSet.get_image_off_table(imagePath)
        except Exception:
            return None

    def _run_analysis(self, fragmentIndex):
        fov = self.dataSet.get_fovs()[fragmentIndex]
        dataOrganization = self.dataSet.get_data_organization()
        fileMap = dataOrganization.fileMap
        images = fileMap[fileMap['fov'] == fov].sort_values(
            ['imageType', 'imagingRound'])
        rows = []
        counts = []
        for imageType, imagingRound in zip(images['imageType'],
                                           images['imagingRound']):
            imagePath = dataOrganization._get_image_path(
                imageType, fov, imagingRound)
            labels = self._frame_labels(imageType, imagingRound)
            offTable = self._off_table(imagePath)
            with imagereader.infer_reader(
                    self.dataSet.rawDataPortal.open_file(imagePath)) \
                    as reader:
                frameCount = reader.film_size()[2]
                for frame in range(frameCount):
                    statistics, frameCounts = frame_statistics(
                        reader.load_frame(frame))
                    channel, color, z = labels.get(frame, ('', '', np.nan))
                    row = {'fov': fov, 'imageType': imageType,
                           'imagingRound': imagingRound, 'frame': frame,
                           'channel': channel, 'color': color, 'z': z,
                           **statistics}
                    # .off rows are frames 1, 2, ... in order
                    if offTable is not None and frame < len(offTable):
                        row['stage_z'] = offTable['stage-z'].iloc[frame]
                        row['lock_offset'] = offTable['offset'].iloc[frame]
                        row['lock_good'] = offTable['good-offset'].iloc[frame]
                    rows.append(row)
                    counts.append(frameCounts)
        self.dataSet.save_dataframe_to_csv(
            pd.DataFrame(rows), 'frame_statistics', self.get_analysis_name(),
            fragmentIndex, 'statistics', index=False)
        # Each frame was counted up to its own maximum.
        matrix = np.zeros((len(counts), max(len(c) for c in counts)),
                          dtype=np.uint32)
        for row, frameCounts in enumerate(counts):
            matrix[row, :len(frameCounts)] = frameCounts
        np.savez_compressed(self._counts_path(fragmentIndex), counts=matrix)

    def _counts_path(self, fragmentIndex: int) -> str:
        return self.dataSet._analysis_result_save_path(
            'pixel_value_counts', self, fragmentIndex, 'statistics', '.npz')

    def get_frame_statistics(self, fragmentIndex: int) -> pd.DataFrame:
        """One row per frame of the fov: its image (imageType,
        imagingRound, frame), label (channel, color, z), intensity
        statistics and, when there is a .off file, stage_z, lock_offset
        and lock_good."""
        return self.dataSet.load_dataframe_from_csv(
            'frame_statistics', self.get_analysis_name(), fragmentIndex,
            'statistics')

    def get_frame_colors(self) -> pd.DataFrame:
        """The colour of every frame of each image: columns imageType,
        imagingRound, frame and color ('650', ..., 'blank'). Read from the
        frame table of the image's shutter file: the image's HAL .xml (of
        the first fov) names shutter-<stem>.xml, whose frame table is
        frame-table-<stem>.csv in frame_table_path. Images without one are
        left out."""
        folder = self.parameters.get('frame_table_path', os.path.join(
            os.path.dirname(os.path.normpath(self.dataSet.rawDataPath)),
            'metadata'))
        dataOrganization = self.dataSet.get_data_organization()
        fileMap = dataOrganization.fileMap
        tables = []
        for (imageType, imagingRound), rows in fileMap.groupby(
                ['imageType', 'imagingRound']):
            imagePath = dataOrganization._get_image_path(
                imageType, rows['fov'].iloc[0], imagingRound)
            xml = self.dataSet.rawDataPortal.open_file(
                imagePath).get_sibling_with_extension('.xml')
            stem = shutter_stem(xml.read_as_text()) if xml.exists() \
                else None
            path = os.path.join(folder, 'frame-table-%s.csv' % stem)
            if stem is None or not os.path.exists(path):
                continue
            colors = frame_table_colors(pd.read_csv(path, index_col=0))
            tables.append(pd.DataFrame({
                'imageType': imageType, 'imagingRound': imagingRound,
                'frame': colors.index, 'color': colors.to_numpy()}))
        return pd.concat(tables, ignore_index=True) if tables else \
            pd.DataFrame(columns=['imageType', 'imagingRound', 'frame',
                                  'color'])

    def get_pixel_value_counts(self, fragmentIndex: int) -> np.ndarray:
        """The number of pixels of each value (columns 0 to the largest
        value of the fov) in every frame of the fov (rows, in the order of
        get_frame_statistics)."""
        with np.load(self._counts_path(fragmentIndex)) as saved:
            return saved['counts']
