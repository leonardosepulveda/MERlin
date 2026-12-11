import os
from abc import abstractmethod
import numpy as np
import pandas as pd
from typing import Dict
from typing import Tuple
from typing import List
from shapely import geometry

from merlin.core import analysistask
from merlin.util import globalpositions
from merlin.util import resourceestimate


def _nominal_positions_and_overlap(dataSet, overlapFractionParam):
    """Shared setup for `RegisterFovNeighbors` and `LeastSquaresGlobalAlignment`:
    every fov's nominal (stage-reported) position, and the overlap fraction
    to register/score against (the given value, or -- if None -- inferred
    from the measured grid step size vs. the fov's own width, same
    convention the real-data comparison `merlin.util.globalpositions` is
    ported from used). Factored out so both tasks derive this identically
    rather than each keeping their own copy to drift apart.
    """
    fovs = dataSet.get_fovs()
    nominalPositions = {f: tuple(dataSet.get_fov_offset(f)) for f in fovs}
    micronsPerPixel = dataSet.get_microns_per_pixel()
    frameWidthUm = dataSet.get_image_dimensions()[0] * micronsPerPixel

    stepSizeUm = globalpositions.estimate_step_size_um(nominalPositions)
    overlapFraction = overlapFractionParam
    if overlapFraction is None:
        overlapFraction = max(
            0.0, 1.0 - stepSizeUm / frameWidthUm) if frameWidthUm > 0 else 0.0

    return fovs, nominalPositions, micronsPerPixel, stepSizeUm, overlapFraction


def _load_registration_image(dataSet, registrationParameters, fov,
                              template=None):
    """The image `RegisterFovNeighbors` registers one fov on, per its
    *registrationParameters*: the fiducial frame, or the max projection of
    one data channel's z stack (e.g. DAPI, or an antibody/readout channel),
    with hot pixels removed unless disabled, then *template* (the fiducial
    frame's camera template, see `RegisterFovNeighbors._fiducial_template`)
    subtracted if given. Shared with `LeastSquaresGlobalAlignment`, so its
    overlap QC scores the same image.
    """
    channel = registrationParameters['max_projection_data_channel']
    if channel is None:
        image = dataSet.get_fiducial_image(
            registrationParameters['fiducial_data_channel'], fov,
            registrationParameters.get('fiducial_frames'))
    else:
        dataOrganization = dataSet.get_data_organization()
        if isinstance(channel, str):
            channel = dataOrganization.get_data_channel_index(channel)
        zPositions = np.atleast_1d(dataOrganization.data.loc[channel, 'zPos'])
        if len(zPositions) > 1:
            # this fov's own z range (see allowRaggedZStacks)
            zPositions = dataOrganization._get_available_z_positions([channel], fov)
        image = None
        for zPosition in zPositions:
            plane = dataSet.get_raw_image(channel, fov, zPosition)
            image = plane if image is None else np.maximum(image, plane)
    if registrationParameters['remove_hot_pixels']:
        image = globalpositions.remove_hot_pixels(image)
    if template is not None:
        image = image.astype(np.float32) - template
    return image


class GlobalAlignment(analysistask.AnalysisTask):

    """
    An abstract analysis task that determines the relative position of
    different field of views relative to each other in order to construct
    a global alignment.
    """
    def __init__(self, dataSet, parameters=None, analysisName=None):
        super().__init__(dataSet, parameters, analysisName)

    @abstractmethod
    def fov_coordinates_to_global(
            self, fov: int, fovCoordinates: Tuple[float, float]) \
            -> Tuple[float, float]:
        """Calculates the global coordinates based on the local coordinates
        in the specified field of view.

        Args:
            fov: the fov where the coordinates are measured
            fovCoordinates: a tuple containing the x and y coordinates
                or z, x, and y coordinates (in pixels) in the specified fov.
        Returns:
            A tuple containing the global x and y coordinates or
            z, x, and y coordinates (in microns)
        """
        pass

    @abstractmethod
    def global_coordinates_to_fov(
            self, fov: int, globalCoordinates: List[Tuple[float, float]]) \
            -> List[Tuple[float, float]]:
        """Calculates the fov pixel coordinates for a list of global coordinates
        in the specified field of view.

        Args:
            fov: the fov where the coordinates are measured
            globalCoordinates: a list of tuples containing the x and
                               y coordinates (in pixels) in the specified fov.
        Returns:
            A list of tuples containing the global x and y coordinates
            (in microns)
        """
        pass
        # TODO this can be updated to take either a list or a single coordinate
        # and to convert z position

    @abstractmethod
    def fov_to_global_transform(self, fov: int) -> np.ndarray:
        """Calculates the transformation matrix for an affine transformation
        that transforms the fov coordinates to global coordinates.

        Args:
            fov: the fov to calculate the transformation
        Returns:
            a numpy array containing the transformation matrix
        """
        pass

    @abstractmethod
    def get_global_extent(self) -> Tuple[float, float, float, float]:
        """Get the extent of the global coordinate system.

        Returns:
            a tuple where the first two indexes correspond to the minimum
            and x and y extents and the last two indexes correspond to the
            maximum x and y extents. All are in units of microns.
        """
        pass

    @abstractmethod
    def fov_coordinate_array_to_global(self, fov: int,
                                       fovCoordArray: np.array) -> np.array:
        """A bulk transformation of a list of fov coordinates to
           global coordinates.
        Args:
            fov: the fov of interest
            fovCoordArray: numpy array of the [z, x, y] positions to transform
        Returns:
            numpy array of the global [z, x, y] coordinates
        """
        pass

    def get_fov_boxes(self) -> List:
        """
        Creates a list of shapely boxes for each fov containing the global
        coordinates as the box coordinates.

        Returns:
            A list of shapely boxes
        """
        fovs = self.dataSet.get_fovs()
        boxes = [geometry.box(*self.fov_global_extent(f)) for f in fovs]

        return boxes


class SimpleGlobalAlignment(GlobalAlignment):

    """A global alignment that uses the theoretical stage positions in
    order to determine the relative positions of each field of view.
    """

    def __init__(self, dataSet, parameters=None, analysisName=None):
        super().__init__(dataSet, parameters, analysisName)

    def get_estimated_memory(self):
        return 1

    def get_estimated_time(self):
        return 0

    def _run_analysis(self):
        # This analysis task does not need computation
        pass

    def get_dependencies(self):
        return []

    def _get_fov_offset(self, fov: int) -> Tuple[float, float]:
        """The fov's (x, y) offset in the global coordinate system, in
        microns. Factored out (rather than calling
        ``self.dataSet.get_fov_offset`` directly below) so a subclass
        (e.g. LeastSquaresGlobalAlignment) can substitute a corrected
        offset while reusing every other coordinate-transform method
        unchanged.
        """
        return self.dataSet.get_fov_offset(fov)

    def fov_coordinates_to_global(self, fov, fovCoordinates):
        fovStart = self._get_fov_offset(fov)
        micronsPerPixel = self.dataSet.get_microns_per_pixel()
        if len(fovCoordinates) == 2:
            return (fovStart[0] + fovCoordinates[0]*micronsPerPixel,
                    fovStart[1] + fovCoordinates[1]*micronsPerPixel)
        elif len(fovCoordinates) == 3:
            zPositions = self.dataSet.get_z_positions(fov)
            return (np.interp(fovCoordinates[0], np.arange(len(zPositions)),
                              zPositions),
                    fovStart[0] + fovCoordinates[1]*micronsPerPixel,
                    fovStart[1] + fovCoordinates[2]*micronsPerPixel)

    def fov_coordinate_array_to_global(self, fov: int,
                                       fovCoordArray: np.array) -> np.array:
        tForm = self.fov_to_global_transform(fov)
        toGlobal = np.ones(fovCoordArray.shape)
        toGlobal[:, [0, 1]] = fovCoordArray[:, [1, 2]]
        globalCentroids = np.matmul(tForm, toGlobal.T).T[:, [2, 0, 1]]
        globalCentroids[:, 0] = fovCoordArray[:, 0]
        return globalCentroids

    def fov_global_extent(self, fov: int) -> List[float]:
        """
        Returns the global extent of a fov, output interleaved as
        xmin, ymin, xmax, ymax

        Args:
            fov: the fov of interest
        Returns:
            a list of four floats, representing the xmin, xmax, ymin, ymax
        """

        return [x for y in (self.fov_coordinates_to_global(fov, (0, 0)),
                            self.fov_coordinates_to_global(
                                fov, self.dataSet.get_image_dimensions()))
                for x in y]

    def global_coordinates_to_fov(self, fov, globalCoordinates):
        tform = np.linalg.inv(self.fov_to_global_transform(fov))

        def convert_coordinate(coordinateIn):
            coords = np.array([coordinateIn[0], coordinateIn[1], 1])
            return np.matmul(tform, coords).astype(int)[:2]
        pixels = [convert_coordinate(x) for x in globalCoordinates]
        return pixels

    def fov_to_global_transform(self, fov):
        micronsPerPixel = self.dataSet.get_microns_per_pixel()
        globalStart = self.fov_coordinates_to_global(fov, (0, 0))

        return np.float32([[micronsPerPixel, 0, globalStart[0]],
                           [0, micronsPerPixel, globalStart[1]],
                           [0, 0, 1]])

    def get_global_extent(self):
        fovSize = self.dataSet.get_image_dimensions()
        fovBounds = [self.fov_coordinates_to_global(x, (0, 0))
                     for x in self.dataSet.get_fovs()] + \
                    [self.fov_coordinates_to_global(x, fovSize)
                     for x in self.dataSet.get_fovs()]

        minX = np.min([x[0] for x in fovBounds])
        maxX = np.max([x[0] for x in fovBounds])
        minY = np.min([x[1] for x in fovBounds])
        maxY = np.max([x[1] for x in fovBounds])

        return minX, minY, maxX, maxY


class CorrelationGlobalAlignment(GlobalAlignment):

    """
    A global alignment that uses the cross-correlation between
    overlapping regions in order to determine the relative positions
    of each field of view.
    """

    # TODO - implement.  I expect rotation might be needed for this alignment
    # if the x-y orientation of the camera is not perfectly oriented with
    # the microscope stage

    def __init__(self, dataSet, parameters=None, analysisName=None):
        super().__init__(dataSet, parameters, analysisName)

    def get_estimated_memory(self):
        return 1000

    def get_estimated_time(self):
        return 60

    def fov_coordinates_to_global(self, fov, fovCoordinates):
        raise NotImplementedError

    def fov_to_global_transform(self, fov):
        raise NotImplementedError

    def get_global_extent(self):
        raise NotImplementedError

    def fov_coordinate_array_to_global(self, fov: int,
                                       fovCoordArray: np.array) -> np.array:
        raise NotImplementedError

    @staticmethod
    def _calculate_overlap_area(x1, y1, x2, y2, width, height):
        """Calculates the overlapping area between two rectangles with
        equal dimensions.
        """

        dx = min(x1+width, x2+width) - max(x1, x2)
        dy = min(y1+height, y2+height) - max(y1, y2)

        if dx > 0 and dy > 0:
            return dx*dy
        else:
            return 0

    def _get_overlapping_regions(self, fov: int, minArea: int = 2000):
        """Get a list of all the fovs that overlap with the specified fov.
        """
        positions = self.dataSet.get_stage_positions()
        pixelToMicron = self.dataSet.get_microns_per_pixel()
        fovMicrons = [x*pixelToMicron
                      for x in self.dataSet.get_image_dimensions()]
        fovPosition = positions.loc[fov]
        overlapAreas = [i for i, p in positions.iterrows()
                        if self._calculate_overlap_area(
                p['X'], p['Y'], fovPosition['X'], fovPosition['Y'],
                fovMicrons[0], fovMicrons[1]) > minArea and i != fov]

        return overlapAreas

    def _run_analysis(self):
        fov1 = self.dataSet.get_fiducial_image(0, 0)
        fov2 = self.dataSet.get_fiducial_image(0, 1)

        return fov1, fov2


class RegisterFovNeighbors(analysistask.ParallelAnalysisTask):

    """
    Registers one fov against each of its present 4-connected neighbours
    (`merlin.util.globalpositions.register_fov_against_neighbors`), one
    fragment per fov.

    This is the per-fov, Slurm-parallel map half of `LeastSquaresGlobalAlignment`'s
    two-task split -- see that class's own docstring, and FINDINGS.md
    (2026-09-03), for why: the original single-job
    `LeastSquaresGlobalAlignment._run_analysis` cached every fov's fiducial
    frame for the life of the call, OOM-killing on a real 1651-fov
    experiment. Splitting the frame-heavy registration step into one
    fragment per fov bounds each fragment's own memory to at most two
    frames (the fov's own plus its current neighbour's) instead of the
    whole dataset, and gets real cluster parallelism for what was
    previously a single serial job.

    Writes one CSV per fov of that fov's own correspondences as anchor
    (empty, header-only, if the fov has no surviving neighbour -- e.g. an
    isolated fov); `return_exported_data` reads it back as a list of
    `NeighborCorrespondence`.

    Registration image (see `_load_registration_image`): the
    `fiducial_data_channel` fiducial frame by default, or, with
    `max_projection_data_channel` set (a data channel index or name), the
    max projection of that channel's z stack. On LT074's test samples a
    DAPI or readout max projection registered where weak beads failed
    (held-out edge error 0.02-0.06 um vs 0.9-6.4 um). Do not sum
    cross-power over z planes instead: on spinning-disk data 16% of edges
    came out ~3 um off.

    `fiducial_frames` (default None) picks the fiducial frames to register
    on, separately from the warp: None uses the data organization's
    fiducialFrame, whose several frames give their max projection. On
    LT081 lineage (3 bead frames, z -0.5, 0, +0.5 um) PL013 found the max
    projection's neighbour steps closest to the data channels' (x pairs
    RMS 221 nm, vs 437 nm for z = 0 alone).

    `fiducial_template_task` (a `warp.FiducialTemplate`, default None)
    subtracts the fiducial frame's camera template: the camera's row
    pattern locks facing bands at a zero perpendicular shift on weak beads.
    Fiducial path only. On LT074's samples it fixed one row-locked BC553
    disk edge (11.2 -> 0.76 um) but did not rescue BC555 disk (use a max
    projection there), and changed strong-bead edges by <= 0.009 um.
    """

    def __init__(self, dataSet, parameters=None, analysisName=None):
        super().__init__(dataSet, parameters, analysisName)

        if 'fiducial_template_task' not in self.parameters:
            self.parameters['fiducial_template_task'] = None
        if 'fiducial_data_channel' not in self.parameters:
            self.parameters['fiducial_data_channel'] = 0
        if 'max_projection_data_channel' not in self.parameters:
            self.parameters['max_projection_data_channel'] = None
        if 'fiducial_frames' not in self.parameters:
            self.parameters['fiducial_frames'] = None
        if 'remove_hot_pixels' not in self.parameters:
            self.parameters['remove_hot_pixels'] = True
        if 'hann_window' not in self.parameters:
            # On for max projections: BC555_sample_05/epi DAPI max, held-out
            # 0.258 -> 0.189 um, rejected 10.5% -> 3.6% of edges. Off for
            # beads: on lt056's 32-56 px bands it made them worse (0.025 ->
            # 0.047 um).
            self.parameters['hann_window'] = \
                self.parameters['max_projection_data_channel'] is not None
        if 'overlap_fraction' not in self.parameters:
            # None -> inferred in _run_analysis (see
            # _nominal_positions_and_overlap).
            self.parameters['overlap_fraction'] = None
        if 'tolerance_fraction' not in self.parameters:
            self.parameters['tolerance_fraction'] = 0.25
        if 'upsample_factor' not in self.parameters:
            self.parameters['upsample_factor'] = 100
        if self.parameters['fiducial_template_task'] is not None and \
                self.parameters['max_projection_data_channel'] is not None:
            raise ValueError('fiducial_template_task applies to the fiducial '
                             'frame, not to max_projection_data_channel')
        if self.parameters['fiducial_frames'] is not None and (
                self.parameters['fiducial_template_task'] is not None or
                self.parameters['max_projection_data_channel'] is not None):
            # the template is built from the data organization's frames
            raise ValueError('fiducial_frames cannot be combined with '
                             'fiducial_template_task or '
                             'max_projection_data_channel')

    def fragment_count(self):
        return len(self.dataSet.get_fovs())

    #: A fov's own frame plus (up to) one neighbour frame are ever held at
    #: once -- see `globalpositions.register_fov_against_neighbors` -- so
    #: peak memory doesn't scale with the experiment's total fov count,
    #: only with a single frame's size.
    providesMemoryEstimate = True
    providesTimeEstimate = True

    def get_estimated_memory(self):
        # kTask itself is still an uncalibrated proxy -- reused from
        # FiducialCorrelationWarp (warp.py; same skimage.registration.
        # phase_cross_correlation algorithm family) against 2 full frames
        # (anchor + neighbour). This task's own real jobs (BC555_sample_05
        # /disk, sacct MaxRSS) landed well under the resulting estimate,
        # consistent with kTask=59 being conservative here (this task
        # correlates only a cropped overlap band, not a full frame), but
        # the cluster's 30s accounting-sample interval is too coarse to
        # trust for these ~13-190s jobs, so kTask isn't re-tuned from that
        # data.
        # A max projection also holds the plane being read (3 frames).
        frameCount = 2 if self.parameters['max_projection_data_channel'] is None else 3
        return resourceestimate.estimate_stack_memory_mb(
            self.dataSet, frameCount=frameCount, kTask=59, baselineMb=230)

    def get_estimated_time(self):
        # Calibrated against BC555_sample_05/disk (2304x2304 16-bit
        # frames): sacct over 312 real completed jobs gave a 13-17s floor
        # regardless of neighbour count (fixed overhead: imports +
        # MERFISHDataSet construction) and a median of 28s -- neighbour
        # count itself had no measurable effect (r^2=0.001 against it),
        # so the per-frame term below is a physically-reasoned fit (~4
        # MB/s effective per-frame open+read cost on shared storage for
        # up to 5 frames: anchor + 4 neighbours), not an independently
        # measured slope. Floored at 4 minutes raw (5 requested): at a
        # 1-minute request 89 of 384 BC555d fovs timed out (2026-09-14),
        # while healthy nodes at 3 minutes finished every fov in <= 180 s;
        # the 17 LT066m timeouts at 3 minutes were all on one node.
        # A max projection reads every z plane of each of the 5 fovs:
        # BC555 disk DAPI (100 planes) took 51-58 s per fov, ~0.07 s per
        # plane after startup; 0.15 s per plane is used.
        if self.parameters['max_projection_data_channel'] is None:
            width, height = self.dataSet.get_image_dimensions()
            secondsPerFrame = width * height * resourceestimate.BYTES_PER_PIXEL / 4_000_000
        else:
            secondsPerFrame = 0.15
        rawMinutes = resourceestimate.estimate_stack_time_minutes(
            frameCount=5 * self._planes_per_image(),
            secondsPerFrame=secondsPerFrame, baselineMinutes=0.25)
        return max(rawMinutes, 4.0)

    def _planes_per_image(self) -> int:
        channel = self.parameters['max_projection_data_channel']
        if channel is None:
            return 1
        dataOrganization = self.dataSet.get_data_organization()
        if isinstance(channel, str):
            channel = dataOrganization.get_data_channel_index(channel)
        return len(np.atleast_1d(dataOrganization.data.loc[channel, 'zPos']))

    def get_dependencies(self):
        if self.parameters['fiducial_template_task'] is None:
            return []
        return [self.parameters['fiducial_template_task']]

    def _fiducial_template(self):
        """The camera template to subtract from each registration image,
        or None."""
        templateName = self.parameters['fiducial_template_task']
        if templateName is None:
            return None
        templateTask = self.dataSet.load_analysis_task(templateName)
        templateTask.check_matches(self.parameters['remove_hot_pixels'])
        return templateTask.get_template(self.parameters['fiducial_data_channel'])

    _CORRESPONDENCE_COLUMNS = [
        'anchor_fov', 'neighbor_fov', 'direction',
        'nominal_x', 'nominal_y', 'measured_x', 'measured_y', 'error']

    def return_exported_data(
            self, fragmentIndex) -> List[globalpositions.NeighborCorrespondence]:
        df = self.dataSet.load_dataframe_from_csv(
            'neighbor_correspondences_raw', self, resultIndex=fragmentIndex)
        return [
            globalpositions.NeighborCorrespondence(
                anchor_fov=int(row.anchor_fov), neighbor_fov=int(row.neighbor_fov),
                direction=row.direction, nominal_xy=(row.nominal_x, row.nominal_y),
                measured_xy=(row.measured_x, row.measured_y), error=row.error)
            for row in df.itertuples()
        ]

    def _run_analysis(self, fragmentIndex):
        _, nominalPositions, micronsPerPixel, _, overlapFraction = \
            _nominal_positions_and_overlap(
                self.dataSet, self.parameters['overlap_fraction'])

        template = self._fiducial_template()
        anchorImage = []

        def load_frame(fov):
            image = _load_registration_image(
                self.dataSet, self.parameters, fov, template)
            if fov == fragmentIndex:
                anchorImage.append(image)
            return image

        correspondences = globalpositions.register_fov_against_neighbors(
            fragmentIndex, nominalPositions, load_frame,
            pixel_size_um=micronsPerPixel, overlap_fraction=overlapFraction,
            tolerance_fraction=self.parameters['tolerance_fraction'],
            upsample_factor=self.parameters['upsample_factor'],
            hann_window=self.parameters['hann_window'])

        self.dataSet.save_dataframe_to_csv(
            pd.DataFrame([
                {'anchor_fov': c.anchor_fov, 'neighbor_fov': c.neighbor_fov,
                 'direction': c.direction,
                 'nominal_x': c.nominal_xy[0], 'nominal_y': c.nominal_xy[1],
                 'measured_x': c.measured_xy[0], 'measured_y': c.measured_xy[1],
                 'error': c.error}
                for c in correspondences
            ], columns=self._CORRESPONDENCE_COLUMNS),
            'neighbor_correspondences_raw', self, resultIndex=fragmentIndex)

        # A max projection reads every z plane (~8 s for 100 planes), and
        # LeastSquaresGlobalAlignment's overlap-correlation pass would
        # otherwise rebuild it ~3 times per fov in one serial job. Its
        # overlap edges (~4x overlap_fraction of the frame) are saved here
        # instead; a fiducial frame is cheap enough to reload.
        if self.parameters['max_projection_data_channel'] is not None:
            if not anchorImage:  # no neighbour, so registration loaded nothing
                anchorImage.append(load_frame(fragmentIndex))
            for side, edge in globalpositions.overlap_edges(
                    anchorImage[0], overlapFraction).items():
                self.dataSet.save_numpy_analysis_result(
                    edge, self._edge_result_name(side), self.analysisName,
                    resultIndex=fragmentIndex, subdirectory='overlap_edges')

    @staticmethod
    def _edge_result_name(side: str) -> str:
        return 'overlap_edge_' + side.replace('+', 'p').replace('-', 'm')

    def get_overlap_edges(self, fov: int) -> Dict[str, np.ndarray]:
        """*fov*'s saved `globalpositions.overlap_edges`, keyed by side."""
        return {side: self.dataSet.load_numpy_analysis_result(
                    self._edge_result_name(side), self.analysisName,
                    resultIndex=fov, subdirectory='overlap_edges')
                for side in globalpositions.EDGE_SIDES}

    def has_overlap_edges(self, fovs, overlapFraction: float) -> bool:
        """Whether every fov in *fovs* has saved overlap edges, cut at
        *overlapFraction* (the edges of an earlier run at a different
        fraction can't be reused)."""
        if self.parameters['max_projection_data_channel'] is None:
            return False
        for fov in fovs:
            for side in globalpositions.EDGE_SIDES:
                if not os.path.exists(self.dataSet._analysis_result_save_path(
                        self._edge_result_name(side), self.analysisName,
                        fov, 'overlap_edges', '.npy')):
                    return False
        width, height = self.dataSet.get_image_dimensions()
        edges = self.get_overlap_edges(fovs[0])
        return edges['+x'].shape[1] == globalpositions._overlap_px(
            width, overlapFraction) and edges['+y'].shape[0] == \
            globalpositions._overlap_px(height, overlapFraction)


class LeastSquaresGlobalAlignment(SimpleGlobalAlignment):

    """
    A global alignment that corrects each fov's nominal (stage-reported)
    position from real pairwise image-registration measurements between
    every 4-connected neighbouring fov: per-direction outlier rejection,
    one displacement affine (camera-vs-stage rotation and scale), then a
    per-fov least-squares solve with a weak prior toward that affine. See
    `merlin.util.globalpositions`' module docstring for the method.

    `correction_summary` holds two QC values besides the in-sample
    `residual_rms_um`:

    - `affine_rotation_deg`/`affine_singular_values`. Expected: ST2
      -0.27 to -0.30 deg, 0.9839/0.9814; MF3 -0.95 deg, ~1.0145; MFX +0.01
      deg. A rotation far from its microscope's value means the
      registrations failed.
    - `heldout_edge_error_um`: 5-fold held-out edge error (median, p90) for
      the final, affine-only and nominal positions. Expected final
      0.04-0.13 um; nominal ~3.3 um.

    Reuses every coordinate-transform method from `SimpleGlobalAlignment`
    unchanged (`fov_coordinates_to_global`, `fov_to_global_transform`,
    `get_global_extent`, etc.) by overriding only `_get_fov_offset` to
    return the corrected position once `_run_analysis` has computed it.

    The per-fov pairwise registration this task's joint fit consumes is
    computed by its `RegisterFovNeighbors` dependency (see that class's
    own docstring for why this is a separate, per-fov-parallel task and
    not inlined here as it originally was) -- this task itself only
    gathers each fov's already-registered correspondences, runs the joint
    least-squares solve (which, unlike registration, is not parallelizable
    per-fov: it needs every fov's correspondences at once), and scores the
    result.
    """

    def __init__(self, dataSet, parameters=None, analysisName=None):
        super().__init__(dataSet, parameters, analysisName)
        self._correctedPositions = None

        if 'neighbor_registration_task' not in self.parameters:
            self.parameters['neighbor_registration_task'] = 'RegisterFovNeighbors'
        self.registrationTask = self.dataSet.load_analysis_task(
            self.parameters['neighbor_registration_task'])

        if 'overlap_fraction' not in self.parameters:
            # None -> inferred in _run_analysis from the measured grid step
            # size vs. the fov's own width, same convention the real-data
            # comparison this method is ported from used.
            self.parameters['overlap_fraction'] = None
        if 'mad_threshold' not in self.parameters:
            self.parameters['mad_threshold'] = 5.0
        if 'affine_prior_weight' not in self.parameters:
            self.parameters['affine_prior_weight'] = 1e-3
        if 'overlap_correlations' not in self.parameters:
            # False skips the compute_overlap_correlations QC pass (the
            # `correlation` column is left NaN and the two overlap-
            # correlation figures are not drawn). The corrected positions
            # don't depend on it. Worth turning off when each fov's
            # registration image is a many-plane max projection: that pass
            # reloads ~2.9 images per fov.
            self.parameters['overlap_correlations'] = True

    #: No frame is ever held beyond the bounded `_BoundedFrameCache` used
    #: by this task's own final `compute_overlap_correlations` QC pass
    #: (globalpositions.py) -- the frame-heavy registration step now lives
    #: entirely in `RegisterFovNeighbors`. So, unlike before this task's
    #: split, memory here is roughly constant in fov count rather than
    #: scaling with it.
    providesMemoryEstimate = True
    providesTimeEstimate = True

    def get_estimated_memory(self):
        # Measured (/usr/bin/time -v, 2304x2304 frames, after the 2026-09-26
        # redesign): peak RSS 948 MB on LT066m (1138 fovs), 990 MB on
        # BC555d disk (603 fovs), so flat in fov count. ~300 MB is imports
        # plus the dataset; the rest is `_BoundedFrameCache`'s 8 frames,
        # one frame's load transients (zarr read, remove_hot_pixels' float64
        # copies: ~17 frames' worth) and the figures. kTask=9 fits the
        # larger peak with ~8% to spare. Older sacct peaks of 6-8 GB
        # (2026-08-29 to 2026-09-03) predate the RegisterFovNeighbors split.
        return resourceestimate.estimate_stack_memory_mb(
            self.dataSet, frameCount=8, kTask=9, baselineMb=300)

    def get_estimated_time(self):
        # Measured on the same two runs: 25.5 min (LT066m) and 13.2 min
        # (BC555d), ~1.3 s per fov. Nearly all of it is the final
        # compute_overlap_correlations pass, which loads ~2.6-2.9 images
        # per fov (the 8-frame cache misses) at ~0.44 s each for a
        # fiducial frame, mostly remove_hot_pixels' two full-frame
        # medians. With a max-projection registration image the pass reads
        # RegisterFovNeighbors' saved overlap edges instead (rebuilding the
        # projection took 7.4-8.4 s per load for 100 DAPI planes on
        # BC553_sample_02 disk): 0.058 s per fov's edges plus 0.039 s per
        # correspondence (~4 per fov), measured on 40 BC553 fovs; 0.4 s
        # per fov is used. frameCount stands in for the fov count.
        # Without the pass, the fit plus 5 cross-validation refits took
        # under 1 min each on 2020 fovs.
        if not self.parameters['overlap_correlations']:
            return 6
        if self.registrationTask.parameters['max_projection_data_channel'] is None:
            secondsPerFov = 1.5
        else:
            secondsPerFov = 0.4
        return resourceestimate.estimate_stack_time_minutes(
            frameCount=len(self.dataSet.get_fovs()),
            secondsPerFrame=secondsPerFov, baselineMinutes=6)

    def get_dependencies(self):
        return [self.parameters['neighbor_registration_task']]

    def _get_fov_offset(self, fov: int) -> Tuple[float, float]:
        return self._load_corrected_positions()[fov]

    def _load_corrected_positions(self) -> dict:
        if self._correctedPositions is None:
            positionsDF = self.dataSet.load_dataframe_from_csv(
                'corrected_positions', self)
            self._correctedPositions = {
                int(row.fov): (float(row.x), float(row.y))
                for row in positionsDF.itertuples()
            }
        return self._correctedPositions

    def _run_analysis(self):
        fovs, nominalPositions, micronsPerPixel, stepSizeUm, overlapFraction = \
            _nominal_positions_and_overlap(
                self.dataSet, self.parameters['overlap_fraction'])

        registrationParameters = self.registrationTask.parameters
        template = self.registrationTask._fiducial_template()

        def load_frame(fov):
            return _load_registration_image(
                self.dataSet, registrationParameters, fov, template)

        correspondences = []
        for fov in fovs:
            correspondences.extend(self.registrationTask.return_exported_data(fov))

        # A residual within one pixel of its direction's median is below
        # the registration's resolution, so never an outlier.
        kept, rejected = globalpositions.filter_correspondence_outliers(
            correspondences, mad_threshold=self.parameters['mad_threshold'],
            min_threshold_um=micronsPerPixel)

        priorWeight = self.parameters['affine_prior_weight']
        toleranceFraction = registrationParameters['tolerance_fraction']
        correction = globalpositions.fit_global_positions(
            kept, nominalPositions, prior_weight=priorWeight,
            tolerance_fraction=toleranceFraction)
        correctedPositions = correction.positions

        self.dataSet.save_dataframe_to_csv(
            pd.DataFrame([
                {'fov': f, 'x': correctedPositions[f][0], 'y': correctedPositions[f][1]}
                for f in fovs
            ]),
            'corrected_positions', self)

        if correspondences:
            keptKeys = {(c.anchor_fov, c.neighbor_fov, c.direction) for c in kept}
            # Only kept correspondences fed the correction fit, so only
            # those are meaningful to score against the FINAL positions;
            # rejected ones get no correlation (NaN).
            correlations = {}
            if self.parameters['overlap_correlations']:
                useEdges = self.registrationTask.has_overlap_edges(
                    fovs, overlapFraction)
                width, height = self.dataSet.get_image_dimensions()
                correlations = globalpositions.compute_overlap_correlations(
                    kept, correctedPositions, load_frame,
                    pixel_size_um=micronsPerPixel,
                    overlap_fraction=overlapFraction,
                    load_edges=(self.registrationTask.get_overlap_edges
                                if useEdges else None),
                    frame_shape=(height, width))
            self.dataSet.save_dataframe_to_csv(
                pd.DataFrame([
                    {'anchor_fov': c.anchor_fov, 'neighbor_fov': c.neighbor_fov,
                     'direction': c.direction,
                     'nominal_x': c.nominal_xy[0], 'nominal_y': c.nominal_xy[1],
                     'measured_x': c.measured_xy[0], 'measured_y': c.measured_xy[1],
                     'error': c.error,
                     'kept': (c.anchor_fov, c.neighbor_fov, c.direction) in keptKeys,
                     'correlation': correlations.get(
                         (c.anchor_fov, c.neighbor_fov, c.direction), np.nan)}
                    for c in correspondences
                ]),
                'neighbor_correspondences', self)

        rotationDeg, singularValues = globalpositions.rotation_and_scale(
            correction.affine)
        heldOutErrors = globalpositions.cross_validate_positions(
            kept, nominalPositions, prior_weight=priorWeight,
            tolerance_fraction=toleranceFraction)
        self.dataSet.save_json_analysis_result(
            {'n_correspondences': len(correspondences), 'n_kept': len(kept),
             'n_rejected': len(rejected), 'n_components': correction.n_components,
             'residual_rms_um': correction.residual_rms_um,
             'heldout_edge_error_um': {
                 name: ({'median': float(np.median(errors)),
                         'p90': float(np.percentile(errors, 90))}
                        if len(errors) else None)
                 for name, errors in heldOutErrors.items()},
             'affine': correction.affine.tolist(),
             'affine_rotation_deg': rotationDeg,
             'affine_singular_values': singularValues.tolist(),
             'step_size_um': stepSizeUm, 'overlap_fraction': overlapFraction},
            'correction_summary', self.analysisName)
