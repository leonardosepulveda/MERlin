import os
import time
import warnings
import cv2
import numpy as np
from skimage import measure
from skimage import segmentation
from skimage import exposure
from skimage import transform
from skimage import color
from skimage import util
from skimage import io
from shapely import geometry
from typing import List, Dict, Tuple
from scipy.spatial import cKDTree
import scipy.ndimage

# cellpose takes a long time to load do it run_analysis?
    
from merlin.core import dataset
from merlin.core import analysistask
from merlin.analysis.createffc import CreateFfc
from merlin.util import spatialfeature
from merlin.util import watershed
from merlin.util import resourceestimate
import pandas
import networkx as nx

class FeatureSavingAnalysisTask(analysistask.ParallelAnalysisTask):

    """
    An abstract analysis class that saves features into a spatial feature
    database.
    """

    def __init__(self, dataSet: dataset.DataSet, parameters=None,
                 analysisName=None):
        super().__init__(dataSet, parameters, analysisName)

    def _reset_analysis(self, fragmentIndex: int = None) -> None:
        super()._reset_analysis(fragmentIndex)
        self.get_feature_database().empty_database(fragmentIndex)

    def get_feature_database(self) -> spatialfeature.SpatialFeatureDB:
        """ Get the spatial feature database this analysis task saves
        features into.

        Returns: The spatial feature database reference.
        """
        return spatialfeature.HDF5SpatialFeatureDB(self.dataSet, self)


class WatershedSegment(FeatureSavingAnalysisTask):

    """
    An analysis task that determines the boundaries of features in the
    image data in each field of view using a watershed algorithm.
    
    Since each field of view is analyzed individually, the segmentation results
    should be cleaned in order to merge cells that cross the field of
    view boundary.
    """

    def __init__(self, dataSet, parameters=None, analysisName=None):
        super().__init__(dataSet, parameters, analysisName)

        if 'seed_channel_name' not in self.parameters:
            self.parameters['seed_channel_name'] = 'DAPI'
        if 'watershed_channel_name' not in self.parameters:
            self.parameters['watershed_channel_name'] = 'polyT'

    def fragment_count(self):
        return len(self.dataSet.get_fovs())

    def get_estimated_memory(self):
        # TODO - refine estimate
        return 2048

    def get_estimated_time(self):
        # TODO - refine estimate
        return 5

    def get_dependencies(self):
        return [self.parameters['warp_task'],
                self.parameters['global_align_task']]

    def get_cell_boundaries(self) -> List[spatialfeature.SpatialFeature]:
        featureDB = self.get_feature_database()
        return featureDB.read_features()

    def _run_analysis(self, fragmentIndex):
        globalTask = self.dataSet.load_analysis_task(
                self.parameters['global_align_task'])

        seedIndex = self.dataSet.get_data_organization().get_data_channel_index(
            self.parameters['seed_channel_name'])
        seedImages = self._read_and_filter_image_stack(fragmentIndex,
                                                       seedIndex, 5)

        watershedIndex = self.dataSet.get_data_organization() \
            .get_data_channel_index(self.parameters['watershed_channel_name'])
        watershedImages = self._read_and_filter_image_stack(fragmentIndex,
                                                            watershedIndex, 5)
        seeds = watershed.separate_merged_seeds(
            watershed.extract_seeds(seedImages))
        normalizedWatershed, watershedMask = watershed.prepare_watershed_images(
            watershedImages)

        seeds[np.invert(watershedMask)] = 0
        watershedOutput = segmentation.watershed(
            normalizedWatershed, measure.label(seeds), mask=watershedMask,
            connectivity=np.ones((3, 3, 3)), watershed_line=True)

        zPos = np.array(self.dataSet.get_z_positions(fragmentIndex))
        featureList = [spatialfeature.SpatialFeature.feature_from_label_matrix(
            (watershedOutput == i), fragmentIndex,
            globalTask.fov_to_global_transform(fragmentIndex), zPos)
            for i in np.unique(watershedOutput) if i != 0]

        featureDB = self.get_feature_database()
        featureDB.write_features(featureList, fragmentIndex)

    def _read_and_filter_image_stack(self, fov: int, channelIndex: int,
                                     filterSigma: float) -> np.ndarray:
        filterSize = int(2*np.ceil(2*filterSigma)+1)
        warpTask = self.dataSet.load_analysis_task(
            self.parameters['warp_task'])
        return np.array([cv2.GaussianBlur(
            warpTask.get_aligned_image(fov, channelIndex, z),
            (filterSize, filterSize), filterSigma)
            for z in range(len(self.dataSet.get_z_positions(fov)))])


class CellPoseSegment3D(FeatureSavingAnalysisTask):

    """
    An analysis task that determines the boundaries of features in the
    image data in each field of view using cellpose (https://github.com/
    MouseLand/cellpose).

    3D implementation for spinning disk
    One and two color 

    """

    def __init__(self, dataSet, parameters=None, analysisName=None):
        super().__init__(dataSet, parameters, analysisName)

        if 'diameter' not in self.parameters:
            self.parameters['diameter'] = 120
        if 'channel_1_name' not in self.parameters:
            self.parameters['channel_1_name'] = 'DAPI' # maybe sharper to segment on
        if 'channel_2_name' not in self.parameters:
            self.parameters['channel_2_name'] = None # default no channel 2
        
        # better to supply a user trained model
        if 'model_type' not in self.parameters:
            self.parameters['model_type'] = 'cyto2' # specify cp model if not using user trained model path
        if 'path_to_user_model' not in self.parameters:
            self.parameters['path_to_user_model'] = False
            
        # save mask file
        if 'dump_segmented_masks' not in self.parameters:
            self.parameters['dump_segmented_masks'] = True
        # save the raw images
        if 'dump_segmented_images' not in self.parameters:
            self.parameters['dump_segmented_images'] = True
        # only save for certain FOVs?
        if 'dump_segmented_FOVs' not in self.parameters:
            self.parameters['dump_segmented_FOVs'] = list(range(self.fragment_count()))
        # save rgb masks
        if 'dump_rgb_masks' not in self.parameters:
            self.parameters['dump_rgb_masks'] = True
        if 'use_gpu' not in self.parameters:
            self.parameters['use_gpu'] = False

        if 'cellpose_2D_to_3D_stitching' not in self.parameters:
            self.parameters['cellpose_2D_to_3D_stitching'] = True # cellpose way of doing stitching
            # if this is true cellpose will stitch 2D planes into 3D
            # if this is false cellpose will run the model along the Z axis... I believe...

        if 'anisotropy' not in self.parameters:
            # not used for 2d-3d stitching
            # ex. 2 if z is samples half as dense as XY
            # so should be z step size / pixel size
            self.parameters['anisotropy'] = 1 
        if 'stitch_threshold' not in self.parameters:
            self.parameters['stitch_threshold'] = 0.4
            # CP model.eval documentation:
            # if stitch_threshold>0.0 and not do_3D, masks are stitched in 3D to return volume segmentation
            
        # downsample to save on memory for cellpose
            # ex downsample_factor 2 will reduce the image size in half, but keep the same number of z planes
        if 'downsample_factor' not in self.parameters:
            self.parameters['downsample_factor'] = None

    def fragment_count(self):
        return len(self.dataSet.get_fovs())

    def get_estimated_memory(self):
        # TODO - refine estimate
        return 2048

    def get_estimated_time(self):
        # TODO - refine estimate
        return 5

    def get_dependencies(self):
        return [self.parameters['warp_task'],
                self.parameters['global_align_task']]

    def get_cell_boundaries(self) -> List[spatialfeature.SpatialFeature]:
        featureDB = self.get_feature_database()
        return featureDB.read_features()

    def _read_image_stack(self, fov: int, channelIndex: int) -> np.ndarray:
        warpTask = self.dataSet.load_analysis_task(
            self.parameters['warp_task'])
        
        transformation = warpTask.get_transformation(fov, channelIndex)

        zPositions = self.dataSet.get_z_positions_segmentation(fov)

        stack = []
        for zPos in zPositions:
            rawImage = self.dataSet.get_raw_image(channelIndex, fov, zPos)
            warpedImage = transform.warp(rawImage, transformation, preserve_range=True)
            stack.append(warpedImage)

        return np.array(stack).astype(rawImage.dtype)

    def _save_tiff_images(self, fov, filename_prefix, image_stack, use_skimage = False):
        '''Save a stack of images as a tiff file.'''
        if use_skimage:
            image_name = self.dataSet._analysis_image_name(
                self, filename_prefix, fov)
            io.imsave(image_name, image_stack)
        else:
            with self.dataSet.writer_for_analysis_images(self, filename_prefix, fov) as outputTif:
                for frame in image_stack:
                        outputTif.write(frame,
                                    photometric='MINISBLACK',
                                    contiguous=True)

    ###
    # make a reader for segmented masks
    # is this the best place to do this?
    # probably should be in dataset...
    # note we need to load a zIndex not a frameIndex or a zPosition
    def _load_mask_image(self, fov, zIndex, filename_prefix = 'segmented_mask'):
        imagePath = self.dataSet._analysis_image_name(self, filename_prefix, fov)
        return self.dataSet.load_image(imagePath, zIndex, transform = False)
    ###

    def _run_analysis(self, fragmentIndex):
        
        # only import cellpose when we run the analysis
        import cellpose.models
        import cellpose.utils

        globalTask = self.dataSet.load_analysis_task(
                self.parameters['global_align_task'])

        # assume single channel first
        is_two_channel = False
        cellpose_channels = [0,0]
        if self.parameters['channel_2_name'] is not None:
            is_two_channel = True
            cellpose_channels = [1,2]

        # get channel index and read images
        channel_1_id = self.dataSet.get_data_organization().get_data_channel_index(
                self.parameters['channel_1_name'])
        seg_images_1 = self._read_image_stack(fragmentIndex, channel_1_id)

        if is_two_channel:
            channel_2_id = self.dataSet.get_data_organization().get_data_channel_index(
                self.parameters['channel_2_name'])
            seg_images_2 = self._read_image_stack(fragmentIndex, channel_2_id)

        # downsample the image to save on memory
        if self.parameters['downsample_factor'] is not None:
            factor = self.parameters['downsample_factor']
            num_frames, rows_i, cols_i = seg_images_1.shape
            rows_f = int(rows_i / factor)
            cols_f = int(cols_i / factor)
            seg_images_1 = transform.resize(seg_images_1, [num_frames,rows_f,cols_f],
                preserve_range = True).astype(seg_images_1.dtype)
            if is_two_channel:
                seg_images_2 = transform.resize(seg_images_2, [num_frames,rows_f,cols_f],
                    preserve_range = True).astype(seg_images_2.dtype)
            # scale the diameter factor too
            self.parameters['diameter'] = self.parameters['diameter']/factor

        # stack the images if necessary
        if is_two_channel:
            seg_images = np.stack([seg_images_1, seg_images_2], axis = 3) # this should be a [z,x,y,c] stack
        else:
            seg_images = seg_images_1

        # get ready for cellpose stuff
        # select the model    
        # if path_to_user_model exist, override and use user model
        if self.parameters['path_to_user_model']:
            model = cellpose.models.CellposeModel(
                            gpu = self.parameters['use_gpu'],
                            pretrained_model=self.parameters['path_to_user_model'])
        else:
            model = cellpose.models.Cellpose(gpu=self.parameters['use_gpu'],
                                             model_type=self.parameters['model_type'])

        # evaluate the model using one of two ways, 3d vs 2d stitching
        # 2d stitching seems smoother imo
        if self.parameters['cellpose_2D_to_3D_stitching']:
            # 2d-3d stitching method
            cellpose_output = model.eval(seg_images, 
                                            diameter = self.parameters['diameter'], 
                                            do_3D = False,
                                            channels = cellpose_channels,
                                            stitch_threshold=self.parameters['stitch_threshold']
                                            )
        else:
            # 3d anisotropy method
            cellpose_output = model.eval(seg_images, 
                                            diameter = self.parameters['diameter'], 
                                            do_3D = True,
                                            channels = cellpose_channels,
                                            anisotropy = self.parameters['anisotropy']
                                            )
                                            
        # only take the mask output of cellpose
        # do it this way since sometimes cellpose responds with 3 or 4 outputs... weird...
        masks = cellpose_output[0]
        
        # recall that the segmentation channel may have more z positions
        # only take those zpositions
        zPos = np.array(self.dataSet.get_z_positions(fragmentIndex))
        zPos_segment = np.array(self.dataSet.get_z_positions_segmentation(fragmentIndex))
        sel = np.isin(zPos_segment, zPos)
        if sel.sum() != len(zPos):
            warnings.warn(
                ('Segmentation z positions for fov {0} do not fully cover '
                 "this fov's regular z positions (expected {1} matches, "
                 'found {2}); feature z-coordinates for this fov are '
                 "derived from the segmentation channel's own retained z "
                 'positions instead.')
                .format(fragmentIndex, len(zPos), sel.sum()))
        # use the actually-retained z-values (not the unfiltered zPos) as the
        # z-coordinate for each retained mask plane -- these are guaranteed to
        # match masks/seg_images_1's length and order after the sel mask,
        # unlike zPos which only coincides with them when every zPos entry is
        # present in zPos_segment
        zPosRetained = zPos_segment[sel]
        masks = masks[sel]

        seg_images_1 = seg_images_1[sel]

        # upsample the images if they were downsampled
        if self.parameters['downsample_factor'] is not None:
            masks = transform.resize(masks, [len(masks),rows_i,cols_i],
                order = 0,
                preserve_range = True).astype(masks.dtype)

            seg_images_1 = transform.resize(seg_images_1, [len(masks),rows_i,cols_i],
                order = 1,
                preserve_range = True).astype(seg_images_1.dtype)
            if is_two_channel:
                seg_images_2 = seg_images_2[sel]
                seg_images_2 = transform.resize(seg_images_2, [len(masks),rows_i,cols_i],
                    order = 1,
                    preserve_range = True).astype(seg_images_2.dtype)

        # saving images
        if self.parameters['dump_segmented_masks'] and fragmentIndex in self.parameters['dump_segmented_FOVs']:
            self._save_tiff_images(fragmentIndex, 'segmented_mask_', masks)
        
        if self.parameters['dump_segmented_images'] and fragmentIndex in self.parameters['dump_segmented_FOVs']:
            self._save_tiff_images(fragmentIndex, 'segmented_images_1_', seg_images_1)
            if is_two_channel:
                self._save_tiff_images(fragmentIndex, 'segmented_images_2_', seg_images_2)
        
        if self.parameters['dump_rgb_masks'] and fragmentIndex in self.parameters['dump_segmented_FOVs']:
            rgb = color.label2rgb(masks)
            self._save_tiff_images(fragmentIndex, 'segmented_mask_rgb_', util.img_as_ubyte(rgb), use_skimage = True)

        # extract the features
        mask_values = np.unique(masks)[1:] # ignore the zero mask value

        featureList = [spatialfeature.SpatialFeature.feature_from_label_matrix(
                        (masks == val),
                        fragmentIndex,
                        globalTask.fov_to_global_transform(fragmentIndex),
                        zPosRetained) for val in mask_values]

        featureDB = self.get_feature_database()
        featureDB.write_features(featureList, fragmentIndex)

class CellPoseSegmentSAM(FeatureSavingAnalysisTask):

    """
    An analysis task that determines the boundaries of features in the
    image data in each field of view using cellpose (https://github.com/
    MouseLand/cellpose).

    Cellpose4 or CellposeSAM
    need up updated to cellpose>4.0
    also make sure tensorflow with cuda is enabled
    """

    def __init__(self, dataSet, parameters=None, analysisName=None):
        super().__init__(dataSet, parameters, analysisName)

        # expected cell diameter in full-resolution pixels (scaled by
        # downsample_factor before it reaches cellpose). None lets
        # cellpose-SAM segment at the image's own scale.
        if 'diameter' not in self.parameters:
            self.parameters['diameter'] = None
        if 'channel_1_name' not in self.parameters:
            self.parameters['channel_1_name'] = 'DAPI' # maybe sharper to segment on
        if 'channel_2_name' not in self.parameters:
            self.parameters['channel_2_name'] = None # default no channel 2
        
        if 'path_to_user_model' not in self.parameters:
            self.parameters['path_to_user_model'] = False
            
        # save the raw images
        if 'dump_segmented_images' not in self.parameters:
            self.parameters['dump_segmented_images'] = False

        # we really need this for CP4...
        if 'use_gpu' not in self.parameters:
            self.parameters['use_gpu'] = True

        # use CP name
        if 'do_3D' not in self.parameters:
            self.parameters['do_3D'] = True

        if 'anisotropy' not in self.parameters:
            # only used with do_3D. z step / xy pixel size of the volume
            # cellpose sees, ex. 2 if z is sampled half as dense as XY.
            # 'auto' computes it per fov from the segmentation z positions,
            # the microns per pixel and downsample_factor (see
            # _get_anisotropy); a number overrides that. None is accepted
            # as 'auto' for older configs but, unlike cellpose's own None,
            # does not mean 1.
            self.parameters['anisotropy'] = 'auto'
        self._anisotropy_override()  # fail on a bad value when built
        if self.parameters['anisotropy'] is None:
            warnings.warn(
                'CellPoseSegmentSAM anisotropy null is read as auto (computed '
                'per fov); write auto or a number instead.')

        if 'stitch_threshold' not in self.parameters:
            self.parameters['stitch_threshold'] = 0.25 # only for 2d stitching

        # downsample to save on memory for cellpose
        # this may be critical for CP4 where the network time is very slow
        # recommended to keep at least 4
        # ex downsample_factor 4 divides the rows and the columns by 4 each
        # (1/16 of the pixels), but keeps the same number of z planes
        if 'downsample_factor' not in self.parameters:
            self.parameters['downsample_factor'] = 4

        # some other CP params
        if 'flow3D_smooth' not in self.parameters:
            self.parameters['flow3D_smooth'] = 0
        if 'min_size' not in self.parameters:
            self.parameters['min_size'] = 0
        if 'flow_threshold' not in self.parameters:
            self.parameters['flow_threshold'] = 0.4
        if 'cellprob_threshold' not in self.parameters:
            self.parameters['cellprob_threshold'] = 0.0
        if 'tile_norm_blocksize' not in self.parameters:
            self.parameters['tile_norm_blocksize'] = 0

        # this is in case sometimes the masks come out a bit patchy
        if 'expand_mask' not in self.parameters:
            self.parameters['expand_mask'] = 0

        # overwrite old masks, by default we will rewrite, but setting false could save time if segmentation is long...
        if 'use_old_segmentation' not in self.parameters:
            self.parameters['use_old_segmentation'] = False

        # number of worker processes used to extract per-cell spatial
        # features after segmentation (the slow, serial step for FOVs with
        # many cells). 1 keeps the original serial behavior; only raise
        # this if the cluster resource allocation for this rule also
        # requests that many CPUs, otherwise the extra processes just
        # compete for the single allocated core.
        if 'feature_extraction_processes' not in self.parameters:
            self.parameters['feature_extraction_processes'] = 1

        # name of a CellPoseEvalSAM task that already ran cellpose on a
        # GPU. When set, this task only post-processes its masks
        # (expand, z selection, upsampling, mask tiff, features) and
        # needs no GPU. None runs cellpose here, as before.
        if 'eval_task' not in self.parameters:
            self.parameters['eval_task'] = None

        # with use_ffc, each raw frame is flat-field corrected,
        # (raw - dark) / field, with the ffc_task's (a CreateFfc) field
        # for that channel, before the warp, and the stack stays float32
        if 'use_ffc' not in self.parameters:
            self.parameters['use_ffc'] = False
        if self.parameters['use_ffc'] and 'ffc_task' not in self.parameters:
            raise analysistask.InvalidParameterException(
                'use_ffc is set for %s but ffc_task is not'
                % self.analysisName)

    def fragment_count(self):
        return len(self.dataSet.get_fovs())

    #: Both estimates are calibrated against stage-by-stage benchmarks of
    #: this task on BC553 disk FOVs (2304x2304 frames, downsample_factor
    #: 4, 3-100 segmentation planes, 2D and 3D, A100 MIG 3g.20gb) plus
    #: two completed BC555_sample_05 runs (epi: 25 planes of 2048x2048,
    #: max 3679 MB; disk: 100 planes of 2304x2304, max 9741 MB). GPU
    #: memory is flat (about 2.6 GB reserved) whatever the stack size,
    #: since the cellpose tile batch sets it, so neither estimate covers
    #: the GPU.
    providesMemoryEstimate = True
    providesTimeEstimate = True

    def _segmentation_frame_count(self):
        channelCount = 2 if self.parameters['channel_2_name'] else 1
        return channelCount * len(self.dataSet.get_z_positions_segmentation())

    def get_estimated_memory(self):
        # Peak host memory is the larger of two stages.
        # - Loading: _read_image_stack keeps every warped frame as full
        #   resolution float64 before the uint16 copy, measured as
        #   590 MB + 16.8 bytes per full-resolution pixel per plane
        #   (9.5 GB at 100 planes). downsample_factor does not reduce it.
        # - Everything after (cellpose model, eval, upsampling, features):
        #   measured flat at 2.4-3.7 GB for 3-20 planes, and 3.7 GB in the
        #   25-plane epi run. From about 40 planes on, loading dominates.
        loadMb = resourceestimate.estimate_stack_memory_mb(
            self.dataSet, frameCount=self._segmentation_frame_count(),
            kTask=8.4, baselineMb=590)
        if self.parameters['eval_task'] is not None:
            # post-processing only: no model. LT066 fovs 0-49 (101
            # planes, 2026-10-14) peaked at 3.3 GiB, well under the
            # loading term, which is kept as a generous CPU request.
            return loadMb
        return max(loadMb, 3700)

    def get_estimated_time(self):
        if self.parameters['eval_task'] is not None:
            # post-processing only. Pilot on an H200 (2026-10-14):
            # upsample 5 s, mask 10 s, features 9-23 s per 100-plane fov.
            return 5 + 0.1 * self._segmentation_frame_count()
        # Seconds per stage, measured on the BC553 disk benchmark:
        # - 45 s fixed: imports and model load (40 s on first use on a
        #   node, 5 s after).
        # - 0.4 s per plane: load and warp, downsample, stitch3D,
        #   expand_labels, upsample.
        # - eval: 1.5 + 0.34 s per plane in 2D, 103 + 0.35 s per plane in
        #   3D (without anisotropy).
        # - features: 0.025 s per plane for find_objects, plus 0.03 s per
        #   cell. The cell count is not known ahead of the run; 2000
        #   covers the 790-1718 cells seen per 206 um disk FOV.
        # Doubled for the stages that were not benchmarked (writing the
        # mask tiff and the feature database).
        frameCount = self._segmentation_frame_count()
        if self.parameters['do_3D']:
            evalSeconds = 103 + 0.35 * frameCount
        else:
            evalSeconds = 1.5 + 0.34 * frameCount
        seconds = 45 + 0.4 * frameCount + evalSeconds \
            + 0.025 * frameCount + 0.03 * 2000
        # Floored so the request is 1 h (41.6 x 1.2 + 10 -> 60 min).
        # Every timeout burns a GPU for the whole limit, the largest
        # cost of the pipeline, while a longer limit costs nothing. The
        # formula alone requested 22 min; BC553 disk reached 20.2 min.
        return max(2 * seconds / 60, 41.6)

    def get_dependencies(self):
        dependencies = [self.parameters['warp_task'],
                        self.parameters['global_align_task']]
        if self.parameters['eval_task'] is not None:
            dependencies.append(self.parameters['eval_task'])
        if self.parameters['use_ffc']:
            dependencies.append(self.parameters['ffc_task'])
        return dependencies

    def get_cell_boundaries(self) -> List[spatialfeature.SpatialFeature]:
        featureDB = self.get_feature_database()
        return featureDB.read_features()

    def _ffc_inputs(self, channelIndex):
        """The (field, dark) of channelIndex's color, loaded once per
        channel."""
        if not hasattr(self, '_ffcCache'):
            self._ffcCache = {}
            self._ffcTask = self.dataSet.load_analysis_task(
                self.parameters['ffc_task'])
        if channelIndex not in self._ffcCache:
            self._ffcCache[channelIndex] = (
                self._ffcTask.get_ffc_field_for_channel(channelIndex),
                self._ffcTask.get_dark_frame())
        return self._ffcCache[channelIndex]

    def _read_image_stack(self, fov: int, channelIndex: int) -> np.ndarray:
        warpTask = self.dataSet.load_analysis_task(
            self.parameters['warp_task'])

        transformation = warpTask.get_transformation(fov, channelIndex)

        # here we get more z positions
        zPositions = self.dataSet.get_z_positions_segmentation(fov)

        stack = [self.read_image_plane(fov, channelIndex, zPos,
                                       transformation)
                 for zPos in zPositions]
        return np.array(stack)

    def read_image_plane(self, fov: int, channelIndex: int, zPos: float,
                         transformation=None) -> np.ndarray:
        """One plane as cellpose sees it (before downsampling): flat-field
        corrected if use_ffc, then warped onto the reference round."""
        if transformation is None:
            transformation = self.dataSet.load_analysis_task(
                self.parameters['warp_task']).get_transformation(
                    fov, channelIndex)
        rawImage = self.dataSet.get_raw_image(channelIndex, fov, zPos)
        outputDtype = rawImage.dtype
        if self.parameters['use_ffc']:
            # the field is in camera pixels, so correct before the
            # warp. float32 output: corrected corners can pass the
            # raw range.
            rawImage = CreateFfc.apply_ffc(
                rawImage, *self._ffc_inputs(channelIndex))
            outputDtype = np.float32
        warpedImage = transform.warp(rawImage, transformation,
                                     preserve_range=True)
        return warpedImage.astype(outputDtype)

    def _anisotropy_override(self):
        """The anisotropy parameter as a float, or None when it is 'auto'
        (any case) or None and should be computed per fov.
        """
        anisotropy = self.parameters['anisotropy']
        if anisotropy is None or (isinstance(anisotropy, str)
                                  and anisotropy.lower() == 'auto'):
            return None
        if isinstance(anisotropy, str):
            raise ValueError(
                "CellPoseSegmentSAM anisotropy must be 'auto' or a number, "
                "not {0!r}".format(anisotropy))
        return float(anisotropy)

    def _get_anisotropy(self, fov: int) -> float:
        """The z step divided by the xy pixel size of the (downsampled)
        volume cellpose sees for this fov, or the anisotropy parameter
        when one is set.
        """
        override = self._anisotropy_override()
        if override is not None:
            return override

        zPositions = np.unique(self.dataSet.get_z_positions_segmentation(fov))
        if len(zPositions) < 2:
            return 1.0
        zSteps = np.diff(zPositions)
        zStep = float(np.median(zSteps))
        if not np.allclose(zSteps, zStep):
            warnings.warn(
                'Segmentation z steps for fov {0} are not uniform ({1}); '
                'using the median step {2} um for the anisotropy.'
                .format(fov, zSteps, zStep))
        pixelSize = self.dataSet.get_microns_per_pixel() \
            * (self.parameters['downsample_factor'] or 1)
        return zStep / pixelSize

    def _save_tiff_images(self, fov, filename_prefix, image_stack, use_skimage = False):
        '''Save a stack of images as a tiff file.'''
        if use_skimage:
            image_name = self.dataSet._analysis_image_name(
                self, filename_prefix, fov)
            io.imsave(image_name, image_stack)
        else:
            with self.dataSet.writer_for_analysis_images(self, filename_prefix, fov) as outputTif:
                for frame in image_stack:
                        outputTif.write(frame,
                                    photometric='MINISBLACK',
                                    contiguous=True)

    ###
    # make a reader for segmented masks
    # is this the best place to do this?
    # probably should be in dataset...
    # note we need to load a zIndex not a frameIndex or a zPosition
    def _load_mask_image(self, fov, zIndex = None, filename_prefix = 'segmented_mask_'):
        imagePath = self.dataSet._analysis_image_name(self, filename_prefix, fov)
        return self.dataSet.load_image(imagePath, zIndex, transform = False)
    
        # it might be better to use the function 
        # dataset.get_analysis_image
    
    # could probably do this with recursion...
    def _load_mask_stack(self, fov, filename_prefix = 'segmented_mask_'):
            num_z = len(self.dataSet.get_z_positions(fov))
            masks = [self._load_mask_image(fov, zIndex, filename_prefix = 'segmented_mask_') for zIndex in range(num_z)]
            return np.array(masks)

    def _read_eval_input(self, fov: int) -> Dict:
        """Read and downsample this fov's segmentation stack(s) into the
        array cellpose evaluates. Also keeps the full-resolution stacks
        (for dump_segmented_images) and their xy size (for upsampling the
        masks back)."""
        channel_1_id = self.dataSet.get_data_organization()\
            .get_data_channel_index(self.parameters['channel_1_name'])
        seg_images_1 = self._read_image_stack(fov, channel_1_id)
        seg_images_2 = None
        if self.parameters['channel_2_name'] is not None:
            channel_2_id = self.dataSet.get_data_organization()\
                .get_data_channel_index(self.parameters['channel_2_name'])
            seg_images_2 = self._read_image_stack(fov, channel_2_id)

        num_frames, rows_i, cols_i = seg_images_1.shape
        seg_1, seg_2 = seg_images_1, seg_images_2
        # downsample the image to save on memory
        if self.parameters['downsample_factor'] is not None:
            factor = self.parameters['downsample_factor']
            rows_f = int(rows_i / factor)
            cols_f = int(cols_i / factor)
            seg_1 = transform.resize(seg_images_1, [num_frames, rows_f, cols_f],
                preserve_range = True).astype(seg_images_1.dtype)
            if seg_images_2 is not None:
                seg_2 = transform.resize(seg_images_2, [num_frames, rows_f, cols_f],
                    preserve_range = True).astype(seg_images_2.dtype)

        # stack the images if necessary
        if seg_2 is not None:
            seg_images = np.stack([seg_1, seg_2], axis = 3) # this should be a [z,x,y,c] stack
        else:
            seg_images = seg_1
        return dict(seg_images=seg_images, seg_images_1=seg_images_1,
                    seg_images_2=seg_images_2, rows=rows_i, cols=cols_i)

    def _build_model(self):
        # only import cellpose when we really need it since it is slow
        import cellpose.models
        import torch
        # without a usable GPU cellpose quietly runs on the CPU, many times
        # slower while still holding the GPU; fail so the job is rerun
        if self.parameters['use_gpu'] and not torch.cuda.is_available():
            raise RuntimeError('use_gpu is set but torch sees no CUDA GPU')
        # if path_to_user_model exist, override and use user model - must be trained in cellpose
        if self.parameters['path_to_user_model']:
            return cellpose.models.CellposeModel(gpu = self.parameters['use_gpu'],
                                                pretrained_model=self.parameters['path_to_user_model'])
        return cellpose.models.CellposeModel(gpu=self.parameters['use_gpu'])

    def _eval_masks(self, model, seg_images: np.ndarray, fov: int) -> np.ndarray:
        """Run cellpose on the downsampled stack and return its masks, at
        the downsampled resolution and with every segmentation plane."""
        import cellpose.utils
        is_two_channel = seg_images.ndim == 4
        # there could be an issue here if we have a two channel image but a single z stack... watch out...
        # axes for cellpose
        channel_axis = 3 if seg_images.ndim == 4 else None

        diameter = self.parameters['diameter']
        if diameter is not None and self.parameters['downsample_factor'] is not None:
            diameter = diameter / self.parameters['downsample_factor']

        if self.parameters['do_3D']:
            anisotropy = self._get_anisotropy(fov)
            print(f'cellpose do_3D with anisotropy {anisotropy:.3f}')
            cellpose_output = model.eval(seg_images,
                                            do_3D = True,
                                            z_axis = 0,
                                            channel_axis = channel_axis,
                                            anisotropy = anisotropy,
                                            diameter = diameter,
                                            flow3D_smooth = self.parameters['flow3D_smooth'],
                                            flow_threshold = self.parameters['flow_threshold'], 
                                            cellprob_threshold = self.parameters['cellprob_threshold'],
                                            min_size = self.parameters['min_size'],
                                            normalize={"tile_norm_blocksize": self.parameters['tile_norm_blocksize']})
            return cellpose_output[0]

        # 2D mode is a little different from CP1-3 from what I can tell
        masks_shape = np.array(seg_images.shape)
        if is_two_channel:
            masks_shape = masks_shape[:-1]

        masks_raw = np.zeros(masks_shape, dtype = np.uint16)
        # have to run this plane by plane
        for i,im in enumerate(seg_images):
            cellpose_output = model.eval(im,
                                            do_3D = False,
                                            diameter = diameter,
                                            flow_threshold = self.parameters['flow_threshold'], 
                                            cellprob_threshold = self.parameters['cellprob_threshold'],
                                            min_size = self.parameters['min_size'],
                                            normalize={"tile_norm_blocksize": self.parameters['tile_norm_blocksize']})
            masks_raw[i] = cellpose_output[0]
        return cellpose.utils.stitch3D(masks_raw, stitch_threshold=self.parameters['stitch_threshold'])

    def _finish_masks(self, masks: np.ndarray, fov: int, rows_i: int,
                      cols_i: int):
        """Expand, keep this fov's regular z planes and upsample cellpose's
        masks to full resolution. Returns the masks, the kept z positions
        and the boolean plane selection."""
        # this will cause masks to grow with the hope that they are a little smoother...
        if self.parameters['expand_mask'] > 0:
            for i in range(len(masks)):
                masks[i] = segmentation.expand_labels(masks[i], int(self.parameters['expand_mask']))

        # recall that the segmentation channel may have more z positions
        # only take those zpositions
        zPos = np.array(self.dataSet.get_z_positions(fov))
        zPos_segment = np.array(self.dataSet.get_z_positions_segmentation(fov))
        sel = np.isin(zPos_segment, zPos)
        if sel.sum() != len(zPos):
            warnings.warn(
                ('Segmentation z positions for fov {0} do not fully '
                 "cover this fov's regular z positions (expected {1} "
                 'matches, found {2}); feature z-coordinates for this '
                 "fov are derived from the segmentation channel's own "
                 'retained z positions instead.')
                .format(fov, len(zPos), sel.sum()))
        # use the actually-retained z-values (not the unfiltered zPos) --
        # guaranteed to match masks/seg_images's length and order after
        # the sel mask, unlike zPos which only coincides with them when
        # every zPos entry is present in zPos_segment
        zPosRetained = zPos_segment[sel]
        masks = masks[sel]

        # upsample the images if they were downsampled
        if self.parameters['downsample_factor'] is not None:
            masks = transform.resize(masks, [len(masks),rows_i,cols_i],
                order = 0,
                preserve_range = True).astype(masks.dtype)
        return masks, zPosRetained, sel

    def _run_analysis(self, fragmentIndex):

        globalTask = self.dataSet.load_analysis_task(
                self.parameters['global_align_task'])

        # check if the mask is already generated - this may be caused by GPU time limit and spatialfeature bottleneck
        imagePath = self.dataSet._analysis_image_name(self, 'segmented_mask_', fragmentIndex)
        print(f'looking for image at {imagePath}')
        if os.path.exists(imagePath) and self.parameters['use_old_segmentation']:
            print(f'reading saved mask file at {imagePath}')
            masks = self._load_mask_stack(fragmentIndex)
            print(f'loaded saved mask with dimensions {masks.shape} and dtype {masks.dtype}')
            print('skipping resegmenting!')

        # else run the full analysis
        else:
            evalInput = None
            if self.parameters['eval_task'] is not None:
                # cellpose already ran in the eval task, on a GPU
                evalTask = self.dataSet.load_analysis_task(
                    self.parameters['eval_task'])
                masks, rows_i, cols_i = evalTask.load_eval_masks(
                    fragmentIndex)
                if self.parameters['dump_segmented_images']:
                    evalInput = self._read_eval_input(fragmentIndex)
            else:
                print(f'starting cellposeSAM')
                evalInput = self._read_eval_input(fragmentIndex)
                rows_i, cols_i = evalInput['rows'], evalInput['cols']
                masks = self._eval_masks(self._build_model(),
                                         evalInput['seg_images'],
                                         fragmentIndex)

            masks, zPosRetained, sel = self._finish_masks(
                masks, fragmentIndex, rows_i, cols_i)

            self._save_tiff_images(fragmentIndex, 'segmented_mask_', masks)
            
            if self.parameters['dump_segmented_images']:

                seg_images_1 = evalInput['seg_images_1'][sel]
                seg_images_1 = transform.resize(seg_images_1, [len(masks),rows_i,cols_i],
                    order = 1,
                    preserve_range = True).astype(seg_images_1.dtype)
                seg_images_2 = evalInput['seg_images_2']
                if seg_images_2 is not None:
                    seg_images_2 = seg_images_2[sel]
                    seg_images_2 = transform.resize(seg_images_2, [len(masks),rows_i,cols_i],
                        order = 1,
                        preserve_range = True).astype(seg_images_2.dtype)
                    
                self._save_tiff_images(fragmentIndex, 'segmented_images_1_', seg_images_1)
                if seg_images_2 is not None:
                    self._save_tiff_images(fragmentIndex, 'segmented_images_2_', seg_images_2)

        # finish if/else and do the spatial feature part...
        # extract the features

        print('generating features')
        print(f'mask image shape: {masks.shape}')
        
        mask_values = np.unique(masks)[1:] # ignore the zero mask value

        # just in case we got here without loading z positions (the
        # use_old_segmentation branch above loads masks straight from disk
        # and never computes zPosRetained) -- _load_mask_stack sizes its
        # stack from this same fov-scoped regular z count, so it's the
        # correct z-coordinate source for a previously-saved mask stack too
        if 'zPosRetained' not in locals():
            zPosRetained = np.array(self.dataSet.get_z_positions(fragmentIndex))

        t0 = time.time()
        featureList = spatialfeature.SpatialFeature.features_from_label_matrix_stack(
                    masks,
                    mask_values,
                    fragmentIndex,
                    globalTask.fov_to_global_transform(fragmentIndex),
                    zPosRetained,
                    processes=self.parameters['feature_extraction_processes'])
        t1 = time.time()
        print(f'generated features for {len(mask_values)} masks in time {t1-t0}s')

        """
        [spatialfeature.SpatialFeature.feature_from_label_matrix(
                        (masks == val),
                        fragmentIndex,
                        globalTask.fov_to_global_transform(fragmentIndex),
                        zPos) for val in mask_values]
        """

        featureDB = self.get_feature_database()
        featureDB.write_features(featureList, fragmentIndex)


class CellPoseEvalSAM(CellPoseSegmentSAM):
    """Run only cellpose for CellPoseSegmentSAM, on a GPU, for a batch of
    fovs per job.

    Each fragment is a batch of `fovs_per_job` fovs. The model is loaded
    once per batch, and the next fov's stack is read and downsampled in a
    second thread while the GPU evaluates the current one, so the GPU is
    held for about the evaluation time alone. Each fov's masks (at the
    downsampled resolution) are saved as soon as they are done, and a
    rerun of the batch (after a TIMEOUT or a preemption) skips the fovs
    already saved.

    A CellPoseSegmentSAM task with `eval_task` set to this task's name
    then does the rest on a CPU. Both tasks take the same cellpose
    parameters; the eval task's are the ones used.
    """

    def __init__(self, dataSet, parameters=None, analysisName=None):
        super().__init__(dataSet, parameters, analysisName)
        if 'fovs_per_job' not in self.parameters:
            self.parameters['fovs_per_job'] = 50
        if self.parameters['eval_task'] is not None:
            raise analysistask.InvalidParameterException(
                'CellPoseEvalSAM runs cellpose itself; eval_task must be '
                'unset.')

    def _batch_fovs(self, fragmentIndex: int) -> List[int]:
        fovs = sorted(self.dataSet.get_fovs())
        size = self.parameters['fovs_per_job']
        return fovs[fragmentIndex * size:(fragmentIndex + 1) * size]

    def fragment_count(self):
        return int(np.ceil(len(self.dataSet.get_fovs())
                           / self.parameters['fovs_per_job']))

    def get_dependencies(self):
        dependencies = [self.parameters['warp_task'],
                        self.parameters['global_align_task']]
        if self.parameters['use_ffc']:
            dependencies.append(self.parameters['ffc_task'])
        return dependencies

    def get_estimated_memory(self):
        # the next fov's full-resolution stack is loaded while the model
        # evaluates the current one, so both are held at once. LT066
        # batch of 50 (101 planes, 2026-10-14) peaked at 14,535 MiB,
        # the loading term plus 4,938.
        loadMb = resourceestimate.estimate_stack_memory_mb(
            self.dataSet, frameCount=self._segmentation_frame_count(),
            kTask=8.4, baselineMb=590)
        return loadMb + 5000

    def get_estimated_time(self):
        # On an H200 (pilot, 2026-10-14) eval took 28-43 s per fov and
        # reading the next fov overlaps it; 10 + 0.4 s per plane, doubled
        # for slower cards. A batch that still times out resumes from
        # the first unsaved fov on its retry.
        perFovSeconds = 2 * (10 + 0.4 * self._segmentation_frame_count())
        return 2 + self.parameters['fovs_per_job'] * perFovSeconds / 60

    def _mask_path(self, fov: int) -> str:
        return os.path.join(
            self.dataSet.get_analysis_subdirectory(self, 'masks'),
            'mask_%d.npz' % fov)

    def load_eval_masks(self, fov: int):
        """This fov's cellpose masks at the downsampled resolution, with
        every segmentation plane, and the full-resolution rows and
        columns to upsample them to."""
        with np.load(self._mask_path(fov)) as saved:
            return saved['masks'], int(saved['rows']), int(saved['cols'])

    def _save_eval_masks(self, fov: int, masks: np.ndarray, rows: int,
                         cols: int) -> None:
        # written to a temporary name and renamed, so a job killed while
        # saving never leaves a file that a rerun would take as done
        path = self._mask_path(fov)
        tmp = path + '.tmp.npz'
        np.savez_compressed(tmp, masks=masks, rows=rows, cols=cols)
        os.replace(tmp, path)

    def _run_analysis(self, fragmentIndex):
        from concurrent.futures import ThreadPoolExecutor
        todo = [fov for fov in self._batch_fovs(fragmentIndex)
                if not os.path.exists(self._mask_path(fov))]
        print('cellpose eval: %d fovs left in batch %d'
              % (len(todo), fragmentIndex))
        if not todo:
            return
        model = self._build_model()
        with ThreadPoolExecutor(max_workers=1) as reader:
            nextInput = reader.submit(self._read_eval_input, todo[0])
            for i, fov in enumerate(todo):
                evalInput = nextInput.result()
                if i + 1 < len(todo):
                    nextInput = reader.submit(self._read_eval_input,
                                              todo[i + 1])
                t0 = time.time()
                masks = self._eval_masks(model, evalInput['seg_images'], fov)
                self._save_eval_masks(fov, masks, evalInput['rows'],
                                      evalInput['cols'])
                print('fov %d: eval and save %.1f s'
                      % (fov, time.time() - t0))
                del evalInput


class CleanCellBoundaries(analysistask.ParallelAnalysisTask):
    """
    Builds, for each fov, the graph of its cells and the cells they overlap
    in the same or neighbouring fovs (`spatialfeature.construct_overlap_graph`).
    Two cells are linked only when they share at least overlap_threshold of
    the smaller cell's volume, after correcting the z offset between the
    two fovs. Each fov also saves the z offset it measured to each
    neighbour, which CombineCleanedBoundaries turns into per-fov offsets.

    Parameters (defaults from LT066, 33 fovs around fov 1078):
        overlap_threshold (0.5): overlap / smaller cell volume. Cross-fov
            pairs peak near 0 (slivers where outlines touch) and near 0.9
            (the same cell seen twice), with the trough at 0.5.
        max_z_shift_planes (4): the largest seam z offset searched, in
            planes. LT066 fovs disagree by 3 planes (1.57 um) across x
            seams and 1 plane across y seams.
        min_seam_pairs (10): the fewest duplicates needed to measure a
            seam's z offset; below that the seam is not shifted.
        adaptive_z_window (False): widen a seam's z search past
            max_z_shift_planes while its best shift is on the window edge.
            The in-frame focal-plane tilt makes diagonal LT066 seams need
            5-6 planes.
    """
    def __init__(self, dataSet, parameters=None, analysisName=None):
        super().__init__(dataSet, parameters, analysisName)

        if 'overlap_threshold' not in self.parameters:
            self.parameters['overlap_threshold'] = 0.5
        if 'max_z_shift_planes' not in self.parameters:
            self.parameters['max_z_shift_planes'] = 4
        if 'min_seam_pairs' not in self.parameters:
            self.parameters['min_seam_pairs'] = 10
        if 'adaptive_z_window' not in self.parameters:
            self.parameters['adaptive_z_window'] = False

        self.segmentTask = self.dataSet.load_analysis_task(
            self.parameters['segment_task'])
        self.alignTask = self.dataSet.load_analysis_task(
            self.parameters['global_align_task'])

    def fragment_count(self):
        return len(self.dataSet.get_fovs())

    #: Fit to sacct (merlin.util.resourceestimate) on LT066, BC553 disk/
    #: epi and BC555 epi. Each FOV's cells and its neighbours' are held
    #: with their boundaries at every z, so both grow with z count:
    #: 8.0 GB and 90 min on LT066 (101 z) against 1.1-1.3 GB and 5-8 min
    #: at 25 z. BC553 disk (100 z) used 2.9 GB, so cell density matters
    #: too; it isn't known ahead of a run. Only BC553 epi ran the
    #: overlap-removal rewrite of 2026-10-05, and used no more than
    #: before it (1.28 vs 1.34 GB), so the older jobs are used as well.
    providesMemoryEstimate = True
    providesTimeEstimate = True

    def get_estimated_memory(self):
        return 230 + 63 * len(self.dataSet.get_z_positions())

    def get_estimated_time(self):
        return 0.7 * len(self.dataSet.get_z_positions())

    def get_dependencies(self):
        return [self.parameters['segment_task'],
                self.parameters['global_align_task']]

    def return_exported_data(self, fragmentIndex) -> nx.Graph:
        return self.dataSet.load_graph_from_pickle(
            'cleaned_cells', self, fragmentIndex)

    def get_seam_offsets(self, fragmentIndex) -> pandas.DataFrame:
        """The z offsets this fov measured to its neighbours (see
        `spatialfeature.construct_overlap_graph`)."""
        return self.dataSet.load_dataframe_from_csv(
            'seam_z_offsets', self, resultIndex=fragmentIndex)

    def _z_step(self) -> float:
        zPositions = np.unique(self.dataSet.get_z_positions())
        return float(np.median(np.diff(zPositions))) \
            if len(zPositions) > 1 else 1.0

    def _run_analysis(self, fragmentIndex) -> None:
        allFOVs = np.array(self.dataSet.get_fovs())
        fovBoxes = self.alignTask.get_fov_boxes()
        fovIntersections = sorted([i for i, x in enumerate(fovBoxes) if
                                   fovBoxes[fragmentIndex].intersects(x)])
        intersectingFOVs = list(allFOVs[np.array(fovIntersections)])

        featureDB = self.segmentTask.get_feature_database()
        cellsByFOV = {fov: spatialfeature.simple_clean_cells(
            featureDB.read_features(fov)) for fov in intersectingFOVs}
        fovExtents = {fov: fovBoxes[i].bounds
                      for i, fov in zip(fovIntersections, intersectingFOVs)}

        graph, seams = spatialfeature.construct_overlap_graph(
            fragmentIndex, cellsByFOV, fovExtents, self._z_step(),
            overlapThreshold=self.parameters['overlap_threshold'],
            maxZShift=self.parameters['max_z_shift_planes'],
            minSeamPairs=self.parameters['min_seam_pairs'],
            adaptiveZWindow=self.parameters['adaptive_z_window'])

        self.dataSet.save_dataframe_to_csv(
            seams, 'seam_z_offsets', self, resultIndex=fragmentIndex,
            index=False)
        self.dataSet.save_graph_as_pickle(
            graph, 'cleaned_cells', self, fragmentIndex)


class CombineCleanedBoundaries(analysistask.AnalysisTask):
    """
    Joins the per-fov overlap graphs of CleanCellBoundaries and keeps one
    cell wherever cells overlap, preferring the cell farthest from its own
    image edge (`spatialfeature.remove_overlapping_cells`).

    Also solves the per-fov z offsets from the seam offsets
    (`spatialfeature.solve_fov_z_offsets`, unmeasured seams filled from a
    plane fitted to the measured ones) and saves them as
    fov_z_offsets.csv: local z + z_offset_um makes neighbouring fovs agree
    at their seams. The focal plane is tilted against the tissue inside
    each frame, so every seam adds about the same offset and the offsets
    ramp across the section; the common z is therefore consistent at seams
    but is not tissue depth.

    The tilt itself is fitted from the measured seams
    (`spatialfeature.fit_focal_tilt`) and saved as focal_tilt.csv.
    get_tissue_depth uses it to turn a point's local z into a depth that is
    comparable across fovs and across the frame.
    """
    def __init__(self, dataSet, parameters=None, analysisName=None):
        super().__init__(dataSet, parameters, analysisName)

        self.cleaningTask = self.dataSet.load_analysis_task(
            self.parameters['cleaning_task'])

    def get_estimated_memory(self):
        # TODO - refine estimate
        return 2048

    def get_estimated_time(self):
        # TODO - refine estimate
        return 5

    def get_dependencies(self):
        return [self.parameters['cleaning_task']]

    def return_exported_data(self):
        kwargs = {'index_col': 0}
        return self.dataSet.load_dataframe_from_csv(
            'all_cleaned_cells', analysisTask=self.analysisName, **kwargs)

    def get_fov_z_offsets(self) -> pandas.Series:
        """The z offset of each fov in microns, indexed by fov."""
        return self.dataSet.load_dataframe_from_csv(
            'fov_z_offsets', analysisTask=self.analysisName,
            index_col='fov')['z_offset_um']

    def get_focal_tilt(self) -> pandas.Series:
        """gx_um_per_mm, gy_um_per_mm, residual_sd_um, n_seams and
        depth_constant_um of the fitted focal-plane tilt."""
        return self.dataSet.load_dataframe_from_csv(
            'focal_tilt', analysisTask=self.analysisName).iloc[0]

    def get_tissue_depth(self, fov, x, y, z) -> np.ndarray:
        """The tissue depth, in microns, of points at local z (microns) and
        global x, y (microns) in fov.

        A point at plane z of fov sees the tissue at depth z + tilt . (p -
        fov centre) plus fov's residual offset. With the common z of
        get_fov_z_offsets that is common z + tilt . p, less a constant that
        makes the depth z + tilt . (p - centre) on average over the fovs.
        """
        tilt = self.get_focal_tilt()
        offsets = self.get_fov_z_offsets()
        fov = np.asarray(fov)
        return (np.asarray(z) + offsets.reindex(fov.ravel()).values.reshape(
                    fov.shape)
                + tilt.gx_um_per_mm / 1000 * np.asarray(x)
                + tilt.gy_um_per_mm / 1000 * np.asarray(y)
                - tilt.depth_constant_um)

    def get_barcode_depths(self, barcodes: pandas.DataFrame) -> np.ndarray:
        """The tissue depth of barcodes with the columns fov, global_x,
        global_y and z (a plane index, turned into the plane's z
        position)."""
        zPositions = self.dataSet.get_z_positions()
        z = np.interp(barcodes['z'].values, np.arange(len(zPositions)),
                      zPositions)
        return self.get_tissue_depth(
            barcodes['fov'].values, barcodes['global_x'].values,
            barcodes['global_y'].values, z)

    @staticmethod
    def cell_depth_minutes(dataSet, featureReads: int) -> float:
        """Time to add to an export for get_cell_depths: featureReads
        passes over every fov's feature attributes (metadata, z centres).
        A pass over one LT066 fov (about 1,950 cells) took 0.3-0.9 s on
        local disk but 11-19 s on loaded lab storage (2026-11-04), so 20 s
        is allowed."""
        return featureReads * 20 * len(dataSet.get_fovs()) / 60

    def get_cell_depths(self, featureDB,
                        metadata: pandas.DataFrame = None,
                        z: pandas.Series = None) -> pandas.Series:
        """The tissue depth of each cell's centre (bounding-box centre, mean
        z of its planes), indexed by cell id as a string. metadata is
        featureDB.read_feature_metadata() and z the cells' z centres in
        the same order, read here if not given."""
        if metadata is None:
            metadata = featureDB.read_feature_metadata()
        if z is None:
            z = featureDB.read_feature_z_centres().reindex(metadata.index)
        return pandas.Series(self.get_tissue_depth(
            metadata['fov'].values, metadata['center_x'].values,
            metadata['center_y'].values, z.values),
            index=metadata.index.astype(str))

    def _run_analysis(self):
        allFOVs = self.dataSet.get_fovs()
        graph = nx.Graph()
        seams = []
        for currentFOV in allFOVs:
            subGraph = self.cleaningTask.return_exported_data(currentFOV)
            # update() adds in place, like compose() but without copying
            # the whole graph for every fov.
            graph.update(subGraph)
            seams.append(self.cleaningTask.get_seam_offsets(currentFOV))

        cleanedCells = spatialfeature.remove_overlapping_cells(graph)
        self.dataSet.save_dataframe_to_csv(cleanedCells, 'all_cleaned_cells',
                                           analysisTask=self)

        fovBoxes = self.cleaningTask.alignTask.get_fov_boxes()
        fovCentres = {fov: (box.centroid.x, box.centroid.y)
                      for fov, box in zip(allFOVs, fovBoxes)}
        seams = pandas.concat(seams, ignore_index=True)
        offsets = spatialfeature.solve_fov_z_offsets(
            seams, allFOVs, fovCentres)
        self.dataSet.save_dataframe_to_csv(offsets, 'fov_z_offsets',
                                           analysisTask=self, index=False)

        if seams.z_offset_um.notna().sum() >= 2:
            fit = spatialfeature.fit_focal_tilt(seams, fovCentres)
            centres = np.array([fovCentres[f] for f in offsets.fov])
            constant = float(np.mean(
                offsets.z_offset_um.values + centres @ fit['tilt']))
            self.dataSet.save_dataframe_to_csv(pandas.DataFrame([{
                'gx_um_per_mm': fit['tilt'][0] * 1000,
                'gy_um_per_mm': fit['tilt'][1] * 1000,
                'residual_sd_um': fit['residual_sd_um'],
                'n_seams': fit['n_seams'],
                'depth_constant_um': constant}]), 'focal_tilt',
                analysisTask=self, index=False)


class RefineCellDatabases(FeatureSavingAnalysisTask):
    def __init__(self, dataSet, parameters=None, analysisName=None):
        super().__init__(dataSet, parameters, analysisName)

        self.segmentTask = self.dataSet.load_analysis_task(
            self.parameters['segment_task'])
        self.cleaningTask = self.dataSet.load_analysis_task(
            self.parameters['combine_cleaning_task'])

    def fragment_count(self):
        return len(self.dataSet.get_fovs())

    #: Fit to sacct (merlin.util.resourceestimate) on LT066 and BC553
    #: disk/epi: 1.74 GB and 13 min at 101 z, 0.62 GB and 5 min at 25 z,
    #: growing with the z planes of the cell boundaries it reads.
    providesMemoryEstimate = True
    providesTimeEstimate = True

    def get_estimated_memory(self):
        return 230 + 10.5 * len(self.dataSet.get_z_positions())

    def get_estimated_time(self):
        return 2 + 0.02 * len(self.dataSet.get_z_positions())

    def get_dependencies(self):
        return [self.parameters['segment_task'],
                self.parameters['combine_cleaning_task']]

    def _run_analysis(self, fragmentIndex):

        cleanedCells = self.cleaningTask.return_exported_data()
        originalCells = self.segmentTask.get_feature_database()\
            .read_features(fragmentIndex)
        featureDB = self.get_feature_database()
        cleanedC = cleanedCells[cleanedCells['originalFOV'] == fragmentIndex]
        cleanedGroups = cleanedC.groupby('assignedFOV')
        for k, g in cleanedGroups:
            cellsToConsider = g['cell_id'].values.tolist()
            featureList = [x for x in originalCells if
                           str(x.get_feature_id()) in cellsToConsider]
            featureDB.write_features(featureList, fragmentIndex)


class ExportCellMetadata(analysistask.AnalysisTask):
    """
    An analysis task exports cell metadata: one row per cell with its fov,
    volume, centre and bounding box, its z (the mean z of the planes that
    hold its boundary, in microns of the fov's z stack) and, with a
    depth_task, its tissue depth.
    """

    def __init__(self, dataSet, parameters=None, analysisName=None):
        super().__init__(dataSet, parameters, analysisName)

        self.segmentTask = self.dataSet.load_analysis_task(
            self.parameters['segment_task'])

    def get_estimated_memory(self):
        return 2048

    def get_estimated_time(self):
        # One pass over every fov's feature attributes for the cell z.
        return 30 + CombineCleanedBoundaries.cell_depth_minutes(
            self.dataSet, 1)

    def get_dependencies(self):
        depthTask = self.parameters.get('depth_task')
        return [self.parameters['segment_task']] + \
            ([depthTask] if depthTask else [])

    def _run_analysis(self):
        featureDB = self.segmentTask.get_feature_database()
        df = featureDB.read_feature_metadata()
        df['z'] = featureDB.read_feature_z_centres().reindex(df.index).values
        if self.parameters.get('depth_task'):
            df['depth'] = self.dataSet.load_analysis_task(
                self.parameters['depth_task']).get_cell_depths(
                    featureDB, df, df['z']).values

        self.dataSet.save_dataframe_to_csv(df, 'feature_metadata',
                                           self.analysisName)
