Analysis tasks
****************

warp.FiducialFitWarp
---------------------

Description: Aligns image stacks by fitting fiducial spots to Gaussians.

Parameters:

* write\_fiducial\_images -- Flag indicating whether the aligned fiducial images should be saved. These images are helpful for visually verifying the quality of the image alignment.
* initial\_sigma -- initial spot Gaussian standard deviation for the spot  fitting algorithm.
* intensity\_threshold -- minimum spot intensity for spot fitting.
* significance\_threshold --  minimum fit significance for spot fitting.

warp.FiducialCorrelationWarp
-----------------------------

Description: Aligns image stacks by maximizing the cross-correlation between fiducial images. 

Parameters:

* write\_fiducial\_images -- Flag indicating whether the aligned fiducial images should be saved. These images are helpful for visually verifying the quality of the image alignment.

preprocess.DeconvolutionPreprocess
-----------------------------------

Description: High-pass filters and deconvolves the image data in preparation for bit-calling.

Parameters:

* warp\_task -- The name of the warp task that provides the aligned image stacks.
* highpass\_pass -- The standard deviation to use for the high pass filter.
* decon\_sigma -- The standard deviation to use for the Lucy-Richardson deconvolution.
* decon\_iterations -- The number of Lucy-Richardson deconvolution iterations to perform on each image.
* decon\_filter\_size -- The size of the gaussian filter to use for the deconvolution. It is not recommended to set this parameter manually.

preprocess.DeconvolutionPreprocessGuo
--------------------------------------

Description: High-pass filters and deconvolves the image data in preparation for bit-calling. This version uses the Lucy-Richardson deconvolution approach described in this reference - `Guo et al. <http://dx.doi.org/10.1101/647370>`.

Parameters:

* warp\_task -- The name of the warp task that provides the aligned image stacks.
* highpass\_pass -- The standard deviation to use for the high pass filter.
* decon\_sigma -- The standard deviation to use for the Lucy-Richardson deconvolution.
* decon\_iterations -- The number of Lucy-Richardson deconvolution iterations to perform on each image. The default value is 2.
* decon\_filter\_size -- The size of the gaussian filter to use for the deconvolution. It is not recommended to set this parameter manually.
 
optimize.Optimize
------------------

Description: Determines the optimal per-bit scale factors for barcode decoding.

Parameters:

* iteration\_count -- The number of iterations to perform for the optimization.
* fov\_index -- (Optional) A list of [[fov_1, z_value_1], [fov_2, z_value_2], ..] specifying which fields of view and what z values should be used for optimization.
* fov\_per\_iteration -- The number of fields of view to decode in each round of optimization. This will be set to the length of ``fov_index`` if the ``fov_index`` parameter is specified.
* estimate\_initial\_scale\_factors\_from\_cdf -- Flag indicating if the initial scale factors should be estimated from the pixel intensity cdf. If false, the initial scale factors are all set to 1. If true, the initial scale factors are based on the 90th percentile of the pixe intensity cdf.
* area\_threshold -- The minimum barcode area for barcodes to be used in the calculation of the scale factors.

decode.Decode
---------------

Description: Extract barcodes from all field of views using a pixel-based decoding algorithm. This decoding strategy was originally presented in Moffitt*, Hao*, Wang*, et al, PNAS, 2016.

Parameters:

* crop\_width -- The number of pixels from each edge of the image to exclude from decoding. 
* write_decoded\_images -- Flag indicating if the decoded and intensity images should be written.
* minimum\_area -- The area threshold, below which decoded barcodes are ignored.
* lowpass\_sigma -- The standard deviation for the low pass filter prior to decoding.
* remove\_z\_duplicated\_barcodes -- Remove putative duplicate barcode counts from adjacent z planes.
* z\_duplicate\_zPlane\_threshold -- If removing putative duplicate barcodes, number of adjacent z planes to consider, generally anything within 2 µm would be worth considering.
* z\_duplicate\_xy\_pixel\_threshold -- If removing putative duplicate barcodes, maximum euclidean distance in xy pixels that can separate the centroids of putative duplicates.

filterbarcodes.FilterBarcodes
------------------------------

Description: Filters the decoded barcodes based on area and intensity. This filtering strategy was originally presented in Moffitt*, Hao*, Wang*, et al, PNAS, 2016.

Parameters:

* area\_threshold -- Barcodes with areas below the specified area\_threshold are removed.
* intensity\_threshold -- Barcodes with intensities below this threshold are removed.

filterbarcodes.GenerateAdaptiveThreshold
-------------------------------------------

Description: Generate the barcode parameter histograms for the mean intensity, minimimum distance, and area for filtering barcodes with an adaptive threshold. This is run concurrently with decoding in order to minimize the required time.

Parameters:

* run\_after\_task -- The task to start generating the adaptive threshold after. To run concurrently with decode, this can be specified as the preprocess task, otherwise it can be specified as the decode task.
* tolerance -- Tolerance from zero in the optimization routine, if left unset defaults to 0.001. It is useful to adjust this to be more tolerant if an experiment has few blanks or few barcodes overall, as it can be impossible to hit within 0.1% of the requested misidentification rate.

filterbarcodes.AdaptiveFilterBarcodes
----------------------------------------

Description: Use an adaptive barcode to enrich the decode barcodes for the correct barcodes. The adaptive filter selects bins from the three dimension mean intensity, minimum distance, area histogram based on the fraction of blanks within each bin in order to achieve a specified misidentification rate. This filtering strategy was originally presented in Xia*, Fan*, Emanuel*, et al, PNAS, 2019.

Parameters:

* misidentification_rate -- The target misidentification rate, calculated as the number of blank barcodes per blank barcode divided by the number of coding barcodes per coding barcode.

segment.SegmentCells
----------------------

Description: Determines cell boundaries using a watershed algorithm with the seeds determined from a nuclear stain and the watershed performed on a cell stain.

Parameters:

* seed\_channel\_name -- The name of the data channel to use to find seeds
* watershed\_channel\_name -- The name of the data channel to use as the watershed image.W

segment.CleanCellBoundaries
--------------------------------

Description: For a FOV of interest, this task identifies all other FOVs with any overlapping regions, and constructs a graph containing cells from the FOV of interest and all cells from either that FOV or the overlapping FOVs that overlap a cell, with edges connecting overlapping cells

segment.CombineCleanedBoundaries
--------------------------------

Description: Combines the cleaned cell boundaries generated for each fov, and eliminates overlapping cells, preferentially removing cells that overlap with the largest number of other cells until there is no more overlap in a given group of cells.

It also fits the in-frame focal-plane tilt from the seam offsets and saves it as ``focal_tilt.csv``. With it, a point's local z becomes a tissue depth in microns that agrees across fovs and across the frame. Exports given ``depth_task`` add this depth as a ``depth`` column: per barcode (ExportBarcodes), or per cell centre, the mean z of the cell's planes (ExportCellMetadata, ExportPartitionedBarcodes, ExportSumSignals).

segment.RefineCellDatabases
--------------------------------

Description: Creates a new cell database based on an initial cell database and a set of cells to keep.

segment.ExportCellMetadata
--------------------------------

Description: Exports a csv containing the cell metadata, i.e. fov, volume, x and y coordinates.

Parameters:

* depth\_task -- optional; the CombineCleanedBoundaries task to take a tissue depth from. When set, a ``depth`` column is added (see segment.CombineCleanedBoundaries).

createffc.CreateFfc
--------------------

Description: Estimates a flat-field correction (FFC) field -- a per-pixel
illumination/vignetting profile -- for each imaging color used in the
experiment, from a small sample of fovs (those farthest from the imaged
footprint's centroid). One field is estimated per color (not per data
channel), since vignetting is a fixed property of the microscope/objective/
color; every data channel sharing a color reuses the same field. Reads raw
frames directly, so it has no dependency on Warp/GlobalAlign. Consumption is
opt-in: a task that wants FFC applied (e.g. GenerateMosaicTile's ffc\_task
parameter below) loads this task and calls get\_ffc\_field/
get\_ffc\_field\_for\_channel on it.

Parameters:

* fov\_count -- The number of fovs to sample when estimating each color's field.
* smooth\_sigma -- The sigma, in pixels, of the Gaussian smoothing applied to the sampled-frame average.
* normalize\_percentile -- The percentile of the smoothed field used to normalize it to a ~1.0 peak.
* minimum\_value -- The floor value the normalized field is clipped to, to avoid near-zero divisors at the field's dim edges.

generatemosaic.GenerateMosaicTile
-------------------------------

Description: Computes one fov's contribution to the mosaic, for every requested
data channel at a single, fixed z index -- one Slurm fragment per fov. Each fov
is placed using the configured global\_align\_task's fov position (so a corrected,
non-regular fov grid, e.g. from LeastSquaresGlobalAlignment, is placed correctly),
which must be a translation/scale alignment -- one with rotation or shear is not
supported. Each channel's tile is loaded already fiducial-warped (via
warp\_task's own already-computed offsets -- no alignment is recomputed here),
optionally further deconvolved/filtered (image\_source="preprocessed"),
optionally flat-field corrected (ffc\_task, on by default -- see use\_ffc), and
downsampled at each requested resolution; it is then trimmed to this fov's own
non-overlapping region (the pixel-accurate midpoint to each present
4-connected neighbour, so CombineMosaicTiles can place every fov directly with
no blending). Each (fov, channel, downsample) tile is cached to disk before
moving to the next one, so a fragment resubmitted after a timeout or failure
resumes instead of recomputing already-finished tiles.

Parameters:

* global\_align\_task -- The name of the GlobalAlignment task providing each fov's position.
* warp\_task -- The name of the Warp task providing each fov's fiducial-corrected images.
* preprocess\_task -- The name of a Preprocess task; always a dependency, used to source tiles when image\_source is "preprocessed".
* use\_ffc -- Whether to flat-field correct each tile (default true).
* ffc\_task -- The name of a CreateFfc task; required and applied (per data channel color) before downsampling when use\_ffc is true, unused otherwise.
* image\_source -- Either "raw" (default) to use warp\_task's fiducial-corrected image directly, or "preprocessed" to additionally deconvolve/filter it via preprocess\_task.
* downsample -- A positive integer, or a list of them (e.g. [1, 2, 4]) to generate several resolutions of the same mosaic in one pass. Each factor must evenly divide the input images' pixel dimensions on both sides; 1 means the mosaic's native (full) resolution.
* z\_index -- The single z index to generate the mosaic at.
* data\_channels -- The names or indexes of the data channels to generate.
* neighbor\_tolerance\_fraction -- Passed to the same 4-connected-neighbour detection RegisterFovNeighbors uses, to decide how far a candidate fov may sit from this fov's own local step size and still count as a true neighbour (default 0.25).

generatemosaic.CombineMosaicTiles
-------------------------------

Description: Assembles the final mosaic tiff(s) from GenerateMosaicTile's
cached, already-trimmed per-fov tiles. Every fov's tile occupies disjoint
pixels in the canvas, so placing it is a direct array write, not a warp or a
blend -- no image processing happens in this task, which is what makes it safe
to leave serial even though GenerateMosaicTile itself is fully parallel.

Parameters:

* tile\_task -- The name of the GenerateMosaicTile task to assemble.
* separate\_files -- If true, writes one tiff per data channel instead of a single multi-page tiff. Forced true when output\_format is "ome".
* output\_format -- Either "imagej" (default) for a single ImageJ-compatible tiff, or "ome" for one OME-tiff per data channel.
* write\_pyramidal\_tiff -- If true (requires output\_format="ome"), writes each mosaic as a pyramidal tiff with pyramidal\_levels subresolutions.
* pyramidal\_levels -- The number of subresolution levels to write when write\_pyramidal\_tiff is true.
sequential.SumSignal
-------------------------------

Description: Calculates the total intensity within segementation boundaries.

Parameters:

* z\_index -- the z index of the image stack to use for the summation
* apply_highpass -- flag indicating if a highpass filter should be applied to the image prior to summing.
* highpass\_sigma -- the standard deviation to use for the high pass filter

sequential.ExportSumSignals
----------------------------------

Description: Export the sum signals calculated by a SumSignal task to a csv file.

Parameters:

* depth\_task -- optional; the CombineCleanedBoundaries task to take a tissue depth from. When set, a ``depth`` column is added (see segment.CombineCleanedBoundaries).

partition.PartitionBarcodes
-------------------------------

Description: Assigns RNAs to cells if the RNA falls within the segmentation boundary of the cell. Yields a counts per cell csv file for a given fov.

partition.ExportPartitionedBarcodes
----------------------------------

Description: Combines the counts per cell csv files from each fov into a single output file.

Parameters:

* depth\_task -- optional; the CombineCleanedBoundaries task to take a tissue depth from. When set, a ``depth`` column is added (see segment.CombineCleanedBoundaries).

slurmreport.SlurmReport
-------------------------------

Description: An analysis task that generates reports on previously completed analysis tasks using Slurm. This analysis task only works when Merlin is run through Slurm with every analysis task fragment run as a separate job. Its figures are drawn by MakeFigures.

Parameters:

* run\_after\_task -- the task to wait for before generating the Slurm report

makefigures.MakeFigures
-------------------------------

Description: Draw the figures of every completed analysis task, as listed in ``merlin.plots.registry``, into the figures folder (``merlin.<task>.<figure>.png``), with a list of them in ``figures.json``. Figures that are newer than their task's results are skipped. This task does not need to be listed in the analysis parameters: the snakewriter adds it to every workflow, to run after all the other tasks. It can also be run by hand at any time with ``merlin --figures-only``.

Parameters:

* run\_after\_tasks -- optional; the tasks to wait for
* tasks -- optional; the tasks to draw figures for (default: all)

paralleltaskcomplete.ParallelTaskComplete
_________________________________________

Description: Check whether a parallel analysis task has completed all jobs and create a done fine for that task if so. This task does not need to be invoked by the user, it is used by the snakewriter.

Parameters:

* dependent\_task -- the parallel analysis task to check to see if it has completed
