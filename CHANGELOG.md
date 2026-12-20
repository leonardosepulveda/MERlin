# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Versions are listed oldest first. Each feature/fix branch adds a line under
[Unreleased] at the end. A release moves those lines under a new version
heading, bumps `version` in `setup.py`, and tags the merge commit on master as
`vX.Y.Z`. Analyses whose saved `merlin_version` has a
different major number than the running MERlin fail to load
(`merlin.is_compatible`), so the major number only changes for a deliberate
break with existing analyses.

## [0.1.0] - 2019-09-30
### Added
- Iniatialization of this CHANGELOG file to track changes as the version increments

## [0.1.1] - 2019-10-03
### Fixed
- Fixed bug in sum signal

## [0.1.2] - 2019-10-16
### Added
- Exposed tolerance parameter in the adaptive filter barcodes method
- Added plot for scale factor magnitude vs bit index
- Fixed barcode partitioning to include cells from adjacent fields of view when a cell falls across fov boundaries

## [0.1.3] - 2019-12-04
### Fixed
- Addressed bugs present in cleaning overlapping cells and assigning them to a fov
### Added
- Added option to draw field of view labels overlaid on the mosaic

## [0.1.4] - 2019-12-05
### Added
- Added task to evaluate whether a parallel analysis task has completed
### Changed
- Changed the clean overlapping cells to run in parallel
- Snakemake job inputs were simplified using the ParallelCompleteTask to improve DAG construction speed and overall snakemake runtime performance

## [0.1.5] - 2020-01-22
### Changed
- Updated the filemap to only store the file name so that it can easily be pointed to new data home directories. This change maintains backward compatibility.
- Improved decoding speed
### Added
- Parameters to filter tasks that enable removing barcodes that were putatively duplicated across adjacent z planes. 

## [0.1.6] - 2020-04-17
### Fixed
- Fixed bug and edge cases in removal of barcodes duplicated across z planes. Moved to the decode step to prevent unintended conflict with misidentification rate determination.

### Added
- An alternative Lucy-Richardson deconvolution approach that requires ~10x fewer iterations.

## [0.2.0] - 2026-10-03
First release of the leonardosepulveda/MERlin fork since upstream 0.1.6. It
collects work by Xingjie Pan (2021-2022), aaron (2022-2026) and
leonardosepulveda (2023, 2026). Analyses saved by 0.1.6 stay loadable (same
major version).

### Added
- Cellpose segmentation: `CellPoseSegment3D` (one or two channels,
  downsampling, user-trained models) and `CellPoseSegmentSAM`. Spatial
  features store how many z planes carry a polygon.
- 3D acquisitions: `FiducialCorrelationWarp3D`, piezo correction, and
  `CAREPreprocess` denoising.
- Deconvolution with deconwolf (`DeconvolutionPreprocessDW`), resumable, plus
  an option not to save the pixel histogram.
- Decoding: GPU chunked decoding, masked decoding, resumable decoding,
  single-fov optimize/decode (`OptimizeIterationFOV`), chromatic correction
  from file, seeded or explicit fov/z choice and a distance threshold in
  Optimize, and local adaptive filtering (`GenerateAdaptiveThresholdLocal`,
  `AdaptiveFilterBarcodesLocal`).
- Zarr raw images for local files.
- smFISH with bigfish (`SmfishSignal`) and colocalization
  (`SmfishColocalizationSignal`). `SumSignal` takes `channel_names`.
- Mosaics as per-fov tiles combined into one image (`GenerateMosaicTile`,
  `CombineMosaicTiles`), with OME-TIFF output.
- Stitching: `RegisterFovNeighbors` and `LeastSquaresGlobalAlignment`, joint
  least-squares fov positions. `overlap_correlations: false` skips the QC
  correlation pass. With `max_projection_data_channel` set,
  RegisterFovNeighbors saves overlap edges for LSGA to reuse.
- `CreateFfc` flat-field correction and `RegistrationDiagnostics`.
- Fovs with different numbers of z planes (`--allow-ragged-z-stacks`) and
  missing channels (`--allow-missing-channels`).
- YAML (with comments) for analysis parameters (`-a`), microscope parameters
  (`-m`), cluster resource allocation and snakemake parameters (`-k`).
- Per-task memory and time estimates written into the Snakefile's
  `resources:`. A cluster-config entry still overrides them.
- Per-task verification figures (drift QC, overlap correlation, segmentation
  boundaries) and `--figures-path`.
- `--analysis-name`, `--parameters-home`, `--recalculate-filemap`, and
  absolute paths for `-m/-p/-a/-k`. Raw files are found in per-round
  subfolders.
- SLURM job names carry a per-experiment prefix (`job_name_prefix`).
- `python -m merlin.util.slurmlaunchdelay` measures the wait before each
  job's merlin step starts.

### Changed
- Snakemake 8+ API with snakemake-executor-plugin-slurm. Cluster settings
  become per-rule `resources:`, and the old `cluster` sbatch template is
  ignored. Snakemake keeps running unrelated jobs after a failure.
- Dependencies: setuptools 83 without pkg_resources, shapely 2, pandas 2,
  current numpy and tifffile.
- PartitionBarcodes is much faster and corrects molecules on cell boundaries.
- Spatial-feature extraction and global alignment run in parallel.
- FiducialCorrelationWarp upgraded, with fixes for edge artifacts and sparse
  beads.

### Removed
- `GenerateMosaic` (replaced by `GenerateMosaicTile` + `CombineMosaicTiles`).
- Unused segmentation classes, including the 2D `CellPoseSegment` variants.

### Fixed
- Many bugs found while running the lineage-tracing and breast-cancer
  experiments, including: filemap losing per-round subfolders, GenerateMosaic
  edge-tile overflow, global-alignment out-of-memory, non-rectangular fov
  grids in the neighbor search, smFISH crashes on empty boundaries,
  DeconvolutionPreprocess time estimates and TIFF writes, and SlurmReport
  without a task.json. See `git log --first-parent v0.1.6..v0.2.0`.

## [Unreleased]

### Fixed
- SumSignal keeps every cell separate (**rerun SumSignal** on earlier
  outputs). Labels were drawn into a `uint8` mask, so in a fov with more
  than 254 cells, cells 255 onward became one region, and each got the
  summed intensity and pixel count of all of them.
  - Affected: BC553_sample_02 disk (1,705 of 2,020 fovs; 1.07 M of
    1.52 M cells), BC553_sample_02 epi (1,317 of 1,651 fovs; 206 k of
    569 k cells) and BC555_sample_05 epi (267 of 476 fovs; 59 k of
    147 k cells).
- Verification figures no longer take hours on large experiments: the
  barcode radial-distribution metadata is vectorized (same bins, ~500x
  faster) and saved every 50 fovs, so a retry resumes. Segmentation-boundary
  reads are ~2x faster.
- CombineCleanedBoundaries no longer times out on large experiments. Three
  loops that grew with the square of the data size are now near-linear,
  with the same kept cells (ties are broken by node order). On LT066
  (1138 fovs, 2.05M cells), it takes 2 min and 2.5 GB, down from over 3 h
  at 100 GB.
- ExportBarcodes no longer runs out of memory: it reads and writes one
  fov at a time.
- Fov boxes (`GlobalAlignment.fov_global_extent`, `get_fov_boxes`) cover
  the whole image. They assumed 2048 px images, so on 2304 px images
  (LT066) they were 182.9 µm wide instead of 205.7 µm, anchored at pixel
  0, and missed most of the image-overlap band.
- Overlap removal no longer loses cells at fov seams (**breaking**: rerun
  CleanCellBoundaries before CombineCleanedBoundaries; graphs from older
  runs are rejected).
  - The old rule linked any two cells that overlapped at all, and slivers
    where outlines touch chained each seam into one component.
  - Cells are now linked only when they share at least
    `overlap_threshold` (0.5) of the smaller cell's volume.
  - Where cells conflict, the one farthest from its own image edge is
    kept, because a cell near the edge is often cut by the border.
  - On the 13 LT066 fovs whose 8 neighbours were all in a 33-fov test
    block, it keeps 14,510 cells instead of 12,756.
    - In the overlap bands it keeps 3,316 cells instead of 2,700.
    - Away from seams it keeps 99.8% of cells instead of 91.8%.
    - Cell density is now flat across the seams.
- Barcodes in the overlap of two fovs are no longer counted twice. Decode
  crops 100 px per edge, which on LT066 leaves 188 µm tiles on a 182 µm
  grid, so ~6 µm strips were decoded by both fovs, and PartitionBarcodes
  and ExportBarcodes counted them twice.
  - The filter tasks (FilterBarcodes, AdaptiveFilterBarcodes(Local)) now
    keep a barcode only in the fov whose image centre is nearest
    (`remove_overlap_duplicates`, default on). Fov positions come from the
    decode task's `global_align_task`.
  - On a 9-fov LT066 block this drops 5.5% of barcodes (4.7-6.0% per
    fov).
  - Takes effect when the filter task is rerun.
- z-duplicate removal (`remove_z_duplicated_barcodes`) is about 100x
  faster, with the same kept barcodes: an LT066 fov (2.4 M barcodes, 101
  planes) takes 8 s.
- AdaptiveFilterBarcodesLocal applies `remove_z_duplicated_barcodes`. It
  accepted the parameter but ignored it.
- Decode's `minimum_area` and Optimize's `area_threshold` mean "keep
  area >= N" again. Under scikit-image 0.26, `remove_small_objects(...,
  min_size=N)` also removed objects of exactly N pixels, so Decode kept
  area >= 4 for `minimum_area: 3`, and the Optimize refactors kept
  area >= 5 for `area_threshold: 4`. Barcodes are now filtered by their
  pixel count directly, on any scikit-image version.
  - Reruns find more barcodes than runs done in `merlin_cc_env` so far
    (LT066, BC553 epi): the 3-px ones in Decode, and 4-px ones in the
    Optimize refactors.
- PartitionBarcodes takes minutes per fov instead of hours, with the same
  counts. On LT066, fov 265 takes 2.8 min instead of 7.0 h, and fovs 604
  and 189 take 3.5 and 5.1 min (they timed out at 12 h before). Peak
  memory is 3.3-5.0 GB.
  - Barcodes are sorted by plane and x once per fov. Each cell polygon
    then tests only the barcodes in its bounding box, with
    `shapely.contains_xy`, instead of all barcodes on every plane.
  - The assignment to cells uses arrays instead of a Python loop over
    every barcode. With the same `np.random` seed it gives the same
    counts as before, including the random choices between cells.
  - It reads only the 5 barcode columns it uses.
  - Its memory and time estimates are now set (6 GB, 10 min).
  - `make_a_buffered_copy` no longer prints every z index, and
    `contains_positions` no longer rounds the caller's z in place.
- `MinimumDistanceDistributionPlot` was empty: distances were binned as
  log10 into bins made for the raw values.
- The Decode histograms of minimum distance and mean intensity drew
  their bars too wide and shifted, so they overlapped into one block.
- The whole-sample maps of coding and blank barcode density
  (`CodingBarcodeSpatialDistribution`, `BlankBarcodeSpatialDistribution`)
  were drawn with x and y swapped, and labelled in pixels instead of
  microns.
- The per-task resource figure read the requested memory without its
  last digit when sacct reported it as `11000M`.

### Added
- SumSignal `z_index: all` sums each cell over every plane where it has
  a boundary, for totals through the whole cell (e.g. DNA content per
  nucleus). The default (`z_index: 0`) is unchanged.
  - Channel columns hold the summed intensity (not the mean, as with an
    integer `z_index`), plus `<channel>_background`, `Voxels` and
    `Planes`. ExportSumSignals works as before.
  - `<channel>_background` is the sum over planes of that plane's
    background (median outside all cells) times the cell's voxels there,
    so `<channel> - <channel>_background` is the corrected total. The
    per-plane backgrounds are saved per fov (`get_backgrounds`).
  - On LT066 (DAPI, 101 planes, up to 3,499 cells per fov), a fov takes
    at most 4.9 min and 1.6 GB. Its estimates scale with z (2 GB, 18 min
    requested at 101 planes).
- Cluster resource templates take a `cpus` key per task. It is passed
  to SLURM as `--cpus-per-task`. Tasks without it still get 1 CPU, and
  the legacy `n` (`--ntasks`) stays ignored.
- CellPoseEvalSAM: runs only cellpose, on a GPU, for a batch of fovs
  per job (`fovs_per_job`, default 50). The model loads once per batch,
  and the next fov is read while the GPU evaluates the current one. Each
  fov's masks are saved as soon as they are done, and a requeued or
  timed-out batch resumes from the first unsaved fov.
  - CellPoseSegmentSAM with `eval_task: <name>` then does the rest
    (expand, z selection, upsampling, mask tiff, features) on a CPU,
    with the same outputs, so downstream tasks don't change.
  - Without `eval_task`, CellPoseSegmentSAM runs as before.
  - Why: in the one-task job, only cellpose's eval uses the GPU. On an
    H200, eval took 28-43 s of each 100-plane fov's job, and the GPU sat
    idle during the rest.
  - On LT066 fovs 0-49 (gpu_requeue, preempted twice and resumed), the
    two tasks used 537 billing-hours (GPU 532, CPU 5) against 4,885 for
    every production attempt of the one-task job on those fovs (3,222
    for the completed jobs alone), and 1.3 GPU-hours against 7.9. Same
    cell count (100,916); median IoU of each cell's best match 0.998; 14
    of 50 fovs identical.
  - CellPoseSegmentSAM now raises if `use_gpu` is set and torch sees no
    CUDA GPU. Cellpose otherwise runs on the CPU without a warning, as
    it did for 19 min on one H200 node in that test.
- Per-fov z offsets. Neighbouring fovs can disagree in z; on LT066 the
  same cell sits 1.57 µm higher in the right-hand fov and 0.54 µm higher
  in the upper fov.
  - CleanCellBoundaries measures the offset to each neighbour from
    duplicated cells (`max_z_shift_planes`, `min_seam_pairs`). It uses
    that offset when comparing their cells.
  - CombineCleanedBoundaries solves per-fov offsets into
    `fov_z_offsets.csv` (`get_fov_z_offsets()`): local z + offset is a
    common z.
    - Seams with too few cells to measure are filled from a plane fitted
      to the measured ones.
    - On the LT066 block, the solution fits the measured seams to
      0.24 µm rms.
  - PartitionBarcodes moves neighbouring fovs' barcodes into the current
    fov's planes before assigning them to cells (`apply_fov_z_offsets`,
    default on).
    - With a CombineCleanedBoundaries output from before this change, it
      warns and leaves z as it is.
  - Exported barcodes and cell boundaries still use each fov's own z.
- `z_duplicate_xy_distance_um` for AdaptiveFilterBarcodes: the
  z-duplicate radius in µm, used instead of
  `z_duplicate_xy_pixel_threshold` when set.
  - At 0.5 µm planes, one molecule is decoded on about 2.3 planes. On
    LT066 fov 786, 57% of barcodes have a same-gene barcode within
    0.27 µm on the next plane, against 0.014% for a different gene.
  - On spinning-disk data such as LT066, set
    `remove_z_duplicated_barcodes: true` and
    `z_duplicate_xy_distance_um: 0.27`. On a 9-fov block that leaves 1
    barcode per 2.28.
- `fiducialFrame` in the data organization may list several bead frames,
  in the `frame` column's format (`[0, 1, 2]`; `0;1;2` also read). The
  fiducial image is then their max projection, for the warp and the
  fiducial template (`DataOrganization.get_fiducial_frame_indexes`).
  A plain int reads as before. On LT081 lineage (bead frames at z -0.5,
  0, +0.5 um) PL013 found the max projection's warp tile residual at
  3.6 nm median against 8.8 nm for z = 0 alone.
- `RegisterFovNeighbors` `fiducial_frames`: the frames stitching
  registers on, apart from the warp's. Default: the data organization's.

### Changed
- A resumed run no longer reruns finished tasks because MERlin's code
  changed. Snakemake's default rerun triggers (code, params, software
  env, input, mtime) re-planned everything after an upgrade: on LT066,
  all 11,915 jobs, including Decode, CellPose and every Optimize
  iteration. Only a missing output, or an input newer than the output,
  reruns a task now (`--rerun-triggers mtime`). To redo a finished
  task, delete its outputs as before.
- Verification figures are drawn by a separate `<Task>Figures` snakemake
  rule after each task is done (`merlin -t <Task> --figures-only`), not
  inside the task's run or its Done rule. Nothing depends on the Figures
  rule, so slow or failing figures no longer delay or stop the pipeline.
  Its cluster resources can be set per rule, e.g. `DecodeFigures:`.
  Running a task with `merlin -t` alone no longer draws its figures.
- `SegmentationBoundaryPlot.svg` boundaries are simplified to 0.5 µm and
  written with 0.1 µm precision, about 40x smaller.
- ExportBarcodes writes `barcodes.parquet` instead of `barcodes.csv` by
  default (**breaking** for anything that reads the csv). On LT066 (2.0
  billion barcodes), the csv would have been ~105 GB and taken ~7 h to
  write. The task now takes 29 min and writes a 35 GB parquet.
  - Set `"format": "csv"` in its parameters to keep writing
    `barcodes.csv`. That file is identical to before, and it is also
    written one fov at a time.
- Memory and time requests for most per-fov tasks come from MERlin's own
  estimates, fit to every completed job of five runs (LT066, BC553 and
  BC555 disk and epi). Each request covers the slowest fov of every run
  by at least 5%. A pinned value in the cluster resource file still wins.
  - New: Decode (8 GB, 4 h), OptimizeIteration (5 GB/13 min for the
    first iteration, 8 GB/172 min after), SmfishSignal (2 GB, 28 min),
    SumSignal, CleanCellBoundaries, RefineCellDatabases,
    AdaptiveFilterBarcodes (all scaled by z count), GenerateMosaicTile
    (1 GB, 46 min).
  - Against the template's requests, this would have saved about
    38,000 GB-hours of memory over these runs. SmfishSignal (32 GB asked,
    1.6 GB used) and Decode are most of it.
  - CellPoseSegmentSAM's time request is at least 1 h (it was 20-22
    min). Its GPU jobs are about 98% of the pipeline's fairshare cost, and
    a timeout wastes the GPU for the whole limit, while a longer limit
    costs nothing.
  - DeconvolutionPreprocess's time estimate has a 5 min baseline instead
    of 1 min. At 1 min, 385 jobs timed out exactly at its request.
  - Unmeasured subclasses (OptimizeIterationFOV,
    SmfishColocalizationSignal, AdaptiveFilterBarcodesLocal) keep the
    template's values.
- A computed request grows with snakemake's retry attempt (2x, then 3x),
  so a fov that needs more than the estimate succeeds on its retry
  instead of failing again at the same limit.
- CreateFfc averages `fov_count` (default 300, was 10) fovs drawn at random
  across the footprint with `random_seed`, not the fovs farthest from the
  centroid, whose tissue texture the old field kept. The field is
  normalized to median 1 (`normalize_percentile` default 50, was 99.99).
  **Rerun CreateFfc**, and every GenerateMosaicTile that uses it, since
  `use_ffc` defaults to true.
- CreateFfc `dark_frame_indices` (default none) estimates the camera dark
  frame from those frames of `dark_fov_count` fovs, saves it as
  `dark_frame`, and subtracts it before averaging. `apply_ffc` takes an
  optional `dark`, and GenerateMosaicTile passes the saved one.
- SumSignal `use_ffc` (default false) with `ffc_task` flat-field corrects
  each loaded image, (image - dark) / field, before the high-pass filter
  and the sums. Default output is unchanged.
- CellPoseSegmentSAM and CellPoseEvalSAM `use_ffc` (default false) with
  `ffc_task` flat-field correct each raw frame, (raw - dark) / field,
  before the warp, and keep the stack as float32. On LT066 this finds
  whole nuclei in the dim frame corners that the uncorrected run split
  into fragments (+1.8% cells, almost all at the frame border). Default
  output is unchanged.
- CleanCellBoundaries `adaptive_z_window` (default false) widens a seam's
  z search past `max_z_shift_planes` while its best shift is on the window
  edge. The in-frame focal-plane tilt makes LT066 diagonal seams need 5-6
  planes, past the old window of 4. The comments that called the seam
  offsets a tilted coverslip now say focal-plane tilt, and
  CombineCleanedBoundaries' docstring says the common z is consistent at
  seams but ramps across the section.
- CombineCleanedBoundaries fits the in-frame focal-plane tilt from the
  measured seam offsets (`spatialfeature.fit_focal_tilt`, robust to
  outlier seams) and saves it as `focal_tilt.csv` (gx, gy in um/mm, their
  residual SD, the seams used). `get_tissue_depth(fov, x, y, z)` turns a
  point's local z into a depth comparable across fovs and across the
  frame, without the section-wide ramp of the common z.
- Optional `depth_task` (a CombineCleanedBoundaries task) on
  ExportBarcodes, ExportCellMetadata, ExportPartitionedBarcodes and
  ExportSumSignals adds a `depth` column: the tissue depth of each barcode,
  or of each cell's centre (mean z of its planes). Default output is
  unchanged. `HDF5SpatialFeatureDB.read_feature_z_centres` reads the cell
  z centres without loading the geometry.
  - Feature databases now save each cell's z centre (`z_centre`
    attribute) when written, so reading the centres is one attribute per
    cell (0.3 s per LT066 fov on local disk, against 7.3 s scanning the
    planes, which older databases still fall back to). Rerun the
    segmentation tasks to get the fast read.
  - The export time estimates include the depth read when `depth_task`
    is set.
- OptimizeIteration's default `area_threshold` is 3 (was 4), matching
  the `minimum_area: 3` that Decode is run with, since both now mean
  "spots of N px or more". Only configs that leave it out change.
- **Breaking:** all figures are drawn by one task, `MakeFigures`
  (`merlin.analysis.makefigures`), from one list of figures
  (`merlin/plots/registry.py`). The workflow has a single figure rule,
  which runs after all other tasks; `SnakefileGenerator` adds it, so
  recipes do not change. The per-task `<Task>Figures` rules, the
  `_generate_verification_figures` hook and `generate_figures()` are
  gone. Cluster resource entries named `<Task>Figures` are no longer
  used; give `MakeFigures` an entry instead.
  - `merlin --figures-only` (with or without `-t`) draws the figures of
    the tasks completed so far, and can be run while the analysis is
    running. Figures newer than their task's results are skipped.
  - `figures.json` in the figures folder lists every current figure
    (file, task, group, caption).
  - SlurmReport and RegistrationDiagnostics figures are saved in the
    figures folder too (png only), not in their task folders.
    RegistrationDiagnostics saves its camera template for the figure.
  - Optimize figures are drawn for the last iteration only: the two
    history figures already contain the earlier iterations, and the
    scale factor figure shows them as grey lines.
  - SegmentationBoundaryPlot is a real image (whole sample and one fov);
    the svg is saved next to it in the figures folder.
  - The two whole-sample barcode density maps, which only
    PlotPerformance drew, are drawn again.
  - Figures that explain themselves: next to this run's data, a
    schematic of what the plot looks like in each case. The registration
    diagnostics are one figure per check (passing and failing schematic,
    this run, and the recommendation from that check) plus the camera
    template; z_corrected_vs_z has a side-view schematic of z against
    z-corrected.
  - Segmentation: z-corrected against z of the cells and a map of
    their difference, cell volume against z with the z-corrected median
    dashed on top (replaces cell_volume_vs_depth), and cells per z and
    z-corrected as lines (replaces cells_per_depth). z-corrected is the
    depth column: z corrected for the focal tilt and fov offsets.
  - New `barcodes` group (PartitionBarcodes): genes against
    gene barcodes per cell (scatter and heatmap, with marginal
    distributions), and gene barcodes per cell against cell volume.
  - The drift QC of FiducialCorrelationWarp is three figures (shift
    vectors, shift distance histogram, deviation heatmap); the vector
    and histogram axes span 1.2 x the largest value.
  - New `acquisition` group, from the new `AcquisitionQC` task: the
    stage-z the focus lock held at the start of each fov, per round (by
    fov, as violins, and as maps of each round minus the first); per
    colour, maps of each fov's median intensity at the middle plane, one
    panel per round, and violins of it over the fovs per round, also for
    bead and blank frames.

- `AcquisitionQC` (`merlin.analysis.acquisitionqc`): a task with no
  dependencies, one fragment per fov, that reads every frame of the raw
  images and saves per frame the count of each pixel value (compressed),
  intensity statistics, and the focus lock record from the `.off` file.
  The colour of every frame (blank frames included) comes from the frame
  table of the image's HAL shutter file (`get_frame_colors`).
- `CheckRawData` (`merlin.analysis.checkrawdata`): checks each fov's
  raw files before any task reads them, one fragment per fov. For zarr
  v2 it checks that every chunk is on disk, and for blosc that none is
  shorter than its header declares. A missing chunk is otherwise read
  as an all-zero frame, with no error. A fov with an incomplete file
  fails, naming the files and chunk keys. Results go in a per-fov table
  and a summary. Ported from MERci's `check_zarr_chunk_integrity`.
- New optional task parameter `raw_data_check_task`: any task that sets
  it waits for that `CheckRawData` task (`get_all_dependencies`).
- `ImageDataSet.get_image_off_table`: the whole `.off` file of an image.
- `ExportCellMetadata` saves each cell's z (mean z of its planes) as a
  `z` column.

### Removed
- `PlotPerformance` and `PlotEngine`; `MakeFigures` draws their plots.
- SlurmReport no longer uploads its tables to an outside server.
