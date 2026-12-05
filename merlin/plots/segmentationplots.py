import os

import cv2
import numpy as np
from matplotlib import pyplot as plt

from merlin.plots._base import AbstractPlot


class SegmentationBoundaryPlot(AbstractPlot):

    # Boundaries come at pixel resolution (~500 points per cell).
    # Simplifying to this tolerance (in microns, the svg's units) keeps
    # ~10-30 points per cell, which looks the same at whole-section scale
    # and keeps the svg to hundreds of MB rather than many GB.
    SIMPLIFY_TOLERANCE_UM = 0.5

    # The png shows the whole sample at OVERVIEW_PIXELS along its longer
    # side, next to the cells of one fov at ZOOM_PIXELS, where single
    # cells can be told apart.
    OVERVIEW_PIXELS = 3000
    ZOOM_PIXELS = 1500

    def __init__(self, analysisTask):
        super().__init__(analysisTask)

    def get_required_tasks(self):
        return {'segment_task': 'all'}

    def get_required_metadata(self):
        return []

    def _generate_plot(self, inputTasks, inputMetadata):
        segmentTask = inputTasks['segment_task']
        dataSet = segmentTask.dataSet
        featureDB = segmentTask.get_feature_database()

        # Every boundary goes two places, one fov at a time, so memory
        # stays at one fov's polygons whatever the size of the dataset
        # (holding them all as matplotlib artists ran out of memory on
        # large experiments): as vector paths into an svg next to the
        # figure, and as lines into two small images that make the
        # figure itself.
        extent = self._sample_extent(dataSet)
        overview = _BoundaryImage(extent, self.OVERVIEW_PIXELS)
        svgPath = self._svg_path(dataSet, segmentTask)
        cellCounts = self._write_boundaries(
            svgPath, dataSet, featureDB, extent, overview)

        fig, axes = plt.subplots(1, 2, figsize=(16, 8))
        panels = [(axes[0], overview, '%s: %i cell boundaries'
                   % (segmentTask.get_analysis_name(),
                      sum(cellCounts.values())))]
        zoomFov = self._typical_fov(cellCounts)
        if zoomFov is None:
            axes[1].axis('off')
        else:
            # The zoom is drawn from a second read of that one fov.
            boundaries = self._fov_boundaries(featureDB, zoomFov)
            allPoints = np.concatenate(boundaries)
            zoomExtent = (*allPoints.min(axis=0), *allPoints.max(axis=0))
            zoom = _BoundaryImage(zoomExtent, self.ZOOM_PIXELS)
            zoom.draw(boundaries)
            panels.append((axes[1], zoom, 'the %i cells of fov %s'
                           % (len(boundaries), zoomFov)))
            minX, minY, maxX, maxY = zoomExtent
            axes[0].plot([minX, maxX, maxX, minX, minX],
                         [minY, minY, maxY, maxY, minY],
                         color='tab:red', lw=1)
        for ax, image, title in panels:
            minX, minY, maxX, maxY = image.extent
            ax.imshow(image.pixels, cmap='gray_r', vmin=0, vmax=255,
                      extent=(minX, maxX, minY, maxY),
                      interpolation='nearest')
            ax.set_xlabel('x (microns)')
            ax.set_ylabel('y (microns)')
            ax.set_title(title)
        fig.text(0.5, 0.01, 'vector version: %s' % os.path.basename(svgPath),
                 ha='center', fontsize=8)
        return fig

    def _svg_path(self, dataSet, segmentTask) -> str:
        os.makedirs(dataSet.figuresPath, exist_ok=True)
        return os.path.join(dataSet.figuresPath, '.'.join(
            ['merlin', segmentTask.get_analysis_name(), self.figure_name(),
             'svg']))

    @staticmethod
    def _frame_size_um(dataSet):
        micronsPerPixel = dataSet.get_microns_per_pixel()
        return tuple(d * micronsPerPixel for d in dataSet.get_image_dimensions())

    def _sample_extent(self, dataSet):
        """(minX, minY, maxX, maxY) in microns, from the fov grid itself
        (nominal stage position + frame size) plus a margin, not from the
        feature boundaries -- cheap (no feature reads needed) and a safe
        superset, since a fov's own cells can't extend past that fov's
        own image extent."""
        frameWidthUm, frameHeightUm = self._frame_size_um(dataSet)
        offsets = [dataSet.get_fov_offset(f) for f in dataSet.get_fovs()]
        minX = min(x for x, y in offsets) - frameWidthUm / 2
        maxX = max(x for x, y in offsets) + frameWidthUm / 2
        minY = min(y for x, y in offsets) - frameHeightUm / 2
        maxY = max(y for x, y in offsets) + frameHeightUm / 2
        margin = 0.02 * max(maxX - minX, maxY - minY)
        return minX - margin, minY - margin, maxX + margin, maxY + margin

    @staticmethod
    def _typical_fov(cellCounts):
        """The fov whose number of cells is the median over the fovs that
        have cells, or None if no fov has any. The fov in the middle of
        the grid can be empty (a hole in the tissue)."""
        withCells = sorted((count, fov) for fov, count in cellCounts.items()
                           if count > 0)
        return withCells[len(withCells) // 2][1] if withCells else None

    def _fov_boundaries(self, featureDB, fov) -> list:
        """The simplified boundaries of the cells of fov, each an array
        of (x, y) in microns. Each fov's boundaries are read at that
        fov's own per-cell occupied z (see the docstring of
        read_feature_boundaries_at_own_z() for why a single shared
        z-index isn't enough)."""
        boundaries = []
        for features in featureDB.read_feature_boundaries_at_own_z(fov):
            for feature in features:
                feature = feature.simplify(self.SIMPLIFY_TOLERANCE_UM)
                coords = np.asarray(feature.exterior.coords)
                if len(coords) >= 2:
                    boundaries.append(coords)
        return boundaries

    def _write_boundaries(self, svgPath, dataSet, featureDB, extent,
                          image) -> dict:
        """Write every cell boundary to the svg and draw it into image.
        Returns the number of boundaries of each fov."""
        minX, minY, maxX, maxY = extent
        cellCounts = {}
        with open(svgPath, 'w') as svgFile:
            svgFile.write(
                '<svg xmlns="http://www.w3.org/2000/svg" '
                'viewBox="%.2f %.2f %.2f %.2f">\n'
                '<title>Segmentation boundaries</title>\n'
                '<style>polyline{fill:none;stroke:#1f77b4;'
                'stroke-width:0.75;vector-effect:non-scaling-stroke}'
                '</style>\n'
                % (minX, -maxY, maxX - minX, maxY - minY))

            # Stream one fov at a time: each fov's boundaries are written
            # out and discarded before the next fov is read.
            for fov in dataSet.get_fovs():
                boundaries = self._fov_boundaries(featureDB, fov)
                for coords in boundaries:
                    points = ' '.join(
                        '%.1f,%.1f' % (x, -y) for x, y in coords)
                    svgFile.write('<polyline points="%s"/>\n' % points)
                cellCounts[fov] = len(boundaries)
                image.draw(boundaries)

            svgFile.write('</svg>\n')
        return cellCounts


class _BoundaryImage:
    """A greyscale image of a region of the sample, in which boundaries
    given in microns are drawn as one-pixel lines."""

    def __init__(self, extent, longSidePixels: int):
        self.extent = extent
        minX, minY, maxX, maxY = extent
        self._scale = longSidePixels / max(maxX - minX, maxY - minY)
        self.pixels = np.zeros(
            (max(1, int(np.ceil((maxY - minY) * self._scale))),
             max(1, int(np.ceil((maxX - minX) * self._scale)))), np.uint8)

    def draw(self, boundaries) -> None:
        minX, minY, maxX, maxY = self.extent
        # Row 0 is the top of the image, i.e. the largest y.
        pixelBoundaries = [
            np.round(np.column_stack(
                [(b[:, 0] - minX) * self._scale,
                 (maxY - b[:, 1]) * self._scale])).astype(np.int32)
            for b in boundaries
            if b[:, 0].max() >= minX and b[:, 0].min() <= maxX
            and b[:, 1].max() >= minY and b[:, 1].min() <= maxY]
        if pixelBoundaries:
            cv2.polylines(self.pixels, pixelBoundaries, False, 255)
