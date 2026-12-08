"""Shared look of the figures MakeFigures saves: titles of one size that
never run wider than their axes, and colorbars as tall as their axes.
"""

from matplotlib import pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

#: font size of every axes title and figure suptitle
TITLE_SIZE = 12


def colorbar(mappable, ax, label: str = None):
    """A colorbar beside ax, exactly as tall as ax (also when ax has an
    equal aspect ratio, where fig.colorbar makes it taller)."""
    cax = make_axes_locatable(ax).append_axes('right', size='4%', pad=0.08)
    cbar = ax.figure.colorbar(mappable, cax=cax)
    if label:
        cbar.set_label(label)
    cax._isMerlinColorbar = True
    # Later plt.title / plt.xlabel calls must still go to ax.
    if plt.fignum_exists(ax.figure.number):
        plt.sca(ax)
    return cbar


def _wrap(text, maxWidth: float, renderer) -> None:
    """Break the matplotlib Text into lines no wider than maxWidth
    (display pixels), at spaces. A single word wider than that stays on
    its own line."""
    lines = []
    for paragraph in text.get_text().split('\n'):
        line = ''
        for word in paragraph.split(' '):
            candidate = word if not line else line + ' ' + word
            text.set_text(candidate)
            if line and text.get_window_extent(renderer).width > maxWidth:
                lines.append(line)
                line = word
            else:
                line = candidate
        lines.append(line)
    text.set_text('\n'.join(lines))


def finish_figure(fig) -> None:
    """Give every title of fig the same size, wrap it to the width of its
    axes (a suptitle to the figure), and lay the figure out again."""
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        width = ax.get_window_extent(renderer).width
        for title in (ax.title, ax._left_title, ax._right_title):
            if title.get_text():
                title.set_fontsize(TITLE_SIZE)
                _wrap(title, width, renderer)
    if fig._suptitle is not None and fig._suptitle.get_text():
        fig._suptitle.set_fontsize(TITLE_SIZE)
        _wrap(fig._suptitle, fig.bbox.width * 0.95, renderer)
    # tight_layout leaves no room for colorbars added with colorbar(), so
    # widen the gaps between columns when a figure has one.
    hasColorbar = any(getattr(a, '_isMerlinColorbar', False)
                      for a in fig.axes)
    fig.tight_layout(pad=1, w_pad=6 if hasColorbar else None)
