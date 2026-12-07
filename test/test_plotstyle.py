import numpy as np
import pandas
from matplotlib import pyplot as plt

from merlin.plots import _style


def test_long_title_is_wrapped_to_its_axes():
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].set_title(' '.join(['word'] * 40))
    _style.finish_figure(fig)
    renderer = fig.canvas.get_renderer()
    title = axes[0].title
    assert '\n' in title.get_text()
    assert title.get_fontsize() == _style.TITLE_SIZE
    assert title.get_window_extent(renderer).width \
        <= axes[0].get_window_extent(renderer).width + 1
    plt.close(fig)


def test_colorbar_is_as_tall_as_an_equal_aspect_axes():
    fig, ax = plt.subplots(figsize=(8, 4))
    image = ax.imshow(np.random.default_rng(0).random((10, 10)))
    cbar = _style.colorbar(image, ax, 'value')
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    assert np.isclose(cbar.ax.get_window_extent(renderer).height,
                      ax.get_window_extent(renderer).height, atol=1)
    plt.close(fig)


def test_drift_rounds_label_channels_of_one_round_together():
    from merlin.plots import warpplots

    class DataOrganization:
        data = pandas.DataFrame({
            'channelName': ['bit1', 'bit2', 'bit3', 'bit4', 'DAPI'],
            'fiducialImageType': ['hal', 'hal', 'hal', 'hal', 'cells'],
            'fiducialImagingRound': [1, 1, 2, 2, -1]})

    assert warpplots._round_labels(DataOrganization()) == {
        0: '1', 1: '1', 2: '2', 3: '2', 4: 'DAPI'}
