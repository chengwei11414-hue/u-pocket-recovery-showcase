"""NumPy inference for the U-pocket turn and reposition policies."""

from itertools import product
from pathlib import Path

import numpy as np


REPOSITION_ACTIONS = tuple(
    product(
        (-0.10, -0.055, 0.0, 0.055, 0.10),
        (-0.46, -0.24, 0.0, 0.24, 0.46),
    )
)


def _load_layers(path, widths):
    layers = []
    with np.load(path, allow_pickle=False) as arrays:
        for index, (inputs, outputs) in enumerate(zip(widths, widths[1:])):
            weights = arrays[f"w{index}"]
            bias = arrays[f"b{index}"]
            if weights.shape != (outputs, inputs) or bias.shape != (outputs,):
                raise ValueError(f"Unexpected shape in layer {index} of {path.name}")
            if weights.dtype != np.float32 or bias.dtype != np.float32:
                raise ValueError(f"Expected float32 parameters in {path.name}")
            layers.append((weights, bias))
    return layers


def _forward(features, layers):
    inputs = layers[0][0].shape[1]
    activations = np.asarray(features, dtype=np.float32)
    if activations.shape[-1:] != (inputs,) or not np.isfinite(activations).all():
        raise ValueError(f"Expected finite features with {inputs} values on the last axis")

    for weights, bias in layers[:-1]:
        activations = np.tanh(activations @ weights.T + bias)
    weights, bias = layers[-1]
    return activations @ weights.T + bias


class RecoveryModel:
    """Load the two exported PPO policies and evaluate one input or a batch."""

    def __init__(self, weights_dir=None):
        directory = Path(weights_dir) if weights_dir is not None else Path(__file__).with_name("models")
        self._turn = _load_layers(directory / "primary.npz", (158, 64, 64, 2))
        self._room = _load_layers(directory / "specialist.npz", (14, 64, 64, 25))

    def turn(self, features):
        """Return normalized linear and angular proposals in model coordinates."""
        outputs = _forward(features, self._turn)
        linear = outputs[..., :1]
        softsign = linear / (1.0 + np.abs(linear))
        return np.tanh(np.concatenate((softsign, outputs[..., 1:]), axis=-1))

    def reposition_scores(self, features):
        """Return one score for each entry in REPOSITION_ACTIONS."""
        return _forward(features, self._room)
