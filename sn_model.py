"""
sn_model
================

This module provides a very simple, self‑contained spiking neural network (SNN) implementation
based on leaky integrate‑and‑fire (LIF) neurons.  The design here is deliberately modest:

* It does **not** require PyTorch or any specialised SNN framework.
* It uses plain NumPy arrays and simple update rules to propagate spikes over time.
* It is intended as a pedagogical scaffold for research where more sophisticated
  surrogate‑gradient training may later be added.

The key class exposed by this module is `SimpleSNN`, which accepts
input features at each time step and produces spike counts for a set of output neurons.  A
helper function `extract_features` collects these spike counts into a static feature
representation suitable for RSA or encoding analyses.

This implementation should not be considered a drop‑in replacement for fully fledged
spiking neural network libraries, but it allows prototyping without external
dependencies.  See the example in ``main.py`` for usage.
"""

from dataclasses import dataclass
from typing import Tuple
import numpy as np

@dataclass
class LIFParams:
    """Parameters controlling the dynamics of a leaky integrate‑and‑fire neuron."""
    tau_m: float = 10.0  # membrane time constant (ms)
    v_rest: float = 0.0  # resting membrane potential
    v_reset: float = 0.0  # reset potential after a spike
    v_thresh: float = 1.0  # spike threshold
    dt: float = 1.0  # simulation time step (ms)


def lif_update(
    v: np.ndarray,
    i: np.ndarray,
    params: LIFParams,
) -> Tuple[np.ndarray, np.ndarray]:
    """Update membrane voltage and emit spikes for a vector of LIF neurons.

    Args:
        v: Current membrane potentials for each neuron (shape: [n_neurons]).
        i: Input current for each neuron at this time step (shape: [n_neurons]).
        params: LIF parameters controlling dynamics.

    Returns:
        A tuple of (v_new, spikes), where ``v_new`` is the updated membrane voltage
        and ``spikes`` is a binary vector indicating which neurons emitted a spike.

    The update follows the discrete‑time approximation:

        dv = (−(v − v_rest) + i) * dt / tau_m
        v = v + dv

    Whenever v reaches or exceeds v_thresh a spike is emitted and the voltage
    is reset to v_reset.
    """
    # Leak towards resting potential
    dv = (-(v - params.v_rest) + i) * (params.dt / params.tau_m)
    v_next = v + dv
    # Determine spikes
    spikes = (v_next >= params.v_thresh).astype(np.float32)
    # Reset potentials where spikes occurred
    v_next[spikes.astype(bool)] = params.v_reset
    return v_next, spikes


class SimpleSNN:
    """A simple layer of leaky integrate‑and‑fire neurons with trainable weights.

    This class implements a single fully connected layer of LIF neurons.  Input
    vectors are projected through a weight matrix to produce input currents for
    each neuron at each time step.  The membrane potentials are updated via
    ``lif_update``, and spike counts are accumulated over time.

    Because this implementation uses only NumPy operations and has no
    autodifferentiation, it does not support gradient‑based training.  However,
    weights can be initialised randomly, or externally optimised via simple
    heuristics or evolutionary strategies.  The primary goal here is to convert
    static feature vectors into spike‑count representations for downstream
    representational similarity analysis.
    """

    def __init__(
        self,
        input_dim: int,
        n_neurons: int,
        n_steps: int = 20,
        params: LIFParams | None = None,
        seed: int | None = None,
    ) -> None:
        """Initialise the spiking network.

        Args:
            input_dim: Dimensionality of the input vectors.
            n_neurons: Number of spiking neurons in the layer.
            n_steps: Number of simulation time steps for each input.
            params: Optional custom LIF parameters.  If ``None``, defaults are
                used.
            seed: Optional random seed for weight initialisation.
        """
        self.input_dim = input_dim
        self.n_neurons = n_neurons
        self.n_steps = n_steps
        self.params = params or LIFParams()
        rng = np.random.default_rng(seed)
        # Initialise weights with small random values
        self.weights = rng.normal(loc=0.0, scale=1.0 / np.sqrt(input_dim), size=(input_dim, n_neurons))

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Propagate a single input vector through the network and return spike counts.

        Args:
            x: Input feature vector (shape: [input_dim]).

        Returns:
            An array of spike counts for each neuron (shape: [n_neurons]).

        This method simulates ``n_steps`` time steps.  At each time step, the
        input vector ``x`` is projected onto the neurons via ``weights`` to
        generate an input current.  The membrane potentials are updated and
        spikes are emitted according to the LIF dynamics.  The cumulative
        number of spikes per neuron is returned.
        """
        # Membrane potentials initialised at rest
        v = np.full(self.n_neurons, self.params.v_rest, dtype=np.float32)
        spike_counts = np.zeros(self.n_neurons, dtype=np.float32)
        # Precompute input currents for efficiency
        input_currents = x @ self.weights  # shape: [n_neurons]
        for _ in range(self.n_steps):
            v, spikes = lif_update(v, input_currents, self.params)
            spike_counts += spikes
        return spike_counts

    def extract_features(self, X: np.ndarray) -> np.ndarray:
        """Convert a batch of input feature vectors into spike count features.

        Args:
            X: Input matrix of shape (n_samples, input_dim).

        Returns:
            A matrix of shape (n_samples, n_neurons) where each row contains the
            spike counts of all neurons in response to a single input vector.
        """
        features = np.zeros((X.shape[0], self.n_neurons), dtype=np.float32)
        for idx, x in enumerate(X):
            features[idx] = self.forward(x)
        return features

