"""Zero-noise likelihood for posterior sampling with GWFish signal models.

The likelihood uses the same waveforms, detector projection and noise-weighted inner
product as the Fisher-matrix calculation, so posteriors and Fisher errors come from
the same signal model. The data are a noise-free injection, which is what the Fisher
matrix describes:

    ln L(theta) = -1/2 * sum over detectors <h(theta) - h(theta0), h(theta) - h(theta0)>

Example
-------
>>> from GWFish.modules.detection import Network
>>> from GWFish.modules.likelihood import ZeroNoiseLikelihood
>>> injection = {
...     'mass_1': 1.4, 'mass_2': 1.3, 'luminosity_distance': 400.,
...     'theta_jn': 0.5, 'ra': 1., 'dec': 0.3, 'psi': 0.2, 'phase': 0.,
...     'geocent_time': 1.8e9,
... }
>>> likelihood = ZeroNoiseLikelihood(Network(['ET_Sardinia']), injection, waveform_model='IMRPhenomD')
>>> print(f'{likelihood.network_snr():.0f}')
103
>>> abs(likelihood.log_likelihood(injection)) < 1e-6
True
>>> likelihood.log_likelihood({'luminosity_distance': 420.}) < 0
True

To sample with Bilby, wrap it with :func:`bilby_likelihood`.
"""

import numpy as np

from . import auxiliary as aux
from . import detection as det
from . import waveforms as wf
from . import signals as sig


def detector_signal(parameters, detector, waveform_model=wf.DEFAULT_WAVEFORM_MODEL,
                    waveform_class=wf.LALFD_Waveform, f_ref=wf.DEFAULT_F_REF, grid=None):
    """Signal projected onto one detector, as in ``compute_detector_fisher``.

    :param parameters: dictionary of signal parameters
    :param grid: frequency grid (`GWFish.modules.signals.SignalGrid`); default: the signal's own
    :return: array of shape (number of frequencies, number of detector components)
    """
    return sig.detector_signal(parameters, detector, waveform_model, waveform_class, f_ref, grid=grid)[0]


class ZeroNoiseLikelihood:
    """Gaussian likelihood of a noise-free injection in a GWFish network.

    :param network: a :class:`GWFish.modules.detection.Network`
    :param injection_parameters: dictionary of the injected signal's parameters.
        Parameters that a call to :meth:`log_likelihood` does not set keep these values.
    :param waveform_model: waveform model name, as for the Fisher-matrix functions
    :param waveform_class: waveform class, as for the Fisher-matrix functions
    :param f_ref: reference frequency
    """

    def __init__(self, network, injection_parameters, waveform_model=wf.DEFAULT_WAVEFORM_MODEL,
                 waveform_class=wf.LALFD_Waveform, f_ref=wf.DEFAULT_F_REF):
        self.network = network
        self.injection_parameters = {key: float(value) for key, value in dict(injection_parameters).items()}
        self.waveform_model = waveform_model
        self.waveform_class = waveform_class
        self.f_ref = f_ref
        # data and templates on the frequency grids of the injection
        self.grids = [sig.signal_grid(self.injection_parameters, detector, waveform_model)
                      for detector in network.detectors]
        self.data = [self._signal(detector, grid, self.injection_parameters)
                     for detector, grid in zip(network.detectors, self.grids)]

    def _signal(self, detector, grid, parameters):
        return detector_signal(parameters, detector, self.waveform_model, self.waveform_class, self.f_ref, grid=grid)

    def full_parameters(self, parameters):
        """The injection parameters, updated with the given ones."""
        full = dict(self.injection_parameters)
        full.update({key: float(value) for key, value in parameters.items()})
        return full

    def log_likelihood(self, parameters):
        """Log-likelihood, up to a constant; zero at the injection. Returns a Python float."""
        full = self.full_parameters(parameters)
        total = 0.
        for detector, grid, data in zip(self.network.detectors, self.grids, self.data):
            residual = data - self._signal(detector, grid, full)
            total += np.sum(aux.scalar_product(residual, residual, detector, grid.frequencyvector))
        return float(-0.5 * total)

    def network_snr(self):
        """Optimal network SNR of the injection."""
        return float(np.sqrt(sum(
            np.sum(aux.scalar_product(data, data, detector, grid.frequencyvector))
            for detector, grid, data in zip(self.network.detectors, self.grids, self.data)
        )))


def bilby_likelihood(zero_noise_likelihood):
    """Wrap a :class:`ZeroNoiseLikelihood` as a ``bilby.Likelihood``.

    Bilby is only needed when this function is called. Parameters that the Bilby
    prior does not sample keep their injected values; Bilby's conversion functions
    (for example from chirp mass and mass ratio to component masses) can be applied
    through the prior's ``conversion_function``.
    """
    import bilby

    class GWFishLikelihood(bilby.Likelihood):

        def __init__(self, likelihood):
            super().__init__()
            self.gwfish_likelihood = likelihood

        def log_likelihood(self, parameters=None):
            # Bilby >= 2.8 passes the parameters; older versions set them on the object
            if parameters is None:
                parameters = self.parameters
            return self.gwfish_likelihood.log_likelihood(parameters)

        def log_likelihood_ratio(self, parameters=None):
            return self.log_likelihood(parameters) - self.noise_log_likelihood()

        def noise_log_likelihood(self):
            return 0.

    return GWFishLikelihood(zero_noise_likelihood)
