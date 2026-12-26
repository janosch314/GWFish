"""Detector signals on frequency grids made for each signal.

`detector_signal` is the one function that gives the signal of a source in a detector,
together with the frequency grid it is given on. All of GWFish's SNR, Fisher-matrix,
horizon and likelihood calculations go through it.

There are two kinds of signals:

- Signals without an ``f0`` parameter (compact binaries up to merger): ``geocent_time`` is
  the time of merger. The frequency-domain waveform is projected onto the detector at the
  time t(f) when the signal has frequency f. For a detector with a ``mission_lifetime`` the
  grid starts at the frequency of the signal at ``geocent_time - mission_lifetime``, and it
  ends at the detector's ``fmax`` or at the parameter ``max_frequency_cutoff``. The grid
  has the detector's spacing (``geometric`` with ``npoints`` points, or ``linear`` with ``df``,
  with at least `MIN_LINEAR_GRID_POINTS` points).

- Signals with an ``f0`` parameter (e.g. double white dwarfs): ``f0`` is the gravitational-wave
  frequency at ``geocent_time``, the start of the observation, which lasts the detector's
  ``mission_lifetime``. The frequency evolves as in general relativity (leading order, from
  the chirp mass), or linearly with the parameter ``fdot`` if it is given. Such signals evolve
  so slowly that the detector's motion (the Moon's rotation and orbit, a constellation's
  orbit around the Sun) modulates them within a frequency bin's worth of their evolution,
  so t(f) is not defined. Their strain is therefore simulated in the time domain, projected
  onto the detector sample by sample (with the detector's response at the instantaneous
  frequency), and Fourier transformed. The grid is uniform, with spacing 1 / mission_lifetime,
  and covers the frequency evolution, the Doppler width and the modulation sidebands.
  A signal that would need more than `MAX_TIME_DOMAIN_SAMPLES` samples, or that merges during
  the observation, chirps fast enough for t(f) to hold: it is computed in the stationary-phase
  approximation of the same model, projected at t(f), on a grid from f0 to the frequency at the
  end of the observation (or the detector's ``fmax``).
  Both treatments use the leading-order quasi-circular inspiral (amplitude and frequency
  evolution from the chirp mass; with ``fdot``, a linear frequency evolution and only the
  time-domain treatment), and ``phase`` is the phase at ``geocent_time``: the waveform model
  passed to `detector_signal` is not used for signals with ``f0``.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.fft import fft, next_fast_len

from . import auxiliary as aux
from . import constants as cst
from . import detection as det
from . import waveforms as wf

# at most this many time samples for a signal with an f0 parameter
MAX_TIME_DOMAIN_SAMPLES = 2 ** 22

# bound on the detector's speed relative to the Solar System barycentre, over c
# (orbit around the Sun 29.8 km/s, of the Moon around the Earth 1.0 km/s, Earth rotation 0.5 km/s)
MAX_SPEED_OVER_C = 1.2e-4

# modulations of the antenna pattern: period of the detector's rotation, and the number
# of its harmonics that the frequency grid covers on either side of the signal
MODULATION_PERIOD = {
    'earth': cst.sidereal_day * 3600.,
    'moon': cst.lunar_sidereal_period * 3600.,
    'solarorbit': 3.15581e7,
}
MODULATION_HARMONICS = 8

# the grid extends at least this many bins on either side of the signal (the observation's
# finite length spreads the signal over neighbouring bins)
MIN_HALF_BAND_BINS = 500

# a linear grid narrower than the detector's band has at least this many points
MIN_LINEAR_GRID_POINTS = 1000

# at least this many samples per period of the detector's rotation
MIN_SAMPLES_PER_MODULATION_PERIOD = 64


@dataclass
class SignalGrid:
    """The frequency grid of a signal, and how its signal is computed.

    :attr frequencyvector: the frequencies, in Hz (1D)
    :attr method: ``'frequency_domain'`` (projection at t(f)) or ``'time_domain'``
    :attr t_start, duration, n_samples, carrier, bins: the time series of a time-domain
        signal: start (GPS), length, number of samples, the frequency at which it is
        demodulated, and the indices of the Fourier bins that make up the grid
    :attr merger_time: for a signal with ``f0`` treated in the frequency domain, the
        time of merger from its frequency evolution (at the parameters the grid was made for)
    :attr t_observation_start: for such a signal, the start of its observation (geocent_time)
    :attr duration: for a time-domain signal, the length of the time series; for an f0 signal
        treated in the frequency domain, the time it is observed for
    :attr sweep: for an f0 signal, the change of its frequency during the observation
    """
    frequencyvector: np.ndarray
    method: str
    t_start: Optional[float] = None
    duration: Optional[float] = None
    n_samples: Optional[int] = None
    carrier: Optional[float] = None
    bins: Optional[np.ndarray] = None
    merger_time: Optional[float] = None
    t_observation_start: Optional[float] = None
    sweep: Optional[float] = None


def has_f0(parameters):
    """Whether the signal has an ``f0`` parameter (NaN counts as absent)."""
    value = _get(parameters, 'f0')
    return value is not None and np.isfinite(value)


def _get(parameters, key):
    value = parameters.get(key, None) if hasattr(parameters, 'get') else None
    if value is None:
        return None
    return float(value)


def _fdot(parameters):
    value = _get(parameters, 'fdot')
    if value is None or not np.isfinite(value):
        return None
    return value


def chirp_mass_seconds(parameters):
    """Detector-frame chirp mass, G Mc / c^3, in seconds."""
    local = aux.check_and_convert_to_mass_1_mass_2(dict(parameters))
    m1 = float(local['mass_1']) * cst.Msol
    m2 = float(local['mass_2']) * cst.Msol
    return cst.G * (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2 / cst.c ** 3


def time_to_merger(parameters, frequency):
    """Time from frequency `frequency` to merger, at leading post-Newtonian order (as t_of_f_PN)."""
    mc = chirp_mass_seconds(parameters)
    return 5. / (256. * np.pi ** (8 / 3)) / mc ** (5 / 3) / np.asarray(frequency) ** (8 / 3)


def frequency_at_time_to_merger(parameters, tau):
    """Gravitational-wave frequency at time `tau` before merger (inverse of `time_to_merger`)."""
    mc = chirp_mass_seconds(parameters)
    return (5. / (256. * np.pi ** (8 / 3)) / mc ** (5 / 3) / np.asarray(tau)) ** (3 / 8)


def frequency_grid(detector, f_low, f_high):
    """A grid from f_low to f_high (within the detector's band) with the detector's spacing.

    The detector's own grid when the range covers its whole band; empty if the range is
    outside the band.
    """
    if f_low <= detector.fmin and f_high >= detector.fmax:
        return np.reshape(detector.frequencyvector, -1).copy()
    f_low = max(f_low, detector.fmin)
    f_high = min(f_high, detector.fmax)
    if not f_high > f_low:
        return np.zeros(0)
    if detector.spacing == 'linear':
        # the detector's spacing, or finer for a narrow range
        n = max(int((f_high - f_low) / detector.df) + 1, MIN_LINEAR_GRID_POINTS)
        return np.linspace(f_low, f_high, n)
    return np.geomspace(f_low, f_high, num=detector.npoints)


def _frequency_domain_grid(parameters, detector, t_start=None, t_end=None, merger_time=None):
    """(see `signal_grid`)"""
    """Grid of a signal that merges at `merger_time` (default: geocent_time), observed from
    t_start (default: merger_time - mission_lifetime) to t_end."""
    tc = float(parameters['geocent_time']) if merger_time is None else merger_time
    if t_start is None and detector.mission_lifetime is not None:
        t_start = tc - detector.mission_lifetime
    f_low, f_high = detector.fmin, detector.fmax
    if t_start is not None:
        f_low = max(f_low, float(frequency_at_time_to_merger(parameters, tc - t_start)))
    if t_end is not None and t_end < tc:
        f_high = min(f_high, float(frequency_at_time_to_merger(parameters, tc - t_end)))
    cutoff = _get(parameters, 'max_frequency_cutoff')
    if cutoff is not None and np.isfinite(cutoff):
        f_high = min(f_high, cutoff)
    grid = SignalGrid(frequency_grid(detector, f_low, f_high), 'frequency_domain', merger_time=merger_time)
    if merger_time is not None:
        # an f0 signal: observed from t_start (geocent_time) until merger or the end of the observation
        grid.t_observation_start = t_start
        grid.duration = min(tc, t_end if t_end is not None else tc) - t_start
        grid.sweep = (grid.frequencyvector[-1] - grid.frequencyvector[0]) if len(grid.frequencyvector) else 0.
    return grid


def _f0_grid(parameters, detector):
    T = detector.mission_lifetime
    if T is None:
        raise ValueError(
            f"Signals with an f0 parameter are simulated over the detector's mission_lifetime, "
            f"which detector {detector.name} does not have.")
    t0 = float(parameters['geocent_time'])
    f0 = float(parameters['f0'])
    fdot = _fdot(parameters)

    if fdot is not None:
        f_end = f0 + fdot * T
        if f_end <= 0:
            raise ValueError(f'With f0 = {f0} Hz and fdot = {fdot} Hz/s the frequency reaches zero '
                             f'within the observation.')
        f_low, f_high = min(f0, f_end), max(f0, f_end)
        tau0 = None
    else:
        tau0 = float(time_to_merger(parameters, f0))
        if tau0 <= T:
            # merges during the observation
            return _frequency_domain_grid(parameters, detector, t_start=t0, merger_time=t0 + tau0)
        f_low, f_high = f0, float(frequency_at_time_to_merger(parameters, tau0 - T))

    period = MODULATION_PERIOD[detector.location]
    half_band = max(MAX_SPEED_OVER_C * f_high + MODULATION_HARMONICS / period, MIN_HALF_BAND_BINS / T)
    band_low = max(f_low - half_band, detector.fmin)
    band_high = min(f_high + half_band, detector.fmax)

    # sampling: twice the full band (complex samples), and resolving the detector's rotation
    full_band = f_high - f_low + 2 * half_band
    dt = min(0.5 / full_band, period / MIN_SAMPLES_PER_MODULATION_PERIOD)
    n_samples = next_fast_len(int(np.ceil(T / dt)))
    if n_samples > MAX_TIME_DOMAIN_SAMPLES:
        if tau0 is None:
            raise ValueError(
                f'The signal with f0 = {f0} Hz and fdot = {fdot} Hz/s sweeps {f_high - f_low:.3g} Hz '
                f'during the observation, which would take {n_samples} time samples '
                f'(at most {MAX_TIME_DOMAIN_SAMPLES}).')
        return _frequency_domain_grid(parameters, detector, t_start=t0, t_end=t0 + T,
                                      merger_time=t0 + tau0)

    carrier = 0.5 * (f_low + f_high)
    df = 1. / T
    if band_high > band_low:
        bins = np.arange(int(np.ceil((band_low - carrier) / df)), int(np.floor((band_high - carrier) / df)) + 1)
    else:
        bins = np.zeros(0, dtype=int)
    return SignalGrid(carrier + bins * df, 'time_domain', t_start=t0, duration=T,
                      n_samples=n_samples, carrier=carrier, bins=bins, sweep=f_high - f_low)


def signal_grid(parameters, detector):
    """The frequency grid of a signal in a detector (see the module's description)."""
    if has_f0(parameters):
        return _f0_grid(parameters, detector)
    return _frequency_domain_grid(parameters, detector)


def as_merger_parameters(parameters):
    """Parameters of an f0 signal treated in the frequency domain: geocent_time becomes the
    time of merger, from f0 at geocent_time and the frequency evolution."""
    local = dict(parameters)
    t0 = float(local['geocent_time'])
    local['geocent_time'] = t0 + float(time_to_merger(local, float(local['f0'])))
    local.pop('f0', None)
    local.pop('fdot', None)
    return local


def stationary_phase_polarizations(parameters, frequencies):
    """Polarizations of a signal with f0 (no fdot) in the stationary-phase approximation.

    The same leading-order inspiral as `time_domain_polarizations`, whose phase is `phase` at
    geocent_time, where the frequency is f0.

    :return: (polarizations (n, 2), time of each frequency t(f), GPS)
    """
    local = aux.check_and_convert_to_mass_1_mass_2(dict(parameters))
    f0 = float(local['f0'])
    t0 = float(local['geocent_time'])
    mc = chirp_mass_seconds(local)
    frequencies = np.reshape(frequencies, -1)
    tau0 = float(time_to_merger(local, f0))
    ratio = (f0 / frequencies) ** (8 / 3)
    since_start = tau0 * (1 - ratio)
    # phase at t(f), in cycles since geocent_time
    cycles = 1.6 * f0 * tau0 * (1 - (f0 / frequencies) ** (5 / 3))
    fdot = 96. / 5. * np.pi ** (8 / 3) * mc ** (5 / 3) * frequencies ** (11 / 3)
    phase = float(local['phase']) + 2 * np.pi * (cycles - frequencies * since_start
                                                  - np.mod(frequencies * t0, 1.)) + np.pi / 4
    amplitude = 4. * cst.c * mc ** (5 / 3) * (np.pi * frequencies) ** (2 / 3) \
        / (float(local['luminosity_distance']) * cst.Mpc) * 0.5 / np.sqrt(fdot)
    cos_iota = np.cos(float(local['theta_jn']))
    polarizations = np.stack([amplitude * 0.5 * (1 + cos_iota ** 2), amplitude * cos_iota * -1.j], axis=-1) \
        * np.exp(1.j * phase)[:, np.newaxis]
    return polarizations, t0 + since_start


def time_domain_polarizations(parameters, times):
    """Plus and cross polarizations of a signal with an f0 parameter, as complex samples.

    The real polarizations are h_+ = Re[2 P_+], h_x = Re[2 P_x], with P the returned columns:
    the factor 1/2 makes the Fourier transform of P the positive-frequency part of that of h,
    in GWFish's convention (exp(-2 pi i f t)). The phase is given relative to
    2 pi `carrier` (t - t_start), see `time_domain_signal`.

    :param times: times since geocent_time (the start of the observation)
    :return: (polarizations (n, 2) without the carrier, instantaneous frequency (n,), phase (n,) in cycles)
    """
    local = aux.check_and_convert_to_mass_1_mass_2(dict(parameters))
    f0 = float(local['f0'])
    fdot = _fdot(local)
    mc = chirp_mass_seconds(local)
    if fdot is not None:
        frequency = f0 + fdot * times
        cycles = f0 * times + 0.5 * fdot * times ** 2
    else:
        tau0 = float(time_to_merger(local, f0))
        log_remaining = np.log1p(-times / tau0)
        frequency = f0 * np.exp(-0.375 * log_remaining)
        cycles = 1.6 * f0 * tau0 * (-np.expm1(0.625 * log_remaining))

    amplitude = 4. * cst.c * mc ** (5 / 3) * (np.pi * frequency) ** (2 / 3) \
        / (float(local['luminosity_distance']) * cst.Mpc)
    cos_iota = np.cos(float(local['theta_jn']))
    polarizations = np.stack([
        0.5 * amplitude * 0.5 * (1 + cos_iota ** 2),
        0.5 * amplitude * cos_iota * -1.j,
    ], axis=-1)
    return polarizations, frequency, cycles


def time_domain_signal(parameters, detector, grid):
    """Signal of an f0 source on its grid, from the projected time series."""
    n = grid.n_samples
    if len(grid.bins) and 2 * max(-grid.bins[0], grid.bins[-1]) >= n:
        raise ValueError('The frequency grid is wider than the band its time series samples.')
    dt = grid.duration / n
    since_start = np.arange(n) * dt
    times = grid.t_start + since_start

    polarizations, frequency, cycles = time_domain_polarizations(parameters, since_start)
    phase = float(parameters['phase']) + 2 * np.pi * (cycles - grid.carrier * since_start)
    polarizations = polarizations * np.exp(1.j * phase)[:, np.newaxis]

    local = dict(parameters)
    project = {'moon': det.projection_moon, 'solarorbit': det.projection_solarorbit,
               'earth': det.projection_earth}[detector.location]
    series = project(local, detector, polarizations, times, slice(None),
                     frequencyvector=frequency[:, np.newaxis])

    spectrum = fft(series, axis=0)[np.mod(grid.bins, n)] * dt
    # the time series starts at t_start
    shift = np.exp(-2.j * np.pi * np.mod(grid.frequencyvector * grid.t_start, 1.))
    return spectrum * shift[:, np.newaxis]


def detector_signal(parameters, detector, waveform_model=wf.DEFAULT_WAVEFORM_MODEL,
                    waveform_class=wf.LALFD_Waveform, f_ref=wf.DEFAULT_F_REF, grid=None,
                    long_wavelength_approx=True):
    """Signal of a source in the components of a detector, on the signal's own frequency grid.

    Example usage:

    ```
    >>> import numpy as np
    >>> from GWFish.modules.detection import Detector, SNR
    >>> from GWFish.modules.signals import detector_signal
    >>> lgwa = Detector('LGWA')
    >>> dwd = {'mass_1': 0.6, 'mass_2': 0.6, 'luminosity_distance': 1e-3, 'f0': 5e-3,
    ...        'theta_jn': 1., 'ra': 1., 'dec': 0.5, 'psi': 0.3, 'phase': 0.,
    ...        'geocent_time': 1.4e9}
    >>> signal, grid = detector_signal(dwd, lgwa)
    >>> snr = np.sqrt(np.sum(SNR(lgwa, signal, frequencyvector=grid.frequencyvector) ** 2))

    ```

    :param parameters: the signal's parameters (dict or pandas Series)
    :param detector: a `Detector`
    :param waveform_model: the waveform model, for signals without f0 (see the module's description)
    :param waveform_class: the waveform class, for signals without f0
    :param f_ref: reference frequency, for signals without f0
    :param grid: the grid to compute the signal on (default: the signal's own, from `signal_grid`);
        give it to compare signals with different parameters on the same frequencies
    :param long_wavelength_approx: for Earth detectors, see `GWFish.modules.detection.projection`
    :return: (signal of shape (number of frequencies, number of components), `SignalGrid`)
    """
    if grid is None:
        grid = signal_grid(parameters, detector)
    n_components = len(detector.components)

    if grid.method == 'time_domain':
        if len(grid.frequencyvector) == 0:
            return np.zeros((0, n_components), dtype=complex), grid
        return time_domain_signal(parameters, detector, grid), grid

    if len(grid.frequencyvector) < 2:
        return np.zeros((len(grid.frequencyvector), n_components), dtype=complex), grid
    if grid.merger_time is not None:
        # an f0 signal that chirps fast: stationary-phase approximation of the same model
        polarizations, t_of_f = stationary_phase_polarizations(parameters, grid.frequencyvector)
        signal = det.projection(parameters, detector, polarizations, t_of_f,
                                frequencyvector=grid.frequencyvector,
                                long_wavelength_approx=long_wavelength_approx, time_window=False)
        return signal, grid

    data_params = {'frequencyvector': grid.frequencyvector[:, np.newaxis], 'f_ref': f_ref}
    waveform = waveform_class(waveform_model, parameters, data_params)
    polarizations = waveform()
    signal = det.projection(parameters, detector, polarizations, waveform.t_of_f,
                            frequencyvector=grid.frequencyvector,
                            long_wavelength_approx=long_wavelength_approx, time_window=False)
    return signal, grid
