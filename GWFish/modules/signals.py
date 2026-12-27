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

  A signal with ``f0`` ends at the frequency ``max_frequency_cutoff``, if it has one (NaN or
  ``inf``: it does not end); signals without it never end before the end of the observation.
  For double white dwarfs, `dwd_merger_frequency` and `dwd_merger_frequency_of` give the end of
  the inspiral in the contact and Roche scenarios of Benetti et al. (2026), to use as
  ``max_frequency_cutoff``.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.fft import fft, next_fast_len

from . import auxiliary as aux
from . import constants as cst
from . import detection as det
from . import tabulated as tab
from . import waveforms as wf

SOLAR_RADIUS = 6.957e8  # m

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

# white dwarfs: Chandrasekhar mass (Msun) and mean molecular weight per electron
CHANDRASEKHAR_MASS = 1.44
MU_E = 2.

# at least this many samples per period of the detector's rotation
MIN_SAMPLES_PER_MODULATION_PERIOD = 64


@dataclass
class SignalGrid:
    """The frequency grid of a signal, and how its signal is computed.

    :attr frequencyvector: the frequencies, in Hz (1D)
    :attr method: ``'frequency_domain'`` (projection at t(f)), ``'time_domain'`` (signals with f0)
        or ``'broadband'`` (tabulated strains, see `GWFish.modules.tabulated`)
    :attr t_start, duration, n_samples, carrier, bins: the time series of a time-domain
        signal: start (GPS), length, number of samples, the frequency at which it is
        demodulated, and the indices of the Fourier bins that make up the grid
    :attr merger_time: for a signal with ``f0`` treated in the frequency domain, the
        time of merger from its frequency evolution (at the parameters the grid was made for)
    :attr t_observation_start: for such a signal, the start of its observation (geocent_time)
    :attr duration: for a time-domain signal, the length of the time series; for an f0 signal
        treated in the frequency domain, the time it is observed for
    :attr sweep: for an f0 signal, the change of its frequency during the observation
    :attr signal_end: for a time-domain signal that ends during the observation (at its end
        frequency), the time from its start to its end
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
    signal_end: Optional[float] = None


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


def white_dwarf_radius(mass):
    """Radius of a white dwarf of the given mass (Msun), in m.

    The mass-radius relation of a cold, fully degenerate star (Padmanabhan 2001), as used by
    Benetti et al. (2026, A&A, doi:10.1051/0004-6361/202556940), Eq. 2:
    R = 0.022 / mu_e (M / M_Ch)^(-1/3) [1 - (M / M_Ch)^(4/3)]^(1/2) R_sun, with mu_e = 2 and
    M_Ch = 1.44 Msun. It agrees with SeBa's to better than 1% above 0.5 Msun.
    """
    x = np.asarray(mass, dtype=float) / CHANDRASEKHAR_MASS
    with np.errstate(invalid='ignore', divide='ignore'):
        return 0.022 / MU_E * x ** (-1 / 3) * np.sqrt(1 - x ** (4 / 3)) * SOLAR_RADIUS


def roche_lobe_fraction(q):
    """Roche-lobe radius over the separation, for mass ratio q = donor / accretor (Eggleton 1983)."""
    q = np.asarray(q, dtype=float)
    return 0.49 * q ** (2 / 3) / (0.6 * q ** (2 / 3) + np.log(1 + q ** (1 / 3)))


def dwd_merger_frequency(mass_1, mass_2, scenario='contact', redshift=0.):
    """Gravitational-wave frequency at which the inspiral of a double white dwarf ends.

    The two scenarios of Benetti et al. (2026, A&A, doi:10.1051/0004-6361/202556940), Sect. 2.1:

    - ``'contact'``: the two white dwarfs touch, at the separation R(m1) + R(m2);
    - ``'roche'``: the lighter white dwarf fills its Roche lobe (Eggleton 1983), at the separation
      R(m_light) / r_L(m_light / m_heavy). This is the conservative choice; hydrodynamic
      simulations find the merger at two to three white-dwarf radii, between the two.

    The radii are from `white_dwarf_radius`, and the frequency is twice the Keplerian orbital
    frequency at that separation.

    :param mass_1, mass_2: source-frame masses in Msun (numbers or arrays)
    :param scenario: ``'contact'`` or ``'roche'``
    :param redshift: the frequency is divided by 1 + redshift (detector frame)
    :return: frequency in Hz; NaN where a mass is not between 0 and the Chandrasekhar mass
    """
    m1 = np.asarray(mass_1, dtype=float)
    m2 = np.asarray(mass_2, dtype=float)
    if scenario == 'contact':
        separation = white_dwarf_radius(m1) + white_dwarf_radius(m2)
    elif scenario == 'roche':
        light, heavy = np.minimum(m1, m2), np.maximum(m1, m2)
        separation = white_dwarf_radius(light) / roche_lobe_fraction(light / heavy)
    else:
        raise ValueError(f"scenario must be 'contact' or 'roche', not {scenario!r}")
    valid = (m1 > 0) & (m1 < CHANDRASEKHAR_MASS) & (m2 > 0) & (m2 < CHANDRASEKHAR_MASS)
    with np.errstate(invalid='ignore', divide='ignore'):
        frequency = np.sqrt(cst.G * (m1 + m2) * cst.Msol / separation ** 3) / np.pi / (1 + np.asarray(redshift))
    frequency = np.where(valid, frequency, np.nan)
    return frequency[()] if frequency.ndim == 0 else frequency


def dwd_merger_frequency_of(parameters, scenario='contact'):
    """`dwd_merger_frequency` of a signal or a population, in the detector frame.

    The masses can be given in any of GWFish's mass parameters; source-frame masses are those of
    ``mass_1_source`` and ``mass_2_source`` if given, else the detector-frame masses divided by
    1 + ``redshift`` (0 if not given).

    Example: end the signals of a population of double white dwarfs at contact

    ```
    >>> import pandas as pd
    >>> from GWFish.modules.signals import dwd_merger_frequency_of
    >>> population = pd.DataFrame({'mass_1': [0.6, 1.0], 'mass_2': [0.6, 0.8]})
    >>> population['max_frequency_cutoff'] = dwd_merger_frequency_of(population, 'contact')
    >>> print([f'{f * 1e3:.1f} mHz' for f in population['max_frequency_cutoff']])
    ['57.3 mHz', '115.1 mHz']

    ```

    :param parameters: a dict, pandas Series or DataFrame of signal parameters
    :param scenario: ``'contact'`` or ``'roche'``
    :return: the frequency in Hz (an array for a DataFrame); NaN where a mass is not between 0
        and the Chandrasekhar mass
    """
    local = aux.check_and_convert_to_mass_1_mass_2(parameters.copy() if hasattr(parameters, 'copy') else dict(parameters))
    keys = local.keys()
    redshift = local['redshift'] if 'redshift' in keys else 0.
    if 'mass_1_source' in keys and 'mass_2_source' in keys:
        m1, m2 = local['mass_1_source'], local['mass_2_source']
    else:
        m1, m2 = local['mass_1'] / (1 + redshift), local['mass_2'] / (1 + redshift)
    return dwd_merger_frequency(np.asarray(m1, dtype=float), np.asarray(m2, dtype=float), scenario,
                                np.asarray(redshift, dtype=float))


def _end_frequency(parameters):
    """The frequency at which a signal with f0 ends: its max_frequency_cutoff, or None."""
    cutoff = _get(parameters, 'max_frequency_cutoff')
    if cutoff is None or not np.isfinite(cutoff):
        return None
    return cutoff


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


def _frequency_domain_grid(parameters, detector, t_start=None, t_end=None, merger_time=None,
                           cutoff='parameters'):
    """(see `signal_grid`); cutoff: the end frequency (default: the parameter max_frequency_cutoff)"""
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
    if isinstance(cutoff, str):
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
    f_cut = _end_frequency(parameters)
    if f_cut is not None and f_cut <= f0 and (fdot is None or fdot >= 0):
        # the signal has ended before the observation starts
        return SignalGrid(np.zeros(0), 'time_domain', t_start=t0, duration=T, n_samples=0,
                          bins=np.zeros(0, dtype=int), sweep=0., signal_end=0.)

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
            return _frequency_domain_grid(parameters, detector, t_start=t0, merger_time=t0 + tau0,
                                          cutoff=f_cut)
        f_low, f_high = f0, float(frequency_at_time_to_merger(parameters, tau0 - T))

    # ends during the observation
    signal_end = None
    if f_cut is not None and f_cut < f_high:
        if fdot is not None:
            signal_end = (f_cut - f0) / fdot
        else:
            signal_end = tau0 - float(time_to_merger(parameters, f_cut))
        f_high = f_cut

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
                                      merger_time=t0 + tau0, cutoff=f_cut)

    carrier = 0.5 * (f_low + f_high)
    df = 1. / T
    if band_high > band_low:
        bins = np.arange(int(np.ceil((band_low - carrier) / df)), int(np.floor((band_high - carrier) / df)) + 1)
    else:
        bins = np.zeros(0, dtype=int)
    return SignalGrid(carrier + bins * df, 'time_domain', t_start=t0, duration=T,
                      n_samples=n_samples, carrier=carrier, bins=bins, sweep=f_high - f_low,
                      signal_end=signal_end)


def signal_grid(parameters, detector, waveform_model=None):
    """The frequency grid of a signal in a detector (see the module's description).

    :param waveform_model: a `GWFish.modules.tabulated.TabulatedStrain` gives the grid of that strain
    """
    if isinstance(waveform_model, tab.TabulatedStrain):
        return tab.broadband_grid(parameters, detector, waveform_model)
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
    if grid.signal_end is not None:
        # the signal has ended (at its end frequency); the end is that of the grid's parameters
        polarizations[since_start > grid.signal_end] = 0.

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
    :param waveform_model: the waveform model, for signals without f0 (see the module's description),
        or a `GWFish.modules.tabulated.TabulatedStrain`
    :param waveform_class: the waveform class, for signals without f0
    :param f_ref: reference frequency, for signals without f0
    :param grid: the grid to compute the signal on (default: the signal's own, from `signal_grid`);
        give it to compare signals with different parameters on the same frequencies
    :param long_wavelength_approx: for Earth detectors, see `GWFish.modules.detection.projection`
    :return: (signal of shape (number of frequencies, number of components), `SignalGrid`)
    """
    if grid is None:
        grid = signal_grid(parameters, detector, waveform_model)
    n_components = len(detector.components)

    if grid.method == 'broadband':
        if not isinstance(waveform_model, tab.TabulatedStrain):
            raise ValueError('A broadband grid needs a TabulatedStrain as waveform_model.')
        return tab.broadband_signal(parameters, detector, waveform_model, grid,
                                    long_wavelength_approx=long_wavelength_approx), grid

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
