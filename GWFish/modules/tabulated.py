"""Signals from tabulated strain data: simulated supernovae, numerical-relativity waveforms
and any other source given as time series rather than as a waveform model.

A `TabulatedStrain` holds the strain of a source as time series, in one of three forms:

- `TabulatedStrain.from_polarizations`: the polarizations h_+(t), h_x(t) seen from one direction,
  at a given distance. The viewing direction is fixed in the data, so ``theta_jn`` and ``phase``
  are not used.
- `TabulatedStrain.from_quadrupole`: the second time derivative of the source's mass quadrupole
  moment, Qdd_ij(t), in a frame fixed in space. The strain is computed for any line of sight,
  h_ij = 2 G / (c^4 d) Qdd_ij^TT.
- `TabulatedStrain.from_modes`: the l = 2 modes h_2m(t) of the strain at a given distance,
  h_+ - i h_x = sum_m h_2m(t) Y^{-2}_{2m}(theta, phi), with the spin-weighted spherical harmonics
  in LAL's convention. Modes that are not given are zero; for each m > 0 given without -m,
  h_{2,-m} = (-1)^m conj(h_{2m}), as for a mass quadrupole. A pure (2, +-2) source with
  h_{2,-2} = conj(h_22) has the angular dependence of a compact binary.

For the last two forms, the line of sight in the source's frame is given by the parameters
``theta_jn`` (polar angle) and ``phase`` (azimuth). ``psi`` rotates the polarization basis about the
line of sight, ``ra`` and ``dec`` place the source on the sky, ``geocent_time`` is the GPS time at
the geocenter of the series' time zero, and the strain is scaled to ``luminosity_distance`` (Mpc)
and stretched by ``redshift`` (optional): h(t) = (1 + z) (d_ref / d_L) h_ref(t / (1 + z)).

Use a strain in place of a waveform model, e.g. ``detector_signal(parameters, detector,
waveform_model=strain)`` or ``compute_network_errors(network, population, waveform_model=strain)``:
GWFish projects the time series onto each detector sample by sample, with the detector's antenna
pattern and its delay to the geocenter at each sample (so that the Earth's rotation and the Moon's
motion are included for signals of any length), and Fourier transforms the projected series.
This is available for Earth-based detectors (in the long-wavelength approximation) and lunar
detectors; detectors whose response depends on frequency (LISA's time-delay interferometry, or Earth
detectors without the long-wavelength approximation) are not supported yet.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.interpolate import CubicSpline

from . import constants as cst

# bounds on the delay between the geocenter and a detector (s): Earth radius, and the Earth-Moon
# distance plus the Moon's radius, over c, with a margin
MAX_DELAY = {'earth': 0.025, 'moon': 1.45}


def _uniform(times, series, dt=None):
    """Resample series (n, ...) given at increasing times onto a uniform grid (cubic spline)."""
    times = np.asarray(times, dtype=float)
    series = np.asarray(series)
    if times.ndim != 1 or len(times) < 4 or series.shape[0] != len(times):
        raise ValueError('The time series must have at least four samples, one per time.')
    steps = np.diff(times)
    if np.any(steps <= 0):
        raise ValueError('The times must be increasing.')
    if not np.all(np.isfinite(series)):
        raise ValueError('The time series contains values that are not finite.')
    if dt is None:
        dt = float(np.median(steps))
    if np.allclose(steps, dt, rtol=1e-6, atol=0) and dt == float(np.median(steps)):
        return times[0], dt, series
    n = int(np.floor((times[-1] - times[0]) / dt)) + 1
    uniform = times[0] + np.arange(n) * dt
    return times[0], dt, CubicSpline(times, series, axis=0)(uniform)


def _taper(series, window):
    """Taper series with half Hann windows covering the fractions `window` = (start, end) of it."""
    if window is None:
        return series
    start, end = (window, window) if np.isscalar(window) else window
    n = series.shape[0]
    taper = np.ones(n)
    for fraction, sl, flip in [(start, slice(None), False), (end, slice(None, None, -1), True)]:
        m = int(round(fraction * n))
        if m > 1:
            ramp = 0.5 * (1 - np.cos(np.pi * np.arange(m) / m))
            if flip:
                taper[n - m:] *= ramp[::-1]
            else:
                taper[:m] *= ramp
    shape = (-1,) + (1,) * (series.ndim - 1)
    return series * taper.reshape(shape)


def spin_weighted_harmonics_l2(theta, phi):
    """Y^{-2}_{2m}(theta, phi) for m = -2, ..., 2, in LAL's convention."""
    c, s = np.cos(theta), np.sin(theta)
    return {
        -2: np.sqrt(5 / (64 * np.pi)) * (1 - c) ** 2 * np.exp(-2j * phi),
        -1: np.sqrt(5 / (16 * np.pi)) * s * (1 - c) * np.exp(-1j * phi),
        0: np.sqrt(15 / (32 * np.pi)) * s ** 2,
        1: np.sqrt(5 / (16 * np.pi)) * s * (1 + c) * np.exp(1j * phi),
        2: np.sqrt(5 / (64 * np.pi)) * (1 + c) ** 2 * np.exp(2j * phi),
    }


class TabulatedStrain:
    """The strain of a source as time series; see the module's description.

    Make one with `from_polarizations`, `from_quadrupole` or `from_modes`. The series are resampled
    onto a uniform grid if they are not uniform (cubic spline; `dt` sets its step, by default the
    median step), and tapered with half Hann windows: `window` is the fraction of the duration that
    each end's taper covers, or a pair (start, end) of fractions; `window=None` tapers nothing. A
    series that does not start and end at zero needs a taper, since the Fourier transform otherwise
    sees a jump; one that ends in a merger or a collapse should get (start, 0.).

    :attr times: the uniform sample times (s), with 0 the time of ``geocent_time``
    :attr dt: their step (s)
    :attr distance: the distance (Mpc) of the tabulated strain (1 Mpc for `from_quadrupole`)
    :attr form: ``'polarizations'``, ``'quadrupole'`` or ``'modes'``
    """

    def __init__(self, form, t0, dt, data, distance):
        self.form = form
        self.dt = float(dt)
        self.distance = float(distance)
        self._data = data
        n = next(iter(data.values())).shape[0] if isinstance(data, dict) else data.shape[0]
        self.times = t0 + np.arange(n) * self.dt

    @classmethod
    def from_polarizations(cls, times, h_plus, h_cross, distance, window=0.01, dt=None):
        """Polarizations seen from one direction, at `distance` (Mpc)."""
        t0, dt, series = _uniform(times, np.stack([h_plus, h_cross], axis=-1), dt)
        return cls('polarizations', t0, dt, _taper(series, window), distance)

    @classmethod
    def from_quadrupole(cls, times, quadrupole_ddot, window=0.01, dt=None):
        """Second time derivative of the mass quadrupole moment, in SI units (kg m^2 / s^2).

        :param quadrupole_ddot: array of shape (n, 3, 3), or (n, 6) with the components
            xx, xy, xz, yy, yz, zz, in a frame fixed in space
        """
        q = np.asarray(quadrupole_ddot, dtype=float)
        if q.ndim == 2 and q.shape[1] == 6:
            xx, xy, xz, yy, yz, zz = q.T
            q = np.stack([np.stack([xx, xy, xz], -1), np.stack([xy, yy, yz], -1),
                          np.stack([xz, yz, zz], -1)], -2)
        if q.ndim != 3 or q.shape[1:] != (3, 3):
            raise ValueError('quadrupole_ddot must have shape (n, 3, 3) or (n, 6).')
        t0, dt, series = _uniform(times, q, dt)
        return cls('quadrupole', t0, dt, _taper(series, window), 1.)

    @classmethod
    def from_modes(cls, times, modes, distance, window=0.01, dt=None):
        """l = 2 modes of the strain at `distance` (Mpc).

        :param modes: dict {(2, m): complex array}; see the module's description
        """
        given = {}
        for (l, m), h in modes.items():
            if l != 2 or abs(m) > 2:
                raise ValueError(f'Only l = 2 modes are supported, not {(l, m)}.')
            given[m] = np.asarray(h, dtype=complex)
        for m in list(given):
            if m > 0 and -m not in given:
                given[-m] = (-1) ** m * np.conj(given[m])
        keys = sorted(given)
        t0, dt, series = _uniform(times, np.stack([given[m] for m in keys], axis=-1), dt)
        series = _taper(series, window)
        return cls('modes', t0, dt, {m: series[:, i] for i, m in enumerate(keys)}, distance)

    @property
    def duration(self):
        return self.times[-1] - self.times[0] + self.dt

    def polarizations(self, theta=0., phi=0.):
        """h_+, h_x at the strain's distance, for the line of sight (theta, phi) in the source's frame
        (not used for `from_polarizations`): two arrays of the length of `times`."""
        if self.form == 'polarizations':
            return self._data[:, 0], self._data[:, 1]
        if self.form == 'quadrupole':
            e_theta = np.array([np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta)])
            e_phi = np.array([-np.sin(phi), np.cos(phi), 0.])
            factor = cst.G / cst.c ** 4 / (self.distance * cst.Mpc)
            q = self._data
            h_plus = factor * (np.einsum('i,tij,j->t', e_theta, q, e_theta) - np.einsum('i,tij,j->t', e_phi, q, e_phi))
            h_cross = factor * 2 * np.einsum('i,tij,j->t', e_theta, q, e_phi)
            return h_plus, h_cross
        harmonics = spin_weighted_harmonics_l2(theta, phi)
        h = sum(self._data[m] * harmonics[m] for m in self._data)
        return h.real, -h.imag


@dataclass
class _BroadbandTiming:
    """Sampling of a broadband signal's detector series (made for the central parameters)."""
    geocent_time: float
    redshift: float


def broadband_grid(parameters, detector, strain):
    """The frequency grid of a tabulated strain in a detector (see `GWFish.modules.signals`)."""
    from .signals import SignalGrid
    _check_detector(detector)
    z = float(parameters.get('redshift', 0.)) if hasattr(parameters, 'get') else 0.
    dt = (1 + z) * strain.dt
    pad = int(np.ceil(MAX_DELAY[detector.location] / dt)) + 4
    n = next_fast_len(len(strain.times) + 2 * pad)
    tc = float(parameters['geocent_time'])
    t_start = tc + (1 + z) * strain.times[0] - pad * dt
    frequencies = rfftfreq(n, dt)
    bins = np.nonzero((frequencies >= detector.fmin) & (frequencies <= detector.fmax))[0]
    grid = SignalGrid(frequencies[bins], 'broadband', t_start=t_start, duration=n * dt, n_samples=n, bins=bins)
    grid.timing = _BroadbandTiming(tc, z)
    grid.pad = pad
    return grid


def _check_detector(detector):
    if detector.location not in MAX_DELAY:
        raise NotImplementedError(
            f'Tabulated strains are not supported yet for detector {detector.name} ({detector.location}), '
            f'whose response depends on frequency.')


def broadband_signal(parameters, detector, strain, grid, long_wavelength_approx=True):
    """Signal of a tabulated strain in a detector's components, on its grid."""
    from .detection import projection_earth, projection_moon
    _check_detector(detector)
    if detector.location == 'earth' and not long_wavelength_approx:
        raise NotImplementedError('Tabulated strains need the long-wavelength approximation for Earth detectors.')
    z = float(parameters.get('redshift', 0.)) if hasattr(parameters, 'get') else 0.
    if not np.isclose(z, grid.timing.redshift, rtol=0, atol=1e-12):
        raise ValueError('The redshift differs from that of the grid; make a grid for this redshift.')

    n, dt = grid.n_samples, grid.duration / grid.n_samples
    times = grid.t_start + np.arange(n) * dt

    theta = float(parameters.get('theta_jn', 0.))
    phi = float(parameters.get('phase', 0.))
    h_plus, h_cross = strain.polarizations(theta, phi)
    scale = (1 + z) * strain.distance / float(parameters['luminosity_distance'])
    padded = np.zeros((n, 2))
    padded[grid.pad:grid.pad + len(h_plus), 0] = scale * h_plus
    padded[grid.pad:grid.pad + len(h_plus), 1] = scale * h_cross
    spectrum = rfft(padded, axis=0)
    frequencies = rfftfreq(n, dt)

    # antenna patterns at each sample: the projections at zero frequency, of unit polarizations
    project = {'earth': projection_earth, 'moon': projection_moon}[detector.location]
    unit = np.zeros((n, 2))
    unit[:, 0] = 1.
    f_plus = project(parameters, detector, unit, times, frequencyvector=np.zeros(n)).real
    unit[:, 0], unit[:, 1] = 0., 1.
    f_cross = project(parameters, detector, unit, times, frequencyvector=np.zeros(n)).real

    # shift of geocent_time from that of the grid
    time_shift = float(parameters['geocent_time']) - grid.timing.geocent_time
    ra, dec = float(parameters['ra']), float(parameters['dec'])
    sample_index = np.arange(n)
    out = np.zeros((len(grid.bins), len(detector.components)), dtype=complex)
    for k, component in enumerate(detector.components):
        # delay of the component with respect to the geocenter, at each sample
        delay = component.ephem.phase_term(ra, dec, times, 1 / (2 * np.pi)) + time_shift
        mean_delay = float(np.mean(delay))
        # the mean delay exactly, by a phase in the frequency domain; its change over the
        # signal by cubic interpolation
        shifted = irfft(spectrum * np.exp(-2j * np.pi * frequencies * mean_delay)[:, np.newaxis], n=n, axis=0)
        residual = (delay - mean_delay) / dt
        if np.any(residual != 0):
            shifted = CubicSpline(sample_index, shifted, axis=0)(sample_index - residual)
        series = f_plus[:, k] * shifted[:, 0] + f_cross[:, k] * shifted[:, 1]
        out[:, k] = rfft(series)[grid.bins] * dt

    # the series starts at t_start
    return out * np.exp(-2j * np.pi * np.mod(grid.frequencyvector * grid.t_start, 1.))[:, np.newaxis]
