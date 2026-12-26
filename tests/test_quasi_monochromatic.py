"""Signals with an f0 parameter (double white dwarfs and other slowly evolving binaries),
and the frequency grids of individual signals (GWFish.modules.signals)."""
import warnings

import numpy as np
import pytest
from hypothesis import given, settings

from GWFish.modules import signals as sg
from GWFish.modules.detection import Detector, SNR, projection
from GWFish.modules.fishermatrix import FisherMatrix, compute_detector_fisher, invertSVD, sky_localization_area
from GWFish.modules.horizon import compute_SNR
from GWFish.modules.waveforms import LALFD_Waveform, t_of_f_PN

from .test_horizon import extrinsic

DETECTORS = ['LGWA', 'LISA']
FISHER_PARAMETERS = ['f0', 'chirp_mass', 'luminosity_distance', 'theta_jn', 'ra', 'dec', 'psi', 'phase']


@pytest.fixture(scope='module', params=DETECTORS, ids=DETECTORS)
def low_frequency_detector(request):
    # defined here so that the ephemeris are not recomputed every iteration
    return Detector(request.param)


def dwd(**changes):
    """A 0.6 + 0.6 Msun double white dwarf at 1 kpc, at 5 mHz at the start of the observation."""
    params = {
        'chirp_mass': 0.5223, 'mass_ratio': 1., 'luminosity_distance': 1e-3, 'f0': 5e-3,
        'theta_jn': 1., 'ra': 1., 'dec': 0.5, 'psi': 0.3, 'phase': 0., 'geocent_time': 1.4e9,
    }
    params.update(changes)
    return params


def snr(detector, signal, grid):
    return np.sqrt(np.sum(SNR(detector, signal, frequencyvector=grid.frequencyvector) ** 2))


@given(extrinsic())
@settings(max_examples=10, deadline=None)
def test_f0_signal(low_frequency_detector, extrinsic):
    right_ascension, declination, polarization, gps_time, theta_jn, phase = extrinsic
    T = low_frequency_detector.mission_lifetime
    # the observation ends at gps_time (within LGWA's stored lunar frame)
    params = dwd(ra=right_ascension, dec=declination, psi=polarization, theta_jn=theta_jn,
                 phase=phase, geocent_time=gps_time - T)

    signal, grid = sg.detector_signal(params, low_frequency_detector)

    assert grid.method == 'time_domain'
    # uniform grid with the resolution of the observation, around the signal
    assert np.allclose(np.diff(grid.frequencyvector), 1 / T, rtol=1e-9, atol=0)
    f_end = sg.frequency_at_time_to_merger(params, sg.time_to_merger(params, params['f0']) - T)
    assert grid.frequencyvector[0] < params['f0'] < f_end < grid.frequencyvector[-1]
    assert np.all(np.isfinite(signal))
    assert snr(low_frequency_detector, signal, grid) > 0


def test_parseval(low_frequency_detector):
    """The grid holds (almost) all of the projected time series' energy."""
    params = dwd()
    signal, grid = sg.detector_signal(params, low_frequency_detector)

    n = grid.n_samples
    dt = grid.duration / n
    since_start = np.arange(n) * dt
    polarizations, frequency, cycles = sg.time_domain_polarizations(params, since_start)
    polarizations = polarizations * np.exp(1j * (params['phase'] + 2 * np.pi * (cycles - grid.carrier * since_start)))[:, None]
    project = {'moon': sg.det.projection_moon, 'solarorbit': sg.det.projection_solarorbit}[low_frequency_detector.location]
    series = project(params, low_frequency_detector, polarizations, grid.t_start + since_start, slice(None),
                     frequencyvector=frequency[:, None])

    energy_time = np.sum(np.abs(series) ** 2) * dt
    energy_frequency = np.sum(np.abs(signal) ** 2) / grid.duration
    assert energy_frequency == pytest.approx(energy_time, rel=1e-4)


def test_converged(low_frequency_detector):
    """A wider band or finer sampling does not change the SNR."""
    params = dwd()
    reference = snr(low_frequency_detector, *sg.detector_signal(params, low_frequency_detector))

    grid = sg.signal_grid(params, low_frequency_detector)
    finer = sg.SignalGrid(**{**grid.__dict__, 'n_samples': 4 * grid.n_samples})
    assert snr(low_frequency_detector, *sg.detector_signal(params, low_frequency_detector, grid=finer)) \
        == pytest.approx(reference, rel=1e-5)

    wider = sg.SignalGrid(**{**grid.__dict__, 'n_samples': 4 * grid.n_samples,
                             'bins': np.arange(grid.bins[0] - 3000, grid.bins[-1] + 3001)})
    wider.frequencyvector = grid.carrier + wider.bins / grid.duration
    assert snr(low_frequency_detector, *sg.detector_signal(params, low_frequency_detector, grid=wider)) \
        == pytest.approx(reference, rel=1e-4)


def test_fisher_frequency_bound(low_frequency_detector):
    """f0 error of a phase that is quadratic in time with free phase, f0 and fdot (here: the
    chirp mass), at the start of the observation: sqrt(192) / (2 pi SNR T). The detector's
    motion adds a little information (LISA)."""
    params = dwd()
    fisher, snr_square = compute_detector_fisher(low_frequency_detector, params, FISHER_PARAMETERS)
    covariance, _ = invertSVD(fisher)
    sigma_f0 = np.sqrt(covariance[0, 0])

    bound = np.sqrt(192) / (2 * np.pi * np.sqrt(snr_square) * low_frequency_detector.mission_lifetime)
    assert 0.85 < sigma_f0 / bound < 1.05


@pytest.mark.parametrize('f0, chirp_mass', [(0.02, 1.0), (0.03, 1.0)])
def test_time_domain_matches_stationary_phase(f0, chirp_mass):
    """Where the signal chirps fast enough for t(f) (stationary time 1/sqrt(fdot) much shorter
    than a year), both treatments of f0 signals agree."""
    detector = Detector('LISA')
    params = dwd(f0=f0, chirp_mass=chirp_mass, luminosity_distance=1., theta_jn=0.7, ra=2.1,
                 dec=-0.4, psi=0.9, phase=0.3, geocent_time=1.45e9)
    T = detector.mission_lifetime
    t0 = params['geocent_time']
    tau0 = float(sg.time_to_merger(params, f0))

    time_domain = sg.signal_grid(params, detector)
    stationary_phase = sg._frequency_domain_grid(params, detector, t_start=t0, t_end=t0 + T, merger_time=t0 + tau0)
    assert time_domain.method == 'time_domain'

    results = []
    for grid in [time_domain, stationary_phase]:
        signal, _ = sg.detector_signal(params, detector, grid=grid)
        fisher = FisherMatrix('TaylorF2', params, FISHER_PARAMETERS, detector, waveform_class=LALFD_Waveform,
                              grid=grid).fm
        covariance, _ = invertSVD(fisher)
        errors = np.sqrt(np.diag(covariance))
        sky = sky_localization_area(covariance, params['dec'], 4, 5)
        results.append(np.concatenate([[snr(detector, signal, grid)], errors, [sky]]))

    np.testing.assert_allclose(results[0], results[1], rtol=1e-2)


def test_fdot_parameter():
    """fdot equal to that of general relativity at f0 gives (almost) the same signal; fdot is
    a Fisher parameter of its own."""
    detector = Detector('LISA')
    params = dwd()
    tau0 = float(sg.time_to_merger(params, params['f0']))
    with_fdot = dwd(fdot=3 / 8 * params['f0'] / tau0)

    assert snr(detector, *sg.detector_signal(with_fdot, detector)) \
        == pytest.approx(snr(detector, *sg.detector_signal(params, detector)), rel=1e-4)

    fisher, _ = compute_detector_fisher(detector, with_fdot, ['f0', 'fdot', 'luminosity_distance', 'phase'])
    covariance, _ = invertSVD(fisher)
    assert np.all(np.isfinite(covariance)) and np.all(np.diag(covariance) > 0)


def test_f0_signal_that_merges():
    """An f0 signal that merges during the observation is computed at t(f), from f0 up."""
    detector = Detector('LGWA')
    params = dwd(chirp_mass=1.2, f0=0.2, luminosity_distance=10., geocent_time=1.5e9)
    assert sg.time_to_merger(params, params['f0']) < detector.mission_lifetime

    signal, grid = sg.detector_signal(params, detector)
    assert grid.method == 'frequency_domain'
    assert grid.frequencyvector[0] == pytest.approx(params['f0'])
    assert grid.frequencyvector[-1] == pytest.approx(detector.fmax)
    assert np.all(signal[:-1] != 0)


def test_f0_needs_mission_lifetime():
    with pytest.raises(ValueError, match='mission_lifetime'):
        sg.detector_signal(dwd(f0=10.), Detector('ET_Sardinia'))


def test_nan_f0_is_a_signal_without_f0():
    """In a population with f0 for some signals only, NaN means: no f0."""
    detector = Detector('LISA')
    params = {'mass_1': 3e5, 'mass_2': 2e5, 'luminosity_distance': 1e4, 'theta_jn': 1., 'ra': 1., 'dec': 0.5,
              'psi': 0.3, 'phase': 0., 'geocent_time': 1.4e9}
    s1, g1 = sg.detector_signal(params, detector, waveform_model='IMRPhenomD')
    s2, g2 = sg.detector_signal({**params, 'f0': np.nan}, detector, waveform_model='IMRPhenomD')
    assert g2.method == 'frequency_domain'
    np.testing.assert_array_equal(s1, s2)


def test_lifetime_cut():
    """A merging signal's grid starts at its frequency at geocent_time - mission_lifetime, and the
    SNR changes continuously with the lifetime."""
    detector = Detector('LGWA')
    params = {'mass_1': 1.4, 'mass_2': 1.4, 'luminosity_distance': 100., 'theta_jn': 1., 'ra': 1., 'dec': 0.5,
              'psi': 0.3, 'phase': 0., 'geocent_time': 1.8e9}
    snrs = []
    for lifetime in [1e7, 1.001e7]:
        detector.mission_lifetime = lifetime
        signal, grid = sg.detector_signal(params, detector, waveform_model='TaylorF2')
        assert t_of_f_PN(params, grid.frequencyvector[:1])[0] == pytest.approx(params['geocent_time'] - lifetime,
                                                                               abs=1e-3)
        assert np.all(signal != 0)
        snrs.append(snr(detector, signal, grid))
    # the extra 1e4 s add a little SNR at the lowest frequencies
    assert 0 < snrs[1] / snrs[0] - 1 < 1e-2


def test_redefine_tf_vectors_is_deprecated():
    detector = Detector('LISA')
    with pytest.warns(DeprecationWarning, match='redefine_tf_vectors'):
        compute_SNR(dwd(), detector, redefine_tf_vectors=True)


@pytest.mark.parametrize('m1, m2, contact, roche', [(0.6, 0.6, 57.3e-3, 37.8e-3), (1.0, 0.8, 115.1e-3, 59.1e-3)])
def test_dwd_merger_frequency(m1, m2, contact, roche):
    """The contact and Roche scenarios of Benetti et al. (2026)."""
    assert sg.dwd_merger_frequency(m1, m2, 'contact') == pytest.approx(contact, abs=1e-4)
    assert sg.dwd_merger_frequency(m1, m2, 'roche') == pytest.approx(roche, abs=1e-4)
    for scenario in ['contact', 'roche']:
        assert sg.dwd_merger_frequency(m1, m2, scenario) == sg.dwd_merger_frequency(m2, m1, scenario)
        assert sg.dwd_merger_frequency(m1, m2, scenario, redshift=0.1) \
            == pytest.approx(sg.dwd_merger_frequency(m1, m2, scenario) / 1.1)
    assert np.isnan(sg.dwd_merger_frequency(1.5, 0.8))
    with pytest.raises(ValueError):
        sg.dwd_merger_frequency(m1, m2, 'tidal')


def test_dwd_merger_frequency_of():
    """Any of GWFish's mass parameters, for a signal or a population."""
    import pandas as pd
    m1, m2 = 1.0, 0.8
    expected = sg.dwd_merger_frequency(m1, m2, 'contact')
    chirp_mass = (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2
    assert sg.dwd_merger_frequency_of({'mass_1': m1, 'mass_2': m2}) == pytest.approx(expected)
    assert sg.dwd_merger_frequency_of({'chirp_mass': chirp_mass, 'mass_ratio': m2 / m1}) == pytest.approx(expected)
    assert sg.dwd_merger_frequency_of({'mass_1_source': m1, 'mass_2_source': m2, 'redshift': 0.01}) \
        == pytest.approx(expected / 1.01)
    population = pd.DataFrame({'mass_1': [m1, 0.6], 'mass_2': [m2, 0.6]})
    np.testing.assert_allclose(sg.dwd_merger_frequency_of(population, 'roche'),
                               sg.dwd_merger_frequency([m1, 0.6], [m2, 0.6], 'roche'))


def test_cutoff_ends_time_domain_signal():
    """A signal with f0 ends at max_frequency_cutoff: ending halfway through LISA's observation
    (two of its four years), it keeps half of its SNR squared."""
    detector = Detector('LISA')
    T = detector.mission_lifetime
    params = dwd(fdot=1e-15)
    cutoff = params['f0'] + params['fdot'] * T / 2

    full, full_grid = sg.detector_signal(params, detector)
    ended, grid = sg.detector_signal({**params, 'max_frequency_cutoff': cutoff}, detector)

    assert grid.signal_end == pytest.approx(T / 2)
    assert grid.frequencyvector[-1] > cutoff  # the grid still covers the Doppler width and the sidebands
    assert snr(detector, ended, grid) ** 2 == pytest.approx(0.5 * snr(detector, full, full_grid) ** 2, rel=0.03)
    # no cutoff (NaN or inf): the signal does not end
    for no_cutoff in [np.nan, np.inf]:
        assert sg.signal_grid({**params, 'max_frequency_cutoff': no_cutoff}, detector).signal_end is None


def test_cutoff_below_f0():
    """A signal whose cutoff is below f0 has ended before the observation."""
    detector = Detector('LGWA')
    signal, grid = sg.detector_signal(dwd(max_frequency_cutoff=4e-3), detector)
    assert len(grid.frequencyvector) == 0
    assert snr(detector, signal, grid) == 0


def test_no_automatic_cutoff():
    """Without max_frequency_cutoff an f0 signal does not end, even past the contact of its white dwarfs."""
    detector = Detector('LGWA')
    params = dwd(f0=0.0565, luminosity_distance=1e-2, geocent_time=1.5e9)
    grid = sg.signal_grid(params, detector)
    assert grid.signal_end is None
    assert grid.frequencyvector[-1] > sg.dwd_merger_frequency_of(params, 'contact')
