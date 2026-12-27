"""Tabulated strains: conventions of the three input forms, and the broadband projection."""

import numpy as np
import pytest

from GWFish.modules import constants as cst
from GWFish.modules import signals as sig
from GWFish.modules import waveforms as wf
from GWFish.modules.auxiliary import scalar_product
from GWFish.modules.detection import Detector, projection_earth, projection_moon
from GWFish.modules.fishermatrix import FisherMatrix, invertSVD
from GWFish.modules.tabulated import TabulatedStrain, spin_weighted_harmonics_l2

PARAMS = {'ra': 2.1, 'dec': -0.4, 'psi': 0.9, 'geocent_time': 1187008882.4, 'luminosity_distance': 100.,
          'theta_jn': 0.7, 'phase': 0.3}


def bar_quadrupole(t, frequency=300., tilt=0.4):
    """Qdd of a bar rotating at `frequency` about an axis tilted by `tilt` from z, plus a burst along z."""
    envelope = np.exp(-0.5 * ((t - 0.05) / 0.02) ** 2)
    w = 2 * np.pi * frequency
    q = np.zeros((len(t), 3, 3))
    q[:, 0, 0] = np.cos(2 * w * t)
    q[:, 1, 1] = -np.cos(2 * w * t)
    q[:, 0, 1] = q[:, 1, 0] = np.sin(2 * w * t)
    q *= 1e38 * envelope[:, None, None]
    burst = 3e37 * np.exp(-0.5 * (t / 0.002) ** 2)
    q[:, 2, 2] += 2 * burst / 3
    q[:, 0, 0] -= burst / 3
    q[:, 1, 1] -= burst / 3
    c, s = np.cos(tilt), np.sin(tilt)
    rot = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return np.einsum('ij,tjk,lk->til', rot, q, rot)


def test_modes_follow_from_quadrupole():
    t = np.arange(-0.05, 0.15, 1 / 8192.)
    quadrupole = TabulatedStrain.from_quadrupole(t, bar_quadrupole(t), window=None)
    # h_2m = int (h_+ - i h_x) conj(Y_2m) dOmega, by quadrature over the sphere
    theta, w_theta = np.polynomial.legendre.leggauss(16)
    phis = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    modes = {(2, m): 0. for m in range(-2, 3)}
    for x, w in zip(theta, w_theta):
        for phi in phis:
            h_plus, h_cross = quadrupole.polarizations(np.arccos(x), phi)
            harmonics = spin_weighted_harmonics_l2(np.arccos(x), phi)
            for m in range(-2, 3):
                modes[(2, m)] = modes[(2, m)] + w * 2 * np.pi / len(phis) * (h_plus - 1j * h_cross) * np.conj(harmonics[m])
    from_modes = TabulatedStrain.from_modes(t, modes, distance=1., window=None)
    for angles in [(0.3, 1.1), (2.0, -0.4), (np.pi / 2, 0.)]:
        a = np.array(quadrupole.polarizations(*angles))
        b = np.array(from_modes.polarizations(*angles))
        assert np.max(np.abs(a - b)) < 1e-10 * np.max(np.abs(a))
    # a mass quadrupole: the negative-m modes are fixed by the positive ones
    assert np.allclose(modes[(2, -2)], np.conj(modes[(2, 2)]), atol=1e-12 * np.max(np.abs(modes[(2, 2)])))
    implied = TabulatedStrain.from_modes(t, {k: v for k, v in modes.items() if k[1] >= 0}, distance=1., window=None)
    assert np.allclose(implied.polarizations(0.3, 1.1), from_modes.polarizations(0.3, 1.1))


def test_22_mode_has_the_angular_pattern_of_a_binary():
    t = np.linspace(0, 1, 2001)
    Phi = 2 * np.pi * (30 * t + 10 * t ** 2)
    strain = TabulatedStrain.from_modes(t, {(2, 2): np.exp(-1j * Phi)}, distance=1., window=None)
    A = 4 * np.sqrt(5 / (64 * np.pi))
    for theta, phi in [(0., 0.), (0.7, 0.3), (np.pi / 2, 1.0), (2.5, -2.)]:
        h_plus, h_cross = strain.polarizations(theta, phi)
        assert np.allclose(h_plus, A * (1 + np.cos(theta) ** 2) / 2 * np.cos(Phi - 2 * phi), atol=1e-12)
        assert np.allclose(h_cross, A * np.cos(theta) * np.sin(Phi - 2 * phi), atol=1e-12)


def test_modes_reproduce_lal_polarizations():
    lal = pytest.importorskip('lal')
    ls = pytest.importorskip('lalsimulation')
    m1, m2, distance, iota, phi_ref, dt, f_min = 30., 25., 400., 0.9, 0.4, 1 / 2048., 15.
    approximant = ls.GetApproximantFromString('IMRPhenomTHM')
    params = lal.CreateDict()
    mode_array = ls.SimInspiralCreateModeArray()
    ls.SimInspiralModeArrayActivateMode(mode_array, 2, 2)
    ls.SimInspiralModeArrayActivateMode(mode_array, 2, -2)
    ls.SimInspiralWaveformParamsInsertModeArray(params, mode_array)
    r = distance * 1e6 * lal.PC_SI
    h_plus, h_cross = ls.SimInspiralChooseTDWaveform(m1 * lal.MSUN_SI, m2 * lal.MSUN_SI, 0, 0, 0, 0, 0, 0, r, iota,
                                                     phi_ref, 0, 0, 0, dt, f_min, f_min, params, approximant)
    modes = ls.SimInspiralChooseTDModes(0., dt, m1 * lal.MSUN_SI, m2 * lal.MSUN_SI, 0, 0, 0, 0, 0, 0, f_min,
                                        f_min, r, None, 2, approximant)
    series = {(2, m): ls.SphHarmTimeSeriesGetMode(modes, 2, m).data.data for m in (-2, 2)}
    t = np.arange(len(series[(2, 2)])) * dt
    strain = TabulatedStrain.from_modes(t, series, distance, window=None)
    # LAL's polarizations look along the azimuth pi/2 - phi_ref of the frame of its modes
    p, c = strain.polarizations(iota, np.pi / 2 - phi_ref)
    assert np.allclose(p, h_plus.data.data, rtol=0, atol=1e-9 * np.max(np.abs(p)))
    assert np.allclose(c, h_cross.data.data, rtol=0, atol=1e-9 * np.max(np.abs(c)))


def test_quadrupole_formula_face_on():
    # a bar rotating about z seen face-on: h = 2 G / (c^4 d) Qdd, both polarizations of equal size
    t = np.linspace(0, 0.1, 1001)
    q = np.zeros((len(t), 3, 3))
    q[:, 0, 0], q[:, 1, 1] = np.cos(400 * t), -np.cos(400 * t)
    q[:, 0, 1] = q[:, 1, 0] = np.sin(400 * t)
    strain = TabulatedStrain.from_quadrupole(t, 1e38 * q, window=None)
    h_plus, h_cross = strain.polarizations(0., 0.)
    amplitude = 2 * cst.G / cst.c ** 4 / cst.Mpc * 1e38
    assert np.allclose(np.hypot(h_plus, h_cross), amplitude, rtol=1e-12)
    six = np.stack([q[:, 0, 0], q[:, 0, 1], q[:, 0, 2], q[:, 1, 1], q[:, 1, 2], q[:, 2, 2]], axis=-1)
    assert np.allclose(TabulatedStrain.from_quadrupole(t, 1e38 * six, window=None).polarizations(0.4, 1.)[0],
                       strain.polarizations(0.4, 1.)[0])


def pulse_strain(sigma, t0=0.):
    t = np.arange(-12 * sigma, 12 * sigma, sigma / 20) + t0
    return TabulatedStrain.from_polarizations(t, np.exp(-0.5 * ((t - t0) / sigma) ** 2), 0 * t, distance=1., window=None)


@pytest.mark.parametrize('name, sigma', [('CE40', 2e-3), ('LGWA', 0.4)])
def test_pulse_has_analytic_spectrum(name, sigma):
    detector = Detector(name)
    params = dict(PARAMS, luminosity_distance=1.)
    signal, grid = sig.detector_signal(params, detector, waveform_model=pulse_strain(sigma))
    assert grid.method == 'broadband'
    f = grid.frequencyvector
    project = projection_earth if detector.location == 'earth' else projection_moon
    times = params['geocent_time'] + np.array([0., 1e-3])
    f_plus = project(params, detector, np.array([[1., 0.], [1., 0.]]), times, frequencyvector=np.zeros(2)).real[0]
    for k, component in enumerate(detector.components):
        delay = component.ephem.phase_term(params['ra'], params['dec'], np.array([params['geocent_time']]), 1 / (2 * np.pi))[0]
        expected = f_plus[k] * sigma * np.sqrt(2 * np.pi) * np.exp(-2 * (np.pi * sigma * f) ** 2) \
            * np.exp(-2j * np.pi * f * (params['geocent_time'] + delay))
        keep = np.abs(expected) > 1e-3 * np.max(np.abs(expected))
        assert np.max(np.abs(signal[keep, k] - expected[keep])) < 2e-4 * np.max(np.abs(expected))


def test_distance_redshift_and_time_shift():
    detector = Detector('CE40')
    strain = pulse_strain(2e-3)
    signal, grid = sig.detector_signal(PARAMS, detector, waveform_model=strain)
    farther, _ = sig.detector_signal(dict(PARAMS, luminosity_distance=300.), detector, waveform_model=strain, grid=grid)
    assert np.allclose(farther, signal / 3, rtol=0, atol=1e-12 * np.max(np.abs(signal)))
    later_time = PARAMS['geocent_time'] + 1e-3
    later, _ = sig.detector_signal(dict(PARAMS, geocent_time=later_time), detector, waveform_model=strain, grid=grid)
    shift = np.exp(-2j * np.pi * grid.frequencyvector[:, None] * (later_time - PARAMS['geocent_time']))
    # equal up to the change of the antenna pattern in 1 ms
    assert np.allclose(later, signal * shift, rtol=0, atol=2e-6 * np.max(np.abs(signal)))
    # (1 + z) stretched in time and (1 + z) brighter: the spectrum is (1 + z)^2 h((1 + z) f)
    z = 0.5
    redshifted, grid_z = sig.detector_signal(dict(PARAMS, redshift=z), detector, waveform_model=strain)
    h_plus, h_cross = strain.polarizations()
    stretched = TabulatedStrain.from_polarizations((1 + z) * strain.times, (1 + z) * h_plus, (1 + z) * h_cross,
                                                   distance=strain.distance, window=None)
    expected, grid_stretched = sig.detector_signal(PARAMS, detector, waveform_model=stretched)
    assert np.allclose(grid_z.frequencyvector, grid_stretched.frequencyvector)
    assert np.allclose(redshifted, expected, rtol=0, atol=1e-6 * np.max(np.abs(expected)))
    with pytest.raises(ValueError):
        sig.detector_signal(dict(PARAMS, redshift=z), detector, waveform_model=strain, grid=grid)


def test_tabulated_chirp_agrees_with_frequency_domain_model():
    lal = pytest.importorskip('lal')
    ls = pytest.importorskip('lalsimulation')
    m1, m2, distance, iota, phi_ref, dt, f_min = 30., 30., 1000., 0.7, 0.4, 1 / 4096., 8.
    h_plus, h_cross = ls.SimInspiralTD(m1 * lal.MSUN_SI, m2 * lal.MSUN_SI, 0, 0, 0, 0, 0, 0, distance * 1e6 * lal.PC_SI,
                                       iota, phi_ref, 0, 0, 0, dt, f_min, 50., None,
                                       ls.GetApproximantFromString('IMRPhenomXAS'))
    t = h_plus.epoch.gpsSeconds + h_plus.epoch.gpsNanoSeconds * 1e-9 + np.arange(h_plus.data.length) * dt
    strain = TabulatedStrain.from_polarizations(t, h_plus.data.data, h_cross.data.data, distance, window=(0.02, 0.))
    params = {'mass_1': m1, 'mass_2': m2, 'luminosity_distance': distance, 'theta_jn': iota, 'phase': phi_ref,
              'ra': 2.1, 'dec': -0.4, 'psi': 0.9, 'geocent_time': 1187008882.4}
    detector = Detector('CE40')
    tab, tab_grid = sig.detector_signal(params, detector, waveform_model=strain)
    fd, fd_grid = sig.detector_signal(params, detector, waveform_model='IMRPhenomXAS', waveform_class=wf.LALFD_Waveform,
                                      f_ref=50.)

    def snr(signal, grid):
        keep = grid.frequencyvector >= 12.
        return np.sqrt(np.sum(scalar_product(signal[keep], signal[keep], detector, grid.frequencyvector[keep])))

    assert snr(tab, tab_grid) == pytest.approx(snr(fd, fd_grid), rel=2e-3)

    fisher_parameters = ['luminosity_distance', 'ra', 'dec', 'psi', 'geocent_time']
    errors = []
    for model, cls, grid in [(strain, None, tab_grid), ('IMRPhenomXAS', wf.LALFD_Waveform, fd_grid)]:
        fm = FisherMatrix(model, params, fisher_parameters, detector, waveform_class=cls, f_ref=50., grid=grid).fm
        errors.append(np.sqrt(np.diag(invertSVD(fm)[0])))
    assert np.allclose(errors[0], errors[1], rtol=0.05)


def test_viewing_angles_in_fisher_matrix():
    t = np.arange(-0.05, 0.15, 1 / 8192.)
    strain = TabulatedStrain.from_quadrupole(t, bar_quadrupole(t), window=0.05)
    detector = Detector('CE40')
    params = dict(PARAMS, luminosity_distance=0.01)
    fisher_parameters = ['ra', 'dec', 'psi', 'geocent_time', 'luminosity_distance', 'theta_jn', 'phase']
    fm = FisherMatrix(strain, params, fisher_parameters, detector).fm
    assert np.all(np.isfinite(fm)) and np.all(np.diag(fm) > 0)
    # the polarizations alone carry no viewing angles
    flat = TabulatedStrain.from_polarizations(t, *strain.polarizations(0.7, 0.3), distance=1e-3)
    signal, grid = sig.detector_signal(params, detector, waveform_model=flat)
    other, _ = sig.detector_signal(dict(params, theta_jn=2.), detector, waveform_model=flat, grid=grid)
    assert np.array_equal(signal, other)


def test_unsupported_detectors_and_bad_input():
    strain = pulse_strain(2e-3)
    with pytest.raises(NotImplementedError):
        sig.detector_signal(PARAMS, Detector('LISA'), waveform_model=strain)
    with pytest.raises(NotImplementedError):
        sig.detector_signal(PARAMS, Detector('CE40'), waveform_model=strain, long_wavelength_approx=False)
    t = np.linspace(0, 1, 100)
    with pytest.raises(ValueError):
        TabulatedStrain.from_polarizations(t[::-1], t, t, distance=1.)
    with pytest.raises(ValueError):
        TabulatedStrain.from_polarizations(t, t * np.nan, t, distance=1.)
    with pytest.raises(ValueError):
        TabulatedStrain.from_modes(t, {(3, 3): t}, distance=1.)
    with pytest.raises(ValueError):
        TabulatedStrain.from_quadrupole(t, np.zeros((100, 5)))


def test_nonuniform_times_are_resampled():
    t = np.sort(np.random.default_rng(1).uniform(0, 1, 4000))
    t[0], t[-1] = 0., 1.
    h = np.sin(2 * np.pi * 5 * t)
    strain = TabulatedStrain.from_polarizations(t, h, h, distance=1., window=None, dt=1e-3)
    assert strain.dt == 1e-3
    assert np.allclose(strain.polarizations()[0], np.sin(2 * np.pi * 5 * strain.times), atol=1e-6)
