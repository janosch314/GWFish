"""Tests for lunararray detectors (LGWA): stored lunar frame, station position, projection."""

import numpy as np
import pandas as pd
import pytest

import GWFish.modules.ephemeris as ephemeris
from GWFish.modules.detection import Detector, Network, projection_moon
from GWFish.modules.fishermatrix import compute_network_errors
from GWFish.modules.waveforms import TaylorF2

TIMES = np.array([1.2e9, 1.4e9, 1.6e9, 1.8e9])  # 2018 to 2037

# Antenna patterns (rows: components at azimuth 0 and pi/2; columns: TIMES) for unit h+ and hx.
# Computed from the lunar frame of jacopok/lgwa-response (lunarsky), rotated to the
# detectors.yaml LGWA site; they agree with lgwa_response's own antenna patterns to ~1e-4.
REFERENCE_PATTERNS = [
    ((3.44616, -0.408084, 0.3),
     [[0.322866, -0.062776, -0.29938, 0.004592], [0.25089, -0.181798, 0.134893, 0.423722]],
     [[-0.348167, -0.819101, 0.617571, 0.599083], [-0.842754, 0.539246, 0.706246, -0.674926]]),
    ((0.5, 1.1, 2.0),
     [[-0.435745, -0.401058, 0.498908, 0.305662], [-0.552848, 0.573023, 0.329411, -0.563771]],
     [[0.531277, -0.3948, -0.339041, 0.396057], [-0.180965, -0.30905, 0.370807, 0.405946]]),
]


@pytest.fixture(scope='module')
def lgwa():
    return Detector('LGWA')


def test_frame_is_orthonormal_and_right_handed(lgwa):
    vertical, north, east = lgwa.components[0].ephem.frame(np.linspace(1.2e9, 1.8e9, 1000))
    for vector in (vertical, north, east):
        assert np.allclose(np.linalg.norm(vector, axis=1), 1)
    assert np.allclose(np.einsum('ti,ti->t', vertical, north), 0, atol=1e-6)
    assert np.allclose(np.cross(north, vertical), east, atol=1e-6)


def test_lunar_spin_axis(lgwa):
    # the vertical of a site at latitude lat circles the lunar pole at angle 90 deg - |lat|;
    # the lunar pole is at about RA 270 deg, Dec 66.5 deg
    times = np.linspace(1.5e9, 1.5e9 + 27.32 * 86400, 2000)
    vertical, _, _ = lgwa.components[0].ephem.frame(times)
    pole = -vertical.mean(axis=0)  # LGWA is near the lunar south pole
    pole /= np.linalg.norm(pole)
    assert np.rad2deg(np.arcsin(pole[2])) == pytest.approx(66.5, abs=2)
    assert np.rad2deg(np.arctan2(pole[1], pole[0])) % 360 == pytest.approx(270, abs=5)


def test_station_is_on_the_lunar_surface(lgwa):
    station = lgwa.components[0].ephem
    x, y, z = station.get_coordinates(TIMES)
    xm, ym, zm = ephemeris.MoonEphemeris().get_coordinates(TIMES)
    distance = np.sqrt((x - xm)**2 + (y - ym)**2 + (z - zm)**2)
    assert distance == pytest.approx(station.radius, rel=1e-9)
    assert station.radius == pytest.approx(1737.1e3)


@pytest.mark.parametrize('sky, plus, cross', REFERENCE_PATTERNS)
def test_antenna_patterns(lgwa, sky, plus, cross):
    ra, dec, psi = sky
    parameters = {'ra': ra, 'dec': dec, 'psi': psi}
    lgwa.frequencyvector = np.zeros((len(TIMES), 1))  # zero frequency: no time-delay phase
    try:
        f_plus = projection_moon(parameters, lgwa, np.tile([1., 0.], (len(TIMES), 1)), TIMES[:, None]).real
        f_cross = projection_moon(parameters, lgwa, np.tile([0., 1.], (len(TIMES), 1)), TIMES[:, None]).real
    finally:
        del lgwa.frequencyvector
    assert f_plus.T == pytest.approx(np.array(plus), abs=1e-3)
    assert f_cross.T == pytest.approx(np.array(cross), abs=1e-3)


def test_times_outside_the_stored_frame(lgwa):
    with pytest.raises(ValueError, match='outside the stored lunar frame'):
        lgwa.components[0].ephem.frame(np.array([1e8]))


def test_missing_frame_file(tmp_path):
    with pytest.raises(FileNotFoundError, match='compute_lunar_frame'):
        ephemeris.LunarStationEphemeris(0.1, 0.2, data_path=tmp_path)


def test_lgwa_in_a_network():
    parameters = pd.DataFrame({
        'chirp_mass': [1.1975], 'mass_ratio': [0.83085], 'luminosity_distance': [43.7476],
        'theta_jn': [2.545], 'ra': [3.44616], 'dec': [-0.408084], 'psi': [0.], 'phase': [0.],
        'geocent_time': [1.6e9], 'a_1': [0.], 'a_2': [0.], 'lambda_1': [0.], 'lambda_2': [0.],
    })
    fisher_parameters = ['chirp_mass', 'mass_ratio', 'ra', 'dec', 'luminosity_distance']

    detected, snr, errors, sky_localization = compute_network_errors(
        network=Network(['LGWA'], detection_SNR=(0., 8.)),
        parameter_values=parameters,
        fisher_parameters=fisher_parameters,
        waveform_model='TaylorF2',
        waveform_class=TaylorF2,
    )
    assert list(detected) == [0]
    assert 25 < snr[0] < 40
    assert np.all(np.isfinite(errors)) and np.all(errors > 0)
    assert 0 < sky_localization[0] < 1e-6
