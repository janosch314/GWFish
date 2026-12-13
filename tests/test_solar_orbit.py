"""Tests for satellitesolarorbit detectors (LISA): orbit, constellation geometry, time delay."""

import numpy as np
import pytest

import GWFish.modules.ephemeris as ephemeris
from GWFish.modules.detection import Detector, yGW

YEAR = np.linspace(1.6e9, 1.6e9 + 3.156e7, 1000)  # one year, from 2030


@pytest.fixture(scope='module')
def lisa():
    return Detector('LISA')


def to_ecliptic(vectors):
    return vectors @ ephemeris.ECLIPTIC_TO_ICRS


def test_ecliptic_frame():
    # the north ecliptic pole is at RA 270 deg, Dec 90 deg - obliquity
    pole = ephemeris.ECLIPTIC_TO_ICRS @ np.array([0., 0., 1.])
    assert np.rad2deg(np.arctan2(pole[1], pole[0])) % 360 == pytest.approx(270.)
    assert np.rad2deg(np.arcsin(pole[2])) == pytest.approx(90 - 23.4392794, abs=1e-6)


def test_offset_from_the_earth(lisa):
    constellation = lisa.components[0].ephem
    assert constellation.orbital_offset_angle == pytest.approx(np.deg2rad(-20.))

    sun, centre, _ = constellation._sun_and_centre(YEAR)
    earth = np.stack(constellation.earth.get_coordinates(YEAR), axis=-1)
    centre_helio, earth_helio = to_ecliptic(centre - sun), to_ecliptic(earth - sun)

    # angle from the Earth along the ecliptic, positive in the direction of orbital motion
    angle = np.arctan2(np.cross(earth_helio, centre_helio)[:, 2], np.einsum('ti,ti->t', earth_helio, centre_helio))
    assert np.rad2deg(angle) == pytest.approx(-20., abs=1e-6)
    assert np.linalg.norm(centre_helio, axis=1) == pytest.approx(np.linalg.norm(earth_helio, axis=1))


def test_constellation_geometry(lisa):
    constellation = lisa.components[0].ephem
    positions = constellation.spacecraft_positions(YEAR)
    centre = np.stack(constellation.get_coordinates(YEAR), axis=-1)

    arms = np.linalg.norm(positions[:, [1, 2, 0]] - positions[:, [2, 0, 1]], axis=-1)
    assert arms == pytest.approx(lisa.components[0].L, rel=1e-6)
    assert np.abs(positions.mean(axis=1) - centre).max() < 1.

    normal = np.cross(positions[:, 1] - positions[:, 0], positions[:, 2] - positions[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    inclination = np.rad2deg(np.arccos(np.abs(to_ecliptic(normal)[:, 2])))
    assert inclination == pytest.approx(60., abs=1e-6)


@pytest.mark.parametrize('sky, expected_variation_s', [
    ((np.deg2rad(270.), np.deg2rad(90 - 23.4392794)), (0., 2.)),  # ecliptic pole
    ((0., 0.), (990., 1010.)),                                   # vernal equinox, in the ecliptic
])
def test_annual_time_delay(lisa, sky, expected_variation_s):
    # with f = 1 / (2 pi), the phase term is the delay in seconds
    delay = lisa.components[0].ephem.phase_term(*sky, YEAR, np.full_like(YEAR, 1 / (2 * np.pi)))
    low, high = expected_variation_s
    assert low <= np.ptp(delay) <= high


def test_orbital_offset_angle_is_required(tmp_path):
    config = tmp_path / 'detectors.yaml'
    config.write_text('''
NOOFFSET:
        arm_length:       2.5e9
        psd_data:         LISA_psd.txt
        duty_factor:      1
        detector_class:   satellitesolarorbit
        mission_lifetime: 4 * 3.16e7
        plotrange:        1e-3, 0.3, 1e-22, 1e-19
        fmin:             1e-4
        fmax:             0.3
        spacing:          linear
        df:               1e-4
''')
    with pytest.raises(KeyError, match='orbital_offset_angle'):
        Detector('NOOFFSET', config=config)


def test_arm_response_cross_terms():
    # A wave travelling along -z with psi = 0 has e_plus = diag(-1, 1, 0) and e_cross_xy = 1.
    # Turning an arm in the x-y plane by 45 deg turns the response to h+ into the response to hx:
    # h_ab e_a e_b is -1 for h+ along x and +1 for hx along (x + y) / sqrt(2).
    n = 4
    ff = np.geomspace(1e-4, 1e-2, n)[:, np.newaxis]
    other_arms = np.array([[0.3, -0.8, 0.2], [-0.6, 0.1, 0.5]])
    other_arms /= np.linalg.norm(other_arms, axis=1, keepdims=True)

    def response(arm0, polarizations):
        eij = np.tile(np.vstack((arm0, other_arms)), (n, 1, 1))
        return yGW(0, 1, polarizations, eij, theta=0., ra=0., psi=0., L=2.5e9, ff=ff)

    y_plus = response(np.array([1., 0., 0.]), np.tile([1., 0.], (n, 1)))
    y_cross = response(np.array([1., 1., 0.]) / np.sqrt(2), np.tile([0., 1.], (n, 1)))
    assert np.allclose(y_cross, -y_plus)
