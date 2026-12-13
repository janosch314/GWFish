"""The A, E, T noise PSDs of satellitesolarorbit detectors (LISA) follow from GWFish's own TDI channels.

Each single link y[:, i, j] of detection.alpha is the light travelling along arm i (opposite
spacecraft i) and received at spacecraft j, emitted by the third spacecraft; a delay over one arm
is a factor exp(+ix), x = 2 pi f L / c. A link from emitter e to receiver r carries
- laser frequency noise p_e delayed minus p_r (which the Sagnac combinations must cancel),
- its own optical-metrology noise (PSD S_oms),
- the velocity noise of the test masses at both ends of the arm (PSD S_pm each): delta_r + delayed delta_e.
"""

import numpy as np
import pytest

import GWFish.modules.constants as cst
from GWFish.modules.detection import PSD_PATH, Detector, alpha

LINKS = [(i, j) for i in range(3) for j in range(3) if i != j]
AET_MATRIX = np.array([[-1, 0, 1], [1, -2, 1], [1, 1, 1]]) / np.array([[np.sqrt(2)], [np.sqrt(6)], [np.sqrt(3)]])


@pytest.fixture(scope='module')
def lisa():
    return Detector('LISA')


def emitter_receiver(i, j):
    return 3 - i - j, j


def channel_coefficients(link_noise, L, f):
    """A, E, T as linear combinations of the independent noise sources, shape (3, sources, f)."""
    sources = sorted({s for (i, j) in LINKS for s in link_noise(i, j)})
    coefficients = np.zeros((3, len(sources), len(f)), dtype=complex)
    for n, source in enumerate(sources):
        y = np.zeros((len(f), 3, 3), dtype=complex)
        for i, j in LINKS:
            y[:, i, j] = link_noise(i, j).get(source, 0.)
        coefficients[:, n] = [alpha(a, y, L, f[:, np.newaxis]) for a in range(3)]
    return np.einsum('ca,anf->cnf', AET_MATRIX, coefficients)


def test_laser_noise_cancels(lisa):
    L = lisa.components[0].L
    f = np.geomspace(1e-4, 0.3, 300)
    delay = np.exp(2j * np.pi * f * L / cst.c)

    def laser(i, j):
        e, r = emitter_receiver(i, j)
        return {('laser', e): delay, ('laser', r): -np.ones_like(f)}

    assert np.abs(channel_coefficients(laser, L, f)).max() < 1e-12


def test_noise_psds_follow_from_the_channels(lisa):
    # compare on the frequencies of the PSD file, where GWFish computes its PSDs (no interpolation)
    L = lisa.components[0].L
    raw = np.loadtxt(PSD_PATH / 'LISA_psd.txt')
    keep = (raw[:, 0] >= 1e-4) & (raw[:, 0] <= 0.3)
    f, S_pm, S_oms = raw[keep, 0][::20], raw[keep, 1][::20], raw[keep, 2][::20]
    delay = np.exp(2j * np.pi * f * L / cst.c)

    def noise(i, j):
        e, r = emitter_receiver(i, j)
        return {
            ('oms', i, j): np.sqrt(S_oms),
            ('tm', r, i): np.sqrt(S_pm),
            ('tm', e, i): np.sqrt(S_pm) * delay,
        }

    aet = channel_coefficients(noise, L, f)
    covariance = np.einsum('cnf,dnf->cdf', aet, aet.conj())

    for c in range(3):
        for d in range(3):
            if c != d:
                assert np.abs(covariance[c, d]).max() < 1e-10 * np.abs(covariance[c, c]).max()
        psd_data = lisa.components[c].psd_data
        psd = psd_data[np.searchsorted(psd_data[:, 0], f), 1]
        np.testing.assert_allclose(covariance[c, c].real, psd, rtol=1e-9, atol=0)
