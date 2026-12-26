import numpy as np

from GWFish.modules.detection import Detector, projection
from GWFish.modules.signals import detector_signal
from GWFish.modules.waveforms import TaylorF2, t_of_f_PN

import pytest

ATOL = 1e-30

# @pytest.mark.xfail
def test_max_f_cutoff_170817():
    
    params = {
        'mass_1_source': 1.4, 
        'mass_2_source': 1.4, 
        'redshift': 0.01,
        'luminosity_distance': 40,
        'theta_jn': 5/6 * np.pi,
        'ra': 3.45,
        'dec': -0.41,
        'psi': 1.6,
        'phase': 0,
        'geocent_time': 1187008882, 
        'max_frequency_cutoff': 400,
    }
    
    detector = Detector('ET_Sardinia')

    data_params = {
        'frequencyvector': detector.frequencyvector,
        'f_ref': 50.
    }
    waveform_obj = TaylorF2('TaylorF2', params, data_params)
    hphc = waveform_obj()
    t_of_f = waveform_obj.t_of_f
    
    proj_with_cutoff = projection(params, detector, hphc, t_of_f)
    
    # the signal should be cut off at high frequency, therefore 
    # the last element should be zero, while at low frequency it should
    # be nonzero.
    assert np.allclose(proj_with_cutoff[-1, :], 0j, atol=ATOL)
    assert not np.allclose(proj_with_cutoff[0, :], 0j, atol=ATOL)
    
    params.pop('max_frequency_cutoff')
    
    data_params = {
        'frequencyvector': detector.frequencyvector,
        'f_ref': 50.
    }
    waveform_obj = TaylorF2('TaylorF2', params, data_params)
    hphc = waveform_obj()
    t_of_f = waveform_obj.t_of_f
    
    proj_no_cutoff = projection(params, detector, hphc, t_of_f)
    
    assert not np.allclose(proj_no_cutoff[-1, :], 0j, atol=ATOL)
    
def test_max_f_cutoff_signal_duration():
    """max_frequency_cutoff ends the signal's grid; the mission lifetime starts it."""

    # 170817-like parameters, with masses switched to BWD-like ones.
    params = {
        'mass_1_source': .6, 
        'mass_2_source': .6, 
        'redshift': 0.01,
        'luminosity_distance': 40,
        'theta_jn': 5/6 * np.pi,
        'ra': 3.45,
        'dec': -0.41,
        'psi': 1.6,
        'phase': 0,
        # merger time; the 10-year observation before it lies within LGWA's stored lunar frame (2005 to 2055)
        'geocent_time': 1_800_000_000,
        'max_frequency_cutoff': .2,
    }

    # LGWA mission duration is 10 years
    detector = Detector('LGWA')
    start = params['geocent_time'] - detector.mission_lifetime

    # the signal's own grid: from the frequency at the start of the observation to the cutoff
    signal, grid = detector_signal(params, detector, waveform_model='TaylorF2', waveform_class=TaylorF2)
    frequencies = grid.frequencyvector
    assert len(frequencies) == detector.npoints
    assert frequencies[-1] == pytest.approx(params['max_frequency_cutoff'])
    assert t_of_f_PN(params, frequencies[:1])[0] == pytest.approx(start, abs=1e-3)
    assert np.all(signal != 0.j)

    # projection on the detector's grid: zero above the cutoff and before the start of the observation
    data_params = {
        'frequencyvector': detector.frequencyvector,
        'f_ref': 50.
    }
    waveform_obj = TaylorF2('TaylorF2', params, data_params)
    timevector = np.reshape(waveform_obj.t_of_f, -1)
    signal = projection(params, detector, waveform_obj(), waveform_obj.t_of_f)
    ff = np.reshape(detector.frequencyvector, -1)
    expected_nonzero = (ff <= params['max_frequency_cutoff']) & (timevector >= start - 1e-9 * detector.mission_lifetime)
    assert np.any(expected_nonzero)
    np.testing.assert_array_equal(signal[:, 0] != 0, expected_nonzero)
