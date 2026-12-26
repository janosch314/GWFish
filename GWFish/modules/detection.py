from scipy.interpolate import interp1d
from scipy.integrate import trapezoid 
import matplotlib.pyplot as plt
import numpy as np
import yaml
from pathlib import Path
import copy
import GWFish.modules.constants as cst
import GWFish.modules.ephemeris as ephem
from astropy.coordinates import EarthLocation
import warnings
from astropy.utils.exceptions import AstropyWarning

DEFAULT_CONFIG = Path(__file__).parent.parent / 'detectors.yaml'
PSD_PATH = Path(__file__).parent.parent / 'detector_psd'

class DetectorComponent:

    def __init__(self, name, component, detector_def):
        self.id = component
        self.name = name
        self.detector_def = detector_def
        self.setProperties()

    def setProperties(self):
        detector_def = self.detector_def

        self.duty_factor = eval(str(detector_def['duty_factor']))
        if 'psd_path' in detector_def:
            self.psd_path = eval(detector_def['psd_path'])
        else:
            self.psd_path = PSD_PATH

        if (detector_def['detector_class'] == 'earthDelta') or (detector_def['detector_class'] == 'earthL'):

            self.lat = eval(str(detector_def['lat']))
            self.lon = eval(str(detector_def['lon']))
            
            self.ephem = ephem.EarthLocationGCRSEphemeris(
                EarthLocation.from_geodetic(
                    np.rad2deg(self.lon), 
                    np.rad2deg(self.lat)
            ))
            
            self.arm_azimuth = eval(str(detector_def['azimuth']))

            self.opening_angle = eval(str(detector_def['opening_angle']))

            if (detector_def['detector_class'] == 'earthDelta'):
                self.arm_azimuth += 2.*self.id*np.pi/3.

            self.e_long = np.array([-np.sin(self.lon), np.cos(self.lon), 0])
            self.e_lat = np.array(
                [-np.sin(self.lat) * np.cos(self.lon), -np.sin(self.lat) * np.sin(self.lon), np.cos(self.lat)])
            self.position = np.array(
                [np.cos(self.lat) * np.cos(self.lon), np.cos(self.lat) * np.sin(self.lon), np.sin(self.lat)])
            self.e1 = np.cos(self.arm_azimuth) * self.e_long + np.sin(self.arm_azimuth) * self.e_lat
            self.e2 = np.cos(self.arm_azimuth + self.opening_angle) * self.e_long + np.sin(
                self.arm_azimuth + self.opening_angle) * self.e_lat

            self.psd_data = np.loadtxt(self.psd_path / detector_def['psd_data'])
            
            

        elif detector_def['detector_class'] == 'lunararray':

            self.lat = eval(str(detector_def['lat']))
            self.lon = eval(str(detector_def['lon']))
            # position and local frame (vertical, north, east) from the stored lunar ephemeris
            self.ephem = ephem.LunarStationEphemeris(self.lat, self.lon)

            # the channel measures along cos(azimuth) * east + sin(azimuth) * north
            self.azimuth = eval(str(detector_def['azimuth']))

            self.psd_data = np.loadtxt(self.psd_path / detector_def['psd_data'])
            self.psd_data[:, 1] = self.psd_data[:, 1]/eval(str(detector_def['number_stations']))
        elif detector_def['detector_class'] == 'satellitesolarorbit':
            self.L = eval(str(detector_def['arm_length']))
            if 'orbital_offset_angle' not in detector_def:
                raise KeyError(
                    f'{self.name}: satellitesolarorbit detectors need orbital_offset_angle, the angle '
                    'of the constellation from the Earth along the ecliptic in radians '
                    '(negative if trailing the Earth, e.g. -20 * np.pi / 180. for LISA)'
                )
            self.orbital_offset_angle = eval(str(detector_def['orbital_offset_angle']))
            self.ephem = ephem.SolarOrbitEphemeris(self.L, self.orbital_offset_angle)

            
            # psd_data contains proof-mass (PM) and optical-metrology-subsystem (OMS) noise as Doppler noise (y)
            raw_data = np.loadtxt(PSD_PATH / detector_def['psd_data'])
            ff = raw_data[:,0]
            self.psd_data = np.zeros((len(ff), 2))
            S_pm = raw_data[:,1]
            S_oms = raw_data[:,2]

            self.psd_data[:, 0] = ff

            if self.id < 2:
                # instrument noise of A,E channels
                self.psd_data[:, 1] = 16 * np.sin(np.pi * ff * self.L / cst.c) ** 2 * (
                        3 + 2 * np.cos(2 * np.pi * ff * self.L / cst.c) + np.cos(
                    4 * np.pi * ff * self.L / cst.c)) * S_pm \
                                      + 8 * np.sin(np.pi * ff * self.L / cst.c) ** 2 * (
                                              2 + np.cos(2 * np.pi * ff * self.L / cst.c)) * S_oms
            else:
                # instrument noise of T channel: 2 (1 + 2 cos x)^2 (4 sin^2(x/2) S_pm + S_oms), x = 2 pi f L / c
                self.psd_data[:, 1] = 2 * (1 + 2 * np.cos(2 * np.pi * ff * self.L / cst.c)) ** 2 * (
                        4 * np.sin(np.pi * ff * self.L / cst.c) ** 2 * S_pm + S_oms)

        self.Sn = interp1d(self.psd_data[:, 0], self.psd_data[:, 1], bounds_error=False, fill_value=1.)

    def plot_psd(self):
        plt.loglog(self.psd_data[:, 0], np.sqrt(self.psd_data[:, 1]), label=f'Component {self.id}')
        plt.xlabel('Frequency [Hz]')
        plt.ylabel('Strain noise [Hz$^{1/2}$]')
        plt.grid(True)
        plt.tight_layout()

class Detector:
    
    def __init__(self, name: str, config=DEFAULT_CONFIG):
        """"""
        self.components = []

        self.name = name
        self.config = config

        with open(config) as f:
            doc = yaml.load(f, Loader=yaml.FullLoader)

        detectors = []
        for key in doc.keys():
            detectors.append(key)
        if self.name not in detectors:
            raise ValueError('Detector ' + self.name + ' invalid!')

        detector_def = doc[self.name]

        self.plotrange = np.fromstring(detector_def['plotrange'], dtype=float, sep=',')

        fmin = eval(str(detector_def['fmin']))
        fmax = eval(str(detector_def['fmax']))
        spacing = str(detector_def['spacing'])

        # the settings of the frequency grid, also used for the grids of individual signals
        self.fmin = float(fmin)
        self.fmax = float(fmax)
        self.spacing = spacing
        self.df = None
        self.npoints = None

        if spacing == 'linear':
            df = eval(str(detector_def['df']))
            self.df = float(df)
            self.frequencyvector = np.linspace(fmin, fmax, int((fmax - fmin) / df) + 1)
        elif spacing == 'geometric':
            npoints = eval(str(detector_def['npoints']))
            self.npoints = int(npoints)
            self.frequencyvector = np.geomspace(fmin, fmax, num=int(npoints))

        self.frequencyvector = self.frequencyvector[:, np.newaxis]

        # observation time of space detectors; None for Earth-based detectors
        self.mission_lifetime = None

        if detector_def['detector_class'] == 'lunararray':
            self.location = 'moon'
            self.mission_lifetime = eval(str(detector_def['mission_lifetime']))
        elif (detector_def['detector_class'] == 'earthDelta') or (detector_def['detector_class'] == 'earthL'):
            self.L = eval(str(detector_def['arm_length']))
            self.location = 'earth'
        elif detector_def['detector_class'] == 'satellitesolarorbit':
            self.location = 'solarorbit'
            self.mission_lifetime = eval(str(detector_def['mission_lifetime']))

        if (detector_def['detector_class'] == 'earthDelta') or (detector_def['detector_class'] == 'satellitesolarorbit'):
            for k in np.arange(3):
                self.components.append(DetectorComponent(name=name, component=k, detector_def=detector_def))
        elif detector_def['detector_class'] == 'lunararray':
            if detector_def['azimuth']==None:
                detector_def['azimuth'] = '0'
                self.components.append(DetectorComponent(name=name, component=0, detector_def=detector_def))
                detector_def['azimuth'] = 'np.pi/2.'
                self.components.append(DetectorComponent(name=name, component=1, detector_def=detector_def))
            else:
                self.components.append(DetectorComponent(name=name, component=0, detector_def=detector_def))
        else:
            self.components.append(DetectorComponent(name=name, component=0, detector_def=detector_def))


class Network:
    """Class for a network of detectors.
    
    Example initialization:
    
    ```
    >>> network = Network(['ET_Sardinia', 'CE20'])
    >>> print(network.name)
    ET_Sardinia_CE20
    
    ```
    
    
    :attr detectors: list of `Detector` objects 
    """

    def __init__(self, detector_ids: list[str], detection_SNR: tuple[float, float]=(0., 10.), config: Path=DEFAULT_CONFIG):
        """
        :param detector_ids: list of detector names
        :param detection_SNR: tuple of single-detector and network detection threshold SNR
            - the first value is single-detector SNR threshold for that detector
            to be included in the Fisher matrix analysis
            - the second value is the network SNR threshold for the signal to be 
            processed at all
        :param config: configuration yaml file, defaults to the one described in the [included detectors](#included-detectors) section

        """
        self.name = detector_ids[0]
        for id in detector_ids[1:]:
            self.name += '_' + id

        self.detection_SNR = detection_SNR
        self.config = config

        self.detectors = [
            Detector(name=identifier, config=config)
            for identifier in detector_ids
        ]

    def partial(self, sub_network_ids: list[int]):
        
        new_network = copy.deepcopy(self)
        
        new_network.detectors = [
            self.detectors[i] for i in sub_network_ids
        ]
        
        return new_network

def GreenwichMeanSiderealTime(gps):
    # calculate the Greenwhich mean sidereal time
    return np.mod(9.533088395981618 + (gps - 1126260000.) / 3600. * 24. / cst.sidereal_day, 24) * np.pi / 12.



def yGW(i, j, polarizations, eij, theta, ra, psi, L, ff):
    ek = -np.array([np.sin(theta) * np.cos(ra), np.sin(theta) * np.sin(ra), np.cos(theta)])
    u = np.array([np.cos(theta) * np.cos(ra), np.cos(theta) * np.sin(ra), -np.sin(theta)])
    v = np.array([-np.sin(ra), np.cos(ra), 0])

    m = -u * np.sin(psi) - v * np.cos(psi)
    n = -u * np.cos(psi) + v * np.sin(psi)

    hxx = polarizations[:, 0] * (m[0] * m[0] - n[0] * n[0]) + polarizations[:, 1] * (m[0] * n[0] + n[0] * m[0])
    hxy = polarizations[:, 0] * (m[0] * m[1] - n[0] * n[1]) + polarizations[:, 1] * (m[0] * n[1] + n[0] * m[1])
    hxz = polarizations[:, 0] * (m[0] * m[2] - n[0] * n[2]) + polarizations[:, 1] * (m[0] * n[2] + n[0] * m[2])
    hyy = polarizations[:, 0] * (m[1] * m[1] - n[1] * n[1]) + polarizations[:, 1] * (m[1] * n[1] + n[1] * m[1])
    hyz = polarizations[:, 0] * (m[1] * m[2] - n[1] * n[2]) + polarizations[:, 1] * (m[1] * n[2] + n[1] * m[2])
    hzz = polarizations[:, 0] * (m[2] * m[2] - n[2] * n[2]) + polarizations[:, 1] * (m[2] * n[2] + n[2] * m[2])

    if i == np.mod(j + 1, 3):
        sgn = -1
    else:
        sgn = 1
    k = np.delete(np.array([0, 1, 2]), [i, j])[0]

    muk = (eij[:, np.mod(k + 1, 3), :] - eij[:, np.mod(k - 1, 3), :]) @ ek
    muk = muk[:, np.newaxis]
    muj = (eij[:, np.mod(j + 1, 3), :] - eij[:, np.mod(j - 1, 3), :]) @ ek
    muj = muj[:, np.newaxis]

    proj = eij[:, i, :] @ ek

    # strain along the arm, h_ab e_a e_b: the off-diagonal terms appear twice
    h_ifo = eij[:, i, 0] ** 2 * hxx + eij[:, i, 1] ** 2 * hyy + eij[:, i, 2] ** 2 * hzz \
            + 2 * (eij[:, i, 0] * eij[:, i, 1] * hxy + eij[:, i, 0] * eij[:, i, 2] * hxz + eij[:, i, 1] * eij[:, i, 2] * hyz)

    y = 0.5 / (1 + sgn * proj[:, np.newaxis]) * (
            np.exp(2j * np.pi * ff * L / cst.c * (muk / 3. + 1.)) - np.exp(2j * np.pi * ff * L / cst.c * muj / 3.)) * h_ifo[:,np.newaxis]

    return y


def alpha(i, yGWij, L, ff):
    dL = np.exp(2j * np.pi * ff[:, 0] * L / cst.c)
    dL2 = np.exp(4j * np.pi * ff[:, 0] * L / cst.c)

    return yGWij[:, np.mod(i + 1, 3), i] - yGWij[:, np.mod(i - 1, 3), i] \
           + dL * (yGWij[:, i, np.mod(i - 1, 3)] - yGWij[:, i, np.mod(i + 1, 3)]) \
           + dL2 * (yGWij[:, np.mod(i - 1, 3), np.mod(i + 1, 3)] - yGWij[:, np.mod(i + 1, 3), np.mod(i - 1, 3)])


def AET(polarizations, eij, theta, ra, psi, L, ff):
    yGWij = np.zeros((len(ff), 3, 3), dtype='complex')
    for k1 in np.arange(3):
        for k2 in np.arange(k1 + 1, 3):
            yGWij[:, k1, k2] = yGW(k1, k2, polarizations, eij, theta, ra, psi, L, ff)[:, 0]
            yGWij[:, k2, k1] = yGW(k2, k1, polarizations, eij, theta, ra, psi, L, ff)[:, 0]

    a0 = alpha(0, yGWij, L, ff)
    a1 = alpha(1, yGWij, L, ff)
    a2 = alpha(2, yGWij, L, ff)

    A = (a2 - a0) / np.sqrt(2)
    E = (a0 - 2 * a1 + a2) / np.sqrt(6)
    T = (a0 + a1 + a2) / np.sqrt(3)

    return np.hstack((A[:, np.newaxis], E[:, np.newaxis], T[:, np.newaxis]))


def projection(parameters, detector, polarizations, timevector, frequencyvector=None,
               long_wavelength_approx=True, redefine_tf_vectors=None, observation_start=None,
               time_window=True):
    """Signal of a frequency-domain waveform in the components of a detector.

    :param parameters: the signal's parameters
    :param detector: a `Detector`
    :param polarizations: plus and cross polarizations, shape (number of frequencies, 2)
    :param timevector: time of each frequency, t(f), as GPS time
    :param frequencyvector: the frequencies of the polarizations; defaults to the detector's
    :param long_wavelength_approx: Earth detectors only; False includes the arms' transfer functions
    :param observation_start: start of the observation (GPS) for space detectors;
        default: `geocent_time - mission_lifetime`
    :param time_window: whether to set the signal to zero outside the observation; False for
        frequencies that were chosen within it (such as the grids of
        `GWFish.modules.signals.detector_signal`), so that the derivatives of the signal
        do not see the window's edge move
    :return: array of shape (number of frequencies, number of detector components)

    The signal is zero at frequencies above the parameter `max_frequency_cutoff`, if given,
    and, for space detectors, outside the observation: from `observation_start` (default
    `geocent_time - mission_lifetime`) for the mission's lifetime.
    `GWFish.modules.signals.detector_signal` gives the signal on a frequency grid made for it,
    which starts at the frequency the signal has at the start of the observation.
    """
    if frequencyvector is None:
        frequencyvector = detector.frequencyvector
    frequencyvector = np.reshape(frequencyvector, (-1, 1))
    times = np.reshape(timevector, -1)

    if redefine_tf_vectors is not None:
        warnings.warn(
            "redefine_tf_vectors is deprecated and has no effect: use "
            "GWFish.modules.signals.detector_signal, which gives each signal its own frequency grid.",
            DeprecationWarning, stacklevel=2)

    in_band = np.ones(len(times), dtype=bool)
    f_max = parameters.get('max_frequency_cutoff', None)
    if f_max is not None and np.isfinite(f_max):
        in_band &= frequencyvector[:, 0] <= f_max
    if time_window and detector.mission_lifetime is not None:
        if observation_start is None:
            observation_start = parameters['geocent_time'] - detector.mission_lifetime
        # (with a small tolerance for a grid that starts or ends exactly at the observation's edges)
        tolerance = 1e-9 * detector.mission_lifetime
        in_band &= (times >= observation_start - tolerance) \
            & (times <= observation_start + detector.mission_lifetime + tolerance)

    proj = np.zeros((len(times), len(detector.components)), dtype=complex)
    if np.any(in_band):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', AstropyWarning)
            if detector.location == 'earth':
                proj = projection_earth(parameters, detector, polarizations, timevector, in_band,
                                        long_wavelength_approx=long_wavelength_approx,
                                        frequencyvector=frequencyvector)
            elif detector.location == 'moon':
                proj = projection_moon(parameters, detector, polarizations, timevector, in_band,
                                       frequencyvector=frequencyvector)
            elif detector.location == 'solarorbit':
                proj = projection_solarorbit(parameters, detector, polarizations, timevector, in_band,
                                             frequencyvector=frequencyvector)
            else:
                raise ValueError(f'Unknown detector location {detector.location}')

    if redefine_tf_vectors:
        return proj, times, frequencyvector
    return proj


def projection_solarorbit(parameters, detector, polarizations, timevector, in_band_slice=slice(None), frequencyvector=None):
    """
    TDI channels A, E, T of a triangular constellation in orbit around the Sun.

    The spacecraft positions come from ephemeris.SolarOrbitEphemeris, in ICRS, so
    ra, dec and psi are used as given. The signal is delayed by the light travel time
    to the barycentric position of the constellation centre; the delays between the
    spacecraft and the centre are part of the single-link responses (yGW).
    """
    if frequencyvector is None:
        frequencyvector = detector.frequencyvector
    ff = np.reshape(frequencyvector, (-1, 1))[in_band_slice]
    components = detector.components

    proj = np.zeros(
        shape=(np.size(timevector), len(components)),
        dtype=complex
    )

    times = np.reshape(timevector, -1)[in_band_slice]

    ra = parameters['ra']
    dec = parameters['dec']
    psi = parameters['psi']

    theta = np.pi / 2. - dec

    constellation = components[0].ephem
    pp = constellation.spacecraft_positions(times)
    eij = (pp[:, [1, 2, 0], :] - pp[:, [2, 0, 1], :]) / components[0].L

    phase_shift = constellation.phase_term(ra, dec, times, np.reshape(ff, -1))

    proj[in_band_slice, :] = AET(polarizations[in_band_slice, :], eij, theta, ra, psi, components[0].L, ff) \
        * np.exp(-1.j * phase_shift)[:, np.newaxis]

    return proj

def sinc(x):
    return np.sin(x)/x

def Michelson_transfer_function(x, x_c, proj_arm):

    norm_f = x/(2*x_c)

    term1 = sinc(norm_f*(1-proj_arm)) * np.exp(-1.j * norm_f *(3+proj_arm))
    term2 = sinc(norm_f*(1+proj_arm)) * np.exp(-1.j * norm_f *(1+proj_arm))

    return 0.5 * (term1 + term2)


def projection_earth(parameters, detector, polarizations, timevector, in_band_slice=slice(None), long_wavelength_approx = True, frequencyvector=None):
    """
    See Nishizawa et al. (2009) arXiv:0903.0528 for definitions of the polarisation tensors.
    [u, v, w] represent the Earth-frame
    [m, n, omega] represent the wave-frame
    Note1: there is a typo in the definition of the wave-frame in Nishizawa et al.
    Note2: it is computationally more expensive to use numpy.einsum instead of working with several vector quantities
    """

    # timevector = parameters['geocent_time'] * np.ones_like(timevector)  # switch off Earth's rotation

    nf = len(polarizations[:, 0])
    if frequencyvector is None:
        frequencyvector = detector.frequencyvector
    ff = np.reshape(frequencyvector, (-1, 1))[in_band_slice, :]

    components = detector.components
    proj = np.zeros((nf, len(components)), dtype=complex)

    if timevector.ndim == 1:
        timevector = timevector[:, np.newaxis]

    ra = parameters['ra']
    dec = parameters['dec']
    psi = parameters['psi']

    # generally the long wavelenght approximation is True
    # when long_wl it is set to 1 inside the parmaeters passed, you automatically set long_wavelenght_approx = False

    theta = np.pi / 2. - dec
    gmst = GreenwichMeanSiderealTime(timevector[in_band_slice])
    phi = ra - gmst

    # wave vector components
    kx = -np.sin(theta) * np.cos(phi)
    ky = -np.sin(theta) * np.sin(phi)
    kz = -np.cos(theta)

    # start_time = time.time()
    # u = np.array([np.cos(theta) * np.cos(phi[:,0]), np.cos(theta) * np.sin(phi[:,0]), -np.sin(theta)*np.ones_like(phi[:,0])])
    ux = np.cos(theta) * np.cos(phi[:, 0])
    uy = np.cos(theta) * np.sin(phi[:, 0])
    uz = -np.sin(theta)
    # v = np.array([-np.sin(phi[:,0]), np.cos(phi[:,0]), np.zeros_like(phi[:,0])])
    vx = -np.sin(phi[:, 0])
    vy = np.cos(phi[:, 0])
    vz = 0
    # print("Creating vectors u,v: %s seconds" % (time.time() - start_time))

    # start_time = time.time()
    # m = -u * np.sin(psi) - v * np.cos(psi)
    mx = -ux * np.sin(psi) - vx * np.cos(psi)
    my = -uy * np.sin(psi) - vy * np.cos(psi)
    mz = -uz * np.sin(psi) - vz * np.cos(psi)
    # n = -u * np.cos(psi) + v * np.sin(psi)
    nx = -ux * np.cos(psi) + vx * np.sin(psi)
    ny = -uy * np.cos(psi) + vy * np.sin(psi)
    nz = -uz * np.cos(psi) + vz * np.sin(psi)
    # print("Creating vectors m, n: %s seconds" % (time.time() - start_time))

    # start_time = time.time()
    # hpij = np.einsum('ij,kj->jik', m, m) - np.einsum('ij,kj->jik', n, n)
    # hcij = np.einsum('ij,kj->jik', m, n) + np.einsum('ij,kj->jik', n, m)
    # hij = np.einsum('i,ijk->ijk', polarizations[:, 0], hpij) + np.einsum('i,ijk->ijk', polarizations[:, 1], hcij)
    hxx = polarizations[in_band_slice, 0] * (mx * mx - nx * nx) + polarizations[in_band_slice, 1] * (mx * nx + nx * mx)
    hxy = polarizations[in_band_slice, 0] * (mx * my - nx * ny) + polarizations[in_band_slice, 1] * (mx * ny + nx * my)
    hxz = polarizations[in_band_slice, 0] * (mx * mz - nx * nz) + polarizations[in_band_slice, 1] * (mx * nz + nx * mz)
    hyy = polarizations[in_band_slice, 0] * (my * my - ny * ny) + polarizations[in_band_slice, 1] * (my * ny + ny * my)
    hyz = polarizations[in_band_slice, 0] * (my * mz - ny * nz) + polarizations[in_band_slice, 1] * (my * nz + ny * mz)
    hzz = polarizations[in_band_slice, 0] * (mz * mz - nz * nz) + polarizations[in_band_slice, 1] * (mz * nz + nz * mz)
    # print("Calculation GW tensor: %s seconds" % (time.time() - start_time))

    # start_time = time.time()
    for k in np.arange(len(components)):
        e1 = components[k].e1
        e2 = components[k].e2

        # interferometer position
        # x_det = components[k].position[0] * cst.R_earth
        # y_det = components[k].position[1] * cst.R_earth
        # z_det = components[k].position[2] * cst.R_earth
        # phase_shift = np.squeeze(x_det * kx + y_det * ky + z_det * kz) * 2 * np.pi / cst.c * np.squeeze(ff)
        
        phase_shift = components[k].ephem.phase_term(ra, dec, np.squeeze(timevector)[in_band_slice], np.squeeze(ff))

        if long_wavelength_approx:
            
            proj[in_band_slice, k] = 0.5 * (e1[0] ** 2 - e2[0] ** 2) * hxx \
                        + 0.5 * (e1[1] ** 2 - e2[1] ** 2) * hyy \
                        + 0.5 * (e1[2] ** 2 - e2[2] ** 2) * hzz \
                        + (e1[0] * e1[1] - e2[0] * e2[1]) * hxy \
                        + (e1[0] * e1[2] - e2[0] * e2[2]) * hxz \
                        + (e1[1] * e1[2] - e2[1] * e2[2]) * hyz

            proj[in_band_slice, k] *= np.exp(-1.j * phase_shift)
        
        else:
            # the detailed calculation can be found at this link
            # https://thesis.unipd.it/handle/20.500.12608/1/browse?filter_type=authority&authority=ist48184&filter_value=ist48184&filter_value_display=Amalberti%2C+Loris&type=author&sort_by=ASC&order=&rpp=20
            # in section 2.2
            
            proj_arm1 = kx*e1[0] + ky*e1[1] + kz*e1[2]
            proj_arm2 = kx*e2[0] + ky*e2[1] + kz*e2[2]

            f_c = cst.c / (2*np.pi*detector.L)

            T1 = Michelson_transfer_function(np.squeeze(ff), f_c, proj_arm1[:,0])
            T2 = Michelson_transfer_function(np.squeeze(ff), f_c, proj_arm2[:,0])
                        
            proj[in_band_slice, k] = 0.5 * (T1 * e1[0] ** 2  - T2 * e2[0] ** 2) * hxx \
            + 0.5 * (T1 * e1[1] ** 2 - T2 * e2[1] ** 2) * hyy \
            + 0.5 * (T1 * e1[2] ** 2 - T2 * e2[2] ** 2) * hzz \
            + (T1 * e1[0] * e1[1] - T2 * e2[0] * e2[1]) * hxy \
            + (T1 * e1[0] * e1[2] - T2 * e2[0] * e2[2]) * hxz \
            + (T1 * e1[1] * e1[2] - T2 * e2[1] * e2[2]) * hyz

            proj[in_band_slice, k] *= np.exp(-1.j * phase_shift)
        
    #print("Calculation of projection: %s seconds" % (time.time() - start_time))

    return proj


def projection_moon(parameters, detector, polarizations, timevector, in_band_slice=slice(None), frequencyvector=None):
    """
    Response of a lunar seismometer array: each component measures the strain
    h_ij e1_i e2_j, with e1 the local vertical and e2 the horizontal direction of the
    component (azimuth from east towards north), as in Dyson's half-space model.

    The local frame and the barycentric position of the station come from
    ephemeris.LunarStationEphemeris, so the frame follows the Moon's actual
    orientation (pole, rotation, librations) in ICRS.
    The wave frame [m, n] follows Nishizawa et al. (2009) arXiv:0903.0528,
    as for the Earth-based detectors.
    """

    nt = len(polarizations[:, 0])
    components = detector.components
    proj = np.zeros((nt, len(components)), dtype=complex)

    times = np.reshape(timevector, -1)[in_band_slice]
    if frequencyvector is None:
        frequencyvector = detector.frequencyvector
    frequencies = np.reshape(frequencyvector, -1)[in_band_slice]

    ra = parameters['ra']
    dec = parameters['dec']
    psi = parameters['psi']

    # wave-frame polarization tensors in ICRS
    theta = np.pi / 2. - dec
    u = np.array([np.cos(theta) * np.cos(ra), np.cos(theta) * np.sin(ra), -np.sin(theta)])
    v = np.array([-np.sin(ra), np.cos(ra), 0.])
    m = -u * np.sin(psi) - v * np.cos(psi)
    n = -u * np.cos(psi) + v * np.sin(psi)
    e_plus = np.outer(m, m) - np.outer(n, n)
    e_cross = np.outer(m, n) + np.outer(n, m)

    h_plus = polarizations[in_band_slice, 0]
    h_cross = polarizations[in_band_slice, 1]

    for k, component in enumerate(components):
        vertical, north, east = component.ephem.frame(times)
        horizontal = np.cos(component.azimuth) * east + np.sin(component.azimuth) * north

        f_plus = np.einsum('ti,ij,tj->t', vertical, e_plus, horizontal)
        f_cross = np.einsum('ti,ij,tj->t', vertical, e_cross, horizontal)

        phase_shift = component.ephem.phase_term(ra, dec, times, frequencies)

        proj[in_band_slice, k] = (h_plus * f_plus + h_cross * f_cross) * np.exp(-1.j * phase_shift)

    return proj


def lisaGWresponse(detector):
    ff = detector.frequencyvector
    nf = len(ff)

    polarizations = np.ones((nf, 2))
    components = detector.components

    ra = 0
    dec = np.pi / 2.
    psi = 0

    theta = np.pi / 2. - dec

    # constellation at a fixed reference time: the sky-averaged response does not depend on it
    pp = np.repeat(components[0].ephem.spacecraft_positions(np.array([1.6e9])), nf, axis=0)
    eij = (pp[:, [1, 2, 0], :] - pp[:, [2, 0, 1], :]) / components[0].L

    doppler_to_strain = cst.c / (components[0].L * 2 * np.pi * ff)
    proj = doppler_to_strain * AET(polarizations, eij, theta, ra, psi, components[0].L, ff)

    plt.figure()
    plt.loglog(ff, np.abs(proj[:, 0]))
    plt.loglog(ff, np.abs(proj[:, 1]))
    plt.loglog(ff, np.abs(proj[:, 2]))
    plt.xlabel('Frequency [Hz]')
    plt.ylabel('GW response')
    plt.xlim((ff[0], ff[-1]))
    plt.ylim((1e-5, 10))
    plt.grid(True)
    plt.legend(['A', 'E', 'T'])
    plt.tight_layout()
    plt.savefig('ResponseGW_' + detector.name + '.png')
    plt.close()

    N = 10000
    for k in range(N):
        ra = 2 * np.pi * np.random.rand()
        costheta = 2 * np.random.rand() - 1
        psi = 2 * np.pi * np.random.rand()

        doppler_to_strain = cst.c / (components[0].L * 2 * np.pi * ff)
        proj += (doppler_to_strain * AET(polarizations, eij, np.arccos(costheta), ra, psi, components[0].L,
                                         ff)) ** 2

    proj /= N

    psds = np.zeros((nf, 3))
    for k in range(3):
        psds[:, k] = components[k].Sn(ff[:, 0])

    plt.figure()
    plt.loglog(ff, np.sqrt(psds[:, 0] / np.abs(proj[:, 0])))
    plt.loglog(ff, np.sqrt(psds[:, 1] / np.abs(proj[:, 1])))
    plt.loglog(ff, np.sqrt(psds[:, 2] / np.abs(proj[:, 2])))
    plt.loglog(ff, 1 / np.sqrt(
        np.abs(proj[:, 0]) / psds[:, 0] + np.abs(proj[:, 1]) / psds[:, 1] + np.abs(proj[:, 2]) / psds[:, 2]))
    plt.xlabel('Frequency [Hz]')
    plt.ylabel('Sensitivity [Hz^{-1/2}]')
    plt.xlim((ff[0], ff[-1]))
    # plt.ylim((1e-5, 10))
    plt.grid(True)
    plt.legend(['A', 'E', 'T', 'combined'])
    plt.tight_layout()
    plt.savefig('Sensitivity_Skyav_GW_' + detector.name + '.png')
    plt.close()


def SNR(detector, signals, use_duty_cycle: bool = False, frequencyvector = None):
    if signals.ndim == 1:
        signals = signals[:, np.newaxis]

    if frequencyvector is None:
        frequencyvector = detector.frequencyvector
    frequencyvector = np.reshape(frequencyvector, -1)
    components = detector.components

    SNRs = np.zeros(len(components))
    if len(frequencyvector) < 2:
        return SNRs
    for k, component in enumerate(components):
        integrand = np.abs(signals[:, k]) ** 2 / component.Sn(frequencyvector)
        SNRs[k] = np.sqrt(4 * trapezoid(integrand, frequencyvector, axis=0))

        # set SNRs to zero if interferometer is not operating (according to its duty factor [0,1])
        if use_duty_cycle:
            operating = np.random.rand()
            #print('operating = ',operating)
            if components[k].duty_factor < operating:
                SNRs[k] = 0.

    return SNRs


def analyzeDetections(network, parameters, population, networks_ids):

    detSNR = network.detection_SNR

    ns = len(network.SNR)
    N = len(networks_ids)

    save_data = parameters

    delim = " "
    header = delim.join(parameters.keys())

    for n in np.arange(N):
        maxz = 0

        network_ids = networks_ids[n]
        network_name = '_'.join([network.detectors[k].name for k in network_ids])

        print('Network: ' + network_name)

        SNR = 0
        for d in network_ids:
            SNR += network.detectors[d].SNR ** 2
        SNR = np.sqrt(SNR)

        save_data = np.c_[save_data, SNR]
        header += " " + network_name + "_SNR"

        threshold = SNR > detSNR[1]

        ndet = len(np.where(threshold)[0])

        if ndet > 0:
            maxz = np.max(parameters['redshift'].iloc[np.where(threshold)].to_numpy())
        print(
            'Detected signals with SNR>{:.3f}: {:.3f} ({:} out of {:}); z<{:.3f}'.format(detSNR[1], ndet / ns, ndet, ns,
                                                                                         maxz))

        print('SNR: {:.3f} (min) , {:.3f} (max) '.format(np.min(SNR), np.max(SNR)))

    if 'id' in parameters.columns:
        np.savetxt('Signals_' + population + '.txt', save_data, delimiter=' ', fmt='%s '+"%.3f "*(len(save_data[0,:])-1),
                   header=header, comments='')
    else:
        np.savetxt('Signals_' + population + '.txt', save_data, delimiter=' ', fmt='%.3f', header=header, comments='')

def is_null_slice(s):
    if s.stop is None:
        return False
    if s.start == s.stop == 0:
        return True
    return False
