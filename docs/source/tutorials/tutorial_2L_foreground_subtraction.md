# Cross-correlating the compact-binary foreground with two L-shaped detectors

A stochastic gravitational-wave background is searched for by cross-correlating 
two detectors. 
For the Einstein Telescope in its "2L" configuration, two L-shaped interferometers 
at different sites, the expected cross-correlation of an isotropic background is 
the overlap reduction function (ORF) $\gamma(f)$ times $\Omega_{\rm GW}(f)$, and 
$\gamma$ depends on the relative orientation of the two detectors: it is close to 1 
at low frequencies for aligned detectors, and it vanishes at all frequencies for 
detectors rotated by 45° with respect to each other.

The foreground of compact binary coalescences (CBCs) is not an isotropic Gaussian 
background. 
It is a finite set of sources, each coming from one direction, and the loudest ones 
can be detected and subtracted individually.
This tutorial shows how to

1. set up two L-shaped detectors and compute their ORF from GWFish's detector responses;
2. compute the power and cross-power spectral densities (PSD and CPSD) of a 
   population of binary black holes (BBHs) from 10-s FFT segments;
3. subtract every signal with network signal-to-noise ratio (SNR) above 8 with the 
   error that a noise realisation would cause on its parameters, and compute the 
   spectra of the residual.

For the parameter errors we use Eq. (45) of 
[Cutler & Harms (2006)](https://doi.org/10.1103/PhysRevD.73.042001),

$$ \Delta\theta^a = (\Gamma^{-1})^{ab}\, \langle n | \partial_b h \rangle\,,
$$

where $\Gamma$ is the Fisher matrix and $n$ a noise realisation, and the subtraction 
error to first order, $\delta h = \partial_a h\, \Delta\theta^a$ (their Eq. 46). 
Its norm $\langle \delta h | \delta h \rangle$ follows a $\chi^2$ distribution with 
as many degrees of freedom as there are parameters (their Eq. 47).

```{note}
Evaluating the waveform exactly at $\theta + \Delta\theta$ instead of using the 
linear error is not a good approximation here: with two detectors, the Fisher-matrix 
errors on the sky position, polarisation, phase, distance and inclination are often too 
large for the linear expansion around the true parameters to hold. Realistic best-fit 
parameters would have to come from a full Bayesian analysis.
```

## Two L-shaped detectors

We place one detector at Sos Enattos in Sardinia and one in Lusatia. The first 
detector has one arm along the great circle through both sites; the second one is 
either aligned with it or rotated by 45°.
The detectors are defined in a configuration file, which we write to a temporary folder.

```python
>>> import tempfile
>>> from pathlib import Path
>>> import numpy as np
>>> import pandas as pd
>>> import yaml
>>> from GWFish.modules.detection import Network, projection, SNR, PSD_PATH
>>> from GWFish.modules.waveforms import IMRPhenomD
>>> from GWFish.modules.fishermatrix import Derivative, invertSVD
>>> from GWFish.modules.auxiliary import scalar_product

>>> sites = {'SAR': (40.443, 9.457), 'LUS': (51.31, 14.19)}

>>> def unit_vector(lat, lon):
...     lat, lon = np.radians(lat), np.radians(lon)
...     return np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])

>>> def great_circle_azimuth(site):
...     # azimuth (from east towards north) of the great circle through both sites
...     lat, lon = np.radians(sites[site])
...     east = np.array([-np.sin(lon), np.cos(lon), 0.])
...     north = np.array([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)])
...     up = unit_vector(*sites[site])
...     baseline = unit_vector(*sites['LUS']) - unit_vector(*sites['SAR'])
...     tangent = baseline - np.dot(baseline, up) * up
...     return np.degrees(np.arctan2(tangent @ north, tangent @ east))

>>> def L_detector(site, rotation=0.):
...     lat, lon = sites[site]
...     return {
...         'lat': f'{lat} * np.pi / 180.', 'lon': f'{lon} * np.pi / 180.',
...         'opening_angle': 'np.pi / 2.',
...         'azimuth': f'{great_circle_azimuth(site) + rotation} * np.pi / 180.',
...         'psd_data': 'ET_psd.txt', 'psd_path': f"Path(r'{PSD_PATH}')",
...         'duty_factor': 1.0, 'detector_class': 'earthL', 'arm_length': 15000,
...         'plotrange': '2, 1000, 1e-26, 1e-20', 'fmin': 2., 'fmax': 1024.,
...         'spacing': 'geometric', 'df': 0.0625, 'npoints': 1000,
...     }

>>> config = {'SAR': L_detector('SAR'), 'LUS0': L_detector('LUS'), 'LUS45': L_detector('LUS', 45.)}
>>> config_file = Path(tempfile.mkdtemp()) / 'ET_2L.yaml'
>>> with open(config_file, 'w') as file:
...     yaml.safe_dump(config, file)

>>> network = Network(list(config), config=config_file)
>>> detectors = {detector.name: detector for detector in network.detectors}
>>> pairs = {'aligned': ('SAR', 'LUS0'), '45 deg': ('SAR', 'LUS45')}
>>> frequencyvector = detectors['SAR'].frequencyvector
>>> f = frequencyvector[:, 0]
>>> S_n = detectors['SAR'].components[0].Sn(f)

```

## Overlap reduction functions

The ORF matrix is the sky average of the products of the detector responses to a 
plane wave, normalised so that two co-located, co-aligned L-shaped detectors give 1:

$$ \Gamma_{ij}(f) = \frac{5}{8\pi} \int {\rm d}\Omega \sum_{A = +, \times} 
{\rm Re}\left[R_i^A(f, \hat n)\, R_j^{A*}(f, \hat n)\right]\,.
$$

We compute it with `projection`, which includes the arrival-time phase at each 
site, on a coarse grid in the sky (enough for a check; use more nodes for a figure).

```python
>>> n_theta = 12
>>> mu, weights = np.polynomial.legendre.leggauss(n_theta)
>>> declinations = np.pi / 2 - np.arccos(mu)
>>> right_ascensions = np.arange(2 * n_theta) * np.pi / n_theta
>>> t_ref = 1104105616.
>>> times = np.full(len(f), t_ref)
>>> plus = np.column_stack([np.ones(len(f)), np.zeros(len(f))]).astype(complex)
>>> cross = np.column_stack([np.zeros(len(f)), np.ones(len(f))]).astype(complex)

>>> names = list(config)
>>> Gamma = np.zeros((len(f), 3, 3))
>>> for dec, weight in zip(declinations, weights):
...     for ra in right_ascensions:
...         direction = {'ra': ra, 'dec': dec, 'psi': 0., 'geocent_time': t_ref}
...         for polarization in (plus, cross):
...             R = np.stack([projection(direction, detectors[n], polarization, times)[:, 0] for n in names], 1)
...             Gamma += weight * np.pi / n_theta * np.real(R[:, :, None] * np.conj(R[:, None, :]))
>>> Gamma *= 5 / (8 * np.pi)

>>> gamma = {pair: Gamma[:, 0, names.index(b)] for pair, (a, b) in pairs.items()}
>>> print(f"{np.interp(10., f, gamma['aligned']):.2f}")
0.97
>>> print(abs(np.interp(10., f, gamma['45 deg'])) < 1e-6)
True

```

At 10 Hz the aligned pair recovers almost all of the isotropic signal, while the 
ORF of the 45° pair vanishes. 
It vanishes at every frequency; on this coarse grid, the sky integral of the rapidly 
oscillating arrival-time phase leaves a small numerical residual at high frequencies, 
which decreases as `n_theta` is increased.

## Anisotropic backgrounds

Can an anisotropic background restore the cross-correlation of the 45° pair?
We expand the power on the sky as $P(\hat n) = \sum_{lm} p_{lm} \sqrt{4\pi}\, Y_{lm}(\hat n)$, 
with $p_{00} = 1$ for an isotropic background of unit power, so that the expected 
cross-correlation is $\sum_{lm} p_{lm} \gamma_{lm}(f)$ with

$$ \gamma_{lm}(f) = \frac{5}{8\pi} \int {\rm d}\Omega\, \sqrt{4\pi}\, Y_{lm}(\hat n) \sum_{A} 
R_1^A(f, \hat n)\, R_2^{A*}(f, \hat n)\,.
$$

Since $\sqrt{4\pi}\, Y_{00} = 1$, $\gamma_{00}$ is the ORF $\gamma$ defined above.

For a statistically isotropic sky, in which the GW power fluctuates by a fraction 
$\delta_l$ (rms) in multipole $l$, the response per unit rms anisotropy is 
$\rho_l(f) = \sqrt{\sum_m |\gamma_{lm}|^2 / (2l + 1)}$; for $l = 0$ it is $|\gamma(f)|$. 
We compute it at 10 Hz with the same sky grid and detector responses as above.

```python
>>> try:
...     from scipy.special import sph_harm_y
... except ImportError:  # scipy < 1.15
...     from scipy.special import sph_harm
...     def sph_harm_y(l, m, theta, phi):
...         return sph_harm(m, l, phi, theta)

>>> i10 = np.argmin(np.abs(f - 10.))
>>> lm = [(l, m) for l in range(5) for m in range(-l, l + 1)]
>>> gamma_lm = {pair: np.zeros(len(lm), dtype=complex) for pair in pairs}
>>> for dec, weight in zip(declinations, weights):
...     for ra in right_ascensions:
...         direction = {'ra': ra, 'dec': dec, 'psi': 0., 'geocent_time': t_ref}
...         Y = np.array([sph_harm_y(l, m, np.pi / 2 - dec, ra) for l, m in lm])
...         for polarization in (plus, cross):
...             R = {n: projection(direction, detectors[n], polarization, times)[i10, 0] for n in names}
...             for pair, (a, b) in pairs.items():
...                 gamma_lm[pair] += 5 / (8 * np.pi) * weight * np.pi / n_theta * np.sqrt(4 * np.pi) * Y * R[a] * np.conj(R[b])

>>> def rho(pair, l):
...     index = [k for k, (ll, m) in enumerate(lm) if ll == l]
...     return np.sqrt(np.sum(np.abs(gamma_lm[pair][index]) ** 2) / (2 * l + 1))

>>> print(f"{rho('aligned', 0):.2f}")
0.97
>>> print(rho('45 deg', 0) < 1e-6)
True
>>> print(', '.join(f"{rho('45 deg', l):.2f}" for l in range(1, 5)))
0.00, 0.05, 0.01, 0.05

```

At 45°, the quadrupole and the $l = 4$ multipole still couple at low frequencies, 
but with only about 5% of the response of the aligned pair to an isotropic 
background, and the odd multipoles need the arrival-time phase between the sites, 
which is small at 10 Hz. 
Weighting with the sensitivity curve and summing over all frequencies gives the 
response factors $r_l$, for which 
$\langle {\rm SNR}^2\rangle_{45^\circ} / {\rm SNR}^2_{\rm aligned} = \sum_l \delta_l^2 r_l^2$. 
A search that follows the modulation of the correlation over a sidereal day collects 
all $m$; a search on the time-averaged correlation only $m = 0$.

```{figure} ../figures/et2l_anisotropy_orf_response.png
(a) Isotropic ORF of the aligned and the 45° Sardinia–Lusatia pairs; the 45° ORF 
vanishes at every frequency. (b) Response $\rho_l$ of the 45° pair per unit rms 
anisotropy for $l = 1$–4, with $|\gamma|$ of the aligned pair. Grey band: 10–90% of the 
cross-correlation SNR weight for a flat $\Omega_{\rm GW}$ with the ET 15-km sensitivity.
Long-wavelength limit, sky quadrature with 96 × 192 nodes.
```

```{figure} ../figures/et2l_anisotropy_snr.png
(a) Response factors $r_l$ relative to the aligned isotropic SNR, for a flat 
$\Omega_{\rm GW}$ and the ET 15-km sensitivity: aligned pair (circles), 45° pair with 
a sidereal search (filled squares) and with the time-averaged correlation only 
(open squares). At 45°, $r_2 = 0.050$ and $r_4 = 0.047$. 
(b) SNR of the 45° pair relative to the aligned pair against the total rms anisotropy, 
for a dipole, a quadrupole and a flat angular spectrum ($l = 1$–8); solid lines: 
sidereal search, dashed lines: time-averaged. Star: the kinematic dipole 
($4v/c = 4.9\times10^{-3}$) in its actual direction, $2.5\times10^{-6}$ for a sidereal search.
```

```{figure} ../figures/et2l_orientation_dependence.png
Dependence on the relative orientation $\beta$ of the two detectors. The isotropic 
SNR follows $|\cos 2\beta|$; the $l = 2$ response falls from 0.29 (aligned) to 0.050 
(45°), the $l = 4$ response stays near 0.047, and the dipole response has a sharp 
minimum at 45°.
```

Even an rms anisotropy of order unity would therefore recover only about 5% of the 
SNR that the aligned pair has for an isotropic background. 
The CBC foreground is different: it consists of a finite number of sources, and the 
loudest ones are not averaged away, as the rest of this tutorial shows.

## Signals in 10-s segments

As in the tutorial on {doc}`the astrophysical foreground <tutorial_superposed_cbc_signals>`, 
every frequency of a signal is assigned to the segment in which it is emitted, 
here with the 10-s FFT segments used for the cross-correlation. 
The PSD and CPSD averaged over the $N = T/\tau$ segments of the observation are

$$ S_{ij}(f) = \frac{2}{T} \sum_{\rm segments} {\rm Re}\left[\tilde h_i(f)\, \tilde h_j^*(f)\right]\,,
$$

where $\tilde h_i$ is the sum of all signals in a segment.
We observe for three hours; for a meaningful average, use at least 30 days 
(about 8000 BBH signals of this population).

```python
>>> parameters = pd.read_hdf('injections/BBH_1e5.hdf5')
>>> t0 = 1104105616.
>>> tau = 10.
>>> T_obs = 3 * 3600.
>>> n_segments = int(T_obs / tau)
>>> t_c = parameters['geocent_time']
>>> candidates = parameters[(t_c > t0) & (t_c - 3 * 3600. < t0 + T_obs)]
>>> print(len(candidates))
56

```

## Parameter errors from a noise realisation

For each signal we compute the derivatives of the detector strains with respect to 
the nine parameters of the population, using GWFish's `Derivative` class. 
A noise realisation consistent with the sensitivity curve is drawn as complex 
Gaussian Fourier amplitudes with $\langle |\tilde n(f_k)|^2\rangle = S_n(f_k)/(2 w_k)$, 
where $w_k$ are the trapezoid weights of GWFish's scalar product on the frequency 
grid; then $\langle n | g\rangle$ has variance $\langle g | g\rangle$ for any $g$.
Noise is drawn independently for each detector and each signal (BBH signals hardly 
overlap in time and frequency).
The noise of the Sardinia detector is the same for the two pairs.

```python
>>> fisher_parameters = ['ra', 'dec', 'psi', 'theta_jn', 'luminosity_distance',
...                      'mass_1', 'mass_2', 'geocent_time', 'phase']
>>> w = np.zeros(len(f))
>>> w[1:] += np.diff(f) / 2
>>> w[:-1] += np.diff(f) / 2
>>> rng = np.random.default_rng(42)
>>> threshold_SNR = 8.

>>> cells = {}         # (frequency index, segment) -> summed strain in every detector stream
>>> norms = {pair: [] for pair in pairs}
>>> n_subtracted = {pair: 0 for pair in pairs}

>>> def accumulate(stream, frequency_index, segment, strain):
...     for i, s, h in zip(frequency_index, segment, strain):
...         cells.setdefault((i, s), {}).setdefault(stream, 0j)
...         cells[(i, s)][stream] += h

>>> for _, p in candidates.iterrows():
...     p = p.to_dict()
...     waveform = IMRPhenomD('IMRPhenomD', p, {'frequencyvector': frequencyvector, 'f_ref': 50.})
...     polarizations = waveform()
...     t_of_f = waveform.t_of_f
...     segment = np.floor((np.ravel(t_of_f) - t0) / tau).astype(int)
...     observed = (segment >= 0) & (segment < n_segments)
...     if not observed.any():
...         continue
...     frequency_index = np.nonzero(observed)[0]
...     h = {n: projection(p, detectors[n], polarizations, t_of_f) for n in names}
...     noise = {n: (rng.standard_normal((len(f), 1)) + 1j * rng.standard_normal((len(f), 1)))
...                 * np.sqrt(S_n / (4 * w))[:, None] for n in names}
...     derivatives = {}
...     for n in names:
...         derivative = Derivative('IMRPhenomD', p, detectors[n], waveform_class=IMRPhenomD, f_ref=50.)
...         derivatives[n] = [derivative(q) for q in fisher_parameters]
...     for n in names:
...         accumulate(f'full {n}', frequency_index, segment[observed], h[n][observed, 0])
...     for pair, (a, b) in pairs.items():
...         residual = {a: h[a], b: h[b]}
...         snr = np.sqrt(np.sum(SNR(detectors[a], h[a]) ** 2) + np.sum(SNR(detectors[b], h[b]) ** 2))
...         if snr > threshold_SNR:
...             fisher = sum(np.array([[scalar_product(d1, d2, detectors[n])[0] for d2 in derivatives[n]]
...                                    for d1 in derivatives[n]]) for n in (a, b))
...             fisher_inverse, _ = invertSVD(fisher)
...             if fisher_inverse is not None:
...                 b_vector = sum(np.array([scalar_product(noise[n], d, detectors[n])[0] for d in derivatives[n]])
...                                for n in (a, b))
...                 delta_theta = fisher_inverse @ b_vector                    # Eq. (45)
...                 residual = {n: sum(d * x for d, x in zip(derivatives[n], delta_theta)) for n in (a, b)}  # Eq. (46)
...                 norms[pair].append(sum(scalar_product(residual[n], residual[n], detectors[n])[0] for n in (a, b)))
...                 n_subtracted[pair] += 1
...         for n in (a, b):
...             accumulate(f'residual {pair} {n}', frequency_index, segment[observed], residual[n][observed, 0])

>>> print(n_subtracted)
{'aligned': 21, '45 deg': 22}
>>> print(all(7 < np.mean(norm) < 12 for norm in norms.values()))
True

```

The mean norm of the subtraction error is close to the number of parameters, 9, as 
expected from Eq. (47) of Cutler & Harms (2006): the residual of a subtracted signal 
does not depend on its SNR.

## Spectra before and after subtraction

From the summed strain in every (frequency, segment) cell we compute the PSD of the 
Sardinia detector and the CPSD of each pair, and convert them to energy density with 
$\Omega(f) = 10\pi^2 f^3 S(f) / (3 H_0^2)$.
The uncertainty of a cross-correlation measurement in one frequency bin of width 
$1/\tau$ is $\sigma(f) = \sqrt{S_1 S_2 / N}$, also converted to $\Omega$ 
(Sharma & Harms 2020, [PRD 102, 063009](https://doi.org/10.1103/PhysRevD.102.063009)).

```python
>>> H0 = 2.4e-18
>>> to_omega = 10 * np.pi ** 2 * f ** 3 / (3 * H0 ** 2)

>>> def spectrum(stream_1, stream_2):
...     S = np.zeros(len(f))
...     for (i, s), values in cells.items():
...         S[i] += 2 * np.real(values.get(stream_1, 0j) * np.conj(values.get(stream_2, 0j))) / T_obs
...     return to_omega * S

>>> omega = {
...     'PSD before': spectrum('full SAR', 'full SAR'),
...     'PSD after': spectrum('residual aligned SAR', 'residual aligned SAR'),
...     'CPSD aligned before': spectrum('full SAR', 'full LUS0'),
...     'CPSD aligned after': spectrum('residual aligned SAR', 'residual aligned LUS0'),
...     'CPSD 45 deg before': spectrum('full SAR', 'full LUS45'),
...     'CPSD 45 deg after': spectrum('residual 45 deg SAR', 'residual 45 deg LUS45'),
... }
>>> sigma = to_omega * np.sqrt(S_n * S_n / (T_obs / tau))

>>> band = (f > 5) & (f < 50)
>>> print(omega['PSD after'][band].sum() / omega['PSD before'][band].sum() < 0.02)
True

```

Between 5 and 50 Hz, subtracting the signals with SNR above 8 lowers the foreground 
power by more than a factor of 50 even in these three hours. What is left consists of 
the signals below the threshold and the subtraction errors of the others.
To plot the spectra:

```python
>>> import matplotlib.pyplot as plt

>>> fig, axes = plt.subplots(3, 1, figsize=(7, 8), sharex=True)
>>> for ax, key in zip(axes, ['PSD', 'CPSD aligned', 'CPSD 45 deg']):
...     _ = ax.plot(f, omega[f'{key} before'], color='0.6', label='BBH foreground')
...     _ = ax.plot(f, omega[f'{key} after'], color='C0', label='after subtraction (SNR > 8)')
...     _ = ax.plot(f, sigma, color='green', label=r'ET $\sigma$')
...     _ = ax.set_yscale('symlog', linthresh=1e-15)
...     _ = ax.set_ylabel(r'$\Omega$')
...     _ = ax.set_title(key, loc='left')
>>> _ = axes[-1].set_xscale('log')
>>> _ = axes[-1].set_xlim(2, 1024)
>>> _ = axes[-1].set_xlabel('Frequency [Hz]')
>>> _ = axes[0].legend()

```

```{figure} ../figures/cbc_foreground_2L_subtraction.png
Energy density of the BBH foreground in 30 days (8317 signals), estimated from the 
PSD of the Sardinia detector (top) and from the CPSD of the aligned (middle) and 
45° (bottom) Sardinia–Lusatia pairs, before (grey) and after (blue) subtracting all 
signals with network SNR above 8 with the linear subtraction error of Eq. (46). 
The dashed line is an isotropic Gaussian background with the same mean spectrum, and 
the green lines are the ET 15-km uncertainty $\pm\sigma$ for 10-s segments averaged 
over 30 days. The middle and bottom panels use a symmetric logarithmic scale.
```

Over 30 days, 6142 (aligned) and 6392 (45°) of the 8317 signals have network SNR 
above 8. Subtracting them lowers the single-detector foreground by a factor 250–350 
between 5 and 30 Hz. 
In the aligned pair, the residual cross-correlation is below $\sigma$ at every 
frequency; summed over all 0.1-Hz bins between 2 and 1024 Hz, its signal-to-noise 
ratio is 1.5, against 651 before subtraction.

Before subtraction, the 45° pair is not blind to the foreground: although its ORF 
vanishes, a finite set of sources does not average the product of the two antenna 
patterns to zero, and the loudest, nearest signals leave a cross-correlation with 
band-integrated SNR 17 (for a filter matched to its shape). These are the signals that 
are subtracted first, and after subtraction this SNR is 0.03.

## A background clustered like the galaxies

How large is the 45° cross-correlation for a realistic anisotropy? The unresolved 
sources trace the large-scale distribution of galaxies. Jenkins et al. (2018, 
Phys. Rev. D 98, 063501) give the angular power spectrum of the astrophysical 
background in closed form for a galaxy correlation function $\propto r^{-\gamma}$,

$$ C_l = \frac{4\pi\mathcal{A}\; {}_3F_2\!\left(-l,\, l+1,\, 1-\gamma/2;\, 1,\, 2;\, 1\right)}
{\operatorname{sinc}(\pi\gamma/2)}\,, $$

in the normalisation where $\delta\Omega_{\rm GW}/\bar\Omega_{\rm GW} = \sum a_{lm} Y_{lm}$ 
and $\langle|a_{lm}|^2\rangle = C_l$. With $\gamma = 1.63$ and their inspiral-regime amplitude 
$\mathcal{A} = 9\times10^{-5}$, the rms fluctuation per multipole is 
$\delta_l = \sqrt{(2l+1)\,C_l/4\pi}$. The hypergeometric series terminates, so it is a 
finite sum:

```python
>>> def clustering_cl(l, amplitude=9e-5, slope=1.63):
...     c, total, term = 1 - slope / 2, 0., 1.
...     for k in range(l + 1):
...         total += term
...         term *= (-l + k) * (l + 1 + k) * (c + k) / ((1 + k) * (2 + k) * (k + 1))
...     return 4 * np.pi * amplitude * total / np.sinc(slope / 2)

>>> delta = {l: np.sqrt((2 * l + 1) * clustering_cl(l) / (4 * np.pi)) for l in range(1, 9)}
>>> print(', '.join(f"{delta[l]:.3f}" for l in range(1, 9)))
0.032, 0.037, 0.042, 0.045, 0.048, 0.050, 0.053, 0.055

```

Combined with the response factors $r_l$ of the 45° Sardinia–Lusatia pair (sidereal 
search, ET 15-km sensitivity, figure above), the expected SNR relative to the aligned 
isotropic SNR is $(\sum_l \delta_l^2 r_l^2)^{1/2}$:

```python
>>> r_45 = {1: 7.3e-4, 2: 0.050, 3: 8.2e-3, 4: 0.047, 5: 5.4e-3, 6: 6.8e-4, 7: 1.8e-4, 8: 6.9e-5}
>>> ratio = np.sqrt(sum(delta[l] ** 2 * r_45[l] ** 2 for l in delta))
>>> print(f"{ratio:.1e}")
2.9e-03
>>> print(f"{ratio * 651:.1f}, {ratio * 1.54:.4f}")
1.9, 0.0044

```

For the full foreground (aligned SNR 651 in 30 days) this is an SNR of about 2, well 
below the SNR of 17 that the finite number of loud sources produces; after 
subtraction (aligned SNR 1.5) it is $4\times10^{-3}$. 
The notebook draws one sky from this spectrum, adds the kinematic dipole, and 
simulates the Gaussian background in 144 sidereal-phase bins over 30 days:

```{figure} ../figures/et2l_clustered_background.png
30-day spectra of a Gaussian background whose sky follows one realisation of the 
galaxy-clustering spectrum ($l \le 8$, plus the kinematic dipole), for the mean 
spectrum of the full BBH foreground (grey) and the correlated part of the residual 
after subtraction (blue): drawn spectra (solid), time-averaged anisotropic part 
(dashed) and amplitude of the sidereal modulation (dotted), with the ET 15-km 
$\pm\sigma$. Top: Sardinia PSD; middle and bottom: CPSD of the aligned and 45° 
pairs. In the 45° pair, the sidereal band SNR is 1.6 (full) and 0.004 (after 
subtraction) in 30 days.
```

The clustering changes the spectra by about 1%. Larger predicted fluctuations, such as 
the roughly 30% at 100 Hz of Cusin et al. (2018, Phys. Rev. Lett. 120, 231101), would 
raise these SNRs in proportion, but would still leave the 45° pair far from detecting 
the residual background.

### Clustered hosts of the individual signals

The Gaussian treatment smooths the population into a continuous background, but the 
signals that matter most, the nearby, loud ones, sit in host galaxies, and nearby 
structure is far more anisotropic than the distant universe. The notebook can therefore 
place every signal in a host drawn from a simulated universe 
(`SKY_MODEL = "universe"`). It uses a lognormal galaxy field with the Eisenstein & Hu 
(1998) no-wiggle spectrum, a Planck 2018 cosmology and a constant galaxy bias of 1.5, in 
two nested boxes, so that nearby structure is resolved at 9 Mpc. Each signal keeps its 
distance, masses and orientation; only its sky position changes.

```{figure} ../figures/et2l_simulated_universe.png
(a) Anisotropy of the host density on spheres at five comoving distances (mean of 
three simulated universes): 10–30% per multipole at 250 Mpc, below 1% at $z = 1.5$. 
(b) Band SNR in 30 days for four isotropic skies of the same signals (the original and 
three new uniform draws, open circles) and three clustered universes (filled squares).
```

Every clustered result lies within the scatter between isotropic skies. That scatter 
is large wherever a few loud signals dominate: 15–56 for the 45° foreground and 
0.011–0.029 for the 45° residual after subtraction. A realistic galaxy distribution 
rearranges those few signals, with the same effect as drawing their directions again, 
and changes none of the conclusions above. The aligned residual, a sum over thousands 
of signals, stays at 1.5–1.6 for every sky.
