# Signals from simulated strain data: a core-collapse supernova

GWFish computes most signals from waveform models, but many sources are known only from
simulations: core-collapse supernovae, the late phases of double-white-dwarf or neutron-star mergers,
or numerical-relativity waveforms that no model reproduces. For these, GWFish takes the simulated
strain as data, as time series, and treats it like any other signal: it projects it onto the detectors
and computes SNRs and Fisher matrices for the parameters that do not change the source itself, the
sky position, the arrival time, the distance and the orientation.

In this tutorial we build a toy supernova, observe it at 10 kpc with the Einstein Telescope in its 2L
configuration together with Cosmic Explorer, and estimate how well the network localizes a population
of such supernovae.

## Three ways to give a strain

A simulation describes its source in a frame of its own. Depending on what it provides, a strain is
made with one of three constructors of `TabulatedStrain` (in `GWFish.modules.tabulated`):

- `TabulatedStrain.from_quadrupole(t, Qdd)`: the second time derivative of the source's mass
  quadrupole moment, $\ddot Q_{ij}(t)$ in kg m² s⁻², in a frame fixed in space, as an array of shape
  `(n, 3, 3)` or with the six components `xx, xy, xz, yy, yz, zz` as columns. Many supernova
  simulations publish this. GWFish computes the strain for any line of sight,
  $h_{ij} = \frac{2G}{c^4 d}\,\ddot Q_{ij}^\mathrm{TT}$; a tumbling or precessing source needs nothing
  more than its $\ddot Q_{ij}(t)$.
- `TabulatedStrain.from_modes(t, {(2, 2): h22, (2, 0): h20, ...}, distance)`: the $l=2$ modes of the
  strain at `distance` (Mpc), $h_+ - i h_\times = \sum_m h_{2m}(t)\,{}_{-2}Y_{2m}(\theta, \phi)$, with the
  spin-weighted spherical harmonics in LAL's convention. Modes that are not given are zero, and for
  each $m>0$ given without $-m$, GWFish takes $h_{2,-m} = (-1)^m h_{2m}^*$, as for a mass quadrupole.
- `TabulatedStrain.from_polarizations(t, h_plus, h_cross, distance)`: the polarizations seen from one
  direction, at `distance` (Mpc). The viewing direction is then fixed by the data.

GWFish does not read files: read the table with `numpy.loadtxt` (or whatever its format needs) and pass
the columns, e.g. `t, qxx, qxy, qxz, qyy, qyz, qzz = np.loadtxt('simulation.dat', unpack=True)`. The
times need not be uniform (GWFish resamples them with a cubic spline), and the series are tapered at
both ends, by default over 1% of the duration each, so that the Fourier transform does not see a jump.

## What the parameters mean

- `theta_jn`, `phase`: the polar angle and the azimuth of the line of sight in the source's frame (for
  `from_quadrupole` and `from_modes`; `from_polarizations` ignores them). For a source whose emission is
  a pure $l=2$, $m=\pm2$ mode, as a compact binary's dominant mode or a rotating bar, they have the
  meaning familiar from binaries: $h_+ \propto (1+\cos^2\theta)/2\,\cos(\Phi - 2\phi)$ and
  $h_\times \propto \cos\theta\,\sin(\Phi - 2\phi)$.
- `psi`: the polarization angle, the rotation of the polarization basis about the line of sight;
- `ra`, `dec`: the position on the sky;
- `geocent_time`: the GPS time at the geocenter of the series' time zero (here, the core bounce);
- `luminosity_distance` (Mpc): the strain is scaled from its own distance;
- `redshift` (optional, default 0): the signal is stretched in time and scaled in amplitude,
  $h(t) = (1+z)\,(d_\mathrm{ref}/d_L)\,h_\mathrm{ref}(t/(1+z))$.

```{note}
LAL's own polarizations of a waveform model look along the azimuth $\pi/2 - \phi_\mathrm{ref}$ of the
frame of its modes, so modes from `SimInspiralChooseTDModes` with `phase = pi / 2 - phiRef` give the
polarizations of `SimInspiralChooseTDWaveform` with `phiRef`.
```

## The strain

Real waveforms come from simulations; to keep this tutorial self-contained we build a toy supernova
with two of their features: a short axisymmetric signal at the core bounce ($m=0$, emitted mostly in the
equatorial plane), and a proto-neutron star that develops a rotating bar-like deformation ($m=\pm2$, emitted
mostly along the rotation axis), whose gravitational-wave frequency rises from 150 Hz to 1.2 kHz in the
0.8 s after bounce, with a randomly modulated amplitude. The rotation axis is the frame's $z$ axis.

```python
>>> import numpy as np

>>> rng = np.random.default_rng(seed=1)
>>> dt = 1 / 16384.
>>> t = np.arange(-0.05, 0.8, dt)                          # s; core bounce at t = 0

>>> bounce = 1e43 * np.exp(-0.5 * (t / 1.5e-3) ** 2) * (1 - (t / 1.5e-3) ** 2)  # kg m^2 s^-2
>>> f_gw = 150 + 1300 * np.clip(t, 0, None)                # Hz
>>> Phi = 2 * np.pi * np.cumsum(f_gw) * dt
>>> envelope = np.exp(-0.5 * ((t - 0.35) / 0.15) ** 2) * (t > 0)
>>> modulation = 1 + 0.3 * np.convolve(rng.standard_normal(t.size), np.ones(64) / 8, mode='same')
>>> bar = 3e42 * envelope * modulation

>>> Qdd = np.zeros((t.size, 3, 3))
>>> Qdd[:, 0, 0] = bar * np.cos(Phi) - bounce / 3
>>> Qdd[:, 1, 1] = -bar * np.cos(Phi) - bounce / 3
>>> Qdd[:, 0, 1] = Qdd[:, 1, 0] = bar * np.sin(Phi)
>>> Qdd[:, 2, 2] = 2 * bounce / 3

```

```python
>>> from GWFish.modules.tabulated import TabulatedStrain

>>> supernova = TabulatedStrain.from_quadrupole(t, Qdd)
>>> for theta in [0, np.pi / 2]:
...     h_plus, h_cross = supernova.polarizations(theta, 0.)
...     print(f'theta = {np.degrees(theta):2.0f} deg: max |h+| {100 * np.max(np.abs(h_plus)):.1e}, '
...           f'max |hx| {100 * np.max(np.abs(h_cross)):.1e} at 10 kpc')
theta =  0 deg: max |h+| 2.6e-22, max |hx| 2.6e-22 at 10 kpc
theta = 90 deg: max |h+| 2.7e-22, max |hx| 1.6e-38 at 10 kpc

```

`polarizations` gives the strain at the strain's own distance, 1 Mpc for `from_quadrupole`, hence the
factor 100 for 10 kpc. Seen along the axis, the bar gives both polarizations, circularly; seen from the
equator, only $h_+$ (up to rounding), and the bounce adds to it.

## Reading a strain from a file

Simulation results are usually published as text tables. Two common layouts are a table of $\ddot Q_{ij}$
(time and the six components) and a table of the polarizations multiplied by the distance, $h_+ D$ and
$h_\times D$, often in cm, for one or a few viewing directions. To show both, we first write our toy
supernova into two such files, in a temporary folder:

```python
>>> import os, tempfile
>>> folder = tempfile.mkdtemp()
>>> six = np.stack([Qdd[:, 0, 0], Qdd[:, 0, 1], Qdd[:, 0, 2], Qdd[:, 1, 1], Qdd[:, 1, 2], Qdd[:, 2, 2]], axis=-1)
>>> np.savetxt(os.path.join(folder, 'quadrupole.dat'), np.column_stack([t, six]),
...            header='t [s]  Qdd_xx  Qdd_xy  Qdd_xz  Qdd_yy  Qdd_yz  Qdd_zz [kg m^2 s^-2]')
>>> h_plus, h_cross = supernova.polarizations(np.pi / 2, 0.)   # equator, at 1 Mpc
>>> Mpc_in_cm = 3.0857e24
>>> np.savetxt(os.path.join(folder, 'equator.dat'), np.column_stack([t, h_plus * Mpc_in_cm, h_cross * Mpc_in_cm]),
...            header='t [s]  h_+ D [cm]  h_x D [cm]')

```

Reading them back takes `numpy.loadtxt` (which skips the `#` header lines) and one of the constructors.
The quadrupole table goes to `from_quadrupole` as its six columns; for the polarizations, $h D$ in cm is
the strain at a distance of 1 cm, that is $1/(3.0857\times10^{24})$ Mpc:

```python
>>> table = np.loadtxt(os.path.join(folder, 'quadrupole.dat'))
>>> from_file = TabulatedStrain.from_quadrupole(table[:, 0], table[:, 1:])

>>> t_file, hD_plus, hD_cross = np.loadtxt(os.path.join(folder, 'equator.dat'), unpack=True)
>>> equator = TabulatedStrain.from_polarizations(t_file, hD_plus, hD_cross, distance=1 / Mpc_in_cm)

>>> for name, strain, theta_jn in [('quadrupole', supernova, np.pi / 2), ('quadrupole file', from_file, np.pi / 2),
...                                ('h D file', equator, 0.)]:
...     h = strain.polarizations(theta_jn, 0.)[0] * strain.distance / 0.01   # at 10 kpc
...     print(f'{name}: max |h+| {np.max(np.abs(h)):.4e} at 10 kpc')
quadrupole: max |h+| 2.6771e-22 at 10 kpc
quadrupole file: max |h+| 2.6771e-22 at 10 kpc
h D file: max |h+| 2.6771e-22 at 10 kpc

```

A table of modes, for example the real and imaginary parts of $h_{20}$ and $h_{22}$ times the distance,
goes the same way: `from_modes(t, {(2, 0): re20 + 1j * im20, (2, 2): re22 + 1j * im22}, distance)`.
Check the units of the table and its time origin (here the bounce, which `geocent_time` then refers
to); if the times are not uniform, as in some simulation outputs, GWFish resamples them.

```python
>>> import shutil
>>> shutil.rmtree(folder)

```

## SNR in a detector network

The strain takes the place of the waveform model. GWFish projects it onto each detector sample by
sample, with the detector's antenna pattern and its delay to the geocenter at each time, and then
Fourier transforms the projected series. The frequencies of the signal are the strain's own, within
each detector's band.

```python
>>> from GWFish.modules.detection import Network, SNR
>>> from GWFish.modules.signals import detector_signal

>>> network = Network(['ET_Sardinia', 'ET_Saxony', 'CE40'])
>>> source = {'ra': 4.65, 'dec': -0.5, 'psi': 0.3, 'geocent_time': 1.4e9, 'luminosity_distance': 0.01,
...           'theta_jn': 0., 'phase': 0.}
>>> for theta_jn in [0., np.pi / 4, np.pi / 2]:
...     snrs = []
...     for detector in network.detectors:
...         signal, grid = detector_signal(dict(source, theta_jn=theta_jn), detector, waveform_model=supernova)
...         snrs.append(np.sqrt(np.sum(SNR(detector, signal, frequencyvector=grid.frequencyvector) ** 2)))
...     print(f'theta_jn = {np.degrees(theta_jn):2.0f} deg: SNR ' + ', '.join(f'{s:.1f}' for s in snrs)
...           + f'; network {np.sqrt(np.sum(np.square(snrs))):.1f}')
theta_jn =  0 deg: SNR 198.4, 182.9, 202.9; network 337.6
theta_jn = 45 deg: SNR 150.1, 130.7, 144.3; network 245.9
theta_jn = 90 deg: SNR 107.5, 37.7, 31.9; network 118.3

```

Seen along its axis, the bar's circularly polarized signal reaches every detector; seen from the
equator, the signal is linearly polarized, and how much each detector sees depends on its orientation
with respect to the polarization (here ET_Sardinia sees three times more than the other two). The SNR
scales with the inverse of the distance: the same supernova in the Large Magellanic Cloud, at 50 kpc,
has a fifth of it.

The other two constructors give the same signal when they describe the same strain. The polarizations
seen at `theta_jn = 45°` give the same SNR as the quadrupole viewed from there, but they no longer depend
on `theta_jn` and `phase`:

```python
>>> seen = TabulatedStrain.from_polarizations(supernova.times, *supernova.polarizations(np.pi / 4, 0.),
...                                           distance=1., window=None)
>>> detector = network.detectors[2]
>>> for name, model, theta_jn in [('quadrupole', supernova, np.pi / 4), ('polarizations', seen, np.pi / 4),
...                               ('polarizations, other theta_jn', seen, 2.)]:
...     signal, grid = detector_signal(dict(source, theta_jn=theta_jn), detector, waveform_model=model)
...     print(f'{name}: SNR {np.sqrt(np.sum(SNR(detector, signal, frequencyvector=grid.frequencyvector) ** 2)):.3f}')
quadrupole: SNR 144.329
polarizations: SNR 144.329
polarizations, other theta_jn: SNR 144.329

```

## A population: localizing supernovae

To see how well the network localizes such a supernova, we place it at random sky positions, times,
orientations and polarization angles, at 10 kpc, and use the usual Fisher-matrix analysis. The derivatives
with respect to the angles are numerical, on the signal's grid; the sky position is measured mostly
through the differences of the arrival times at the three sites.

```python
>>> import pandas as pd
>>> from GWFish.modules.fishermatrix import compute_network_errors, sky_localization_percentile_factor

>>> n = 5
>>> population = pd.DataFrame({
...     'ra': rng.uniform(0, 2 * np.pi, n),
...     'dec': np.arcsin(rng.uniform(-1, 1, n)),
...     'psi': rng.uniform(0, np.pi, n),
...     'geocent_time': rng.uniform(1.4e9, 1.4e9 + 3.15e7, n),
...     'luminosity_distance': np.full(n, 0.01),
...     'theta_jn': np.arccos(rng.uniform(-1, 1, n)),
...     'phase': rng.uniform(0, 2 * np.pi, n),
... })
>>> fisher_parameters = ['ra', 'dec', 'psi', 'geocent_time', 'luminosity_distance', 'theta_jn', 'phase']
>>> detected, snr, errors, sky_localization = compute_network_errors(
...     network, population, fisher_parameters=fisher_parameters, waveform_model=supernova)
>>> for i in range(n):
...     print(f'theta_jn {np.degrees(population.theta_jn[i]):4.0f} deg   SNR {snr[i]:6.1f}   '
...           f'90% area {sky_localization[i] * sky_localization_percentile_factor():7.2f} deg2   '
...           f'arrival time {1e6 * errors[i, 3]:5.1f} us   distance {100 * errors[i, 4] / 0.01:4.1f}%')
theta_jn   51 deg   SNR  273.0   90% area    0.00 deg2   arrival time   4.1 us   distance  0.9%
theta_jn  119 deg   SNR  220.4   90% area    0.01 deg2   arrival time   6.3 us   distance  1.2%
theta_jn   13 deg   SNR  281.2   90% area    0.00 deg2   arrival time  12.5 us   distance  1.0%
theta_jn  143 deg   SNR  309.5   90% area    0.01 deg2   arrival time   8.6 us   distance  1.5%
theta_jn  123 deg   SNR  249.1   90% area    0.01 deg2   arrival time   5.4 us   distance  0.9%

```

A supernova at 10 kpc is loud in this network, and its signal reaches up to 1 kHz: each site measures
its arrival time to a few microseconds, and the three sites, thousands of kilometres apart, localize it
to a hundredth of a square degree. Because the bar and the bounce are seen differently from different
directions, the orientation is measured too, and with it the distance, to about 1%.

These numbers assume that the waveform is known, as the Fisher matrix always does. For a real supernova
the signal is not known in advance: its stochastic parts would be measured from the data themselves,
for instance by cross-correlating the detectors, and the localization would be much coarser. The Fisher
matrix gives the best case, the localization if the simulation were exactly right.

## Limitations

- The response is computed for Earth-based detectors in the long-wavelength approximation and for lunar
  detectors. For detectors whose response depends on frequency (LISA, or Earth-based detectors without
  the long-wavelength approximation) a tabulated strain raises an error for now.
- `from_quadrupole` and `from_modes` describe the $l=2$ (quadrupole) radiation, which dominates for
  supernovae; higher multipoles (current quadrupole, mass octupole) are not included.
- The Fisher matrix includes only the parameters that do not change the simulated source; uncertainties
  of the simulation itself (the progenitor, the equation of state, the stochastic parts of the signal)
  are not part of it.
- The waveform is assumed to be known exactly (see above).
- As for all Fisher-matrix estimates, the errors are meaningful only for signals well above the
  detection threshold.
