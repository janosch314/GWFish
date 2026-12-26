# SNR and sky localization of double white dwarfs in LGWA and LISA

Double white dwarfs (DWDs) in our Galaxy are the most numerous sources of the millihertz band.
Their frequency changes so little during a mission that GWFish treats them as signals with a
start frequency `f0` rather than as binaries observed up to their merger: whenever a signal has
the parameter `f0`, GWFish simulates it from `f0` at `geocent_time` over the detector's mission
lifetime, and resolves the modulations of the signal by the detector's motion: the Moon's rotation
and orbit for the Lunar Gravitational-Wave Antenna (LGWA), the constellation's orbit around the Sun
for LISA. How this works is explained in
[signal duration and frequency grids](../explanation/temporal_truncation.md).

In this tutorial we compute the {term}`SNR`s and sky localizations of a small population of
DWDs with different frequencies, observed by LGWA and by LISA.

## The population

All six binaries have two white dwarfs of $0.6\,M_\odot$; their gravitational-wave frequencies at
the start of the observation range from 2 to 50 mHz. Their distances, sky positions and
orientations are random. The units and conventions for the parameters are given in the
[reference](../reference/parameters_units.md); for DWDs, note that `geocent_time` is the start of
the observation, here 1 January 2035, and that the distances are in Mpc.

```python
>>> import numpy as np
>>> import pandas as pd

>>> rng = np.random.default_rng(seed=42)
>>> n = 6
>>> population = pd.DataFrame({
...     'f0': np.geomspace(2e-3, 5e-2, n),
...     'chirp_mass': np.full(n, 0.5223),
...     'mass_ratio': np.ones(n),
...     'luminosity_distance': rng.uniform(1e-3, 1e-2, n),
...     'theta_jn': np.arccos(rng.uniform(-1, 1, n)),
...     'ra': rng.uniform(0, 2 * np.pi, n),
...     'dec': np.arcsin(rng.uniform(-1, 1, n)),
...     'psi': rng.uniform(0, np.pi, n),
...     'phase': rng.uniform(0, 2 * np.pi, n),
...     'geocent_time': np.full(n, 1735257618.),
... })

```

The frequency evolves as general relativity predicts for the given chirp mass; a parameter
`fdot` would set a different, linear evolution, as for binaries that exchange mass.

## Where the inspiral ends

GWFish evolves a signal with `f0` for the whole mission, unless it has the parameter
`max_frequency_cutoff`, the frequency at which it ends. For double white dwarfs this is where
the inspiral ends, which depends on the physics of their merger. GWFish implements the two
scenarios of [Benetti et al. (2026)](https://doi.org/10.1051/0004-6361/202556940), which bracket
the possibilities:

- **contact**: the two white dwarfs touch, at a separation equal to the sum of their radii;
- **Roche**: the lighter white dwarf fills its Roche lobe and starts to be disrupted. This is the
  conservative choice: hydrodynamic simulations find the merger at two to three white-dwarf radii.

The radii follow from the mass-radius relation of degenerate matter. `dwd_merger_frequency_of`
gives these frequencies for any of GWFish's mass parameters, and we end the signals at contact:

```python
>>> from GWFish.modules.signals import dwd_merger_frequency_of

>>> print(f"contact {1e3 * dwd_merger_frequency_of(population.iloc[0], 'contact'):.1f} mHz, "
...       f"Roche {1e3 * dwd_merger_frequency_of(population.iloc[0], 'roche'):.1f} mHz")
contact 57.3 mHz, Roche 37.8 mHz
>>> population['max_frequency_cutoff'] = dwd_merger_frequency_of(population, 'contact')

```

None of these binaries reaches contact during the observation: the 50 mHz binary reaches about
51 mHz in LGWA's ten years. (In the Roche scenario, the 50 mHz binary would not exist as a detached
binary: its lighter white dwarf would already be losing mass.) The last section shows a binary that
does reach contact. GWFish does not set `max_frequency_cutoff` itself, since the masses alone do not
tell white dwarfs from neutron stars, whose masses also lie below the Chandrasekhar mass.

## SNRs and sky localization

The Fisher matrix analysis works as for any other signal. We include all the parameters of the
signals except the mass ratio, which the signals' evolution does not constrain.
The waveform model is not used for signals with `f0`.

```python
>>> from GWFish.modules.detection import Network
>>> from GWFish.modules.fishermatrix import compute_network_errors, sky_localization_percentile_factor

>>> fisher_parameters = ['f0', 'chirp_mass', 'luminosity_distance', 'theta_jn',
...                      'ra', 'dec', 'psi', 'phase']
>>> results = {}
>>> for name in ['LGWA', 'LISA']:
...     detected, snr, errors, sky_localization = compute_network_errors(
...         Network([name], detection_SNR=(0., 8.)), population,
...         fisher_parameters=fisher_parameters)
...     results[name] = snr, errors, sky_localization

```

The sky localization is the one-sigma area in square radians;
`sky_localization_percentile_factor` converts it to the 90% area in square degrees.

```python
>>> print(' f0 [mHz]   d [kpc]   SNR LGWA   SNR LISA   90% area LGWA [deg2]   LISA [deg2]')
 f0 [mHz]   d [kpc]   SNR LGWA   SNR LISA   90% area LGWA [deg2]   LISA [deg2]
>>> for i in range(n):
...     row = population.iloc[i]
...     areas = [results[name][2][i] * sky_localization_percentile_factor() for name in ['LGWA', 'LISA']]
...     print(f'{1e3 * row.f0:9.1f} {1e3 * row.luminosity_distance:9.1f} '
...           f'{results["LGWA"][0][i]:10.3g} {results["LISA"][0][i]:10.3g} '
...           f'{areas[0]:22.2g} {areas[1]:13.2g}')
      2.0       8.0     0.0597       21.7                8.1e+05           7.3
      3.8       4.9      0.417        141                6.6e+03          0.07
      7.2       8.7       2.17        186                1.1e+02         0.017
     13.8       7.3       5.76        154                    2.4        0.0045
     26.3       1.8        161        904                 0.0006       2.2e-05
     50.0       9.8        806        275                9.4e-06       8.6e-05

```

The Fisher errors of all parameters are in `errors`, in the order of `fisher_parameters`.
For example, the frequency is measured with these one-sigma errors, in nHz:

```python
>>> for i in range(n):
...     print(f'{1e3 * population.f0[i]:5.1f} mHz: LGWA {1e9 * results["LGWA"][1][i, 0]:.2g}, '
...           f'LISA {1e9 * results["LISA"][1][i, 0]:.2g}')
  2.0 mHz: LGWA 1.2e+02, LISA 0.84
  3.8 mHz: LGWA 17, LISA 0.11
  7.2 mHz: LGWA 3.2, LISA 0.1
 13.8 mHz: LGWA 1.2, LISA 0.1
 26.3 mHz: LGWA 0.043, LISA 0.021
 50.0 mHz: LGWA 0.0081, LISA 0.064

```

## A look at one signal

`GWFish.modules.signals.detector_signal` gives the signal of a source in a detector, together
with the frequency grid that GWFish made for it. For the first binary in LGWA:

```python
>>> from GWFish.modules.detection import Detector
>>> from GWFish.modules.signals import detector_signal

>>> lgwa = Detector('LGWA')
>>> signal, grid = detector_signal(population.iloc[0], lgwa)
>>> print(grid.method, grid.n_samples, len(grid.frequencyvector))
time_domain 8575 2297
>>> print(f'{grid.frequencyvector[0]:.7f} Hz to {grid.frequencyvector[-1]:.7f} Hz, '
...       f'spacing {np.diff(grid.frequencyvector)[0]:.2e} Hz')
0.0019964 Hz to 0.0020036 Hz, spacing 3.16e-09 Hz
>>> print(f'1 / mission lifetime = {1 / lgwa.mission_lifetime:.2e} Hz')
1 / mission lifetime = 3.16e-09 Hz

```

The signal was simulated in the time domain, with 8575 samples over LGWA's ten years (about 64 per
rotation of the Moon), and Fourier transformed onto 2297 frequencies spaced by the inverse of the
mission lifetime. They cover the 2 mHz signal and its sidebands: the Doppler shift of LGWA's motion
around the Sun and the Earth, and the modulation by the Moon's rotation, which turns the detector's
antenna pattern once every 27.3 days. `signal` holds the signal in each of LGWA's two components, on
these frequencies.

## A binary that reaches contact

A binary like those above, at 56.5 mHz and 10 kpc, comes into contact during LGWA's observation.
We compare its signal without an end, ending at contact, and ending at the Roche limit:

```python
>>> from GWFish.modules.detection import SNR

>>> near_contact = population.iloc[0].copy()
>>> near_contact['f0'], near_contact['luminosity_distance'] = 0.0565, 1e-2
>>> for scenario in [None, 'contact', 'roche']:
...     near_contact['max_frequency_cutoff'] = np.inf if scenario is None else dwd_merger_frequency_of(near_contact, scenario)
...     signal, grid = detector_signal(near_contact, lgwa)
...     snr = np.sqrt(np.sum(SNR(lgwa, signal, frequencyvector=grid.frequencyvector) ** 2))
...     if grid.signal_end is None:
...         ends = 'does not end'
...     elif grid.signal_end == 0:
...         ends = 'has ended before the observation'
...     else:
...         ends = f'ends after {grid.signal_end / 3.156e7:.1f} years'
...     print(f'{str(scenario):8s}: SNR {snr:4.0f}, the signal {ends}')
None    : SNR  647, the signal does not end
contact : SNR  427, the signal ends after 4.6 years
roche   : SNR    0, the signal has ended before the observation

```

At contact the signal ends after 4.6 of LGWA's ten years, with two thirds of the SNR of a signal
that would go on: the SNR squared drops to 0.44 of its value, a little less than in proportion to the
time observed, since the amplitude grows with the frequency and the part that is cut off is the louder one. In the Roche scenario the binary is beyond its Roche limit from the
start: it is not a detached binary, and GWFish gives it no signal.

## What the results show

**LISA and LGWA cover the band in different ways.** LISA is the more sensitive detector up to a few
tens of mHz: it detects all six binaries, with SNRs between 22 and 904. LGWA's sensitivity rises
steeply with frequency: it does not detect the four binaries below 20 mHz (SNRs between 0.06 and 5.8),
but its SNR exceeds LISA's for the 50 mHz binary (806 against 275).

**The sky localization improves quickly with frequency.** For a long-lived signal, the sky position
is encoded in the Doppler modulation of its phase by the detector's yearly motion around the Sun,
whose amplitude grows in proportion to the frequency, and, more weakly, in the modulation of its
amplitude by the antenna pattern. At similar SNRs, LISA's 90% area shrinks from 0.07 deg² at 3.8 mHz
to 0.0045 deg² at 13.8 mHz; the binaries with SNRs of hundreds at 26 and 50 mHz are localized to
between $10^{-5}$ and $10^{-3}$ deg² in both detectors.

**The frequency is measured very precisely.** Over an observation of length $T$, the error of `f0` is
close to $\sqrt{192}/(2\pi\,\mathrm{SNR}\,T) \approx 2.2/(\mathrm{SNR}\,T)$: the error of a phase that grows
quadratically in time, here with the chirp mass setting the frequency's time derivative. LGWA's
ten-year mission is 2.5 times longer than LISA's four years, so at equal SNR it measures `f0` 2.5 times
better; for the 50 mHz binary, where its SNR is also three times higher, LGWA measures the frequency to
8 pHz, eight times better than LISA.

**Fisher errors need a loud signal.** The Fisher matrix describes the errors only for signals well above
the detection threshold, here an SNR of 8. For LGWA's three binaries below 10 mHz (SNRs 0.06 to 2.2) the errors are
meaningless: their distance errors are 4 to 53 times the distance, and the "90% area" of the 2 mHz
binary is larger than the whole sky (41 253 deg²). `compute_network_errors` returns the indices of the detected signals as its first
output (`detected`), and the errors are meant to be used for those.

```{note}
The mass ratio is not part of the Fisher analysis: at leading order, the signal of a DWD depends
on the masses only through the chirp mass. The chirp mass is measured through the frequency's time
derivative and the amplitude; for the binaries whose frequency barely changes during the mission it is
degenerate with the distance.
```
