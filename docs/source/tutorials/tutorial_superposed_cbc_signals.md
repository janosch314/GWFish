# The astrophysical foreground of compact binary signals

Future detectors such as the Einstein Telescope will see so many compact binary
coalescences (CBCs) that, at any given moment, several signals are in band at once.
Most of them are too weak to be detected individually, but together they form an
astrophysical *foreground* that adds to the instrumental noise.

In this tutorial we estimate how large that foreground is, compared to the 
noise of the detector, for a population of binary black holes (BBHs) observed by
the Einstein Telescope.

The idea is the following.
We split the observation into short time segments of duration $\Delta T$.
A CBC signal sweeps up in frequency, and for every frequency $f$ GWFish gives us the 
time $t(f)$ at which the signal is emitted at that frequency. 
For each segment, we therefore add up the frequency-domain strain $\tilde{h}(f)$ of 
all signals, keeping only the frequencies that are emitted within that segment.
From the summed strain $\tilde{h}_n(f)$ in segment $n$ we compute the equivalent 
power spectral density

$$ S_n(f) = \frac{2 |\tilde{h}_n(f)|^2}{\Delta T}\,,
$$

which can be compared directly to the detector's noise power spectral density.
Looking at how $S_n(f)$ is distributed across segments tells us how loud the 
foreground typically is, and how much it fluctuates.

## Population

We use the population of $10^5$ binary black holes shipped in the `injections` 
folder of the repository, whose merger times are spread over one year.

```python
>>> import numpy as np
>>> import pandas as pd

>>> parameters = pd.read_hdf('injections/BBH_1e5.hdf5')
>>> print(len(parameters))
100000

```

We observe for 12 hours, split into segments of one minute:

```python
>>> t0 = 1104105616    # start of the observation (GPS time)
>>> dT = 60.           # segment duration in seconds
>>> n_segments = 720   # 720 segments of one minute = 12 hours

```

Only signals that are in band during the observation can contribute.
A binary black hole stays in the band of the Einstein Telescope (from 2 Hz) for at most 
a few hours before merging, so we keep the signals that merge after the start of the
observation and less than three hours after its end.

```{note}
Binary neutron stars stay in band much longer: from 2 Hz, for about a day
or more. For them, this margin needs to be increased to a few days.
```

```python
>>> max_in_band_duration = 3 * 3600.

>>> t_c = parameters['geocent_time']
>>> in_window = (t_c > t0) & (t_c - max_in_band_duration < t0 + n_segments * dT)
>>> candidates = parameters[in_window]
>>> print(len(candidates))
161

```

## Detector and waveforms

We use the Einstein Telescope. 
Its configuration contains three interferometers in a triangle; here we only use 
the first one.

```python
>>> from GWFish.modules.detection import Network, projection, SNR
>>> from GWFish.modules.waveforms import IMRPhenomD

>>> network = Network(['ET_Sardinia'])
>>> detector = network.detectors[0]
>>> frequencyvector = detector.frequencyvector

```

Signals that are loud enough to be detected individually can in principle be 
subtracted from the data, so they should not be counted in the foreground. 
We therefore skip all signals with a signal-to-noise ratio (SNR) above a threshold.
The value used here is so high that, in practice, all signals are kept and we 
compute the total foreground; a value of order 10 instead estimates the residual 
foreground of the signals that are not detected individually.

```python
>>> threshold_SNR = 5000.

```

## Summing the signals segment by segment

For each signal, we compute its waveform and its projection onto the detector, and 
we find in which segment each frequency is emitted. 
The `np.add.at` call then adds the strain of each frequency to the segment it belongs to.

```python
>>> h_of_f = np.zeros((len(frequencyvector), n_segments), dtype=complex)
>>> signals_per_segment = np.zeros(n_segments)
>>> n_resolved = 0

>>> for _, signal_parameters in candidates.iterrows():
...     waveform = IMRPhenomD(
...         'IMRPhenomD',
...         signal_parameters,
...         {'frequencyvector': frequencyvector, 'f_ref': 50.},
...     )
...     polarizations = waveform()
...     t_of_f = np.ravel(waveform.t_of_f)
...
...     # segment in which each frequency is emitted
...     segment = np.floor((t_of_f - t0) / dT).astype(int)
...     observed = (segment >= 0) & (segment < n_segments)
...     if not observed.any():
...         continue
...
...     signal = projection(signal_parameters, detector, polarizations, t_of_f)
...     if np.sqrt(np.sum(SNR(detector, signal) ** 2)) >= threshold_SNR:
...         n_resolved += 1
...         continue
...
...     frequency_index = np.nonzero(observed)[0]
...     np.add.at(h_of_f, (frequency_index, segment[observed]), signal[observed, 0])
...     signals_per_segment[np.unique(segment[observed])] += 1

>>> print(n_resolved)
0
>>> print(f'{signals_per_segment.mean():.1f}')
6.9

```

On average, about 7 binary black hole signals are in band at any time.

## Distribution of the foreground

We now compute the equivalent power spectral density of every segment, 
and its percentiles across segments at each frequency.
At high frequencies, signals only last a few seconds, so most segments contain 
nothing there; we leave out the empty segments, so the percentiles describe the 
segments in which a signal is present.

```python
>>> psd_foreground = 2 * np.abs(h_of_f) ** 2 / dT
>>> asd_foreground = np.sqrt(psd_foreground)
>>> asd_foreground[asd_foreground == 0] = np.nan

>>> f = frequencyvector[:, 0]
>>> percentiles = np.nanpercentile(asd_foreground, [10, 50, 90], axis=1)
>>> asd_noise = np.sqrt(detector.components[0].Sn(f))

```

For comparison, we also show the spectrum of a stochastic background with 
an energy density $\Omega_{\rm GW}(f) = 2\times 10^{-10} \, (f / 10\,\mathrm{Hz})^{2/3}$
(Regimbau et al., [arXiv:2002.05365](https://arxiv.org/abs/2002.05365)), 
whose equivalent amplitude spectral density is

$$ \sqrt{S_h(f)} = \sqrt{\frac{3 H_0^2}{10 \pi^2} \frac{\Omega_{\rm GW}(f)}{f^3}}\,.
$$

```python
>>> H0 = 2.4e-18  # Hubble constant in 1/s, about 72 km/s/Mpc
>>> omega_gw = 2e-10 * (f / 10.) ** (2. / 3.)
>>> asd_stochastic = np.sqrt(3 * H0 ** 2 / (10 * np.pi ** 2) * omega_gw / f ** 3)

```

Finally, we plot the histogram of the foreground amplitude across segments, 
with its 10th, 50th and 90th percentiles and the noise of the detector:

```python
>>> import matplotlib.pyplot as plt

>>> bins = np.logspace(-28, -22, 100)
>>> histogram = np.array([
...     np.histogram(asd_foreground[i][~np.isnan(asd_foreground[i])], bins=bins)[0]
...     for i in range(len(f))
... ]).T.astype(float)
>>> histogram[histogram == 0] = np.nan

>>> fig, ax = plt.subplots(figsize=(9, 6))
>>> mesh = ax.pcolormesh(f, bins[:-1], histogram, cmap='RdYlBu_r', shading='auto')
>>> colorbar = fig.colorbar(mesh, ax=ax, label='Number of segments')
>>> for p in percentiles:
...     _ = ax.loglog(f, p, 'k--')
>>> _ = ax.loglog(f, asd_noise, color='green', label='ET noise')
>>> _ = ax.loglog(f, asd_stochastic, color='purple', label=r'$\Omega_{\rm GW} \propto f^{2/3}$')
>>> plotrange = detector.plotrange
>>> _ = ax.set_xlim(plotrange[0], plotrange[1])
>>> _ = ax.set_ylim(plotrange[2] / 100, plotrange[3] / 100)
>>> _ = ax.set_xlabel('Frequency [Hz]')
>>> _ = ax.set_ylabel(r'Strain spectra [$1/\sqrt{\rm Hz}$]')
>>> _ = ax.legend()
>>> ax.grid(True)

```

To save the figure, use for example `fig.savefig('foreground_ET.png', dpi=300)`.

```{figure} ../figures/cbc_foreground_ET.png
Distribution of the foreground of binary black hole signals in one-minute segments 
over 12 hours, for the first interferometer of the Einstein Telescope.
The dashed lines are the 10th, 50th and 90th percentiles across segments, the green 
line is the instrumental noise, and the purple line is the stochastic background for 
comparison.
```

The median foreground stays roughly an order of magnitude below the instrumental
noise, reaching about 15% of it between 5 and 20 Hz, while in one segment out of
ten it reaches more than half of the noise around 10 Hz.
The isolated track far above the noise is a single nearby merger; it would be
detected individually, and lowering `threshold_SNR` to a value of order 10 removes it.

```{note}
This tutorial replaces the script `CBC_Background.py`, which was part of earlier versions 
of the repository. 
That script observed for five days (7200 segments of one minute) and accepted the 
population file, the detectors and the detector configuration as command-line arguments.
```
