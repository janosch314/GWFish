# Signal duration and frequency grids

Each signal gets a frequency grid of its own,
made by `GWFish.modules.signals.detector_signal` (see [the API reference](#api-reference)).
All SNR, Fisher-matrix, horizon and likelihood calculations use it.
There are two kinds of signals.

## Signals that merge (no `f0` parameter)

`geocent_time` is the time of merger $t_c$, and the frequency-domain waveform is projected onto
the detector at the time $t(f)$ when the signal has frequency $f$.

For space- and Moon-based detectors, the observation lasts the mission lifetime $t_m$ and
ends at merger: the signal's grid starts at the frequency $f(t_c - t_m)$ that the signal has
at the start of the observation (leading post-Newtonian order), and ends at the detector's `fmax`.
This is an optimistic choice, since it amounts to assuming that the system at hand
will merge precisely at the end of the mission's lifetime.
The grid has the detector's spacing: `npoints` geometrically spaced frequencies, or a linear
spacing `df` with at least 1000 frequencies.
Signals that start below the detector's `fmin` use the detector's own grid.

This correction is not required for Earth-based detectors, since they are
necessarily constrained to $f \gtrsim 1 \text{Hz}$, and even the lightest compact
objects will not take more than a few days to merge from those frequencies, which
is much shorter than any sensible mission duration.

### `max_frequency_cutoff`

This [parameter](parameter-definitions-units) ends the signal's grid at a lower frequency than
the detector's `fmax`. It does not move the observation: `geocent_time` stays the time of merger.

## Signals with an `f0` parameter

Double white dwarfs and other slowly evolving binaries are given by their gravitational-wave
frequency `f0` at `geocent_time`, which is the start of the observation; the observation
lasts the detector's mission lifetime (an `f0` signal in a detector without `mission_lifetime`,
such as the Earth-based ones, is an error).
The frequency evolves as in general relativity, at leading order:
$f(t) = f_0 (1 - (t - t_0)/\tau_0)^{-3/8}$, with $\tau_0$ the time from $f_0$ to merger, set by
the chirp mass; alternatively, the parameter `fdot` gives a linear evolution $f(t) = f_0 + \dot f (t - t_0)$,
for instance for mass-transferring binaries. The amplitude is that of a circular binary of the given
chirp mass and distance, and `phase` is the phase at `geocent_time`.

These signals evolve so slowly that the detector's motion modulates them faster than their frequency
changes by a frequency bin: the stationary-phase time $1/\sqrt{\dot f}$ of a double white dwarf at
a few mHz is longer than the mission, while the Moon rotates in 27 days and the Earth, the Moon and
LISA orbit the Sun in a year. The modulations spread the signal over sidebands, and there is no time
$t(f)$ at which to evaluate the detector's response. `GWFish` therefore simulates the strain in the time
domain, projects it onto the detector sample by sample (the response, including the Doppler delay to
the barycentre, at the instantaneous frequency), and Fourier transforms the projected time series.
The grid is uniform with spacing $1/t_m$, and covers the frequency evolution plus the Doppler width
($\approx 1.2\times 10^{-4} f$) and eight harmonics of the detector's rotation on either side
(at least 500 bins).

Signals that would need more than $2^{22}$ samples, or that merge during the observation, chirp fast
enough for $t(f)$ to hold. They are computed in the stationary-phase approximation of the same model,
projected at $t(f)$, from `f0` to the frequency at the end of the observation (or the detector's `fmax`).
Where both treatments apply they agree to better than a percent in SNR and Fisher errors; where
$1/\sqrt{\dot f}$ is longer than the modulation periods, $t(f)$ misrepresents the modulations
(for example, it overestimates the precision of `f0` several times and misestimates the sky area).

The waveform model passed to the GWFish functions is not used for signals with `f0`.

### Where a signal with `f0` ends

A signal with `f0` is evolved for the whole mission, unless the parameter `max_frequency_cutoff` is given:
the signal then ends when its frequency reaches it (NaN or `inf`: no end), and it is zero if `f0` is already
above it. For double white dwarfs, `GWFish.modules.signals.dwd_merger_frequency` (from the two masses) and
`dwd_merger_frequency_of` (from a signal's or a population's parameters) give the end of the inspiral in the two
scenarios of [Benetti et al. (2026)](https://doi.org/10.1051/0004-6361/202556940): `'contact'`, when the two white
dwarfs touch, and `'roche'`, when the lighter one fills its Roche lobe (Eggleton 1983), with the white-dwarf radii
from the mass-radius relation of degenerate matter. GWFish does not apply them by itself: the masses alone do not
tell white dwarfs from neutron stars, which can also be lighter than the Chandrasekhar mass.
The [double white dwarf tutorial](../tutorials/tutorial_dwd_population.md) shows how to use them.

## `redefine_tf_vectors`

This parameter of earlier versions of `GWFish` is deprecated: it has no effect, since each signal
has its own frequency grid.
