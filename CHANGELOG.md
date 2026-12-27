# Changelog

All notable changes to `GWFish` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

- **Signals from tabulated strains** (new module `GWFish.modules.tabulated`), for sources known only from
    simulations, such as core-collapse supernovae (replaces PR #93)
    - `TabulatedStrain.from_quadrupole(t, Qdd)`, `.from_modes(t, {(2, m): h_2m}, distance)` (LAL's spin-weighted
        harmonics) and `.from_polarizations(t, h_plus, h_cross, distance)`; non-uniform times are resampled, the ends
        tapered (`window`)
    - Passed as `waveform_model` to `detector_signal`, the Fisher-matrix functions, horizons and the likelihood. The
        strain is projected onto the detector sample by sample (antenna pattern and delay at each time, so signals of
        any length), then Fourier transformed; new grid method `'broadband'`. Earth detectors (long-wavelength
        approximation) and lunar detectors; detectors with a frequency-dependent response (LISA) raise an error
    - `theta_jn` and `phase` are the viewing angles in the source's frame, `geocent_time` the time of the series'
        zero; `luminosity_distance` and `redshift` scale and stretch the strain
    - New tutorial `docs/source/tutorials/tutorial_tabulated_strain.md` (a toy supernova in ET 2L + CE40, read
        from files of Qdd and of h D)
    - Tests: conventions of the three forms (modes against LAL's polarizations), an analytic pulse in CE40 and LGWA,
        distance, redshift and time shifts, a LAL time series against GWFish's frequency-domain model (SNR within
        0.2%, Fisher errors within 5%)

- **End of signals with `f0`, and of double-white-dwarf inspirals**
    - `max_frequency_cutoff` now also ends signals with `f0` that are simulated in the time domain (it was ignored
        there): the signal ends when its frequency reaches it; zero signal if `f0` is above it. No automatic cutoff
    - `signals.dwd_merger_frequency(m1, m2, scenario)` and `signals.dwd_merger_frequency_of(parameters, scenario)`:
        GW frequency at the end of a double white dwarf's inspiral, `'contact'` or `'roche'` (Benetti et al. 2026,
        A&A, doi:10.1051/0004-6361/202556940; Eggleton 1983 Roche lobe; degenerate mass-radius relation), to use as
        `max_frequency_cutoff`
    - DWD tutorial: a section on the two scenarios, and a binary that reaches contact during LGWA's mission
    - Horizon tests: no hypothesis deadlines (they could fail depending on the order of the tests)

- New tutorial: SNR and sky localization of a population of double white dwarfs in LGWA and LISA
    (`docs/source/tutorials/tutorial_dwd_population.md`)
- Doctests and tutorials updated for ET as `ET_Sardinia`, a single 15 km L (they still expected the
    triangle's numbers and the name `ET`); the posterior-sampling tutorial uses the 2L network
    (`ET_Sardinia` + `ET_Saxony`), and its two Bilby runs were redone
- **Frequency grids of individual signals, and signals with `f0`** (new module `GWFish.modules.signals`)
    - `detector_signal(parameters, detector, ...)` gives a signal and its own frequency grid; SNR,
        Fisher matrices (`scalar_product`, `Derivative`), horizons, `utilities.get_snr`/`get_fd_signal` and the
        likelihood all use it. Before, the Fisher matrix always used the detector's grid
    - Merging signals: for space detectors the grid starts at the signal's frequency at
        `geocent_time - mission_lifetime`, exactly, and ends at `fmax` or `max_frequency_cutoff`.
        `max_frequency_cutoff` no longer moves the merger time. Earth-detector results are unchanged
    - Signals with `f0` (double white dwarfs): `f0` is the GW frequency at `geocent_time`, the start of an
        observation of the mission's lifetime; leading-order GR evolution from the chirp mass, or a linear
        one with `fdot`. Simulated in the time domain and projected sample by sample, so the modulations by
        the Moon's rotation and the orbits around the Sun are resolved; uniform grid with spacing
        1 / mission_lifetime. Fast chirpers (and signals that merge) use the stationary-phase form of the
        same model. Detectors without `mission_lifetime` raise an error for `f0` signals
    - `redefine_tf_vectors` is deprecated and has no effect; `in_band_window` and `N_FREQUENCY_POINTS` are removed
    - `projection` takes the frequencies (`frequencyvector`) and the observation's start; `Detector` keeps its
        grid settings (`fmin`, `fmax`, `spacing`, `df`, `npoints`) and has `mission_lifetime = None` on Earth
    - Fisher derivatives of `f0` signals: steps of `f0`, `fdot`, `geocent_time` and the masses change the phase
        by 1e-3 rad over the observation; each derivative is computed once per matrix (was once per entry)
    - Docs: [signal duration and frequency grids](docs/source/explanation/temporal_truncation.md), new
        parameters `f0` and `fdot`

- **Renamed detector:** `ET` is now `ET_Sardinia` (the L in Sardinia, next to `ET_Saxony`); use
    `Detector('ET_Sardinia')` and `Network(['ET_Sardinia', ...])`. Output files are named after it,
    e.g. `Errors_ET_Sardinia_<population>_SNR<x>.txt`. Tests, tutorials, notebooks and docs are updated

- Faster ephemerides for LGWA and LISA
    - The barycentric positions of the Moon (LGWA) and of the Earth and the Sun (LISA) are
        cached on a fixed grid and shared by all components and detectors for the whole session;
        each grid point is computed once, and a request outside the cached range only adds the
        missing years. Before, every component kept its own interpolation and recomputed it for
        each signal outside its range (~5 s per LGWA signal at a new time). Accuracy is unchanged
        (below a metre)
    - Tests: `test_quasi_monochromatic_horizon` draws 10 instead of 100 examples, and the LGWA/LISA
        horizon test has no deadline; the suite runs in under a minute instead of ~6 minutes

- ET in the 2L configuration
    - `ET` is an L-shaped detector with 15 km arms in Sardinia; fix its `opening_angle` to 90 deg
        (it was still the triangle's 60 deg, which lowered the response by sin 60 deg and changed the antenna pattern)
    - Add `ET_Saxony`, the second L of a 2L network, at vertex L1 of the Saxony (Lausitz) candidate site
        with the arm orientation of arXiv:2608.07633; `Network(['ET', 'ET_Saxony'])` is the 2L network
    - The Fisher-output tests use the 2L network (new reference values in `tests/reference_data/`)

- Accurate orbit for `satellitesolarorbit` detectors (LISA)
    - The spacecraft positions are computed in ICRS, like the source positions (`ra`, `dec`, `psi`);
        before, the constellation orbited in the celestial equator instead of the ecliptic (23.4 deg off)
    - The constellation follows the Earth's actual orbit, at the new `orbital_offset_angle` in
        `detectors.yaml` (-20 deg for LISA); before, its orbital phase was zero at GPS time 0 and its
        period 0.4% too long, which put it on the wrong side of the Sun in the 2030s
    - The signal is delayed by the light travel time to the barycentric position of the constellation,
        which gives the annual Doppler modulation (up to 500 s); before, there was no such delay
    - `detection.solarorbit` is replaced by `ephemeris.SolarOrbitEphemeris`
    - Fix the arm response in `yGW`: the off-diagonal terms of $h_{ab} e_a e_b$ were counted once instead of
        twice, which made LISA SNRs too low by up to a factor of 2, depending on the sky position;
        GWFish's LISA SNRs now agree with BBHx and LISA Analysis Tools to within a few per cent
    - Fix the noise PSD of the T channel: its prefactor was $2 + 4\cos^2 x$ instead of $2(1 + 2\cos x)^2$
        ($x = 2\pi f L / c$), which made the T noise 3 times too low at low frequencies and missed its zero at $c/(3L)$;
        the A, E, T PSDs now follow exactly from GWFish's own TDI channels (tests/test_lisa_noise.py)

- Add `modules.likelihood`: a zero-noise likelihood built from the same signal model as the Fisher matrix,
    for posterior sampling, with a wrapper for Bilby (`bilby_likelihood`; Bilby is only needed when it is used),
    and the tutorial "Posterior sampling with Bilby, compared with Fisher errors"

- Replace the script `CBC_Background.py` with the tutorial "The astrophysical foreground of compact binary signals"
    (`docs/source/tutorials/tutorial_superposed_cbc_signals.md`), updated to the current API and run as a doctest

- Accurate geometry for `lunararray` detectors (LGWA), used through the same functions as every other detector
    - The local frame of the station (vertical, north, east) follows the Moon's actual orientation in ICRS,
        read from a stored lunar frame in `GWFish/data/lunar_frame_lat<lat>_lon<lon>.npz` (2005 to 2055);
        before, the frame rotated about the ICRS pole with a mean lunar sidereal time, 22 deg off the lunar spin axis
    - The time delay uses the position of the station (Moon centre plus lunar radius along the vertical), not the Moon centre
    - `MoonEphemeris` interpolates cubically on a 1-hour grid (it was linear on a 12-hour grid, with errors up to ~2000 km)
    - `ephemeris.compute_lunar_frame(detector_name)` recomputes the stored frame with lunarsky
        for the position in `detectors.yaml`; run it after changing the position of a lunar detector
    - Remove `fishermatrix_lgwa`, the LGWA special case in `compute_network_errors`, and its
        `f_lgwa` and `lunarLikelihood` arguments (also in `analyze_and_save_to_txt`); the external
        `lgwa_response` package is no longer used

- Add Solar-Centered ephemeris computed through astropy/jplephem for Earth and Moon-based detectors: `modules.ephemeris`
    - Phase shift is now computed from there during the projection
- Refactor temporal truncation with detector lifetime, now shared across detector classes
    - The `projection` function now has an optional flag, `redefine_tf_vectors`: if enabled, 
        this will redefine the time and frequency vectors as required to shift the time corresponding to the
        given `maximum_frequency_cutoff` to the `geocent_time` --- this way, the signal is guaranteed to lie 
        in the few years before the `geocent_time`, where the ephemeris do not give errors. 
- Remove old Fisher errors computation
    - Removed `SNR` attribute of the `Detector` object, 
    as well as the practice of dynamically saving Fisher matrices as detector object attributes 
    - Remove `analyzeFisherErrors`
- Add new restructured Fisher errors computation
    - `sky_localization_area`, utility function to get sky localization from the Fisher inverse
    - `sky_localization_percentile_factor`, for the conversion from sigmas to percentile contours
    - `compute_detector_fisher`:
        - compute the signal
        - project the signal onto the detector
        - compute SNR and Fisher matrix
    - `compute_network_errors`:
        - loop through signals
        - compute network SNR/Fisher and invert
        - return errors and sky localizations for signals above threshold 
- Add I/O functions for the Fisher errors, reproducing the old functionality
    - `errors_file_name`
    - `output_to_txt_file`
    - `analyze_and_save_to_txt`
- Add the possibility to have PSDs saved in locations other than the GWFish folder 
    - this is accomplished by adding a `psd_path` entry to the detector definition
- Remove `plot` argument to detector definition, which generated a plot at initialization
    - Reintroduced the same functionality as a `self.plot` method
- Make `detector_ids` argument mandatory for network initialization
    - Before, it defaulted to a network of ET only
- Rename `duty_factor` argument of `SNR` function to `use_duty_factor` and cosmetic refactor
- Allow for the computation of horizon as a function of detector-frame mass
- Use dual annealing in the computation of the optimum sky position (max SNR)
- Many new tests and improvements to the test suite

[unreleased]: https://github.com/janosch314/GWFish/compare/main...io-refactor
