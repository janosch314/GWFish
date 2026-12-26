# Posterior sampling with Bilby, compared with Fisher errors

The Fisher matrix gives parameter errors in the limit of a Gaussian likelihood.
To check where this approximation holds, GWFish provides a likelihood that can be
sampled with posterior samplers such as those in [Bilby](https://bilby-dev.github.io/bilby/).
The likelihood uses the same waveforms, detector projection and noise-weighted inner
product as the Fisher matrix, so both come from exactly the same signal model.

The data are a noise-free injection, which is also what the Fisher matrix describes.
For a signal $h(\theta_0)$ with true parameters $\theta_0$, the log-likelihood of
parameters $\theta$ is

$$ \ln \mathcal{L}(\theta) = -\frac{1}{2} \sum_{\rm detectors}
\left\langle h(\theta) - h(\theta_0),\, h(\theta) - h(\theta_0) \right\rangle\,,
$$

which is zero at the injection.

In this tutorial we compare posterior widths with Fisher errors for a
GW170817-like binary neutron star observed by the Einstein Telescope.

## The event

We use the parameters of the GW170817-like event from the test suite, with the
source-frame masses converted to the detector frame.
Spins and tidal deformabilities are kept fixed at their injected values; we vary the
nine parameters below.

```python
>>> import numpy as np
>>> from GWFish.modules.detection import Network
>>> from GWFish.modules.fishermatrix import compute_detector_fisher
>>> from GWFish.modules.fishermatrix import invertSVD
>>> from GWFish.modules.likelihood import ZeroNoiseLikelihood

>>> z = 0.0098
>>> injection = {
...     'mass_1': 1.4957673 * (1 + z),
...     'mass_2': 1.24276395 * (1 + z),
...     'luminosity_distance': 43.74755446,
...     'theta_jn': 2.545065595974997,
...     'ra': 3.44616,
...     'dec': -0.408084,
...     'psi': 0.,
...     'phase': 0.,
...     'geocent_time': 1187008882.4,
...     'a_1': 0.005136138323169717,
...     'a_2': 0.003235146993487445,
...     'lambda_1': 368.17802383555687,
...     'lambda_2': 586.5487031450857,
... }
>>> fisher_parameters = ['mass_1', 'mass_2', 'luminosity_distance', 'theta_jn',
...                      'ra', 'dec', 'psi', 'phase', 'geocent_time']
>>> waveform_model = 'IMRPhenomD_NRTidalv2'
>>> network = Network(['ET_Sardinia'])

```

## Fisher errors

```python
>>> fisher, snr_square = compute_detector_fisher(
...     network.detectors[0], injection,
...     fisher_parameters=fisher_parameters, waveform_model=waveform_model)
>>> covariance = invertSVD(fisher)[0]
>>> print(f'{np.sqrt(snr_square):.0f}')
983

```

Samplers work better with the chirp mass $\mathcal{M}$ and the mass ratio
$q = m_2/m_1$ than with the component masses, so we transform the Fisher covariance
to these coordinates with the Jacobian of $(\mathcal{M}, q)$ with respect to $(m_1, m_2)$:

```python
>>> m1, m2 = injection['mass_1'], injection['mass_2']
>>> chirp_mass = (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2
>>> mass_ratio = m2 / m1
>>> jacobian = np.eye(9)
>>> jacobian[0, :2] = [chirp_mass * (0.6 / m1 - 0.2 / (m1 + m2)),
...                    chirp_mass * (0.6 / m2 - 0.2 / (m1 + m2))]
>>> jacobian[1, :2] = [-m2 / m1 ** 2, 1 / m1]
>>> covariance_sampled = jacobian @ covariance @ jacobian.T

>>> sampled_parameters = ['chirp_mass', 'mass_ratio'] + fisher_parameters[2:]
>>> truth = dict(zip(sampled_parameters,
...                  [chirp_mass, mass_ratio] + [injection[k] for k in fisher_parameters[2:]]))
>>> fisher_errors = dict(zip(sampled_parameters, np.sqrt(np.diag(covariance_sampled))))
>>> for name in ['chirp_mass', 'luminosity_distance', 'theta_jn', 'geocent_time']:
...     print(f'{name}: {fisher_errors[name]:.2e}')
chirp_mass: 2.85e-08
luminosity_distance: 1.19e+00
theta_jn: 4.21e-02
geocent_time: 3.73e-05

```

## The likelihood

`ZeroNoiseLikelihood` computes the injected signal once, when it is created.
Parameters that a call does not set keep their injected values, and the chirp mass
and mass ratio are converted to component masses automatically:

```python
>>> likelihood = ZeroNoiseLikelihood(network, injection, waveform_model=waveform_model)
>>> print(f'{likelihood.network_snr():.0f}')
983
>>> abs(likelihood.log_likelihood(truth)) < 1e-6
True
>>> likelihood.log_likelihood({'luminosity_distance': 50.}) < -1
True

```

One evaluation of this likelihood, for the Einstein Telescope's grid of 1000 frequencies,
takes about 2 ms.

## Sampling with Bilby

The sampling itself needs Bilby and a sampler, which are not dependencies of GWFish:

```bash
pip install bilby dynesty
```

We use uniform priors of $\pm 8$ Fisher standard deviations around the injection,
which matches the flat prior that the Fisher approximation implicitly assumes,
and the nested sampler dynesty with 50 live points.
`bilby_likelihood` wraps the GWFish likelihood for Bilby.
The run takes a few minutes; it is shown here without being run when the documentation
is tested.

```python
import bilby
from GWFish.modules.likelihood import bilby_likelihood

priors = bilby.core.prior.PriorDict()
for name in sampled_parameters:
    low = truth[name] - 8 * fisher_errors[name]
    high = truth[name] + 8 * fisher_errors[name]
    if name == 'mass_ratio':
        high = min(high, 1.)
    priors[name] = bilby.core.prior.Uniform(low, high, name=name)

result = bilby.run_sampler(
    likelihood=bilby_likelihood(likelihood),
    priors=priors,
    sampler='dynesty',
    nlive=50,
    sample='acceptance-walk',
    naccept=10,
    outdir='outdir',
    label='gw170817_et',
)

posterior = result.posterior
for name in sampled_parameters:
    print(name, posterior[name].std() / fisher_errors[name])
```

## Results

We ran the code above twice. Each run needed about 85 000 likelihood evaluations,
took between 2.5 and 3 minutes on a single core, and gave between 250 and 290 posterior
samples. The table compares the standard deviation of each parameter's posterior with
its Fisher error, for both runs.

| Parameter | Fisher error | Ratio, run 1 | Ratio, run 2 |
|---|---|---|---|
| chirp mass ($M_\odot$) | 2.85e-08 | 1.02 | 1.01 |
| mass ratio | 2.02e-04 | 0.99 | 1.03 |
| luminosity distance (Mpc) | 1.19 | 1.55 | 1.31 |
| inclination $\theta_{JN}$ (rad) | 4.21e-02 | 1.84 | 1.48 |
| right ascension (rad) | 2.31e-03 | 1.15 | 1.05 |
| declination (rad) | 1.85e-03 | 0.90 | 0.82 |
| polarization $\psi$ (rad) | 6.55e-02 | 1.61 | 1.31 |
| phase (rad) | 6.58e-02 | 1.61 | 1.31 |
| arrival time (s) | 3.73e-05 | 0.91 | 0.85 |

The difference between the two runs shows how uncertain such short runs are: for
parameters with nearly Gaussian posteriors, the ratios agree to within about 10%; for
the others, they differ by up to 25%. Runs with more live points are needed for precise
values.

Even so, the picture is clear. The Fisher errors describe the masses, the arrival time
and the sky position well, to within about 20%.

For the luminosity distance and the inclination, the posterior is wider than the Fisher
error, by a factor of 1.3 to 1.8, and asymmetric: in the first run, its mean was shifted
by more than one Fisher standard deviation from the injection, and its tail reached
several standard deviations.
This is the well-known degeneracy between distance and inclination, which the Gaussian
Fisher approximation cannot describe.

```{note}
In the first run, the posterior samples of the polarization and phase, and to a lesser
extent of the inclination, reached the edges of the $\pm 8 \sigma$ prior range.
Their true posterior widths are therefore larger than in the table.
For these parameters, a run with their full physical ranges is needed for a quantitative
comparison.
```
