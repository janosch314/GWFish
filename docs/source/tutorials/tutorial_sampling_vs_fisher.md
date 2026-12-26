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
GW170817-like binary neutron star observed by the Einstein Telescope in its 2L configuration:
two 15 km L-shaped interferometers, in Sardinia (`ET_Sardinia`) and at the candidate site
in Saxony (`ET_Saxony`).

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
>>> network = Network(['ET_Sardinia', 'ET_Saxony'])

```

## Fisher errors

The network's Fisher matrix is the sum of those of its detectors:

```python
>>> fisher, snr_square = 0., 0.
>>> for detector in network.detectors:
...     detector_fisher, detector_snr_square = compute_detector_fisher(
...         detector, injection,
...         fisher_parameters=fisher_parameters, waveform_model=waveform_model)
...     fisher, snr_square = fisher + detector_fisher, snr_square + detector_snr_square
>>> covariance = invertSVD(fisher)[0]
>>> print(f'{np.sqrt(snr_square):.0f}')
889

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
chirp_mass: 2.86e-08
luminosity_distance: 6.45e-01
theta_jn: 2.38e-02
geocent_time: 4.30e-05

```

## The likelihood

`ZeroNoiseLikelihood` computes the injected signal once, when it is created.
Parameters that a call does not set keep their injected values, and the chirp mass
and mass ratio are converted to component masses automatically:

```python
>>> likelihood = ZeroNoiseLikelihood(network, injection, waveform_model=waveform_model)
>>> print(f'{likelihood.network_snr():.0f}')
889
>>> abs(likelihood.log_likelihood(truth)) < 1e-6
True
>>> likelihood.log_likelihood({'luminosity_distance': 50.}) < -1
True

```

One evaluation of this likelihood, for the two detectors' grids of 1000 frequencies each,
takes about 3 ms.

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
    label='gw170817_et2l',
)

posterior = result.posterior
for name in sampled_parameters:
    print(name, posterior[name].std() / fisher_errors[name])
```

## Results

We ran the code above twice, with Bilby 2.8.2 and dynesty 2.1.5. Each run needed about
64 000 likelihood evaluations, took about 2.5 minutes on a single core, and gave 251 and
236 posterior samples. The table compares the standard deviation of each parameter's
posterior with its Fisher error, for both runs.

| Parameter | Fisher error | Ratio, run 1 | Ratio, run 2 |
|---|---|---|---|
| chirp mass ($M_\odot$) | 2.86e-08 | 0.96 | 1.02 |
| mass ratio | 2.19e-04 | 0.93 | 0.96 |
| luminosity distance (Mpc) | 0.645 | 1.02 | 0.99 |
| inclination $\theta_{JN}$ (rad) | 2.38e-02 | 1.04 | 1.03 |
| right ascension (rad) | 1.91e-03 | 1.02 | 0.94 |
| declination (rad) | 1.88e-03 | 0.99 | 0.96 |
| polarization $\psi$ (rad) | 7.29e-02 | 0.99 | 0.90 |
| phase (rad) | 7.26e-02 | 0.99 | 0.91 |
| arrival time (s) | 4.30e-05 | 0.99 | 0.94 |

For all nine parameters, the posterior widths agree with the Fisher errors to within 10%,
which is about the precision of such short runs (the two runs differ by up to 10%), and the
posterior means lie within 0.3 Fisher standard deviations of the injection.
No posterior came close to the edges of the $\pm 8 \sigma$ prior range.

This is not true of every network. With the two L-shaped interferometers rotated with
respect to each other, the 2L network measures both polarizations, which breaks the
degeneracies between the distance and the inclination, and between the polarization angle
and the phase. Observed by only one of the two interferometers, the same source (seen almost
face-off, $\theta_{JN} = 2.55$ rad) has posteriors of the distance, inclination,
polarization and phase that are far from Gaussian, and Fisher errors that do not describe them.

```{note}
Runs with more live points are needed for precise values of the ratios. For sources with
degenerate parameters, use priors that cover the parameters' full physical ranges, since
the posterior can reach the edges of a $\pm 8 \sigma$ range.
```
