# Project structure

[Documentation](README.md) · [Commands](../scripts/README.md) · [Data](../data/README.md)

The [Arduino sketch](../hardware/arduino/AMM.ino) records the signal.
The [scripts](../scripts/) select recordings and analysis options, call
[the Python package](../src/vibration_id/) and write local results. The
[tests](../tests/) cover the numerical methods, public inputs and output paths.

For example, follow [the material classifier](../scripts/classify_material_euler_bernoulli.py)
through `pipeline.load_clean_signal`, `spectral.dominant_frequency` and
`materials.young_modulus_from_frequency`. The [batch study](../scripts/run_material_study.py)
uses the same functions with [trial metadata](../data/metadata/material_trials.csv).

## Read and clean signals

| Module | Responsibility |
| --- | --- |
| [`io.py`](../src/vibration_id/io.py) | CSV parsing, time units and column selection |
| [`pipeline.py`](../src/vibration_id/pipeline.py) | Shared loading, cleaning and decimation routines |
| [`preprocessing.py`](../src/vibration_id/preprocessing.py) | Offset removal, onset detection, denoising and velocity |
| [`synthetic.py`](../src/vibration_id/synthetic.py) | Seeded damped oscillator |

## Measure vibration

| Module | Responsibility |
| --- | --- |
| [`spectral.py`](../src/vibration_id/spectral.py) | FFT, interpolated peak frequency and Welch power spectrum |
| [`damping.py`](../src/vibration_id/damping.py) | Hilbert envelope, exponential decay and quality factor |
| [`wavelet_analysis.py`](../src/vibration_id/wavelet_analysis.py) | CWT, DWT energy and dominant-mode reconstruction |
| [`ssa.py`](../src/vibration_id/ssa.py) | SVD reconstruction across repeated recordings |
| [`plotting.py`](../src/vibration_id/plotting.py) | Signal, spectrum, envelope and scalogram plots |

## Identify the dynamics

| Module | Responsibility |
| --- | --- |
| [`sindy_model.py`](../src/vibration_id/sindy_model.py) | Linear oscillator identification with PySINDy |
| [`nonlinear_id.py`](../src/vibration_id/nonlinear_id.py) | Duffing dynamics and polynomial sensor response |
| [`global_fit.py`](../src/vibration_id/global_fit.py) | Three-stage global Duffing fit with nonlinear damping |
| [`backbone.py`](../src/vibration_id/backbone.py) | Frequency versus amplitude and comparison of damping laws |
| [`sensor_residual.py`](../src/vibration_id/sensor_residual.py) | Linear-model subtraction and sensor nonlinearity |
| [`havok.py`](../src/vibration_id/havok.py) | Hankel matrix, SVD and HAVOK regression |
| [`pinn.py`](../src/vibration_id/pinn.py) | Two-stage physics-informed neural network with trainable parameters |

## Connect the signal to the beam

| Module | Responsibility |
| --- | --- |
| [`materials.py`](../src/vibration_id/materials.py) | Euler–Bernoulli forward and inverse models, tip mass and material ranking |
| [`beam_modes.py`](../src/vibration_id/beam_modes.py) | Cantilever mode ratios and the clamp diagnostic |
| [`digital_twin.py`](../src/vibration_id/digital_twin.py) | Beam modes, nonlinear damping and the sensor map in one forward model |

## Explore and publish results

- Open [digital_twin.html](../interactive/digital_twin.html) locally to explore the JavaScript version of the model. It has no build step.
- Browse the [setup photos](../figures/setup/), [experiment story](../figures/story/), [baseline plots](../figures/main/), [sensor results](../figures/sensor/) and [advanced models](../figures/advanced/). The [figure guide](FIGURE_PROVENANCE.md) documents their sources.
- See the [notebook guide](../notebooks/README.md) for the suggested learning sequence and corresponding scripts.
- Keep new runs in `figures/generated/`, `data/generated/` and `reports/`. Review the [data policy](DATA_POLICY.md) before publishing additional data.
