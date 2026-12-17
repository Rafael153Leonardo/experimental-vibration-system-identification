# Experimental Vibration System Identification

[![CI](https://github.com/Rafael153Leonardo/experimental-vibration-system-identification/actions/workflows/ci.yml/badge.svg)](https://github.com/Rafael153Leonardo/experimental-vibration-system-identification/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)

[Guia em português](docs/GUIA_PT_BR.md) · [Quick start](#quick-start) · [Results](#results) · [All commands](scripts/README.md) · [Documentation](docs/README.md)

**A steel ruler, a $2 optical sensor, an Arduino and a Young’s modulus that came
out 7.6× too small.** I built a vibration test bench at home to see how closely
I could reproduce a laboratory measurement. The signal gave me a frequency of
**4.982 Hz**. Finding the missing factor took a second experiment and a micrometer.

![A steel ruler rings down as the FFT peak converges to 4.982 Hz](figures/story/cover_signal_to_physics.gif)

## Quick start

The [sample recordings](data/README.md) are included. For the interactive
model, download [digital_twin.html](interactive/digital_twin.html) and open it
in a browser. It runs locally without Python.

For the analysis, use Python 3.10+ from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python scripts/classify_material_euler_bernoulli.py
```

On Windows PowerShell, use `.\.venv\Scripts\Activate.ps1` for the activation step.

The classifier reads the calibrated steel sample and prints about **4.982 Hz**
and **205.3 GPa** using the [measured geometry](docs/MATERIAL_DATASETS.md)
and the 0.21 g paper target. To plot the same recording, run

```bash
python scripts/run_basic_analysis.py --csv data/sample/sample_inox_raw_calibrated.csv
```

Open `figures/generated/fft.png` to inspect the peak. Without `--csv`, the
plotting script uses the **18.737 Hz** baseline. Its geometry is unknown.

## Results

| Context | Frequency | Geometry | Young’s modulus | Verdict |
| --- | ---: | --- | ---: | --- |
| Plastic ruler (reference) | `7.060 Hz` | `L=0.300 m, h=2.33 mm` | `2.99 GPa` | acrylic / PVC / polystyrene range |
| Inox ruler (calibrated) | `4.982 Hz` | `L=0.300 m, h=0.55 mm` | `205.3 ± 5.3 GPa` | **stainless / carbon steel** (190–210 GPa) |
| Inox ruler (synchronized) | `4.982 Hz` | `L=0.300 m, h=0.55 mm` | `205.3 GPa` | agrees with the calibrated run |
| 18 Hz baseline | `18.737 Hz` | not documented | n/a | signal-analysis validation only |

Run `python scripts/run_material_study.py` to compare the four cases. The
new table goes to `reports/material_classification_summary.csv`. Compare it
with the [published table](data/results/material_classification_summary.csv).
The plastic reference uses a recorded frequency. The other rows use CSV signals.

## How I found the missing factor

### The measurement

A modified TCRT5000 reflective sensor tracks the clamped ruler. An
[Arduino Uno](hardware/arduino/AMM.ino) streams the raw readings at about 1 kHz.
I calibrated the sensor and processed the recordings in Python.

| Experimental rig | Sensor circuit | Sensor alignment |
| --- | --- | --- |
| ![Experimental rig](figures/setup/acquisition_rig_full.jpeg) | ![Arduino sensor circuit](figures/setup/arduino_sensor_circuit.jpeg) | ![Sensor alignment](figures/setup/sensor_target_alignment.jpeg) |

The ruler rings for over 20 seconds. Wavelet denoising and FFT peak
interpolation give **4.982 Hz** for the public sample. The median across
[39 archived steel records](docs/RAW_FFT_AUDIT.md) also rounds to 4.982 Hz.

![Free decay and spectrum of the steel ruler](figures/story/01_measurement.png)

### Was the clamp too soft?

Using the documented 1.5 mm thickness in the Euler–Bernoulli cantilever model
gave **27 GPa**. A photo suggested 1.0 mm, which raised the estimate to
**61 GPa**, close enough to aluminum to be misleading. A flexible clamp could
also make the ruler appear softer, so I drove it at its first four resonances.

![Measured modal ratios compared with an ideal cantilever](figures/story/02_modal_ladder.png)

The measured ratios follow the [ideal cantilever modes](src/vibration_id/beam_modes.py)
to within about 1%. That made a large clamp error unlikely. The
[experiment notes](docs/ORIGINAL_CODE_AUDIT.md) record those four resonances.
The public data includes the free decay and the FFT audit, with the original
forced-response recordings kept outside this repository.

### The micrometer reading

The blade measured **0.55 mm**. At fixed length, density and frequency, the
estimated modulus scales approximately as `1/h²`, so that thickness change
explained the missing factor.

![Thickness estimates of 1.5, 1.0 and 0.55 mm give 27, 61 and 205 GPa](figures/story/03_verdict.png)

**205.3 ± 5.3 GPa** falls in the range for stainless and carbon steel.
Thickness contributed ±1.8% to the uncertainty budget, length and density
±1.3% each, and frequency ±0.2%. With this setup, measuring the blade more
precisely mattered more than improving the sensor.

## System identification and digital twin

| Sensor nonlinearity | HAVOK reconstruction | PINN inverse problem |
| --- | --- | --- |
| ![Sensor nonlinearity](figures/sensor/sensor_nonlinearity_fit.png) | ![HAVOK](figures/advanced/havok_reconstruction.png) | ![PINN](figures/advanced/pinn_inverse_problem.png) |

The [identification scripts](scripts/README.md#system-identification) compare
SINDy, HAVOK, a physics-informed neural network and a global Duffing fit.
The [backbone analysis](scripts/run_backbone_damping.py) found less than 1%
frequency drift as amplitude fell by a factor of three. Allowing damping to
vary with amplitude improved the envelope fit from R² ≈ 0.95 to 0.998.

The [digital twin](src/vibration_id/digital_twin.py) combines the beam modes,
nonlinear damping and the sensor response. Try changing the length, thickness,
tip mass or drive frequency in the [interactive model](interactive/digital_twin.html),
or run `python scripts/run_digital_twin.py` to compare it with the measured signal.

![Digital twin validation and virtual experiments](figures/advanced/digital_twin.png)

## Explore the repository

- [Experiment and sensor calibration](docs/EXPERIMENTAL_NARRATIVE.md) · [Data and units](data/README.md) · [Figure sources](docs/FIGURE_PROVENANCE.md)
- [Python module map](docs/PROJECT_STRUCTURE.md) · [Commands and tests](scripts/README.md) · [CI workflow](.github/workflows/ci.yml)
- [Documentation index](docs/README.md) · [MIT license](LICENSE)
