# Data and units

[Project](../README.md) · [Analysis commands](../scripts/README.md) · [Data policy](../docs/DATA_POLICY.md)

## Recorded signals

Every CSV in [sample/](sample/) is a time series. The
[loader](../src/vibration_id/io.py) sorts samples by time, converts the time
axis to seconds and returns `time_s,signal`. The signal keeps its input units.

| Recording | Time column | Signal column | Use |
| --- | --- | --- | --- |
| [Calibrated steel ruler](sample/sample_inox_raw_calibrated.csv) | `tempo_us` (µs) | `posicao_mm` (mm) | Material estimate, backbone and digital twin |
| [Synchronized steel ruler](sample/sample_inox_synchronized.csv) | `tempo_s` (s) | `posicao_mm_cent` (mm) | Sensor response, PINN and independent frequency check |
| [18 Hz baseline](sample/sample_vibration_18hz.csv) | `tempo_corrigido` (s) | `volt` (V) | Signal processing, global fit, SINDy and HAVOK |

The [Arduino sketch](../hardware/arduino/AMM.ino) sends raw ADC counts. To
inspect a capture saved with its original header, explicitly select the raw
channel in Python.

```python
from vibration_id.io import load_signal_csv

raw = load_signal_csv("data/raw/capture.csv", signal_col="leitura_bruta", time_unit="us")
```

Converting those counts to displacement requires a
[sensor calibration](../docs/EXPERIMENTAL_NARRATIVE.md). The public steel
recordings have already been calibrated.

## Trial metadata and synthetic reference

- [material_trials.csv](metadata/material_trials.csv) links each recording to
  the available specimen dimensions and density. The plastic reference supplies
  a frequency directly. The 18 Hz baseline lacks the geometry needed to infer
  Young’s modulus. See [material notes](../docs/MATERIAL_DATASETS.md).
- [synthetic_damped_oscillator.csv](synthetic/synthetic_damped_oscillator.csv)
  contains a seeded 18.7 Hz simulation with columns `time_s,signal`.

## Published tables

| Table | Coverage |
| --- | --- |
| [Material classification](results/material_classification_summary.csv) | Four trials, including the frequency-only baseline |
| [Noise summary](results/noise_summary.csv) | Noise classification and mean power by recording |
| [FFT audit](results/raw_fft_audit.csv) · [Group summary](results/raw_fft_group_summary.csv) | [Historical audit](../docs/RAW_FFT_AUDIT.md) of the original collection, including recordings outside the public sample |

## Local work

Place unpublished measurements in `data/raw/` or `data/private/`. Git ignores
both. New runs write synthetic signals to `data/generated/`, tables to
`reports/` and plots to `figures/generated/`. The
[command guide](../scripts/README.md) lists the exact filenames.
