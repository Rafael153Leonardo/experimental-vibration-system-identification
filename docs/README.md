# Documentation

[Project overview](../README.md) · [Guia em português](GUIA_PT_BR.md) · [Run an analysis](../scripts/README.md)

## Reproduce a result

| Goal | Start here | Check against |
| --- | --- | --- |
| Recover the steel ruler’s frequency and modulus | [Quick start](../README.md#quick-start) | [Material classification](../data/results/material_classification_summary.csv) |
| Check a recording or specimen | [Signal formats and units](../data/README.md) | [Geometry and material labels](MATERIAL_DATASETS.md) |
| Compare frequencies across runs | [FFT audit](RAW_FFT_AUDIT.md) | [Group statistics](../data/results/raw_fft_group_summary.csv) |
| Recreate a plot | [Analysis commands](../scripts/README.md) | [Figure provenance](FIGURE_PROVENANCE.md) |
| Explore a change to the beam | [Interactive digital twin](../interactive/digital_twin.html) | [Python simulation](../scripts/run_digital_twin.py) |

## Understand the experiment

- [Acquisition and calibration](EXPERIMENTAL_NARRATIVE.md) follows the [Arduino sketch](../hardware/arduino/AMM.ino) through signal processing and model fitting.
- [Original code audit](ORIGINAL_CODE_AUDIT.md) explains the clamp experiment, thickness correction and changes to the numerical methods.
- [Source mapping](SOURCE_MAPPING.md) connects the original research files to the public modules, recordings and plots.

## Work on the code

- [Project structure](PROJECT_STRUCTURE.md) maps the Python modules by task.
- [Notebook guide](../notebooks/README.md) connects planned lessons to working scripts.
- [Tests and formatting](../scripts/README.md#tests) describes the checks run in CI.
- [Data policy](DATA_POLICY.md) lists what can be shared and what stays local.
