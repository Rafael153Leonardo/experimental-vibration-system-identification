# Analysis commands

[Project](../README.md) · [Data and units](../data/README.md) · [Module map](../docs/PROJECT_STRUCTURE.md)

Run these commands from the repository root after the
[Python setup](../README.md#quick-start). Append `--help` to a command for its
options. Each script can also run directly from a checkout with the packages
in [requirements.txt](../requirements.txt) installed.

## Signal processing and materials

| Command | Default input | What to look for |
| --- | --- | --- |
| `python scripts/classify_material_euler_bernoulli.py` | Calibrated steel ruler | Terminal output with the frequency, modulus and candidate materials |
| `python scripts/run_material_study.py` | [Trial metadata](../data/metadata/material_trials.csv) | `reports/material_classification_summary.csv` |
| `python scripts/run_basic_analysis.py` | 18 Hz baseline | Signal, denoising, spectrum, Hilbert envelope and scalogram in `figures/generated/` |
| `python scripts/audit_raw_fft.py --root data/sample --no-denoise` | Three public recordings | Per-file and group tables in `reports/fft/` |

To compare the thickness assumptions, hold the frequency fixed and vary only
the thickness in metres.

```bash
python scripts/classify_material_euler_bernoulli.py --frequency-hz 4.982 --thickness-m 0.0015
python scripts/classify_material_euler_bernoulli.py --frequency-hz 4.982 --thickness-m 0.001
python scripts/classify_material_euler_bernoulli.py --frequency-hz 4.982 --thickness-m 0.00055
```

These give about 27, 61 and 205 GPa, respectively. The classifier assumes
the steel ruler’s dimensions, density and paper target. Supply the physical
parameters for your own specimen, or use the metadata-driven study to keep
unknown geometry explicit.

For a new recording, select a separate figure folder so you can compare it
with the baseline. Check the printed `source` line, since the basic analysis
falls back to a synthetic signal if the requested CSV is missing.

```bash
python scripts/run_basic_analysis.py --csv data/sample/sample_inox_raw_calibrated.csv --out figures/generated/inox
```

## System identification

The output directories below are relative to `figures/generated/`.

| Command | Input | Output |
| --- | --- | --- |
| `python scripts/run_sensor_identification.py` | Synchronized steel ruler | Duffing fit and output map in `sensor/` |
| `python scripts/run_sensor_residual.py` | Synchronized steel ruler | Linear subtraction, residuals and sensor response in `sensor/` |
| `python scripts/run_global_fit.py` | 18 Hz baseline | `advanced/duffing_global_envelope_fit.png` |
| `python scripts/run_backbone_damping.py` | Calibrated steel ruler | `advanced/backbone_damping.png` |
| `python scripts/run_digital_twin.py` | Calibrated steel ruler | `advanced/digital_twin.png` |
| `python scripts/run_advanced_analysis.py` | 18 Hz baseline | HAVOK and, with PySINDy installed, SINDy in `advanced/` |

HAVOK runs with the base dependencies. To include PySINDy and train the
optional PyTorch model, run

```bash
python -m pip install -r requirements-advanced.txt
python scripts/run_advanced_analysis.py --run-pinn
```

The PINN uses the synchronized steel recording by default. Use `--pinn-csv`
to change it independently of the `--csv` input for HAVOK and SINDy.

## Regenerate examples

| Command | Local output |
| --- | --- |
| `python scripts/make_synthetic_sample.py` | `data/generated/synthetic_damped_oscillator.csv` |
| `python scripts/make_story_figures.py` | Three PNGs in `figures/generated/story/` |
| `python scripts/make_cover_gif.py` | `figures/generated/story/cover_signal_to_physics.gif` |

The default destinations keep your runs separate from the
[published figures](../docs/FIGURE_PROVENANCE.md) and reference CSVs.
For a custom destination use `--out` with a file for the material study or
synthetic signal, and a directory for plots and the GIF. The FFT audit
uses `--out-dir`. Choosing a published path explicitly will replace its files.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check src tests scripts
python -m ruff format --check src tests scripts
```

The [CI workflow](../.github/workflows/ci.yml) runs the base checks on
Python 3.10 and 3.12. A separate job includes PySINDy and PyTorch to
exercise the [optional tests](../tests/).
