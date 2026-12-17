# Notebooks

The table maps each planned notebook to a working
[command-line script](../scripts/README.md). The notebooks themselves have
yet to be published. Each script uses the [Python package](../src/vibration_id/).

| Planned notebook | Reproducible script today |
| --- | --- |
| `01_data_cleaning_and_calibration` | [`run_basic_analysis.py`](../scripts/run_basic_analysis.py) (load, onset, denoise) |
| `02_fft_psd_analysis` | [`run_basic_analysis.py`](../scripts/run_basic_analysis.py) (FFT) |
| `03_wavelet_hilbert_damping` | [`run_basic_analysis.py`](../scripts/run_basic_analysis.py) (CWT, Hilbert envelope) |
| `04_sindy_system_identification` | [`run_advanced_analysis.py`](../scripts/run_advanced_analysis.py) (SINDy) |
| `05_havok_svd_advanced` | [`run_advanced_analysis.py`](../scripts/run_advanced_analysis.py) (HAVOK) |
| `06_pinn_optional` | [`run_advanced_analysis.py --run-pinn`](../scripts/run_advanced_analysis.py) |
| sensor + Duffing identification | [`run_sensor_identification.py`](../scripts/run_sensor_identification.py) |
| global Duffing fit | [`run_global_fit.py`](../scripts/run_global_fit.py) |
| sensor residual analysis | [`run_sensor_residual.py`](../scripts/run_sensor_residual.py) |

If notebooks are added later, they should import from `src/vibration_id`
instead of redefining long code blocks, and stay output-light.
