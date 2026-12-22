# Intermapping of Physiological Signals

**Research Internship Project | IIIT Bangalore** *May 2025 - Aug 2025*

![Platform](https://img.shields.io/badge/Platform-Arduino_Nano_33_BLE%20%7C%20RPi_Pico-blue)
![Models](https://img.shields.io/badge/Models-LSTM%20%7C%20CNN--Transformer%20%7C%20TinyML-orange)
![Framework](https://img.shields.io/badge/Framework-PyTorch-red)

## Overview

This project explores how physiological signals relate to one another, and how much of one signal can be predicted from another using deep learning.

The main task is **ECG → PPG**: predicting the optical blood-flow waveform (PPG) from the heart's electrical signal (ECG). Smaller experiments cover chest vibration (SCG), skin conductance (GSR), muscle activity (EMG), and measures such as heart rate and blood pressure. A small LSTM was also ported to two microcontrollers.

This is exploratory research code, not a medical device. Please read [Known limitations](#known-limitations) before using any result.

## What is in the project

### Predicting one signal from another

| Mapping | Model | Main script |
|---|---|---|
| ECG → PPG | Bidirectional LSTM (2 layers, 128 units) | `train_lstm_model.py`, `ecg_to_ppg_prediction_original.py` |
| ECG → PPG (larger) | LSTM | `ecg_to_ppg_improved_training.py` |
| ECG → SCG | CNN + bidirectional LSTM + attention | `train_improved_ecg_to_scg_cpu.py` |
| ECG → GSR | CNN + bidirectional LSTM + Transformer | `ecg_to_gsr_prediction.py` |
| Chest ECG → forearm EMG features | Random Forest, Gradient Boosting, Ridge, ElasticNet | `predict_emg_from_ecg.py` |

### Estimating health measures

| Measure | Script | Where the training label comes from |
|---|---|---|
| Blood pressure (SBP, DBP) | `bp_estimation_mimic.py` | Measured arterial pressure |
| Heart rate | `heart_rate_estimation.py` | Calculated from the signal (see limitation 1) |
| Heart rate variability | `hrv_analysis.py` | Calculated from the signal (see limitations 1 and 4) |
| Pulse rate variability | `prv_analysis.py` | Calculated from the signal (see limitation 1) |
| Breathing rate | `RR_Extract_BIDMC.py`, `respiratory_rate_prediction.py` | Calculated from the signals (see limitation 1) |
| Next beat interval | `beat_to_beat_prediction.py` | Calculated from the signal (see limitation 1) |
| SpO2 | `spo2_hybrid_transformer_cnn.py`, `ecg_to_spo2_synthetic.py` | **Simulated**, demonstration only |
| Cardiac output | `cardiac_output_estimation.py` | **Simulated**, demonstration only |
| Emotion and stress (3 classes) | `emotion_stress_analysis.py` | WESAD labels |

Most of these scripts use a CNN–Transformer hybrid.

### Running on microcontrollers

Both ports use a 16-unit, single-layer LSTM with whole-number (fixed-point) weights. The code is hand-written and does not use TensorFlow Lite. The Arduino version contains weights from the trained model. The Pico version currently runs on random placeholder weights.

| Folder or file | What it does |
|---|---|
| `arduino_nano_csv_playback/` | Feeds a stored ECG recording to the model, so no sensor is needed |
| `arduino_nano_main/` | Reads a live ECG sensor on pin A0 and sends results over Bluetooth |
| `arduino_nano_no_ble_test/` | Test version without Bluetooth |
| `arduino_nano_simple_demo/` | Simple rule-based demo, without the LSTM |
| `pico_tinyml_model.py`, `pico_model_weights.py`, `pico_main.py` | MicroPython version for the Raspberry Pi Pico |

## Results

These are the results saved in this repository. The other scripts have no reliable saved score.

| Task | Pearson r | R² | RMSE | Source |
|---|---|---|---|---|
| ECG → PPG, bidirectional LSTM | 0.899 | 0.808 | 0.433 | `test_results_20250706_224454.txt` |
| ECG → PPG, later run | −0.017 | −1.034 | 1.114 | `maximum_accuracy_results_20250715_001849.png` |
| ECG → PPG, TinyML model (on a computer) | 0.725 | – | – | `tinyml_ppg_results_20250726_113210.png` |
| ECG → SCG, original | 0.270 | 0.100 | 1.022 | `New results.zip` |
| ECG → SCG, improved | 0.299 | 0.085 | 1.013 | `New results.zip` |

RMSE is in normalized units. The TinyML result uses a synthetic PPG target. The results come from different data and setups, so they should not be ranked against each other.

![Training curves and predicted PPG for the bidirectional LSTM](ppg_prediction_results_20250706_224454.png)

## Quick start

### 1. Install

```bash
git clone https://github.com/Pratham007000/Intermapping-Physiological-Signals.git
cd Intermapping-Physiological-Signals
python3 -m venv .venv
source .venv/bin/activate
pip install numpy scipy pandas scikit-learn matplotlib seaborn torch wfdb tqdm PyWavelets psutil
```

On Windows, activate with `.venv\Scripts\activate` instead.

`requirements.txt` lists a wider set of packages. It includes some that no script uses, such as TensorFlow, and leaves out PyWavelets and psutil, which many scripts need.

Extra packages for some scripts:

```bash
pip install neurokit2 pyedflib   # predict_emg_from_ecg.py
pip install pyserial bleak       # Arduino plotting scripts
```

### 2. Train ECG → PPG without downloading data

```bash
python ecg_to_ppg_prediction_original.py
```

This uses the ECG recording in this repository and a **synthetic** PPG target generated from it. It trains for up to 50 epochs, which can be slow without a GPU. It saves the model in `model_checkpoints/` and a plot in the main folder.

### 3. Train ECG → PPG on measured signals

```bash
python extract_bidmc_signals.py
python train_lstm_model.py
```

The first script reads record `bidmc01` from PhysioNet and saves its ECG (lead II) and PPG as `bidmc01_ecg.csv` and `bidmc01_ppg.csv`. If you created these files before with an older version of the script, run it again, because that version saved breathing as ECG.

### 4. Run on an Arduino Nano 33 BLE Sense

1. Install the **Arduino Mbed OS Nano Boards** package and the **ArduinoBLE** library in the Arduino IDE.
2. Open `arduino_nano_csv_playback/arduino_nano_csv_playback.ino` and upload it.
3. Close the Serial Monitor, then plot the output:

```bash
python arduino_ppg_realtime.py --baudrate 115200
```

The baud rate must be given because the script defaults to 9600 and the firmware uses 115200.

See [README_ARDUINO_SETUP.md](README_ARDUINO_SETUP.md) and [ARDUINO_IDE_SETUP_INSTRUCTIONS.md](ARDUINO_IDE_SETUP_INSTRUCTIONS.md) for details.

### 5. Try the Raspberry Pi Pico model on a computer

```bash
python test_pico_code.py
```

This tests the model code with simulated hardware. The Pico model does not load the trained weights yet (see limitation 8). See [PICO_DEPLOYMENT_GUIDE.md](PICO_DEPLOYMENT_GUIDE.md) for wiring and upload steps.

## Datasets

| Dataset | Used for | In this repository? |
|---|---|---|
| [BIDMC PPG and Respiration](https://physionet.org/content/bidmc/1.0.0/) | Heart rate, HRV, PRV, breathing, SpO2, cardiac output | No, download from PhysioNet |
| [CEBS](https://physionet.org/content/cebsdb/1.0.0/) | ECG → SCG | No, download from PhysioNet |
| [ScientISST MOVE](https://physionet.org/content/scientisst-move-biosignals/1.0.1/) | ECG → EMG | No, download from PhysioNet |
| [WESAD](https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection) | Emotion and stress | No, extract to `WESAD/` |
| ECG and GSR emotion recordings (`.mat`) | ECG → GSR | No, set `base_dir` in the script |
| Blood pressure file, `part_1.mat` | Blood pressure | No |
| `ecg_data_20250701_172937.csv` | ECG → PPG | Yes, one ECG recording |
| `realistic_ecg_ppg_data.csv` | ECG → PPG | Yes, synthetic |

## Known limitations

1. **BIDMC channel order.** Several scripts treat channel 0 as ECG. In records 01, 03, 04 and 05 it is breathing; only record 02 has ECG there. Labels calculated from that channel are unreliable. The fix is to select channels by name, as `extract_bidmc_signals.py` does.
2. **Overlap between training and test data.** Many scripts split overlapping windows at random, so near-identical data can appear in both sets. Splitting by person would give a fairer test.
3. **Synthetic targets.** Much of the ECG → PPG work learns a PPG generated from the ECG, not a measured one. SpO2 and cardiac output labels are also simulated.
4. **HRV setup.** The HRV script gives the model RMSSD as an input and also asks it to predict RMSSD. Its 4-second windows are too short for reliable HRV.
5. **Few subjects.** At most five BIDMC patients and one CEBS subject were used.
6. **CEBS sampling rate.** Record b001 is sampled at 5,000 Hz, but the scripts assume 500 Hz.
7. **Source of the best score.** The repository does not record which data produced the 0.899 result.
8. **Microcontroller output is not validated.** The Arduino version uses 16 of the trained model's 48 units and one of its two layers. The playback sketch switches to a sine-based formula when the model output is out of range, and the saved Arduino log is consistent with that formula rather than the LSTM. On the Pico, `load_model_weights()` fills the model with random values and never reads `pico_model_weights.py`, so its output is not a real prediction.
9. **Missing files.** `tinyml_lstm_model.py`, `train_tinyml_ppg_model.py` and `train_improved_ppg_model.py` are not in the repository. Scripts that import them, including several tests and `convert_weights_to_pico.py`, will not run.

## Future work

- Load the trained weights in the Pico version.
- Select BIDMC channels by name in the remaining scripts and rerun the affected experiments.
- Split data by person and report results on people the model has not seen.
- Train ECG → PPG on measured pairs from more people.
- Compare the board's output with the same model on a computer.

## License

No license file has been added yet. The datasets have their own terms.
