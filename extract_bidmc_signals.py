import os

import numpy as np
import wfdb

RECORD = "bidmc01"
ECG_CHANNEL = "II"
PPG_CHANNEL = "PLETH"

# Use local record files if they are in this folder, otherwise read from PhysioNet
if os.path.exists(f"{RECORD}.hea"):
    record = wfdb.rdrecord(RECORD)
else:
    record = wfdb.rdrecord(RECORD, pn_dir="bidmc/1.0.0/")

# Select channels by name because their order differs between BIDMC records.
# Names in the header files can end with a comma, for example "II,".
names = [name.strip(" ,") for name in record.sig_name]
for channel in (ECG_CHANNEL, PPG_CHANNEL):
    if channel not in names:
        raise ValueError(f"Channel {channel} not found in {RECORD}. Available: {names}")

ecg_signal = record.p_signal[:, names.index(ECG_CHANNEL)]
ppg_signal = record.p_signal[:, names.index(PPG_CHANNEL)]

# Save as CSV
np.savetxt(f"{RECORD}_ecg.csv", ecg_signal, delimiter=",")
np.savetxt(f"{RECORD}_ppg.csv", ppg_signal, delimiter=",")

print(f"Saved {RECORD}_ecg.csv and {RECORD}_ppg.csv")
