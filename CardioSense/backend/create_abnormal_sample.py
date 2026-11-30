
import wfdb
import numpy as np
import os
from collections import Counter

FS = 360
DURATION = 30
WINDOW = FS * DURATION

# AAMI mapping used in CardioSense
AAMI = {
    'N': 'N', 'L': 'N', 'R': 'N', 'e': 'N', 'j': 'N',
    'A': 'S', 'a': 'S', 'J': 'S', 'S': 'S',
    'V': 'V', 'E': 'V',
    'F': 'F',
    '/': 'Q', 'f': 'Q', 'Q': 'Q'
}

print("Downloading MIT-BIH Record 200...")
record = wfdb.rdrecord("200", pn_dir="mitdb")
ann = wfdb.rdann("200", "atr", pn_dir="mitdb")

# Select MLII if available
lead = record.sig_name.index("MLII") if "MLII" in record.sig_name else 0
signal = record.p_signal[:, lead]

# Find the 30-second window with the most abnormal annotations
best_start = 0
best_count = -1
best_symbols = []

for start in range(0, len(signal) - WINDOW + 1, FS * 5):
    end = start + WINDOW

    symbols = [
        AAMI[s]
        for sample, s in zip(ann.sample, ann.symbol)
        if start <= sample < end and s in AAMI
    ]

    abnormal = [s for s in symbols if s != "N"]

    if len(abnormal) > best_count:
        best_count = len(abnormal)
        best_start = start
        best_symbols = abnormal

sample = signal[best_start:best_start + WINDOW]

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
output = os.path.join(root, "frontend", "record200_abnormal.csv")

np.savetxt(output, sample, delimiter=",", fmt="%.8f")

print("\nSAMPLE CREATED SUCCESSFULLY")
print("Record: 200")
print("Lead:", record.sig_name[lead])
print("Sampling rate:", FS, "Hz")
print("Duration:", DURATION, "seconds")
print("Abnormal reference annotations:", best_count)
print("Abnormal class distribution:", dict(Counter(best_symbols)))
print("Saved at:", output)
