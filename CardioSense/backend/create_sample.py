
import wfdb
import numpy as np
import os

# Download real MIT-BIH Record 100
record = wfdb.rdrecord("100", pn_dir="mitdb")

# Select MLII lead
lead_index = record.sig_name.index("MLII")
signal = record.p_signal[:, lead_index]

# Known ventricular beat in Record 100
peak = 546792
fs = 360

# Extract 30 seconds around the ventricular beat
start = peak - (15 * fs)
end = peak + (15 * fs)

sample = signal[start:end]

# Save inside frontend folder
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
output = os.path.join(root, "frontend", "record100_sample.csv")

np.savetxt(output, sample, delimiter=",", fmt="%.8f")

print("Sample ECG created successfully!")
print("Lead:", record.sig_name[lead_index])
print("Sampling rate:", fs, "Hz")
print("Duration:", len(sample) / fs, "seconds")
print("Saved at:", output)
