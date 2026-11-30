import numpy as np
import wfdb.processing as processing

FS = 360
PRE_R = 72
POST_R = 144
BEAT_LENGTH = 216

def detect_and_extract_beats(signal, fs=FS):
    signal = np.asarray(signal, dtype=np.float32).flatten()

    if fs != FS:
        raise ValueError("Currently, CardioSense requires 360 Hz ECG input.")

    peaks = processing.xqrs_detect(
        sig=signal,
        fs=fs,
        verbose=False
    )

    beats = []
    times = []

    for peak in peaks:
        start = peak - PRE_R
        end = peak + POST_R

        if start >= 0 and end <= len(signal):
            beats.append(signal[start:end])
            times.append(peak / fs)

    return np.asarray(beats, dtype=np.float32), np.asarray(times), peaks