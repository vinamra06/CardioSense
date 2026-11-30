
import wfdb
from preprocessing import detect_and_extract_beats
from prediction import predict_recording

record = wfdb.rdrecord("100", pn_dir="mitdb")
signal = record.p_signal[:, 0]

beats, times, peaks = detect_and_extract_beats(signal, record.fs)
results = predict_recording(beats)

classes = ["N", "S", "V", "F", "Q"]

abnormal_indices = [
    i for i, pred in enumerate(results["model2_predictions"])
    if pred != -1
]

print("\nABNORMAL BEATS")
print("Total:", len(abnormal_indices))

for i in abnormal_indices:
    print("\nBeat:", i + 1)
    print("Time:", round(float(times[i]), 3), "seconds")
    print("Model 2 class:", classes[results["model2_predictions"][i]])
    print("Confidence:", round(results["model2_confidences"][i] * 100, 2), "%")

annotations = wfdb.rdann("100", "atr", pn_dir="mitdb")

print("\nREFERENCE ANNOTATIONS")

for i in abnormal_indices:
    peak = peaks[i]
    nearby = [
        (int(sample), symbol)
        for sample, symbol in zip(annotations.sample, annotations.symbol)
        if abs(sample - peak) <= 100
    ]
    print("Beat:", i + 1, "Reference:", nearby)
