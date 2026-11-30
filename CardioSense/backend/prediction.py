import os
import numpy as np
import tensorflow as tf

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")

MODEL1_PATH = os.path.join(MODEL_DIR, "cardiosense_model1.keras")
MODEL2_PATH = os.path.join(MODEL_DIR, "cardiosense_model2.keras")

MEAN1 = -0.32011873
STD1 = 0.47526705

MEAN2 = -0.31203347
STD2 = 0.4966658

CLASSES = ["N", "S", "V", "F", "Q"]

print("Loading CardioSense models...")

model1 = tf.keras.models.load_model(MODEL1_PATH)
model2 = tf.keras.models.load_model(MODEL2_PATH)

print("Both models loaded successfully!")


def predict_recording(beats):
    beats = np.asarray(beats, dtype=np.float32)

    if beats.ndim != 2 or beats.shape[1] != 216:
        raise ValueError("Expected beats with shape (number_of_beats, 216).")

    beats1 = ((beats - MEAN1) / STD1).reshape(-1, 216, 1)
    beats2 = ((beats - MEAN2) / STD2).reshape(-1, 216, 1)

    m1_probs = model1.predict(
        beats1, batch_size=256, verbose=0
    ).flatten()

    m1_predictions = (m1_probs >= 0.5).astype(int)

    abnormal_indices = np.where(m1_predictions == 1)[0]

    m2_predictions = np.full(len(beats), -1, dtype=int)
    m2_confidences = np.zeros(len(beats), dtype=float)
    m2_probabilities = {}

    if len(abnormal_indices):
        probs = model2.predict(
            beats2[abnormal_indices],
            batch_size=256,
            verbose=0
        )

        for position, beat_index in enumerate(abnormal_indices):
            m2_predictions[beat_index] = int(np.argmax(probs[position]))
            m2_confidences[beat_index] = float(np.max(probs[position]))
            m2_probabilities[int(beat_index)] = {
                CLASSES[i]: float(probs[position][i])
                for i in range(5)
            }

    return {
        "model1_normal_beats": int(np.sum(m1_predictions == 0)),
        "model1_abnormal_beats": int(np.sum(m1_predictions == 1)),
        "model1_probabilities": m1_probs.tolist(),
        "model2_predictions": m2_predictions.tolist(),
        "model2_confidences": m2_confidences.tolist(),
        "model2_probabilities": m2_probabilities
    }