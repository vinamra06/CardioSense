
import numpy as np
import tensorflow as tf

from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter, find_peaks

FS = 360
R_PEAK = 72
BEAT_LENGTH = 216

CLASS_NAMES = {
    0: "Normal (N)",
    1: "Supraventricular (S)",
    2: "Ventricular (V)",
    3: "Fusion (F)",
    4: "Unknown (Q)"
}


# -------------------------------------------------
# 1. CREATE GRAD-CAM MODEL
# Original target layer: conv1d_5
# -------------------------------------------------

def create_grad_model(model2):

    grad_input = tf.keras.Input(shape=(216, 1))

    x = grad_input
    conv_output = None

    for layer in model2.layers:
        x = layer(x, training=False)

        if layer.name == "conv1d_5":
            conv_output = x

    if conv_output is None:
        raise ValueError(
            "Grad-CAM target layer 'conv1d_5' not found in Model 2."
        )

    grad_model = tf.keras.Model(
        inputs=grad_input,
        outputs=[conv_output, x]
    )

    return grad_model


# -------------------------------------------------
# 2. GENERATE GRAD-CAM HEATMAP
# Original Colab implementation
# -------------------------------------------------

def generate_gradcam(sample, class_id, grad_model):

    sample = np.asarray(sample, dtype=np.float32)

    if sample.ndim == 2:
        sample = sample.reshape(1, 216, 1)

    if sample.shape != (1, 216, 1):
        raise ValueError("Expected sample shape (1, 216, 1).")

    with tf.GradientTape() as tape:

        conv_output, predictions = grad_model(
            tf.convert_to_tensor(sample),
            training=False
        )

        score = predictions[:, class_id]

    gradients = tape.gradient(score, conv_output)

    if gradients is None:
        raise ValueError("Grad-CAM gradients unavailable.")

    weights = tf.reduce_mean(
        gradients, axis=1, keepdims=True
    )

    cam = tf.reduce_sum(
        weights * conv_output, axis=-1
    )

    cam = tf.nn.relu(cam)[0].numpy()

    # Resize to original ECG length
    heatmap = np.interp(
        np.linspace(0, len(cam) - 1, 216),
        np.arange(len(cam)),
        cam
    )

    heatmap = heatmap / (np.max(heatmap) + 1e-8)

    # Smooth the heatmap
    heatmap = gaussian_filter1d(heatmap, sigma=2)

    heatmap = heatmap / (np.max(heatmap) + 1e-8)

    return heatmap


# -------------------------------------------------
# 3. GENERATE XAI TEXT EXPLANATION
# Original Colab implementation
# -------------------------------------------------

def generate_xai_explanation(predicted_class, confidence, heatmap):

    heatmap = np.asarray(heatmap)

    class_name = CLASS_NAMES[int(predicted_class)]

    threshold = 0.5 * np.max(heatmap)

    important_indices = np.where(
        heatmap >= threshold
    )[0]

    if len(important_indices) > 0:

        start_time = important_indices[0] / FS
        end_time = important_indices[-1] / FS

    else:

        start_time = np.argmax(heatmap) / FS
        end_time = start_time

    explanation = (
        f"The model classified this ECG beat as {class_name}, "
        f"with a prediction confidence of {confidence * 100:.2f}%. "
    )

    explanation += (
        f"Grad-CAM identified the region between "
        f"{start_time:.3f}s and {end_time:.3f}s "
        f"as having relatively high influence on the prediction. "
    )

    explanation += (
        "These highlighted regions indicate where the model "
        "found relevant signal information; they do not establish "
        "a clinical diagnosis."
    )

    return {
        "class_name": class_name,
        "confidence": round(float(confidence) * 100, 2),
        "important_region": {
            "start_seconds": round(float(start_time), 3),
            "end_seconds": round(float(end_time), 3)
        },
        "explanation": explanation,
        "heatmap": heatmap.tolist()
    }


# -------------------------------------------------
# 4. ECG LANDMARK DETECTION
# Original detect_ecg_landmarks_v2
# -------------------------------------------------

def detect_ecg_landmarks_v2(ecg):

    ecg = np.asarray(ecg, dtype=np.float32).flatten()

    if len(ecg) != BEAT_LENGTH:
        raise ValueError("Expected a 216-sample ECG beat.")

    smooth = savgol_filter(ecg, 9, 2)

    slope = np.gradient(smooth)

    # QRS ending: slope-based detection
    search = np.abs(slope[R_PEAK:120])

    max_slope = np.max(search)
    threshold = 0.10 * max_slope

    qrs_end = None
    end_method = None

    for i in range(R_PEAK + 1, 115):

        if np.all(np.abs(slope[i:i+5]) < threshold):

            qrs_end = i
            end_method = "Slope"
            break

    # Fallback: amplitude-based method
    if qrs_end is None:

        baseline = np.median(smooth[35:50])

        peak_amplitude = abs(
            smooth[R_PEAK] - baseline
        )

        amplitude_threshold = 0.08 * peak_amplitude

        for i in range(R_PEAK + 1, 120):

            if abs(smooth[i] - baseline) <= amplitude_threshold:

                qrs_end = i
                end_method = "Amplitude fallback"
                break

    # QRS beginning
    baseline = np.median(smooth[35:50])

    peak_amplitude = abs(
        smooth[R_PEAK] - baseline
    )

    amplitude_threshold = 0.08 * peak_amplitude

    qrs_start = None

    for i in range(R_PEAK - 1, 20, -1):

        if abs(smooth[i] - baseline) <= amplitude_threshold:

            qrs_start = i
            break

    # P and T candidates
    p_start = 10
    p_end = max(11, (qrs_start - 5) if qrs_start else 55)

    t_start = (qrs_end + 5) if qrs_end else 90
    t_end = min(len(smooth), 160)

    def find_candidate(start, end):

        if end - start < 5:
            return None

        region = smooth[start:end]

        prominence = max(0.03, 0.08 * np.ptp(region))

        pos, _ = find_peaks(
            region, prominence=prominence
        )

        neg, _ = find_peaks(
            -region, prominence=prominence
        )

        candidates = list(pos) + list(neg)

        if not candidates:
            return None

        peak = max(
            candidates,
            key=lambda p: abs(
                region[p] - np.median(region)
            )
        )

        return start + int(peak)

    p_peak = find_candidate(p_start, p_end)
    t_peak = find_candidate(t_start, t_end)

    return (
        smooth,
        qrs_start,
        qrs_end,
        p_peak,
        t_peak,
        end_method
    )
