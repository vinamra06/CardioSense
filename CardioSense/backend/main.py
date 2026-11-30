
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np

from preprocessing import detect_and_extract_beats
from prediction import (
    predict_recording,
    CLASSES,
    model2,
    MEAN2,
    STD2
)
from xai import (
    create_grad_model,
    generate_gradcam,
    generate_xai_explanation,
    detect_ecg_landmarks_v2
)

app = FastAPI(title="CardioSense API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class ECGRequest(BaseModel):
    signal: list[float]
    fs: int = 360


print("Creating Grad-CAM model...")
grad_model = create_grad_model(model2)
print("Grad-CAM model ready!")


@app.get("/api/health")
def health():
    return {"status": "CardioSense API is running"}


@app.post("/api/analyze")
def analyze(request: ECGRequest):
    try:
        if request.fs != 360:
            raise HTTPException(
                status_code=400,
                detail="Currently, only 360 Hz ECG recordings are supported."
            )

        signal = np.asarray(request.signal, dtype=np.float32)

        if len(signal) < 1080 or not np.all(np.isfinite(signal)):
            raise HTTPException(
                status_code=400,
                detail="Invalid ECG signal. Provide at least 3 seconds of valid data."
            )

        beats, times, peaks = detect_and_extract_beats(signal, request.fs)

        if len(beats) == 0:
            raise HTTPException(
                status_code=400,
                detail="No complete ECG beats could be detected."
            )

        result = predict_recording(beats)

        m1_predictions = np.array(
            result["model1_probabilities"]
        ) >= 0.5

        abnormal_count = int(np.sum(m1_predictions))
        normal_count = len(beats) - abnormal_count

        class_counts = {c: 0 for c in CLASSES}
        output_beats = []
        xai_results = []

        for i in range(len(beats)):
            if m1_predictions[i]:
                class_index = result["model2_predictions"][i]
                beat_type = CLASSES[class_index]
                confidence = result["model2_confidences"][i]
                class_counts[beat_type] += 1

                try:
                    normalized_beat = (
                        (beats[i] - MEAN2) / STD2
                    ).reshape(1, 216, 1)

                    heatmap = generate_gradcam(
                        normalized_beat,
                        class_index,
                        grad_model
                    )

                    explanation = generate_xai_explanation(
                        class_index,
                        confidence,
                        heatmap
                    )

                    _, qrs_start, qrs_end, p_peak, t_peak, end_method = (
                        detect_ecg_landmarks_v2(beats[i])
                    )

                    xai_results.append({
                        "beat_index": i + 1,
                        "time": float(times[i]),
                        "type": beat_type,
                        "confidence": float(confidence),
                        "explanation": explanation["explanation"],
                        "important_region": explanation["important_region"],
                        "heatmap": explanation["heatmap"],
                        "landmarks": {
                            "p_peak_sample": p_peak,
                            "qrs_start_sample": qrs_start,
                            "r_peak_sample": 72,
                            "qrs_end_sample": qrs_end,
                            "t_peak_sample": t_peak,
                            "qrs_end_method": end_method
                        }
                    })

                except Exception as xai_error:
                    print(
                        f"XAI failed for beat {i + 1}: {xai_error}"
                    )

            else:
                beat_type = "N"
                confidence = 1 - result["model1_probabilities"][i]

            output_beats.append({
                "t": float(times[i]),
                "type": beat_type,
                "conf": float(confidence)
            })

        total = len(beats)
        abnormal_classes = sum(class_counts.values())

        m2_distribution = None
        if abnormal_classes:
            m2_distribution = {
                c: class_counts[c] / abnormal_classes
                for c in CLASSES
            }

        return {
            "m1": {
                "normal": normal_count / total,
                "abnormal": abnormal_count / total
            },
            "m2": m2_distribution,
            "beats": output_beats,
            "xai": xai_results,
            "summary": {
                "total_beats": total,
                "normal_beats": normal_count,
                "abnormal_beats": abnormal_count,
                "class_counts": class_counts
            }
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
