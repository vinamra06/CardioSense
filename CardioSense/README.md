# CardioSense

CardioSense is an ECG arrhythmia screening prototype that analyzes ECG recordings using a two-stage deep-learning pipeline and presents beat-level results through a browser-based dashboard.

## Features

- ECG input analysis through a FastAPI backend
- R-peak detection and beat extraction using WFDB
- Two-stage classification: normal/abnormal screening, followed by classification of abnormal beats into N, S, V, F, and Q classes
- Beat-level confidence and summary statistics
- Grad-CAM-based signal-region highlighting and explanatory text
- ECG landmark estimates for P-wave, QRS, and T-wave visualization
- Browser dashboard with sample ECG recordings

## Project structure

```text
CardioSense/
├── backend/
│   ├── main.py
│   ├── prediction.py
│   ├── preprocessing.py
│   ├── xai.py
│   ├── test_prediction.py
│   └── requirements.txt
├── frontend/
│   ├── cardiosense.html
│   └── *_sample*.csv
├── models/
│   ├── cardiosense_model1.keras
│   └── cardiosense_model2.keras
├── .gitignore
└── README.md
```

## Requirements

- Python 3.10–3.12 recommended
- Dependencies listed in `backend/requirements.txt`

TensorFlow installation compatibility depends on your Python version and operating system. If installation fails, use a Python version supported by the TensorFlow release available for your platform.

## Run locally

1. Clone this repository and open a terminal in the project folder.
2. Create and activate a virtual environment.
3. Install dependencies:

   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS/Linux
   source .venv/bin/activate

   pip install -r backend/requirements.txt
   ```

4. Start the API from the backend directory:

   ```bash
   cd backend
   uvicorn main:app --reload
   ```

5. Open `frontend/cardiosense.html` in a browser. The dashboard sends analysis requests to `http://127.0.0.1:8000`.

API health check: `http://127.0.0.1:8000/api/health`

## ECG input expectations

- Sampling frequency: **360 Hz**
- At least **3 seconds** of finite numeric ECG samples
- The backend currently accepts a single signal as a list of floating-point values

The included CSV files are sample ECG signals for trying the dashboard.

## Model pipeline

1. WFDB XQRS detects R-peaks and extracts fixed-length 216-sample beats (72 samples before and 144 after each R-peak).
2. Model 1 estimates whether each beat is normal or abnormal.
3. Model 2 classifies beats flagged as abnormal into five classes: N, S, V, F, and Q.
4. Grad-CAM highlights signal regions that influenced Model 2 predictions.

## Important note

CardioSense is an educational/research prototype, not a medical device. Its predictions and visual explanations are not a clinical diagnosis and must not be used as a substitute for professional medical assessment.
