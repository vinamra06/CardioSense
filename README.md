# ❤️ CardioSense – ECG Arrhythmia Detection & Reporting System

CardioSense is a deep learning-based ECG analysis system designed to detect and classify cardiac arrhythmias from ECG recordings. It uses a two-stage classification pipeline and provides explainable predictions through Grad-CAM visualization.

## 🚀 Features

- **ECG Preprocessing:** Signal processing and R-peak detection using WFDB.
- **Two-Stage Deep Learning:** Identifies normal and abnormal heartbeats, followed by detailed classification.
- **Five-Class Classification:** Classifies abnormal beats into N, S, V, F, and Q categories.
- **Explainable AI:** Uses Grad-CAM to highlight important ECG signal regions influencing predictions.
- **Beat-Level Analysis:** Displays prediction confidence and summary statistics.
- **Interactive Dashboard:** Browser-based interface for ECG visualization and analysis.
- **FastAPI Backend:** Handles ECG processing and model inference.

## 🧠 Technology Stack

- Python
- TensorFlow / Keras
- FastAPI
- WFDB
- NumPy
- HTML, CSS and JavaScript
- Grad-CAM

## 📂 Project Structure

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
│   └── ECG sample CSV files
├── models/
│   ├── cardiosense_model1.keras
│   └── cardiosense_model2.keras
└── README.md
```

## ⚙️ Installation & Setup

**1. Clone the repository**

```bash
git clone https://github.com/vinamra06/CardioSense.git
cd CardioSense
```

**2. Create a virtual environment**

```bash
python -m venv .venv
```

**3. Activate the environment**

Windows:
```bash
.venv\Scripts\activate
```

**4. Install dependencies**

```bash
pip install -r backend/requirements.txt
```

**5. Start the FastAPI backend**

```bash
cd backend
uvicorn main:app --reload
```

**6. Open the frontend**

Open `frontend/cardiosense.html` in your browser.

The dashboard communicates with the backend at `http://127.0.0.1:8000`.

## 🔬 Model Pipeline

1. ECG signals are preprocessed and R-peaks are detected.
2. Fixed-length heartbeat segments are extracted.
3. Model 1 identifies normal and abnormal beats.
4. Model 2 classifies abnormal beats into five categories: N, S, V, F, and Q.
5. Grad-CAM provides visual explanations of model predictions.

## ⚠️ Disclaimer

CardioSense is an educational and research prototype. It is not a certified medical device and must not be used for clinical diagnosis or treatment decisions.

## 👨‍💻 Author

**Vinamra Agarwal**

GitHub: [@vinamra06](https://github.com/vinamra06)
