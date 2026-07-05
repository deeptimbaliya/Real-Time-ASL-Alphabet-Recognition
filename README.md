# Real-Time American Sign Language (ASL) Alphabet Recognition System

A real-time American Sign Language (ASL) alphabet recognition system built using **Python**, **OpenCV**, **MediaPipe**, and **TensorFlow**. The application detects a user's hand through a webcam, extracts hand landmarks, preprocesses them, and predicts the corresponding ASL alphabet in real time.

---

## Features

- Real-time hand detection using MediaPipe
- Recognition of 24 static ASL alphabet gestures (excluding J and Z)
- Live prediction with confidence score
- Custom dataset collection tool
- Landmark translation and normalization
- Deep learning classifier using TensorFlow/Keras
- Modular object-oriented project structure

---

## Tech Stack

- Python
- OpenCV
- MediaPipe
- TensorFlow / Keras
- NumPy
- Scikit-learn
- Pandas

---

## Project Structure

```
.
├── data/
├── models/
├── outputs/
├── src/
│   ├── camera.py
│   ├── hand_detector.py
│   ├── landmark_processor.py
│   ├── dataset_collector.py
│   ├── predictor.py
│   └── trainer.py
├── data_collection.py
├── main.py
├── requirements.txt
└── README.md
```

---

## Dataset

A custom dataset was created using the built-in data collection tool.

- 3,000+ samples
- 24 static ASL alphabet classes
- 21 MediaPipe hand landmarks
- 63 numerical features (x, y, z coordinates)

The landmarks are:

- Translated relative to the wrist
- Scale normalized

to improve robustness against hand position and distance.

---

## Model

- Architecture: Multi-Layer Perceptron (MLP)
- Framework: TensorFlow/Keras
- Input Features: 63
- Output Classes: 24

Performance:

- Training Accuracy: **94.6%**
- Validation Accuracy: **93.9%**
- Test Accuracy: **95%**

---

## Results

Example prediction:

```
Predicted: R
Confidence: 0.89
```

The system performs real-time recognition with confidence-based filtering.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/Real-Time-ASL-Alphabet-Recognition.git
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python main.py
```

To collect new data:

```bash
python data_collection.py
```

---

## Future Improvements

- Support dynamic gestures (J and Z)
- Word recognition
- Sentence recognition
- Prediction smoothing
- Text-to-speech integration

---

## Author

**Deep Timbaliya**

GitHub: https://github.com/deeptimbaliya 