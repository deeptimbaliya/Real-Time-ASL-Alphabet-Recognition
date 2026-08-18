import cv2
from tensorflow import keras
import joblib
from src.v1.camera import Camera
from src.v1.hand_detector import HandDetector
from src.v1.landmark_processor import LandmarkProcessor
from src.v1.predictor import Predictor

model_path = "models\\alphabet_pridictor.keras"
encoder_path = "models\\label_encoder.pkl"

model= keras.models.load_model(model_path)
label_encoder= joblib.load(encoder_path)

print("Model and label encoder loaded successfully.")
model.summary()

camera= Camera(0,640,480)
hand_detector = HandDetector()
landmark_processor= LandmarkProcessor()
predictor = Predictor(model=model, label_encoder=label_encoder)  



while True:
    if not camera.is_open():
        print("Could not open camera.")
        exit()
    frame = camera.read()
    if frame is None:
        print("Error: Failed to read frame from camera.")
        break   
    result=hand_detector.detect(frame)

    if result is not None:
        landmarks = landmark_processor.process(result)
        if landmarks is not None:
            print("get the landmarks")
            predicted_label, confidence = predictor.predict(landmarks)
            if predicted_label is not None:
                cv2.putText(frame, f"Predicted: {predicted_label}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(frame, f"Confidence: {confidence:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        hand_detector.draw_landmarks(frame, result)
    cv2.imshow("frame",frame)


    key=cv2.waitKey(1) & 0xFF


    if key == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()