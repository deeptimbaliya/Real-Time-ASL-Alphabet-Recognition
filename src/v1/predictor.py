import numpy as np

class Predictor:

    def __init__(self, model, label_encoder):
        self.model = model
        self.label_encoder = label_encoder

    def predict(self, landmarks):
        if landmarks is None:
            return None, None
        if landmarks.ndim == 1:
            landmarks = landmarks.reshape((1, -1))
        probabilities = self.model.predict(
            landmarks,
            verbose=0
        )

        predicted_index = np.argmax(probabilities, axis=1)[0]

        predicted_label = self.label_encoder.inverse_transform(
            [predicted_index]
        )[0]

        confidence = probabilities[0][predicted_index]
        if confidence < 0.7:
            return None, confidence

        return predicted_label, confidence