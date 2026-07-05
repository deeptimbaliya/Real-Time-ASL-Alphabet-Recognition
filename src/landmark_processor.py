import numpy as np

class LandmarkProcessor:

    def process(self, result):
        if not result.hand_landmarks:
            return None
        hand_landmarks = result.hand_landmarks[0]
        landmarks = self.extract_landmarks(hand_landmarks)
        landmarks = self.translate(landmarks)
        landmarks = self.normalize(landmarks)
        return landmarks.flatten()

    def extract_landmarks(self, hand_landmarks):
        return np.array(
            [[lm.x, lm.y, lm.z] for lm in hand_landmarks],
            dtype=np.float32
        )
        
    def translate(self, landmarks):
        wrist=landmarks[0]
        return landmarks - wrist

    def normalize(self, landmarks):
        max_dis=np.max(np.linalg.norm(landmarks,axis=1))
        if max_dis > 0:
            landmarks = landmarks / max_dis
        return landmarks