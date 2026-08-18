import os
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import drawing_utils as mp_drawing

# Path to the downloaded hand landmarker model
_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "models", "hand_landmarker.task"
)

# Hand landmark connections (21-point skeleton)
_HAND_CONNECTIONS = mp_vision.HandLandmarksConnections.HAND_CONNECTIONS


class HandDetector:

    def __init__(self, max_num_hands: int = 2,
                 min_detection_confidence: float = 0.7,
                 min_tracking_confidence: float = 0.5):

        base_options = mp_python.BaseOptions(model_asset_path=_MODEL_PATH)
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_tracking_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.detector = mp_vision.HandLandmarker.create_from_options(options)

    def detect(self, frame):
        """
        Detect hands in a BGR frame.

        Args:
            frame: A BGR NumPy array from OpenCV.

        Returns:
            A HandLandmarkerResult (with .hand_landmarks list), or None on error.
        """
        if frame is None:
            return None
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self.detector.detect(mp_image)
        return result

    def draw_landmarks(self, frame, result):
        """
        Draws hand landmarks and connections on the frame in-place.

        Args:
            frame: The BGR frame to draw on.
            result: HandLandmarkerResult returned by detect().

        Returns:
            The annotated frame.
        """
        if result is None or not result.hand_landmarks:
            return frame

        landmark_style = mp_drawing.DrawingSpec(
            color=(0, 255, 0), thickness=2, circle_radius=4
        )
        connection_style = mp_drawing.DrawingSpec(
            color=(255, 0, 0), thickness=2
        )

        for hand_landmarks in result.hand_landmarks:
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=hand_landmarks,
                connections=_HAND_CONNECTIONS,
                landmark_drawing_spec=landmark_style,
                connection_drawing_spec=connection_style,
            )

        return frame

    def close(self):
        """Release the underlying detector resources."""
        self.detector.close()