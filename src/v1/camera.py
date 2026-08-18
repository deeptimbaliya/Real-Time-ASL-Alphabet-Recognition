import cv2

class Camera:
    """
    A wrapper around OpenCV's VideoCapture for reading frames from a camera device.

    Attributes:
        cap_frame (cv2.VideoCapture): The underlying OpenCV video capture object.
    """

    def __init__(self,camera_index,width,height):
        self.cap_frame= cv2.VideoCapture(camera_index)
        self.cap_frame.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap_frame.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def read(self):
        ret,frame = self.cap_frame.read()
        if not ret :
            return None
        return frame

    def release(self):
        self.cap_frame.release()

    def is_open(self):
        if not self.cap_frame.isOpened():
            raise RuntimeError(f"Failed to open camera with index ")
        return True
    
