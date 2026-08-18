import cv2
from src.v1.camera import Camera
from src.v1.hand_detector import HandDetector
from src.v1.dataset_collector import DatasetCollector
from src.v1.landmark_processor import LandmarkProcessor


camera= Camera(1,640,480)
hand_detector = HandDetector()
landmark_processor= LandmarkProcessor()
dataset_collector = DatasetCollector(dataset_path="data/dataset.csv")

current_label = None
recording = False
frame_count = 0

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
        if recording and current_label is not None:
            frame_count +=1 
            if frame_count>=5:
                frame_count=0
                landmarks=landmark_processor.process(result)
                if landmarks is not None:
                    dataset_collector.save_sample(landmarks,current_label)
            
        hand_detector.draw_landmarks(frame,result)
    cv2.putText(frame,f"Recording Status: {recording}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame,f"Label: {current_label if current_label else 'None'}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame,f"total records: {dataset_collector.sample_count}", (10,90), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imshow("frame",frame)
    key=cv2.waitKey(1) & 0xFF


    if key == ord("q"):
        break

    elif key == 32:
        if current_label is None:
            print("Select Label first")
            continue
        recording = not recording
        if recording:
            print(f"recording started for {current_label}")
        else:
            print(f"recording stopped for {current_label}")
        frame_count = 0

    elif ord("a") <= key <= ord("z"):
        recording= False
        current_label = chr(key).upper()
        frame_count=0
        print(f"Start recording for {current_label},press SPACE.....")
camera.release()
cv2.destroyAllWindows()
dataset_collector.close()