
import csv
from pathlib import Path

class DatasetCollector:

    def __init__(self, dataset_path="data/dataset.csv"):
        self.count = 0
        csv_path = Path(dataset_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)

        file_exists = csv_path.exists()
        self.file = open(csv_path, "a", newline="")
        self.writer = csv.writer(self.file)
        
        if not file_exists:
            header=[]
            for i in range(21):
                header.extend([
                    f"x{i}",
                    f"y{i}",
                    f"z{i}"
                ])

            header.append("label")
            self.writer.writerow(header)
            self.file.flush()

        
    
    
    def save_sample(self, landmarks, label):
        self.writer.writerow(landmarks.flatten().tolist() + [label])
        self.file.flush()
        self.count += 1

    @property
    def sample_count(self):
        return self.count

    def close(self):
        self.file.close()