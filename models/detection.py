# IMPORTS
import cv2
import numpy as np
from models.worker import Worker
from modules.distance import find_distance


# CLASSES
class Detection:
    Class = ""
    __objects_count = 0
    __objects_total = 0
    __workers = np.array([])
    
    def __init__(self, class_name):
        self.Class = class_name
        self.__objects_count = 0
        self.__objects_total = 0
        self.__workers = np.array([])
    
    def add_count(self, count_per_frame = 1):
        self.__objects_count += count_per_frame
        
    def add_total(self, total_per_frame = 1):
        self.__objects_total += total_per_frame
        
    def add_or_update_worker(self, worker_id, distance_value, index = 0):
        filtered = list(filter(lambda worker: worker.check_by_id(worker_id), self.__workers))
        if len(filtered) > 0:
            filtered[0].add_distance_value(distance_value, index)
        else:
            self.__workers = np.append(Worker(worker_id, np.array([distance_value]), index), self.__workers)
            self.__objects_count += 1

    def get_worker(self, worker_id):
        if self.Class == "worker":
            filtered = list(filter(lambda worker: worker.check_by_id(worker_id), self.__workers))
            if len(filtered) > 0:
                return filtered[0]
        return None

    def total_per_object(self):
        return self.__objects_total / max(self.__objects_count, 1)
    
class DetectionData:
    __detections = np.array([])
    
    def __init__(self):
        self.__detections = np.array([])
        self.__detections = np.append(self.__detections, [ Detection("machine"), Detection("worker"), Detection("fence") ])
        
    def get_objects_count(self, class_name):
        filtered = list(filter(lambda detection: detection.Class == class_name, self.__detections))
        if len(filtered) > 0:
            return filtered[0].total_per_object()
        return 0

    def get_worker(self, worker_id):
        filtered = list(filter(lambda detection: detection.Class == "worker", self.__detections))
        if len(filtered) > 0:
            return filtered[0].get_worker(worker_id)
        return None

    def load(self, model, video_path, focal_length, threshold = 0.5):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return
        
        video_length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        half = int(video_length / 2)

        parts = [(0, half), (half + 1, video_length)]

        ret, frame = cap.read()
        current_frame = 0
        while ret:
            current_frame += 1
            for i, part in enumerate(parts):
                start, end = part
                if start <= current_frame <= end:
                    results = model(frame)[0]
                    for result in results.boxes.data.tolist():
                        x1, y1, x2, y2, score, class_id = result

                        if score > threshold:                        
                            class_name = results.names[int(class_id)]
                            filtered = list(filter(lambda detection: detection.Class == class_name, self.__detections))
                            if len(filtered) > 0:
                                filtered[0].add_total()
                                if filtered[0].Class.upper() == 'WORKER':
                                    worker_width = abs(x2 - x1)
                                    distance = find_distance(focal_length, worker_width)
                                    if distance != 0:
                                        current_id = 0
                                        filtered[0].add_or_update_worker(current_id, distance, i)
                                                                       
            ret, frame = cap.read()
        
        cap.release()
        cv2.destroyAllWindows()
