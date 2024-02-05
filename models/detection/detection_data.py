# IMPORTS
import cv2
import numpy as np
from models.detection.detection import Detection
from modules.distance import find_distance


# CLASS    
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
    
    def get_fences(self, frame):
        filtered = list(filter(lambda detection: detection.Class == "fence", self.__detections))
        if len(filtered) > 0:
            return filtered[0].get_fences(frame)
        return []

    def load(self, model, video_path, focal_length, threshold = 0.5):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return
        
        video_length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        half = int(video_length / 2)

        ret, frame = cap.read()
        current_frame = 0
        index = 0
        while ret:
            current_frame += 1
            if current_frame > half and index == 0:
                index = 1
            
            results = model(frame)[0]
            for result in results.boxes.data.tolist():
                x1, y1, x2, y2, score, class_id = result

                if score > threshold:                        
                    class_name = results.names[int(class_id)]
                    filtered = list(filter(lambda detection: detection.Class == class_name, self.__detections))
                    if len(filtered) > 0:
                        filtered[0].add_total()
                        if filtered[0].Class.upper() == 'FENCE':
                            filtered[0].add_fence(current_frame, x1, y1, x2, y2)
                        if filtered[0].Class.upper() == 'WORKER':
                            worker_width = abs(x2 - x1)
                            distance = find_distance(focal_length, worker_width)
                            if distance != 0:
                                current_id = 0
                                filtered[0].add_or_update_worker(current_id, current_frame, x1, y1, x2, y2, distance, index)
                                                                       
            ret, frame = cap.read()
        
        cap.release()
        cv2.destroyAllWindows()
