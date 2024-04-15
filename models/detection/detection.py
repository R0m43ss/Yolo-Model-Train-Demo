""" IMPORTS """
import numpy as np
from models.detection.detection_coords import DetectionCoords
from models.worker import Worker


""" CLASS """
class Detection:
    Class = ""
    __objects_count = 0
    __objects_total = 0
    __workers = np.array([])
    __fences = np.array([])
    
    def __init__(self, class_name):
        self.Class = class_name
        self.__objects_count = 0
        self.__objects_total = 0
        self.__workers = np.array([])
        self.__fences = np.array([])
    
    def add_count(self, count_per_frame = 1):
        self.__objects_count += count_per_frame
        
    def add_total(self, total_per_frame = 1):
        self.__objects_total += total_per_frame
        
    def add_or_update_worker(self, worker_id, frame, x1, y1, x2, y2, distance_value, index = 0):
        filtered = list(filter(lambda worker: worker.check_by_id(worker_id), self.__workers))
        if len(filtered) > 0:
            filtered[0].add_distance_value(frame, distance_value, index)
            filtered[0].add_coord_value(DetectionCoords(frame, x1, y1, x2, y2))
        else:
            self.__workers = np.append(Worker(worker_id, DetectionCoords(frame, x1, y1, x2, y2), frame, distance_value, index), self.__workers)
            self.__objects_count += 1

    def add_fence(self, frame, x1, y1, x2, y2):
        self.__fences = np.append(self.__fences, DetectionCoords(frame, x1, y1, x2, y2))

    def get_worker(self, worker_id):
        if self.Class == "worker":
            filtered = list(filter(lambda worker: worker.check_by_id(worker_id), self.__workers))
            if len(filtered) > 0:
                return filtered[0]
        return None

    def get_fences(self, frame):
        return list(filter(lambda fence: fence.Frame == frame, self.__fences))

    def total_per_object(self):
        return self.__objects_total / max(self.__objects_count, 1)




