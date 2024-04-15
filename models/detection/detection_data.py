""" IMPORTS """
import cv2
import numpy as np
import importlib.util
from pycoral.adapters.detect import get_objects
from pycoral.utils.edgetpu import run_inference
from models.detection.detection import Detection
from modules.distance import find_distance
from modules.tf_utils import preprocess_frame, detect_objects


""" GLOBALS """
_CLASSES = [ 'fence', 'machine', 'worker' ]


""" CLASS """    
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
        
    def tf_load(self, interpreter, input_size, floating_model, input_details, output_details, video_path, focal_length, threshold = 0.5):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return
        
        video_length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        half = int(video_length / 2)

        ret, frame = cap.read()
        imH, imW, _ = frame.shape        

        current_frame = 0
        index = 0
        while ret:
            current_frame += 1
            if current_frame > half and index == 0:
                index = 1
            
                input_data = preprocess_frame(frame, floating_model, input_size)
                boxes, classes, scores = detect_objects(interpreter, input_details, output_details, input_data)

                for i in range(len(scores)):
                    if scores[i] > threshold:
                        x1 = int(max(1,(boxes[i][1] * imW)))
                        y1 = int(max(1,(boxes[i][0] * imH)))
                        x2 = int(min(imW,(boxes[i][3] * imW)))                      
                        y2 = int(min(imH,(boxes[i][2] * imH)))
                       
                        class_id = classes[i]
                        class_name = _CLASSES[class_id].upper() 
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
        
    def pycoral_load(interpreter, inference_size, video_path, focal_length, threshold):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return
        
        video_length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        half = int(video_length / 2)

        ret, frame = cap.read()
        height, width, _ = frame.shape
        scale_x, scale_y = width / inference_size[0], height / inference_size[1]      

        current_frame = 0
        index = 0
        while ret:
            current_frame += 1
            if current_frame > half and index == 0:
                index = 1
            
                cv2_im = frame.copy()
                cv2_im_rgb = cv2.cvtColor(cv2_im, cv2.COLOR_BGR2RGB)
                cv2_im_rgb = cv2.resize(cv2_im_rgb, inference_size)
                run_inference(interpreter, cv2_im_rgb.tobytes())
                objs = get_objects(interpreter, threshold)[:3]

                for obj in objs:
                    if obj.score > threshold:
                        bbox = obj.bbox.scale(scale_x, scale_y)
                        x1, y1 = int(bbox.xmin), int(bbox.ymin)
                        x2, y2 = int(bbox.xmax), int(bbox.ymax)                          

                        class_id = obj.id
                        class_name = _CLASSES[class_id].upper() 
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
