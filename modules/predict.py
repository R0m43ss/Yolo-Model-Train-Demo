""" IMPORTS """
import os
import traceback
import configparser
import cv2
from xmlrpc.client import Boolean
from ultralytics import YOLO
from models.detection.detection_data import DetectionData
from modules.distance import find_distance, find_focal_length


""" GLOBALS """
VIDEOS_DIR = os.path.join('.', 'data', 'data_predict', 'test')
THRESHOLD = 0.5
ALERT_MESSAGE = "ALERT"


""" FUNCTIONS """
def predict_videos(train_result_folder = 'train') -> Boolean:  
    print('\n### START DETECTING VIDEOS\n')
    try:
        model_path = os.path.join('.', 'runs', 'detect', train_result_folder, 'weights', 'last.pt')
        model = YOLO(model_path)
        focal_length = find_focal_length(model) 
        
        config = configparser.ConfigParser()
        config.read('detect_config.ini') 
    
        allFiles = os.listdir(VIDEOS_DIR)    

        for file in allFiles:
            if '_out' in file:
                continue
        
            video_path = os.path.join(VIDEOS_DIR, file)
            video_path_out = f'{video_path}_{train_result_folder}_out.mp4'

            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print(f'cannot open file "{video_path}"')
                continue        

            detection_data = DetectionData()
            detection_data.load(model, video_path, focal_length, THRESHOLD)

            ret, frame = cap.read()
            H, W, _ = frame.shape
            out = cv2.VideoWriter(video_path_out, cv2.VideoWriter_fourcc(*'MP4V'), int(cap.get(cv2.CAP_PROP_FPS)), (W, H))         
            
            current_frame = 0
            while ret:
                current_frame += 1
                
                results = model(frame)[0]
                for result in results.boxes.data.tolist():
                    x1, y1, x2, y2, score, class_id = result

                    if score > THRESHOLD:                        
                        show_alert = False
                        color = (0, 255, 0)
                        org_point = (int(x1 + 5), int(y1 + abs(y2-y1)/2))                     

                        class_name = results.names[int(class_id)].upper()
                        name = class_name
                        if class_name == 'WORKER':
                            color = (255, 0, 0)
                            org_point = (int(x1), int(y1 - 10))
                            
                            worker_width = abs(x2 - x1)
                            distance = find_distance(focal_length, worker_width)
                            if distance != 0:
                                name = f'~{round(distance, 2)} CM'
                                
                                current_id = 0
                                worker = detection_data.get_worker(current_id)
                                if worker != None:
                                    fences = detection_data.get_fences(current_frame)
                                    show_alert = worker.is_distance_decreasing(current_frame, fences)
                                    if show_alert:
                                        color = (0, 0, 255)
                                del worker
                                        
                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 4)
                        cv2.putText(frame, name, org_point, cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3, cv2.LINE_AA)
                        if show_alert:
                            cv2.putText(frame, ALERT_MESSAGE, (int(x1 + 5), int(y1 + abs(y2-y1)/2)), cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3, cv2.LINE_AA)

                out.write(frame)
                ret, frame = cap.read()

            del detection_data
            cap.release()
            out.release()
            cv2.destroyAllWindows()
            
        print('\n### FINISH DETECTING VIDEOS\n')
        return True
    except:
        print('\nError occured during predicting videos:\n', traceback.format_exc())
        return False
