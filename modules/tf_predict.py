""" IMPORTS """
import os
import cv2
import time
import traceback
import importlib.util
import configparser
import numpy as np
import tflite_runtime.interpreter as tflite
from xmlrpc.client import Boolean
from modules.distance import calculate_distance, calculate_focal_length, tf_get_ref_image_width
from modules.tf_utils import preprocess_frame, detect_objects
from models.detection.detection_data import DetectionData
from modules.tf_pycoral_predict import pycoral_predict


""" GLOBALS """
_CLASSES = [ 'fence', 'machine', 'worker' ]


""" FUNCTIONS """
def tf_predict(model_name = 'model.tflite') -> Boolean:
    config = configparser.ConfigParser()
    config.read('detect_config.ini')
       
    use_edge_tpu = config["DETECT"]["TfUseEdgeTpu"]        
    if use_edge_tpu == 'True':
        return pycoral_predict(config, model_name);    

    print('\n### TENSORFLOW: START DETECTING VIDEOS\n')
    try:
        model_path = os.path.join('.', 'data', 'tf_data', 'tensorflow', model_name)
        interpreter = tflite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        height = input_details[0]['shape'][1]
        width = input_details[0]['shape'][2]

        floating_model = (input_details[0]['dtype'] == np.float32)
        
        ref_image_width = tf_get_ref_image_width(interpreter, (height, width), floating_model, input_details, output_details)
        focal_length = calculate_focal_length(ref_image_width)        
    
        threshold = float(config["DEFAULT"]["Threshold"])
        alert_message = config["DEFAULT"]["AlertMessage"]
        videos_dir = config["DEFAULT"]["VideosPath"]
        allFiles = os.listdir(videos_dir)    

        start = time.perf_counter()
        for file in allFiles:
            if '_out' in file:
                continue
        
            start = file.index('_') + 1
            end = file.index('.mp4')
            resource_id = int(file[start:end])
            
            video_path = os.path.join(videos_dir, file)
            video_path_out = f'{video_path}_{model_name}_tf_out.mp4'

            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print(f'cannot open file "{video_path}"')
                continue           
            
            detection_data = DetectionData()
            detection_data.tf_load(interpreter, (height, width), floating_model, input_details, output_details, video_path, focal_length, threshold)

            ret, frame = cap.read()
            imH, imW, _ = frame.shape
            out = cv2.VideoWriter(video_path_out, cv2.VideoWriter_fourcc(*'MP4V'), int(cap.get(cv2.CAP_PROP_FPS)), (imW, imH))

            current_frame = 0
            is_alert = False
            while ret:
                current_frame += 1                

                input_data = preprocess_frame(frame, floating_model, (height, width))
                boxes, classes, scores = detect_objects(interpreter, input_details, output_details, input_data)

                for i in range(len(scores)):
                    if scores[i] > threshold:
                        x1 = int(max(1,(boxes[i][1] * imW)))
                        y1 = int(max(1,(boxes[i][0] * imH)))
                        x2 = int(min(imW,(boxes[i][3] * imW)))                      
                        y2 = int(min(imH,(boxes[i][2] * imH)))

                        color = (0, 255, 0)
                        org_point = (int(x1 + 5), int(y1 + abs(y2-y1)/2))                          

                        class_id = classes[i]
                        name = _CLASSES[class_id]
                        class_name = name.upper() 
                        if class_name == 'WORKER':
                            color = (255, 0, 0)
                            org_point = (int(x1), int(y1 - 10))
                            
                            worker_width = abs(x2 - x1)
                            distance = calculate_distance(focal_length, worker_width)
                            if distance != 0:
                                name = f'~{round(distance, 2)} cm'
                                
                                current_id = 0
                                worker = detection_data.get_worker(current_id)
                                if worker != None:
                                    fences = detection_data.get_fences(current_frame)
                                    is_alert = worker.is_distance_decreasing(current_frame, fences)
                                    if is_alert:
                                        color = (0, 0, 255)
                                del worker

                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                        cv2.putText(frame, name, org_point, cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
                        if is_alert:
                            cv2.putText(frame, alert_message, (int(x1 + 5), int(y1 + abs(y2-y1)/2)), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

                out.write(frame)
                ret, frame = cap.read()
            
            del detection_data
            
            cap.release()
            out.release()
            cv2.destroyAllWindows()
            
        end = time.perf_counter()
        print(f'\n### TENSORFLOW: FINISH DETECTING VIDEOS IN {end - start:0.4f} SECONDS\n')

        return True
    except:
        print('\nTENSORFLOW: Error occured during predicting videos:\n', traceback.format_exc())
        return False
