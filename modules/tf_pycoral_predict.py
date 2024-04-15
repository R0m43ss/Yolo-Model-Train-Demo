""" IMPORTS """
import os
import cv2
import time
import traceback
from xmlrpc.client import Boolean
from pycoral.adapters.common import input_size
from pycoral.adapters.detect import get_objects
from pycoral.utils.edgetpu import make_interpreter
from pycoral.utils.edgetpu import run_inference
from modules.distance import calculate_distance, calculate_focal_length, pycoral_get_ref_image_width
from models.detection.detection_data import DetectionData


""" GLOBALS """
_CLASSES = [ 'fence', 'machine', 'worker' ]


""" FUNCTIONS """
def pycoral_predict(config, model_name = 'model.tflite') -> Boolean:
    print('\n### PYCORAL: START DETECTING VIDEOS\n')
    try:
        model_path = os.path.join('.', 'data', 'tf_data', 'tensorflow', model_name)
        interpreter = make_interpreter(model_path)
        interpreter.allocate_tensors()
        inference_size = input_size(interpreter)        

        ref_image_width = pycoral_get_ref_image_width(interpreter, inference_size)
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
            video_path_out = f'{video_path}_{model_name}_pycoral_out.mp4'

            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print(f'cannot open file "{video_path}"')
                continue           
            
            detection_data = DetectionData()
            detection_data.pycoral_load(interpreter, inference_size, video_path, focal_length, threshold)

            ret, frame = cap.read()
            imW, imH, _ = frame.shape
            scale_x, scale_y = imW / inference_size[0], imH / inference_size[1]
            out = cv2.VideoWriter(video_path_out, cv2.VideoWriter_fourcc(*'MP4V'), int(cap.get(cv2.CAP_PROP_FPS)), (imW, imH))

            current_frame = 0
            is_alert = False
            while ret:
                current_frame += 1                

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

                        color = (0, 255, 0)
                        org_point = (int(x1 + 5), int(y1 + abs(y2-y1)/2))                          

                        class_id = obj.id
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
        print(f'\n### PYCORAL: FINISH DETECTING VIDEOS IN {end - start:0.4f} SECONDS\n')

        return True
    except:
        print('\nPYCORAL: Error occured during predicting videos:\n', traceback.format_exc())
        return False

