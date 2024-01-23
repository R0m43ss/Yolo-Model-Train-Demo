# IMPORTS
import os
import traceback
import cv2
from xmlrpc.client import Boolean
from ultralytics import YOLO
from modules.distance import find_distance, find_focal_length


# GLOBALS
VIDEOS_DIR = os.path.join('.', 'data', 'data_predict', 'samples')


# FUNCTIONS
def predict_videos(train_result_folder = 'train') -> Boolean:  
    print('\n### START DETECTING VIDEOS\n')
    try:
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

            ret, frame = cap.read()
            H, W, _ = frame.shape
            out = cv2.VideoWriter(video_path_out, cv2.VideoWriter_fourcc(*'MP4V'), int(cap.get(cv2.CAP_PROP_FPS)), (W, H))

            model_path = os.path.join('.', 'runs', 'detect', train_result_folder, 'weights', 'last.pt')
            model = YOLO(model_path)

            focal_length = find_focal_length(model)

            threshold = 0.5
            while ret:
                results = model(frame)[0]
                for result in results.boxes.data.tolist():
                    x1, y1, x2, y2, score, class_id = result

                    if score > threshold:
                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 4)
                        
                        name = results.names[int(class_id)].upper()
                        if results.names[int(class_id)].upper() == 'WORKER':
                            worker_width = abs(x2 - x1)
                            distance = find_distance(focal_length, worker_width)
                            if distance != 0:
                                name = f'{name}: ~{round(distance, 2)} CM'

                        cv2.putText(frame, name, (int(x1), int(y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 3, cv2.LINE_AA)

                out.write(frame)
                ret, frame = cap.read()

            cap.release()
            out.release()
            cv2.destroyAllWindows()
            
        print('\n### FINISH DETECTING VIDEOS\n')
        return True
    except:
        print('\nError occured during predicting videos:\n', traceback.format_exc())
        return False
