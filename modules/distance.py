# IMPORTS
import os
import traceback
from ultralytics.utils import cv2


# GLOBALS
KNOWN_DISTANCE = 160
KNOWN_WIDTH = 50


# FUNCTIONS
def find_ref_image_width(model): 
    ref_width = 0
    
    try:
        ref_image_path = os.path.join('.', 'data', 'data_measure', 'Reference_image.jpg')
        ref_image = cv2.imread(ref_image_path) 
    
        results = model(ref_image)[0]
        threshold = 0.5
        for result in results.boxes.data.tolist():
            x1, y1, x2, y2, score, class_id = result    
            
            if score > threshold:                        
                if results.names[int(class_id)].upper() == 'WORKER':
                    ref_width = abs(x2 - x1)  
                    return ref_width
    except:
        print('\nError occured during finding focal length:\n', traceback.format_exc())

    return ref_width 

def find_focal_length(model): 
    width_in_ref_image = find_ref_image_width(model)
    focal_length = (width_in_ref_image * KNOWN_DISTANCE) / KNOWN_WIDTH 
    return focal_length 
  
def find_distance(focal_Length, width_in_frame): 
    distance = (KNOWN_WIDTH * focal_Length)/width_in_frame   
    return distance 
