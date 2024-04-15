""" IMPORTS """
import importlib.util
import configparser
import traceback
import cv2
from pycoral.adapters.detect import get_objects
from pycoral.utils.edgetpu import run_inference
from modules.tf_utils import preprocess_frame, detect_objects


""" GLOBALS """
KNOWN_DISTANCE = 160
KNOWN_WIDTH = 50
_CLASSES = [ 'fence', 'machine', 'worker' ]

""" FUNCTIONS """
def find_ref_image_width(model): 
    ref_width = 0
    
    try:
        config = configparser.ConfigParser()
        config.read('detect_config.ini')
        
        ref_image_path = config["DEFAULT"]["RefImagePath"]
        threshold = float(config["DEFAULT"]["Threshold"])     

        ref_image = cv2.imread(ref_image_path) 
    
        results = model(ref_image)[0]
        for result in results.boxes.data.tolist():
            x1, y1, x2, y2, score, class_id = result    
            
            if score > threshold:                        
                if results.names[int(class_id)].upper() == 'WORKER':
                    ref_width = abs(x2 - x1)  
                    return ref_width
    except:
        print('\nError occured during finding focal length:\n', traceback.format_exc())

    return ref_width 

def tf_get_ref_image_width(interpreter, input_size, floating_model, input_details, output_details):
    image_width = 0 

    try:      
        config = configparser.ConfigParser()
        config.read('detect_config.ini')
        
        ref_image_path = config["DEFAULT"]["RefImagePath"]
        threshold = float(config["DEFAULT"]["Threshold"])     

        ref_image = cv2.imread(ref_image_path)
        _, imW, _ = ref_image.shape

        input_data = preprocess_frame(ref_image, floating_model, input_size)
        boxes, classes, scores = detect_objects(interpreter, input_details, output_details, input_data)
        
        for i in range(len(scores)):
            if scores[i] > threshold:
                x1 = int(max(1,(boxes[i][1] * imW)))
                x2 = int(min(imW,(boxes[i][3] * imW)))                      

                class_id = classes[i]
                if _CLASSES[class_id].upper() == 'WORKER':
                    image_width = abs(x2 - x1)
                    return image_width
    except:
        print('\nError occured during calculating reference image width:\n', traceback.format_exc())

    return image_width

def pycoral_get_ref_image_width(interpreter, inference_size):
    image_width = 0 

    try:      
        config = configparser.ConfigParser()
        config.read('detect_config.ini')
        
        ref_image_path = config["DEFAULT"]["RefImagePath"]
        threshold = float(config["DEFAULT"]["Threshold"])     

        ref_image = cv2.imread(ref_image_path)
        height, width, _ = ref_image.shape
        scale_x, scale_y = width / inference_size[0], height / inference_size[1]

        cv2_im = ref_image.copy()
        cv2_im_rgb = cv2.cvtColor(cv2_im, cv2.COLOR_BGR2RGB)
        cv2_im_rgb = cv2.resize(cv2_im_rgb, inference_size)
        run_inference(interpreter, cv2_im_rgb.tobytes())
        objs = get_objects(interpreter, threshold)[:3]
        
        for obj in objs:
            if obj.score > threshold:
                bbox = obj.bbox.scale(scale_x, scale_y)
                x1, x2 = int(bbox.xmin), int(bbox.xmax)

                class_id = obj.id
                if _CLASSES[class_id].upper() == 'WORKER':
                    image_width = abs(x2 - x1)
                    return image_width
    except:
        print('\nError occured during calculating reference image width:\n', traceback.format_exc())
        
    return image_width

def find_focal_length(model): 
    width_in_ref_image = find_ref_image_width(model)
    focal_length = (width_in_ref_image * KNOWN_DISTANCE) / KNOWN_WIDTH 
    return focal_length 
  
def find_distance(focal_Length, width_in_frame): 
    distance = (KNOWN_WIDTH * focal_Length)/width_in_frame   
    return distance 
