""" IMPORTS """
import cv2
import numpy as np


""" GLOBALS """
_INPUT_MEAN = 127.5
_INPUT_STD = 127.5


""" FUNCTIONS """
def preprocess_frame(frame, floating_model, input_size):
    frame1 = frame.copy()
    frame_rgb = cv2.cvtColor(frame1, cv2.COLOR_BGR2RGB)
    frame_resized = cv2.resize(frame_rgb, input_size)
    
    input_data = np.expand_dims(frame_resized, axis=0)
    if floating_model:
        input_data = (np.float32(input_data) - _INPUT_MEAN) / _INPUT_STD    

    return input_data


def detect_objects(interpreter, input_details, output_details, input_data):
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()    

    boxes = interpreter.get_tensor(output_details[1]['index'])[0] 
    classes = interpreter.get_tensor(output_details[3]['index'])[0] 
    scores = interpreter.get_tensor(output_details[0]['index'])[0] 
    
    return boxes, classes, scores

