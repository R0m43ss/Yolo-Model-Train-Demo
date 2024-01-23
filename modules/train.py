# IMPORTS
import os
import traceback
from xmlrpc.client import Boolean
from ultralytics import YOLO


# GLOBALS
MODEL = YOLO('yolov8n.yaml')
CONFIG_PATH = 'config.yaml'
MODELS_DIR = os.path.join('.', 'runs', 'detect')


# FUNCTIONS
def train_model(epochs_count = 100, train_result_folder = 'train') -> Boolean:
    print('\n### START TRAINING MODEL\n')
    try:
        models = os.listdir(MODELS_DIR)    
        for model in models:
            if train_result_folder in model:
                print('\n### FINISH TRAINING MODEL\n')
                return True

        MODEL.train(data=CONFIG_PATH, epochs=epochs_count)
        
        print('\n### FINISH TRAINING MODEL\n')
        return True
    except:
        print('\nError occured during training model:\n', traceback.format_exc())
        return False        
