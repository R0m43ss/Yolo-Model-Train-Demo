# IMPORTS
import sys
import traceback
import configparser
from modules.predict import predict_videos
from modules.train import yolo_train_model, tf_train_model


# GLOBALS
TRAIN_RESULT_FOLDER = 'train7'


# FUNCTIONS
def main() -> int:    
    try:
        config = configparser.ConfigParser()
        config.read('train_config.ini') 

        model = config["DEFAULT"]["Model"].upper()        
        if model == "YOLO":
            train_result = yolo_train_model(1000)  
        elif model == "TENSORFLOW":
            train_result = tf_train_model()  
        else:
            print('Train model is not set properly');

        detect = config["DEFAULT"]["RunDetectAfterTraining"]
        if detect & train_result:
            predict_videos(TRAIN_RESULT_FOLDER)
    except:
        print('\nError occured:\n', traceback.format_exc())

    return 0


# CODE
if __name__ == '__main__':
    sys.exit(main())
