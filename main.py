""" IMPORTS """
import sys
import traceback
import configparser
from modules.predict import predict_videos
from modules.train import yolo_train_model, tf_train_model
from modules.tf_predict import tf_predict


""" FUNCTIONS """
def main() -> int:    
    try:
        config = configparser.ConfigParser()
        config.read('train_config.ini') 

        train_result = False
        train = config["DEFAULT"]["RunTrain"]
        if train == 'True':
            model = config["DEFAULT"]["Model"].upper()        
            if model == "YOLO":
                train_result = yolo_train_model(1000)  
            elif model == "TENSORFLOW":
                train_result = tf_train_model()  
            else:
                print('Train model is not set properly');
        else:
            train_result = True

        detect = config["DEFAULT"]["RunDetectAfterTraining"]
        if detect == 'True' & train_result:
            config2 = configparser.ConfigParser()
            config2.read('detect_config.ini') 
            model = config["DETECT"]["Model"].upper()   
            if model == "YOLO":
                predict_videos(config2["DETECT"]["YoloTrainModel"])
            elif model == "TENSORFLOW":
                tf_predict(config2["DETECT"]["TfTrainModel"])  
            else:
                print('Detect model is not set properly');
    except:
        print('\nError occured:\n', traceback.format_exc())

    return 0


# CODE
if __name__ == '__main__':
    sys.exit(main())
