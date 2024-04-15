""" IMPORTS """
import traceback
import configparser
import tensorflow as tf
from absl import logging
from ultralytics import YOLO
from xmlrpc.client import Boolean
from tflite_model_maker import object_detector

assert tf.__version__.startswith('2')
tf.get_logger().setLevel('ERROR')
logging.set_verbosity(logging.ERROR)


""" FUNCTIONS """
def yolo_train_model(epochs_count = 100) -> Boolean:
    print('\n### YOLO: START TRAINING MODEL\n')
    try:
        config = configparser.ConfigParser()
        config.read('train_config.ini')  
        
        data = config["YOLO"]["ConfigFile"]
        epochs = int(config["DEFAULT"]["Epochs"])
        
        model = YOLO('yolov8n.yaml')
        model.train(data=data, epochs=epochs)
        
        print('\n### YOLO: FINISH TRAINING MODEL\n')
        return True
    except:
        print('\n###YOLO: Error occured during training model:\n', traceback.format_exc())
        return False        
    
def tf_train_model() -> Boolean:
    print('\n### START TRAINING TENSORFLOW MODEL\n')
    try:
        config = configparser.ConfigParser()
        config.read('train_config.ini')          

        spec = config["TF"]["Spec"]
        path = config["TF"]["DataFilePath"]
        train_data, validation_data, test_data = object_detector.DataLoader.from_csv(path)

        batch_size = int(config["TF"]["BatchSize"])
        epochs = int(config["DEFAULT"]["Epochs"])
        model = object_detector.create(train_data, model_spec=spec, epochs=epochs, batch_size=batch_size, train_whole_model=True, validation_data=validation_data)
        model.evaluate(test_data)
        model.export(export_dir='./data/tf_data/tensorflow')
        
        print('\n### FINISH TRAINING TENSORFLOW MODEL\n')
        return True
    except:
        print('\nError occured during training TensorFlow model:\n', traceback.format_exc())
        return False
