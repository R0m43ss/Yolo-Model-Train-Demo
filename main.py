# IMPORTS
import sys
import traceback
from modules.predict import predict_videos
from modules.train import train_model


# GLOBALS
TRAIN_RESULT_FOLDER = 'train7'


# FUNCTIONS
def main() -> int:    
    try:
        train_result = train_model(1000, TRAIN_RESULT_FOLDER)  
        if train_result:
            predict_videos(TRAIN_RESULT_FOLDER)
    except:
        print('\nError occured:\n', traceback.format_exc())

    return 0


# CODE
if __name__ == '__main__':
    sys.exit(main())
