# IMPORTS
from xmlrpc.client import Boolean
import numpy as np


# CLASS
class Worker(object): 
    __id = 0
    __distances = np.array([])
    __distances_per_video = [np.array([]), np.array([])]

    def __init__(self, id, distances, index = 0):
        self.__id = id        
        self.__distances = distances     
        if 0 <= index <= 1:
            self.__distances_per_video[index] = distances
    
    def check_by_id(self, id) -> Boolean:
        return self.__id == id

    def add_distance_value(self, distance, index = 0):
        self.__distances = np.append(self.__distances, distance)
        if 0 <= index <= 1:
            self.__distances_per_video[index] = np.append(self.__distances_per_video[index], distance)

    def is_enough_data(self, count) -> Boolean:
        return len(self.__distances) >= count

    def is_distance_decreasing(self) -> Boolean:
        avg_first = 0        
        avg_last = 0

        length_first = len(self.__distances_per_video[0])
        length_last = len(self.__distances_per_video[1])

        if len(self.__distances_per_video[0]) > 0:
            avg_first = np.average(self.__distances_per_video[0])
            
        if len(self.__distances_per_video[1]) > 0:
            avg_last = np.average(self.__distances_per_video[1])   
            
        if avg_first == 0 and avg_last == 0:
            return False
        if avg_first == 0 and avg_last > 0:
            return self.__decreasing(self.__distances_per_video[1], 1)
        if avg_last == 0 and avg_first > 0:
            return self.__decreasing(self.__distances_per_video[0], 0)
                
        return avg_first > avg_last

    def __decreasing(self, distances, index, depth = 1):
        if depth > 2:
            return index == 1

        splitted = np.array_split(distances, 2)
        avg_first = np.average(splitted[0])
        avg_last = np.average(splitted[1])     
        
        if avg_first == 0 and avg_last == 0:
            return False
        if avg_first == 0 and avg_last > 0:
            return self.__decreasing(splitted[1], 1, depth = depth + 1)
        if avg_last == 0 and avg_first > 0:
            return self.__decreasing(splitted[0], 0, depth = depth + 1)

        return avg_first > avg_last
