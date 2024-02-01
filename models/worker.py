# IMPORTS
from xmlrpc.client import Boolean
import numpy as np


# CLASS
class Worker(object): 
    __id = 0
    __distances = np.array([])
    __distances_per_video = np.array([np.array([]), np.array([])])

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
        if len(self.__distances_per_video[0]) > 0 | len(self.__distances_per_video[1]) > 0:
            avg_first = np.average(self.__distances_per_video[[0])
            avg_last = np.average(self.__distances_per_video[[1])   
            if avg_first == 0:
                return True
            if avg_last == 0:
                return False
                
            return avg_first > avg_last

        if len(self.__distances) == 0:
            return False
        
        splitted = np.array_split(self.__distances, 2)
        avg_first = np.average(splitted[0])
        avg_last = np.average(splitted[1])
        
        # min_elem = self.__distances.min()
        # max_elem = self.__distances.max()
        
        # min_index = self.__distances.argmin()
        # max_index = self.__distances.argmax()
        
        # increasing = np.all(np.diff(self.__moving_average()) > 0)
        # decreasing = self.__is_decreasing()

        return avg_first > avg_last
    
    # def __moving_average(self):
    #     n = len(self.__distances) - 1
        
    #     ret = np.cumsum(self.__distances, dtype=float)
    #     ret[n:] = ret[n:] - ret[:-n]
    #     return ret[n - 1:] / n
    
    # def __is_decreasing(self):
    #     check={}
    #     temp = []
    #     for m, n in enumerate(self.__distances):
    #         try:
    #             if self.__distances[m] < self.__distances[m + 1]:
    #                 temp.append('Increasing')
    #             else:
    #                 temp.append('Decreasing')
    #         except IndexError:
    #             pass
    #     check[temp.count('Increasing')] = False
    #     check[temp.count('Decreasing')] = True

    #     return check[max(check)]


