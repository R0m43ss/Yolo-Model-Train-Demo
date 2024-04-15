""" IMPORTS """
from xmlrpc.client import Boolean
import numpy as np
from models.distance_per_frame import DistancePerFrame


""" CLASS """
class Worker(object): 
    __id = 0
    __coords = np.array([])
    __distances = np.array([])
    __distance_lists = [np.array([]), np.array([])]
    __behind_fence_count = 0

    def __init__(self, id, coord, frame, distance, index = 0):
        self.__id = id       
        self.__coords = np.array([coord])
        self.__distances = np.array([DistancePerFrame(distance, frame)])        

        self.__distance_lists[0] = np.zeros(0)
        self.__distance_lists[1] = np.zeros(0)
        
        if 0 <= index <= 1:
            self.__distance_lists[index] = np.array([distance])
    
    def check_by_id(self, id) -> Boolean:
        return self.__id == id

    def add_distance_value(self, frame, distance, index = 0):
        self.__distances = np.append(self.__distances, DistancePerFrame(distance, frame))        

        if 0 <= index <= 1:
            self.__distance_lists[index] = np.append(self.__distance_lists[index], distance)

    def add_coord_value(self, coord):
        self.__coords = np.append(self.__coords, coord)

    def is_distance_decreasing(self, frame, fences) -> Boolean:
        distances_count = round(len(self.__distances) / 2)  
        if self.__behind_fence_count >= distances_count:
            return False

        if len(fences) > 0:
            coords = list(filter(lambda coord: coord.Frame == frame, self.__coords))
            if len(coords) > 0:
                coord = coords[0]
                for fence in fences:
                    if (fence.X1 < coord.X1 < fence.X2 or fence.X1 < coord.X2 < fence.X2) and (fence.Y1 < coord.Y2 < fence.Y2):
                        self.__behind_fence_count += 1
                        return False

        avg_first = 0        
        avg_last = 0

        if len(self.__distance_lists[0]) > 0:
            avg_first = np.average(self.__distance_lists[0])
            
        if len(self.__distance_lists[1]) > 0:
            avg_last = np.average(self.__distance_lists[1])   
            
        if avg_first == 0 and avg_last == 0:
            return False
        if avg_first == 0 and avg_last > 0:
            return self.__decreasing(self.__distance_lists[1], 1)
        if avg_last == 0 and avg_first > 0:
            return self.__decreasing(self.__distance_lists[0], 0)
                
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
