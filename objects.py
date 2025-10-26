import numpy as np
import math 
import time 
import pygame

class Transmitter:
    def __init__(self, pos, freq=40000, v=343.0, phase=0, diameter=0.01):
        self.pos = pos
        self.f = freq
        self.c = v
        self.omega = 2*np.pi*self.f
        self.k = self.omega/self.c
        self.phase = phase
        self.D = diameter

class Person:
    def __init__(self, pos):
        self.pos = pos