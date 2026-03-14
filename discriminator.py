#!/usr/bin/env python3
import sys
import numpy as np
from keras.layers import Input, Dense, Reshape, Flatten, Dropout
from keras.layers import LeakyReLU
from keras.models import Sequential, Model
from keras.optimizers import Adam
from keras.utils import plot_model

class Discriminator:
    def __init__(self, width = 28, height = 28, channels = 1, latent_size = 100):
        self.CAPACITY = width * height * channels
        self.SHAPE = (width, height, channels)
        self.OPTIMIZER = Adam(learning_rate = 0.0002)
        self.Discriminator = self.model()
        self.Discriminator.compile(loss = "binary_crossentropy", optimizer = self.OPTIMIZER, metrics = ["accuracy"])
        self.Discriminator.summary()

    def model(self):
        model = Sequential()
        model.add(Flatten(input_shape = self.SHAPE))
        model.add(Dense(self.CAPACITY))
        model.add(LeakyReLU(negative_slope = 0.2))
        model.add(Dense(int(self.CAPACITY / 2)))
        model.add(LeakyReLU(negative_slope = 0.2))
        model.add(Dense(1, activation = "sigmoid"))
        return model
    
    def summary(self):
        self.Discriminator.summary()
    
    def save_model(self):
        plot_model(self.Discriminator, to_file = "discriminator.png", show_shapes = True)
