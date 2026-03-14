#!/usr/bin/env python3
import sys
import numpy as np
from keras.layers import Dense, Reshape
from keras.layers import BatchNormalization
from keras.layers import LeakyReLU
from keras.utils import plot_model
from keras.models import Model, Sequential
from keras.optimizers import Adam

class Generator:
    def __init__(self, width = 28, height = 28, channels = 1, latent_size = 100):
        self.WIDTH = width
        self.HEIGHT = height
        self.CHANNELS = channels
        self.OPTIMIZER = Adam(learning_rate = 0.0002)

        self.LATENT_SPACE_SIZE = latent_size
        self.latent_space = np.random.normal(0, 1, (self.LATENT_SPACE_SIZE,))

        self.Generator = self.model()
        self.Generator.compile(loss = "binary_crossentropy", optimizer = self.OPTIMIZER)

        self.Generator.summary()
    
    def model(self, block_starting_size = 128, num_blocks = 4):
        model = Sequential()
        block_size = block_starting_size
        model.add(Dense(block_size, input_shape = (self.LATENT_SPACE_SIZE,)))
        model.add(LeakyReLU(negative_slope = 0.2))
        model.add(BatchNormalization(momentum = 0.8))

        for i in range(num_blocks - 1):
            block_size = block_size * 2
            model.add(Dense(block_size))
            model.add(LeakyReLU(negative_slope = 0.2))
            model.add(BatchNormalization(momentum = 0.8))
        
        model.add(Dense(self.WIDTH * self.HEIGHT * self.CHANNELS, activation = 'tanh'))
        model.add(Reshape((self.WIDTH, self.HEIGHT, self.CHANNELS)))
        return model
    
    def summary(self):
        return self.Generator.summary()
    
    def save_model(self):
        plot_model(self.Generator, to_file = "generator.png", show_shapes = True)