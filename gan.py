#!/usr/bin/env python3
import sys
import numpy as np
from keras.layers import LeakyReLU
from keras.models import Sequential
from keras.optimizers import Adam
from keras.utils import plot_model
from generator import Generator
from discriminator import Discriminator

class GAN:
    def __init__(self, discriminator, generator):
        self.OPTIMIZER = Adam(learning_rate = 0.0002)
        self.Generator = generator
        
        self.Discriminator = discriminator
        self.GAN_model = self.model()
        self.GAN_model.compile(loss = "binary_crossentropy", optimizer = self.OPTIMIZER)

        self.GAN_model.summary()

    def model(self):
        model = Sequential()
        model.add(self.Generator.Generator)   
        model.add(self.Discriminator.Discriminator)
        return model
    
    def summary(self):
        return self.GAN_model.summary()

    def save_model(self):
        plot_model(self.GAN_model, to_file = "GAN_model.png", show_shapes = True)
    
    def save_weights(self):
        self.Generator.Generator.save_weights("generator_weights.weights.h5")
        self.Discriminator.Discriminator.save_weights("discriminator_weights.weights.h5")
        self.GAN_model.save_weights("GAN_model_weights.weights.h5")
        return