#!/usr/bin/env python3
from gan import GAN
from generator import Generator
from discriminator import Discriminator
from keras.datasets import mnist
from random import randint
import numpy as np
import matplotlib.pyplot as plt

class Trainer:
    def __init__(self, width = 28, height = 28, channels = 1, latent_size = 100, epochs = 5000, batch = 32, checkpoint = 50, model_type = -1):
        self.WIDTH = width
        self.HEIGHT = height
        self.CHANNELS = channels
        self.EPOCHS = epochs
        self.BATCH = batch
        self.CHECKPOINT = checkpoint
        self.MODEL_TYPE = model_type
        self.LATENT_SPACE_SIZE = latent_size

        self.GENERATOR = Generator(height = self.HEIGHT, width = self.WIDTH, channels = self.CHANNELS, latent_size = self.LATENT_SPACE_SIZE)
        self.DISCRIMINATOR = Discriminator(height = self.HEIGHT, width = self.WIDTH, channels = self.CHANNELS)
        self.GAN = GAN(generator = self.GENERATOR, discriminator = self.DISCRIMINATOR)

        self.load_MNIST()

    def load_MNIST(self):
        model_type = self.MODEL_TYPE
        allowed_types = [-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        if model_type not in allowed_types:
            print("ERROR: Only integer values from -1 to 9 are allowed for model_type")
        
        (self.X_train, self.Y_train), (_, _) = mnist.load_data()

        if model_type != -1:
            self.X_train = self.X_train[np.where(self.Y_train == int(model_type))]
        
        self.X_train = (np.float32(self.X_train) - 127.5) / 127.5
        self.X_train = np.expand_dims(self.X_train, axis = 3)

        return

    def train(self):
        for e in range(self.EPOCHS):
            count_real_images = int(self.BATCH / 2)
            starting_index = randint(0, (len(self.X_train) - count_real_images))
            real_images_raw = self.X_train[starting_index: starting_index + count_real_images]
            x_real_images = real_images_raw.reshape(count_real_images, self.WIDTH, self.HEIGHT, self.CHANNELS)
            y_real_labels = np.ones([count_real_images, 1])

            latent_space_samples = self.sample_latent_space(count_real_images)
            x_generated_images = self.GENERATOR.Generator.predict(latent_space_samples)
            y_generated_labels = np.zeros([self.BATCH - count_real_images, 1])

            x_batch = np.concatenate([x_real_images, x_generated_images])
            y_batch = np.concatenate([y_real_labels, y_generated_labels])

            self.DISCRIMINATOR.Discriminator.trainable = True
            discriminator_loss = self.DISCRIMINATOR.Discriminator.train_on_batch(x_batch, y_batch)[0]

            x_latent_space_samples = self.sample_latent_space(self.BATCH)
            y_generated_labels = np.ones([self.BATCH, 1])
            
            self.DISCRIMINATOR.Discriminator.trainable = False
            generator_loss = self.GAN.GAN_model.train_on_batch(x_latent_space_samples, y_generated_labels)

            print('EPOCH: ' + str(int(e)) + ', [Discriminator :: Loss: ' + str(discriminator_loss) + '], [Generator :: Loss: ' + str(generator_loss) + ']')
            if e % self.CHECKPOINT == 0:
                self.plot_checkpoint(e)
        
        self.GAN.save_weights()
        return
    
    def sample_latent_space(self, instances):
        return np.random.normal(0, 1, (instances, self.LATENT_SPACE_SIZE))
    
    def plot_checkpoint(self, e):
        filename = "./images/sample_" + str(e) + ".png"
        noise = self.sample_latent_space(16)
        images = self.GENERATOR.Generator.predict(noise)

        plt.figure(figsize = (10, 10))
        for i in range(images.shape[0]):
            plt.subplot(4, 4, i + 1)
            image = images[i, :, :, :]
            image = np.reshape(image, [self.HEIGHT, self.WIDTH])
            plt.imshow(image, cmap = 'gray')
            plt.axis('off')
        plt.tight_layout()
        plt.savefig(filename)
        plt.close('all')
        return