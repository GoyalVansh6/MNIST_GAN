#!/usr/bin/env python3
from trainer import Trainer
import tensorflow as tf

GPU = len(tf.config.list_physical_devices('GPU')) > 0

HEIGHT = 28
WIDTH = 28
CHANNELS = 1
LATENT_SPACE_SIZE = 100
EPOCHS = 50001
BATCH = 32
CHECKPOINT = 500
MODEL_TYPE = 3

if GPU:
    print("GPU is available, training on GPU")
else:
    print("WARNING: GPU not available, training on CPU")

trainer = Trainer(height = HEIGHT, width = WIDTH, channels = CHANNELS, latent_size = LATENT_SPACE_SIZE, epochs = EPOCHS, batch = BATCH, checkpoint = CHECKPOINT, model_type = MODEL_TYPE)
trainer.train()