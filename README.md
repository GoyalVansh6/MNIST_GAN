# MNIST GAN — Generative Adversarial Network

A fully connected GAN built with Keras/TensorFlow that learns to generate handwritten digit images by training on the [MNIST dataset](http://yann.lecun.com/exdb/mnist/).

## How It Works

A GAN consists of two neural networks competing against each other:

- **Generator** — Takes random noise (latent vector of size 100) and learns to produce realistic 28×28 grayscale images
- **Discriminator** — Takes an image and learns to distinguish real MNIST images from generator fakes

They are trained alternately: the discriminator improves at detecting fakes, which forces the generator to produce increasingly realistic images.

<img src="images/GAN_structure.png" width="1000">

## Architecture

### Generator
Input: 100-d noise vector → Dense blocks (128 → 256 → 512 → 1024) with LeakyReLU + BatchNorm → Output: 28×28×1 image (tanh)

<img src="images/generator.png" width="300">

### Discriminator
Input: 28×28×1 image → Flatten → Dense layers (784 → 392) with LeakyReLU → Output: sigmoid (real/fake probability)

<img src="images/discriminator.png" width="300">

### Combined GAN Model

<img src="images/GAN_model.png" width="300" >

## Training Results

### Single Digit (MODEL_TYPE = 3)

A more constrained space for the GAN to learn over results in **faster convergence**. When the model only needs to learn the distribution of a single digit, it can focus all its capacity on capturing the variations within that class.

|                      Epoch 0                      |                     Epoch 5,000                      |                     Epoch 26,000                      |                     Epoch 50,000                      |
| :-----------------------------------------------: | :--------------------------------------------------: | :---------------------------------------------------: | :---------------------------------------------------: |
| <img src="single_digit/sample_0.png" width="150"> | <img src="single_digit/sample_5000.png" width="150"> | <img src="single_digit/sample_26000.png" width="150"> | <img src="single_digit/sample_50000.png" width="150"> |
|                   Random noise                    |                   Emerging shapes                    |                     Clear digits                      |                    Refined output                     |

### Multi Digit (MODEL_TYPE = -1)

The full digits dataset is more challenging due to the inherent diversity of digit shapes and the fact that some digits look visually similar (e.g., 3/8, 1/7, 5/6). The model needs to train **longer** and potentially with **more examples** to learn an appropriate representation of the entire training data distribution.

|                       Epoch 0                        |                       Epoch 5,000                       |                       Epoch 25,000                       |                       Epoch 50,000                       |
| :--------------------------------------------------: | :-----------------------------------------------------: | :------------------------------------------------------: | :------------------------------------------------------: |
| <img src="multiple_digits/sample_0.png" width="150"> | <img src="multiple_digits/sample_5000.png" width="150"> | <img src="multiple_digits/sample_25000.png" width="150"> | <img src="multiple_digits/sample_50000.png" width="150"> |
|                     Random noise                     |                      Noisy shapes                       |                     Emerging digits                      |                     Improving output                     |

### Key Observations

- **Constrained learning space → faster convergence**: Training on a single digit class (e.g., just "3") gives the GAN a simpler target distribution, leading to quicker and clearer results.
- **Full dataset is harder**: The complete digits dataset is more challenging because:
  - There are 10 distinct classes to learn simultaneously
  - Some digits share visual similarities (3 & 8, 1 & 7, 5 & 6), making it harder for the generator to differentiate
  - The model would need to train longer (and potentially with more examples) to learn an appropriate representation of the training data


## Setup & Usage

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the GAN

```bash
python run.py
```

Training will run for 50,001 epochs by default with checkpoint images saved every 500 epochs to `images/`.

### Hyperparameters (in `run.py`)

| Parameter           | Default | Description                                                     |
| ------------------- | ------- | --------------------------------------------------------------- |
| `HEIGHT` / `WIDTH`  | 28      | Image dimensions                                                |
| `CHANNELS`          | 1       | Grayscale                                                       |
| `LATENT_SPACE_SIZE` | 100     | Generator input noise dimension                                 |
| `EPOCHS`            | 50001   | Total training iterations                                       |
| `BATCH`             | 32      | Batch size                                                      |
| `CHECKPOINT`        | 500     | Save sample images every N epochs                               |
| `MODEL_TYPE`        | -1      | Which digit to train on (-1 = all digits, 0-9 = specific digit) |

## Dependencies

- Python 3
- TensorFlow (with CUDA for GPU training)
- Keras
- NumPy
- Matplotlib
