# GAN for MNIST

A Deep Convolutional GAN that learns to generate handwritten digit images.

## Run

```bash
pip install -r requirements.txt
python train.py --epochs 30
```

MNIST is downloaded automatically by Keras. Generated sample grids are saved in `outputs/`.
A checkpoint is saved as `outputs/generator.keras`.
