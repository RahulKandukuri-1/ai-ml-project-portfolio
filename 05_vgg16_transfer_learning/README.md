# VGG16 Transfer Learning on CIFAR-10

Uses ImageNet-pretrained VGG16 as a frozen feature extractor, then fine-tunes its final convolutional block.

## Run

```bash
pip install -r requirements.txt
python train.py --epochs 5
```

CIFAR-10 downloads automatically through Keras. The script resizes images to 160x160, trains a classifier head, fine-tunes the final VGG16 block, evaluates test accuracy, and saves the model and training plot.

The first run downloads ImageNet weights and CIFAR-10 data, so an internet connection is needed. Images are resized batch-by-batch to avoid holding the full enlarged dataset in RAM. For a lower-memory run, use `--batch-size 16` or `--batch-size 8`.
