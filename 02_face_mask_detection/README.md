# Face Mask Detection using CNN

Train a TensorFlow CNN to classify cropped face images as `with_mask` or `without_mask`.

## Dataset structure

Provide a labelled image dataset in this structure:

```text
data/
├── train/
│   ├── with_mask/
│   └── without_mask/
└── validation/
    ├── with_mask/
    └── without_mask/
```

Use images you are permitted to use. The script does not download third-party datasets automatically.

## Train

```bash
pip install -r requirements.txt
python train.py --data data --epochs 10
```

The trained model is saved to `outputs/face_mask_cnn.keras`.

## Predict one image

```bash
python predict.py --image path/to/face.jpg
```

This project classifies an image/crop. It does not perform face localization or webcam detection; provide a cropped face image for best results.
