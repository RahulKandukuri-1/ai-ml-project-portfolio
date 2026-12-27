# AI/ML GitHub Portfolio

A collection of five independent, runnable Python projects:

1. Movie Recommendation System
2. Face Mask Detection (CNN)
3. GAN for MNIST Digit Generation
4. RNN / LSTM / GRU Sequence Forecasting
5. VGG16 Transfer Learning (CIFAR-10)

## Important notes

- Each project has its own `README.md`, `requirements.txt`, and runnable scripts.
- Datasets and trained model weights are **not bundled**. This keeps the repository lightweight and avoids redistributing datasets or large binary files.
- The MovieLens, MNIST and CIFAR-10 projects download their datasets when run. Face Mask Detection requires you to provide a labelled image dataset in the documented folder structure.
- These are runnable starter implementations, not claims of pre-trained, production-grade models. Run the training scripts to create your own weights and outputs.

## Recommended environment

- Python 3.10 or 3.11
- Windows 11, macOS, or Linux
- A GPU is optional. CPU training is possible but may be slower.

## Quick start

Open a terminal in a project folder, create a virtual environment, install that project's dependencies, and follow its README.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

## Repository structure

```text
ai-ml-project-portfolio/
├── 01_movie_recommender/
├── 02_face_mask_detection/
├── 03_gan_mnist/
├── 04_rnn_sequence_forecasting/
├── 05_vgg16_transfer_learning/
├── tests/
├── README.md
├── TEST_REPORT.md
└── .gitignore
```

## Testing status

See [TEST_REPORT.md](TEST_REPORT.md) for exactly what has and has not been tested. In particular, deep-learning training is not reported as successful unless it has actually been run.
