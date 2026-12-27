# Test report for this package build

Test date: 2026-12-27

Runtime: Python 3.13.5. TensorFlow was not present; a pip dry-run could not find package versions because the runtime cannot reach the package index.

## Checks completed in the packaging environment

- Python syntax compilation: **PASS** (all Python scripts and test files compiled).
- Movie recommender: **PASS on synthetic test data** for content-based, collaborative, and hybrid modes; fuzzy title matching and unknown-title error handling were tested.
- MovieLens live dataset download: **NOT VERIFIED** because this environment could not resolve external hosts (no outbound network access).
- TensorFlow projects (Face Mask CNN, GAN-MNIST, RNN/LSTM/GRU, VGG16): **NOT TRAINED HERE** because TensorFlow is not installed in the packaging environment and package installation is blocked by the environment's network restriction.
- Face-mask training also requires a real labelled image dataset from the user; that dataset is not included.
- VGG16 data pipeline was revised to resize images in batches rather than allocating a fully resized CIFAR-10 copy in RAM.

## Important distinction

A syntax pass is not the same as a successful model-training run. The recommender was exercised end-to-end on a synthetic dataset. The TensorFlow scripts still require dependency installation and real training runs on a machine with TensorFlow and the required data available.

## Re-test on Windows

Use a clean virtual environment in each project folder. See each project's README for commands. For Windows CPU training, install TensorFlow natively. For NVIDIA GPU training with modern TensorFlow, use WSL2; see the root README and the official TensorFlow installation documentation.
