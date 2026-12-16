# MNIST ANN Digit Predictor

A simple Streamlit application that predicts a handwritten digit from an uploaded PNG or JPEG image using a trained TensorFlow ANN. The app shows the **top three predictions** and their percentages.

## Features

- Upload a handwritten digit image (`PNG`, `JPG`, or `JPEG`)
- Preview the uploaded image
- Resize the image to the model's required `28 x 28` input
- Convert image pixels to the `0-1` range
- Display the top three digit classes (`0-9`) with confidence percentages
- Simple, compact, responsive Streamlit interface

## Model and Dataset

The project uses the MNIST handwritten digit dataset and an artificial neural network (ANN). The training notebook contains:

- MNIST data loading and preprocessing
- ANN training and validation
- Training/validation metric plots
- Test evaluation
- Confusion matrix
- Exported model saved as `ANN_MNIST.keras`

The recorded test result in the notebook is **97.53% test accuracy**.

The ANN architecture in the notebook is:

```text
Input: 784 values (28 x 28 pixels)
Dense: 128 neurons, ReLU
Dense: 64 neurons, ReLU
Output: 10 neurons, Softmax
```

The model was trained for 10 epochs with Adam and sparse categorical cross-entropy.

## How Prediction Works

1. The uploaded image is opened and converted to grayscale.
2. It is resized to `28 x 28` pixels.
3. Pixel values are scaled from `0-255` to `0-1`.
4. The app checks whether the image is generally light or dark. If the average brightness is above 0.5, it inverts the image so it resembles MNIST's white digit on a black background.
5. The `28 x 28` image is flattened to 784 values.
6. The model returns probabilities for digits `0-9`.
7. Streamlit displays the three highest probabilities.

> Image centering and background style affect results. For the best result, use a clear, centered digit with little empty space and, ideally, a dark background with a light digit.

## Project Structure

```text
MNIST-ANN/
|-- app.py                         # Streamlit application
|-- ANN_MNIST.keras                # Trained TensorFlow model
|-- MNIST_ANN_Classification.ipynb # Training, evaluation and model export
|-- requirements.txt               # Python dependencies
|-- .gitignore                     # Git ignored files and folders
`-- README.md                      # Project documentation
```

## Requirements

- Python 3.9 or newer
- pip
- Internet access may be needed for dependency installation
- A supported TensorFlow environment

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/malik-tanveer/MNIST-ANN.git
cd mnist-ann-Task
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS/Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start the app

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`).

## Dependencies

The project uses:

- `streamlit` for the web interface
- `tensorflow` for loading and running the ANN
- `pillow` for image processing
- `numpy` for array and probability operations
- `pandas` (included in the requirements for the project environment)

## GitHub Upload

Before uploading this project:

1. Activate your virtual environment and run `pip install -r requirements.txt`.
2. Confirm that [app.py](app.py), [requirements.txt](requirements.txt), [ANN_MNIST.keras](ANN_MNIST.keras), [MNIST_ANN_Classification.ipynb](MNIST_ANN_Classification.ipynb), and [README.md](README.md) are included.
3. Confirm that `.venv/`, Python cache files, environment files, Jupyter checkpoints, IDE settings, logs, and secrets are excluded by `.gitignore`.
4. Review files with `git status` before committing.

Example:

```bash
git add .
git commit -m "Add MNIST ANN predictor"
git push origin main
```

Use the default branch name configured in your repository if it is not `main`.

## Notes and Limitations

- Results are predictions, not guaranteed classifications.
- Confidence values are model softmax probabilities.
- Upload quality, digit position, stroke thickness, and image colors can affect prediction accuracy.
- TensorFlow installation and startup can require substantial disk space and memory.

## License

No license has been specified in this repository. Add a license file if you intend to permit reuse or distribution.
