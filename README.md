# True PixelRNN for Image Completion

This project implements "True PixelRNN" architectures for image completion and inpainting tasks. It explores autoregressive modeling using Row LSTM, Diagonal BiLSTM, and Hybrid architectures to reconstruct occluded parts of images.

Developed as part of the Generative AI course (Assignment 2).

## 🚀 Key Features

*   **Authentic PixelRNN Architectures**:
    *   **Row LSTM**: Processes images sequentially row-by-row with causal masking.
    *   **Diagonal BiLSTM**: Captures multi-directional context using bidirectional LSTMs along diagonals.
    *   **Hybrid**: Combines the strengths of both Row LSTM and Diagonal BiLSTM.
*   **Custom Layers**: specialized `MaskedConv2D` for ensuring autoregressive properties (causal dependencies), alongside custom `RowLSTMLayer` and `DiagonalBiLSTMLayer`.
*   **Interactive Web App**: A Streamlit-based interface to visualize model performance on custom images.
*   **Comprehensive Evaluation**: Tracks SSIM (Structural Similarity Index), PSNR, and MAE during training and inference.

## 📂 Project Structure

```
├── true_pixel_rnn.py       # Core model definitions and custom layers
├── train_true_pixelrnn.py  # Training script for all architectures
├── app_true_pixelrnn.py    # Streamlit web application
├── data/                   # Dataset directory (see Data Setup)
├── experiments/            # Training logs, results, and comparison plots
└── saved_model/            # Saved model checkpoints
```

## 🛠️ Prerequisites

Ensure you have Python installed. The project relies on the following libraries:

*   `tensorflow`
*   `numpy`
*   `streamlit`
*   `Pillow` (PIL)
*   `matplotlib`
*   `scikit-learn`

You can install them via pip:

```bash
pip install tensorflow numpy streamlit pillow matplotlib scikit-learn
```

## 📊 Data Setup

The training script expects the following directory structure for the dataset:

```
data/
└── train/
    ├── occluded_images/  # Images with missing regions (input)
    └── original_images/  # Complete original images (ground truth)
```

Ensure your image pairs have matching filenames in both directories.

## 🧠 Training

To train the True PixelRNN models, simply run the main training script:

```bash
python train_true_pixelrnn.py
```

### What Happens During Training?
The script automatically executes a sequence of 3 experiments to train and evaluate different PixelRNN architectures:

1.  **Row LSTM PixelRNN**: Trains for 30 epochs (default).
2.  **Diagonal BiLSTM PixelRNN**: Trains for 30 epochs (default).
3.  **Hybrid PixelRNN**: Trains for 30 epochs (default).

### Training Outputs
*   **Models**: Best checkpoints (based on validation SSIM) are saved to `saved_model/`:
    *   `Experiment_TruePixelRNN_1_RowLSTM.keras`
    *   `Experiment_TruePixelRNN_2_DiagonalBiLSTM.keras`
    *   `Experiment_TruePixelRNN_3_Hybrid.keras`
*   **Results**: JSON logs and comparison plots are saved to `experiments/`.
    *   Look for `true_pixelrnn_comparison.png` for a visual performance summary.

*Note: The batch size is set to 8 by default to accommodate the high memory usage of autoregressive LSTM layers.*

## 💻 Web Application

The project includes a Streamlit app to interactively test the models on new images.

### Setup Step (Critical!) ⚠️
The web application looks for a file specifically named `pixel_rnn.keras`. You must choose which trained model you want to use and rename/copy it.

**Example (Windows Powershell):**
```powershell
# To use the Hybrid model (recommended)
copy saved_model/Experiment_TruePixelRNN_3_Hybrid.keras saved_model/pixel_rnn.keras
```

### Running the App
Once the model is ready, launch the interface:

```bash
streamlit run app_true_pixelrnn.py
```

1.  Open the local URL provided (usually `http://localhost:8501`).
2.  **Upload Input**: Select an image with missing regions (preferably 64x64 pixels).
3.  **Reconstruct**: Click "Reconstruct Image" to see the True PixelRNN in action.
4.  **Analyze**:
    *   Review **SSIM**, **PSNR**, and **MAE** scores.
    *   Check the **Difference Map** to see exactly where the model inpainted.
    *   Download the result.

## 🔬 Architecture Details

### 1. Row LSTM PixelRNN
*   Uses `MaskedConv2D` (Type A) for the first layer to respect causality.
*   Followed by `RowLSTMLayer`s that process the image line-by-line.
*   Ensures pixel $p_{i,j}$ only depends on pixels $p_{<i, \cdot}$ and $p_{i, <j}$.

### 2. Diagonal BiLSTM PixelRNN
*   Uses `MaskedConv2D` for initial feature extraction.
*   Applies `DiagonalBiLSTMLayer` to capture dependencies across diagonals, broadening the receptive field significantly compared to standard convolutions.

### 3. Hybrid PixelRNN
*   A fusion architecture that branches into both Row LSTM and Diagonal BiLSTM paths.
*   Concatenates features to leverage both strong vertical/horizontal and diagonal context.

## 👥 Authors
*   **Hashim Ahmad**
*   **Shoukat Khan**

Submitted to **Dr. Shahela Saif** for **Generative AI — Assignment 2**.
