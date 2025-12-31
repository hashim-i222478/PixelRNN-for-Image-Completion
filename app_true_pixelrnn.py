"""
Streamlit App for True PixelRNN Models
Handles custom layers (MaskedConv2D, RowLSTMLayer, DiagonalBiLSTMLayer)
This application provides a web interface for image completion using PixelRNN models
"""

# Import Streamlit library for creating the web application interface
import streamlit as st
# Import NumPy for numerical operations and array manipulations
import numpy as np
# Import TensorFlow for deep learning model operations
import tensorflow as tf
# Import PIL Image module for image processing and manipulation
from PIL import Image
# Import os module for operating system interactions (file paths, directory operations)
import os
# Import sys module for system-specific parameters and functions
import sys

# Import custom layers from the true_pixel_rnn module
# MaskedConv2D: Custom convolutional layer with masked weights for autoregressive modeling
# RowLSTMLayer: LSTM layer that processes images row by row
# DiagonalBiLSTMLayer: Bidirectional LSTM layer that processes images diagonally
# SSIMMetric: Custom metric to calculate Structural Similarity Index
from true_pixel_rnn import (
    MaskedConv2D, 
    RowLSTMLayer, 
    DiagonalBiLSTMLayer,
    SSIMMetric
)

# Configuration section: Define global constants for the application
# IMAGE_SIZE: Tuple specifying the target dimensions (height, width) for all processed images
IMAGE_SIZE = (64, 64)
# MODEL_DIR: String path to the directory where trained models are stored
MODEL_DIR = 'saved_model'

# Fixed model to load (no selection available in UI)
# FIXED_MODEL_FILENAME: Name of the pre-trained PixelRNN model file to be loaded
FIXED_MODEL_FILENAME = 'pixel_rnn.keras'

# Decorator to cache the loaded model resource, preventing repeated loading on each interaction
@st.cache_resource
def load_model(model_name):
    """
    Load PixelRNN model with custom objects.
    This function handles loading of the saved Keras model along with custom layers.
    """
    # Construct the full file path by joining the model directory with the model filename
    model_path = os.path.join(MODEL_DIR, model_name)
    
    # Check if the model file exists at the specified path
    if not os.path.exists(model_path):
        # Return None for model and an error message if file doesn't exist
        return None, f"Model not found at: {model_path}"
    
    # Try block to handle any exceptions during model loading
    try:
        # Define custom objects for deserialization
        # This dictionary maps custom layer names to their class definitions
        # Required because Keras needs to know how to reconstruct custom layers
        custom_objects = {
            'MaskedConv2D': MaskedConv2D,  # Custom masked convolution layer
            'RowLSTMLayer': RowLSTMLayer,  # Custom row-wise LSTM layer
            'DiagonalBiLSTMLayer': DiagonalBiLSTMLayer,  # Custom diagonal bidirectional LSTM layer
            'SSIMMetric': SSIMMetric,  # Custom SSIM metric for evaluation
        }
        
        # Load model with custom objects
        # custom_objects parameter tells Keras how to deserialize our custom layers
        # compile=False means we'll recompile the model manually with our desired settings
        model = tf.keras.models.load_model(
            model_path,
            custom_objects=custom_objects,
            compile=False
        )
        
        # Recompile with metrics
        # Set optimizer to Adam (adaptive learning rate optimizer)
        # Use MAE (Mean Absolute Error) as the loss function
        # Track both MAE and SSIM as metrics during evaluation
        model.compile(
            optimizer='adam',
            loss='mae',
            metrics=['mae', SSIMMetric()]
        )
        
        # Return the loaded and compiled model with None for error
        return model, None
        
    # Catch any exception that occurs during loading
    except Exception as e:
        # Return None for model and formatted error message
        return None, f"Error loading model: {str(e)}"


def preprocess_image(image, target_size):
    """
    Preprocess uploaded image for model input.
    Converts image to RGB, resizes it, and normalizes pixel values.
    """
    # Convert to RGB if needed
    # Check if the image is not already in RGB mode (it might be grayscale, RGBA, etc.)
    if image.mode != 'RGB':
        # Convert the image to RGB (3 channels: Red, Green, Blue)
        image = image.convert('RGB')
    
    # Resize the image to the target size required by the model
    # LANCZOS is a high-quality downsampling filter that produces smooth results
    image = image.resize(target_size, Image.Resampling.LANCZOS)
    
    # Convert to numpy array and normalize to [0, 1]
    # Convert PIL Image to numpy array with float32 data type
    # Divide by 255.0 to normalize pixel values from [0, 255] range to [0, 1] range
    # Neural networks work better with normalized input values
    img_array = np.array(image, dtype=np.float32) / 255.0
    
    # Return the preprocessed image array ready for model input
    return img_array


def predict_completion(model, image_array):
    """
    Run model prediction on input image.
    Handles both 4D (N, H, W, C) and 5D (N, H, T, W, C) inputs.
    """
    # Determine expected input rank/shape
    # Get the input shape specification from the model to understand what format it expects
    input_shape = model.input_shape

    # Prepare input batch according to expected shape
    # Check if the model expects a 5-dimensional input (batch, height, time, width, channels)
    if isinstance(input_shape, (list, tuple)) and len(input_shape) == 5:
        # Model expects (None, H, T, W, C), usually T == 1 for ConvLSTM
        # Add batch dimension at position 0 (None -> 1) and time dimension at position 2 (T=1)
        # np.newaxis adds a new axis, expanding dimensions
        input_batch = image_array[np.newaxis, :, np.newaxis, :, :]
    else:
        # Default to 4D (None, H, W, C)
        # Only add batch dimension at position 0 for standard convolutional models
        input_batch = image_array[np.newaxis, :, :, :]

    # Predict
    # Run the model prediction on the prepared input batch
    # verbose=0 suppresses progress bar output
    prediction = model.predict(input_batch, verbose=0)

    # Remove batch dimension (and time dim if present in output)
    # Extract the first (and only) element from the batch dimension
    output = prediction[0]
    # Check if output has 4 dimensions and the second dimension is 1 (time dimension)
    if output.ndim == 4 and output.shape[1] == 1:
        # (T=1, W, C) or (H, T=1, C) unlikely for outputs, but handle conservatively
        # If output is (H, 1, W, C), squeeze the time axis to get (H, W, C)
        # np.squeeze removes axes of length 1
        output = np.squeeze(output, axis=1)

    # Clip to [0, 1] range
    # Ensure all pixel values are within valid range [0, 1]
    # Values outside this range are clipped to the boundaries
    output = np.clip(output, 0, 1)

    # Return the processed output image array
    return output


def calculate_metrics(original, reconstructed):
    """
    Calculate image quality metrics.
    Computes SSIM, PSNR, and MAE to evaluate reconstruction quality.
    """
    # SSIM (Structural Similarity Index Measure)
    # SSIM measures the perceptual similarity between two images
    # Values range from -1 to 1, where 1 means perfect similarity
    # Convert numpy arrays to TensorFlow constants for computation
    ssim = tf.image.ssim(
        tf.constant(original, dtype=tf.float32),  # Convert original image to TF tensor
        tf.constant(reconstructed, dtype=tf.float32),  # Convert reconstructed image to TF tensor
        max_val=1.0  # Maximum possible pixel value (images are normalized to [0, 1])
    ).numpy()  # Convert TensorFlow tensor result back to numpy scalar
    
    # PSNR (Peak Signal-to-Noise Ratio)
    # PSNR measures the ratio between maximum signal power and noise power
    # Higher values indicate better quality, typically measured in decibels (dB)
    psnr = tf.image.psnr(
        tf.constant(original, dtype=tf.float32),  # Convert original image to TF tensor
        tf.constant(reconstructed, dtype=tf.float32),  # Convert reconstructed image to TF tensor
        max_val=1.0  # Maximum possible pixel value
    ).numpy()  # Convert result to numpy scalar
    
    # MAE (Mean Absolute Error)
    # Calculate the average absolute difference between corresponding pixels
    # Lower values indicate better reconstruction (0 means perfect match)
    # np.abs computes absolute values, np.mean averages across all pixels
    mae = np.mean(np.abs(original - reconstructed))
    
    # Return all three metrics as a tuple
    return ssim, psnr, mae


def main():
    # Configure the Streamlit page settings
    # page_title: Title shown in browser tab
    # page_icon: Icon shown in browser tab (empty string means no icon)
    # layout: "wide" makes the app use full width of the browser window
    st.set_page_config(
        page_title="PixelRNN Image Completion",
        page_icon="",
        layout="wide"
    )
    
    # Header
    # Display the main title of the application at the top of the page
    st.title("PixelRNN for Image Completion")
    
    # Sidebar - Fixed Model Info
    # Create a header in the sidebar to display model information
    st.sidebar.header("Model")
    # Set the display name for the model (shown to users)
    selected_model_name = "True PixelRNN — Fixed"
    # Set the actual filename of the model to load from disk
    model_filename = FIXED_MODEL_FILENAME
    # Add a horizontal separator line in the sidebar for visual organization
    st.sidebar.markdown("---")
    # Display a label for the model information section
    st.sidebar.markdown("**Using fixed model:**")
    # Show information box with the type of PixelRNN being used
    st.sidebar.info("Row LSTM PixelRNN")
    
    # Load model
    # Display a loading spinner while the model is being loaded from disk
    # This provides visual feedback to the user during the loading process
    with st.spinner(f"Loading {selected_model_name}..."):
        # Call the load_model function which returns both the model object and any error message
        model, error = load_model(model_filename)
    
    # Check if there was an error loading the model
    if error:
        # Display error message in red error box with X icon
        st.error(f"❌ {error}")
        # Show informational message with instructions on how to train models
        st.info("""
        **To train the True PixelRNN models, run:**
        ```bash
        python train_true_pixelrnn.py
        ```
        
        This will train all three True PixelRNN variants:
        - Row LSTM PixelRNN
        - Diagonal BiLSTM PixelRNN
        - Hybrid PixelRNN
        """)
        # Exit the function early since we can't proceed without a model
        return
    
    # Display model information in the sidebar
    # count_params() returns total number of trainable parameters in the model
    # :, formats the number with thousands separators for readability
    st.sidebar.text(f"Parameters: {model.count_params():,}")
    # Show the filename of the loaded model
    st.sidebar.text(f"File: {model_filename}")
    
    # Main content
    col1, col2 = st.columns(2)
    
    with col1:
        st.header("Input Image")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Upload an occluded image (64×64 recommended)",
            type=['png', 'jpg', 'jpeg'],
            help="Upload an image with missing/occluded regions"
        )
        
        # Load example images
        example_dir = 'data/train/occluded_images'
        if os.path.exists(example_dir):
            if st.button("Load Random Example"):
                example_files = [f for f in os.listdir(example_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
                if example_files:
                    random_file = np.random.choice(example_files)
                    uploaded_file = os.path.join(example_dir, random_file)
        
        if uploaded_file is not None:
            # Load and display input image
            if isinstance(uploaded_file, str):
                input_image = Image.open(uploaded_file)
            else:
                input_image = Image.open(uploaded_file)
            
            st.image(input_image, caption="Input (Occluded)", use_container_width=True)
            
            # Preprocess
            input_array = preprocess_image(input_image, IMAGE_SIZE)
            
            # Display info
            st.info(f"Image size: {input_image.size} → Resized to: {IMAGE_SIZE}")
            
            # Process button
            if st.button("Reconstruct Image", type="primary"):
                with col2:
                    st.header("Output Image")

                    with st.spinner("Running True PixelRNN..."):
                        # Predict
                        output_array = predict_completion(model, input_array)
                        
                        # Convert to PIL Image for display
                        output_image = Image.fromarray((output_array * 255).astype(np.uint8))
                        
                        # Display output
                        st.image(output_image, caption="Reconstructed", use_container_width=True)
                        
                        # Calculate metrics
                        ssim, psnr, mae = calculate_metrics(input_array, output_array)
                        
                        # Display metrics
                        st.subheader("Quality Metrics")
                        metric_col1, metric_col2, metric_col3 = st.columns(3)
                        
                        with metric_col1:
                            st.metric(
                                "SSIM",
                                f"{ssim:.4f}",
                                delta=f"{(ssim - 0.90):.4f}" if ssim >= 0.90 else None,
                                help="Structural Similarity Index (higher is better, target: 0.90)"
                            )
                        
                        with metric_col2:
                            st.metric(
                                "PSNR",
                                f"{psnr:.2f} dB",
                                help="Peak Signal-to-Noise Ratio (higher is better)"
                            )
                        
                        with metric_col3:
                            st.metric(
                                "MAE",
                                f"{mae:.4f}",
                                help="Mean Absolute Error (lower is better)"
                            )
                        
                        # Status indicator
                        if ssim >= 0.90:
                            st.success("Excellent reconstruction quality (SSIM ≥ 90%)")
                        elif ssim >= 0.85:
                            st.info("Good reconstruction quality (SSIM ≥ 85%)")
                        else:
                            st.warning("Moderate reconstruction quality (SSIM < 85%)")

                        # Side-by-side comparison
                        st.subheader("Side-by-Side Comparison")
                        comp_col1, comp_col2 = st.columns(2)
                        with comp_col1:
                            st.image(input_image, caption="Input (Occluded)", use_container_width=True)
                        with comp_col2:
                            st.image(output_image, caption="Output (Reconstructed)", use_container_width=True)
                        
                        # Difference map
                        diff = np.abs(input_array - output_array)
                        diff_normalized = (diff / diff.max() * 255).astype(np.uint8) if diff.max() > 0 else diff.astype(np.uint8)
                        diff_image = Image.fromarray(diff_normalized)

                        st.subheader("Difference Map")
                        st.image(diff_image, caption="Absolute Difference (brighter = larger difference)", use_container_width=True)
                        
                        # Download button
                        st.subheader("Download Results")
                        
                        # Convert output to bytes
                        from io import BytesIO
                        buf = BytesIO()
                        output_image.save(buf, format='PNG')
                        byte_data = buf.getvalue()
                        
                        st.download_button(
                            label="Download Reconstructed Image",
                            data=byte_data,
                            file_name="reconstructed_image.png",
                            mime="image/png"
                        )
    
    # Footer with information
    st.markdown("---")
    st.markdown("""
    
    *Developed for image completion using True PixelRNN architectures*
    
    **Team**
    - Developed by: Hashim Ahmad and Shoukat Khan 
    - Submitted to: Dr. Shahela Saif
    - Project: Generative AI — Assignment 2
    """)
    


if __name__ == '__main__':
    main()
