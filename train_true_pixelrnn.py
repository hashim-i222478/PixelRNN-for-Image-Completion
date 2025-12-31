"""
Training Script for True PixelRNN Models
Trains Row LSTM, Diagonal BiLSTM, and Hybrid variants
This script orchestrates the complete training process for all PixelRNN architectures
"""

# Import os module for file system operations (creating directories, checking paths)
import os
# Import json module for saving/loading experiment results in JSON format
import json
# Import NumPy for numerical operations and array manipulations
import numpy as np
# Import TensorFlow for building and training deep learning models
import tensorflow as tf
# Import custom PixelRNN model builders and utilities from the true_pixel_rnn module
# build_row_lstm_pixelrnn: Function to create Row LSTM architecture
# build_diagonal_bilstm_pixelrnn: Function to create Diagonal BiLSTM architecture
# build_hybrid_pixelrnn: Function to create Hybrid architecture combining both approaches
# SSIMMetric: Custom metric class for Structural Similarity Index evaluation
# pixelrnn_loss: Custom loss function optimized for PixelRNN training
from true_pixel_rnn import (
    build_row_lstm_pixelrnn, 
    build_diagonal_bilstm_pixelrnn,
    build_hybrid_pixelrnn,
    SSIMMetric,
    pixelrnn_loss
)
# Import data loading utilities from data_loader module
# load_image_paths: Function to get lists of image file paths
# preprocess_image: Function to prepare images for model input
from data_loader import load_image_paths, preprocess_image
# Import train_test_split for splitting data into training and validation sets
from sklearn.model_selection import train_test_split
# Import matplotlib for creating plots and visualizations of training results
import matplotlib.pyplot as plt

# Configuration section: Define hyperparameters and paths
# IMG_HEIGHT: Height dimension for all images in pixels
IMG_HEIGHT = 64
# IMG_WIDTH: Width dimension for all images in pixels
IMG_WIDTH = 64
# IMAGE_SIZE: Tuple combining height and width for convenience
IMAGE_SIZE = (IMG_HEIGHT, IMG_WIDTH)
# TRAIN_OCCLUDED_DIR: Path to directory containing training images with missing regions
TRAIN_OCCLUDED_DIR = 'data/train/occluded_images'
# TRAIN_ORIGINAL_DIR: Path to directory containing original complete training images
TRAIN_ORIGINAL_DIR = 'data/train/original_images'
# MODEL_SAVE_DIR: Path to directory where trained models will be saved
MODEL_SAVE_DIR = 'saved_model'
# EXPERIMENTS_DIR: Path to directory where experiment results and plots will be saved
EXPERIMENTS_DIR = 'experiments'
# VAL_SPLIT: Fraction of data to use for validation (0.2 = 20%)
VAL_SPLIT = 0.2
# BATCH_SIZE: Number of images to process in each training batch
# Smaller value (8) chosen because PixelRNN models are memory-intensive
BATCH_SIZE = 8  # Smaller batch size for memory-intensive PixelRNN
# BASE_EPOCHS: Maximum number of training epochs
# PixelRNN trains slower so fewer epochs than typical CNNs
BASE_EPOCHS = 30  # PixelRNN trains slower

# Create necessary directories if they don't exist
# exist_ok=True prevents errors if directories already exist
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
os.makedirs(EXPERIMENTS_DIR, exist_ok=True)


def create_datasets(train_occ, train_ori, val_occ, val_ori, batch_size):
    """
    Create datasets for true PixelRNN (no reshaping needed).
    Builds TensorFlow Dataset objects from image paths for training and validation.
    """
    # Inner function that generates batches of data
    # This generator loads images on-the-fly to avoid loading all data into memory at once
    def data_generator(occ_paths, ori_paths):
        # Get the total number of samples in the dataset
        num_samples = len(occ_paths)
        # Infinite loop - generator will keep producing batches indefinitely
        while True:
            # Create random permutation of indices to shuffle data each epoch
            # This ensures each epoch sees data in different order, improving training
            indices = np.random.permutation(num_samples)
            # Iterate through indices in batches
            for i in range(0, num_samples, batch_size):
                # Get indices for current batch
                batch_indices = indices[i:i+batch_size]
                # Initialize empty lists to hold batch data
                batch_occluded = []
                batch_original = []
                
                # Load and preprocess each image in the batch
                for j in batch_indices:
                    # Load and preprocess occluded image from file path
                    occ_img = preprocess_image(occ_paths[j], IMAGE_SIZE)
                    # Load and preprocess original (complete) image from file path
                    ori_img = preprocess_image(ori_paths[j], IMAGE_SIZE)
                    
                    # Append preprocessed images to batch lists
                    batch_occluded.append(occ_img)
                    batch_original.append(ori_img)
                
                # Convert lists to numpy arrays with shape (batch_size, height, width, channels)
                batch_occluded = np.array(batch_occluded)
                batch_original = np.array(batch_original)
                
                # Yield the batch as a tuple (input, target)
                # Generator yields control here and resumes from this point on next call
                yield batch_occluded, batch_original
    
    # Create TensorFlow Dataset for training data
    # from_generator wraps our Python generator into a TensorFlow Dataset
    train_ds = tf.data.Dataset.from_generator(
        lambda: data_generator(train_occ, train_ori),  # Lambda creates new generator instance
        # output_signature defines the shape and type of generated data
        output_signature=(
            # First element: occluded images with shape (batch, height, width, 3 channels)
            tf.TensorSpec(shape=(None, IMAGE_SIZE[0], IMAGE_SIZE[1], 3), dtype=tf.float32),
            # Second element: original images with same shape
            tf.TensorSpec(shape=(None, IMAGE_SIZE[0], IMAGE_SIZE[1], 3), dtype=tf.float32)
        )
    ).prefetch(tf.data.AUTOTUNE)  # Prefetch data in background for performance
    
    # Create TensorFlow Dataset for validation data using same approach
    val_ds = tf.data.Dataset.from_generator(
        lambda: data_generator(val_occ, val_ori),  # Separate generator for validation
        output_signature=(
            tf.TensorSpec(shape=(None, IMAGE_SIZE[0], IMAGE_SIZE[1], 3), dtype=tf.float32),
            tf.TensorSpec(shape=(None, IMAGE_SIZE[0], IMAGE_SIZE[1], 3), dtype=tf.float32)
        )
    ).prefetch(tf.data.AUTOTUNE)  # Prefetch validation data as well
    
    # Calculate number of steps per epoch for training
    # max(1, ...) ensures at least 1 step even if dataset is very small
    # Integer division gives number of complete batches per epoch
    train_steps = max(1, len(train_occ) // batch_size)
    # Calculate number of steps per epoch for validation
    val_steps = max(1, len(val_occ) // batch_size)
    
    # Return all dataset objects and step counts
    return train_ds, val_ds, train_steps, val_steps


# Define True PixelRNN Experiments
PIXELRNN_EXPERIMENTS = [
    {
        'name': 'Experiment_TruePixelRNN_1_RowLSTM',
        'description': 'True PixelRNN with Row LSTM (sequential row processing)',
        'model_builder': lambda: build_row_lstm_pixelrnn((IMG_HEIGHT, IMG_WIDTH, 3), lstm_units=128),
        'epochs': BASE_EPOCHS,
        'techniques': ['Masked Convolutions', 'Row LSTM', 'Autoregressive dependencies']
    },
    {
        'name': 'Experiment_TruePixelRNN_2_DiagonalBiLSTM',
        'description': 'True PixelRNN with Diagonal BiLSTM (multi-directional context)',
        'model_builder': lambda: build_diagonal_bilstm_pixelrnn((IMG_HEIGHT, IMG_WIDTH, 3), lstm_units=64),
        'epochs': BASE_EPOCHS,
        'techniques': ['Masked Convolutions', 'Diagonal BiLSTM', 'Bidirectional context']
    },
    {
        'name': 'Experiment_TruePixelRNN_3_Hybrid',
        'description': 'Hybrid True PixelRNN (Row LSTM + Diagonal BiLSTM)',
        'model_builder': lambda: build_hybrid_pixelrnn((IMG_HEIGHT, IMG_WIDTH, 3), lstm_units=96),
        'epochs': BASE_EPOCHS,
        'techniques': ['Masked Convolutions', 'Row LSTM', 'Diagonal BiLSTM', 'Hybrid architecture']
    }
]


def run_pixelrnn_experiment(exp_config, train_ds, val_ds, train_steps, val_steps):
    """Run a single True PixelRNN experiment."""
    print("\n" + "="*80)
    print(f"Running: {exp_config['name']}")
    print(f"Description: {exp_config['description']}")
    print(f"Techniques: {', '.join(exp_config['techniques'])}")
    print("="*80 + "\n")
    
    # Build model
    model = exp_config['model_builder']()
    print(f"\nModel architecture: {model.name}")
    print(f"Total parameters: {model.count_params():,}")
    
    # Compile with appropriate loss and metrics
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005)  # Lower LR for PixelRNN
    model.compile(
        optimizer=optimizer,
        loss=pixelrnn_loss,
        metrics=['mae', SSIMMetric()]
    )
    
    # Setup callbacks
    model_path = os.path.join(MODEL_SAVE_DIR, f"{exp_config['name']}.keras")
    
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor='val_ssim',
            mode='max',
            save_best_only=True,
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=8,
            verbose=1,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=4,
            min_lr=1e-6,
            verbose=1
        )
    ]
    
    # Train
    print(f"\nStarting training for {exp_config['epochs']} epochs...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=exp_config['epochs'],
        steps_per_epoch=train_steps,
        validation_steps=val_steps,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate
    print(f"\n--- Evaluating {exp_config['name']} ---")
    results = model.evaluate(val_ds, steps=val_steps, return_dict=True, verbose=0)
    
    # Save results
    exp_results = {
        'name': exp_config['name'],
        'description': exp_config['description'],
        'techniques': exp_config['techniques'],
        'model_type': model.name,
        'total_parameters': int(model.count_params()),
        'final_val_loss': float(results['loss']),
        'final_val_mae': float(results['mae']),
        'final_val_ssim': float(results['ssim']),
        'best_val_ssim': float(max(history.history['val_ssim'])),
        'epochs_trained': len(history.history['loss']),
        'history': {k: [float(v) for v in vals] for k, vals in history.history.items()}
    }
    
    # Save to JSON
    results_path = os.path.join(EXPERIMENTS_DIR, f"{exp_config['name']}_results.json")
    with open(results_path, 'w') as f:
        json.dump(exp_results, f, indent=2)
    
    print(f"\n✓ {exp_config['name']} completed!")
    print(f"  Model Type: {model.name}")
    print(f"  Parameters: {model.count_params():,}")
    print(f"  Best Val SSIM: {exp_results['best_val_ssim']:.4f} ({exp_results['best_val_ssim']*100:.1f}%)")
    print(f"  Final Val MAE: {exp_results['final_val_mae']:.4f}")
    print(f"  Model saved: {model_path}")
    print(f"  Results saved: {results_path}\n")
    
    return exp_results


def plot_pixelrnn_comparison(all_results):
    """Create comparison plots for True PixelRNN experiments."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Plot 1: SSIM comparison
    ax1 = axes[0, 0]
    for result in all_results:
        label = result['name'].replace('Experiment_TruePixelRNN_', '').replace('_', ' ')
        ax1.plot(result['history']['val_ssim'], label=label, linewidth=2)
    ax1.axhline(y=0.90, color='r', linestyle='--', label='Target (90%)', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Validation SSIM', fontsize=12)
    ax1.set_title('True PixelRNN: SSIM Comparison', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Loss comparison
    ax2 = axes[0, 1]
    for result in all_results:
        label = result['name'].replace('Experiment_TruePixelRNN_', '').replace('_', ' ')
        ax2.plot(result['history']['val_loss'], label=label, linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Validation Loss', fontsize=12)
    ax2.set_title('True PixelRNN: Loss Comparison', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Final SSIM bar chart
    ax3 = axes[1, 0]
    names = [r['name'].replace('Experiment_TruePixelRNN_', '').replace('_', '\n') for r in all_results]
    ssim_scores = [r['best_val_ssim'] for r in all_results]
    params = [r['total_parameters'] for r in all_results]
    
    colors = ['red' if s < 0.85 else 'orange' if s < 0.90 else 'green' for s in ssim_scores]
    bars = ax3.bar(range(len(names)), ssim_scores, color=colors, alpha=0.7)
    ax3.axhline(y=0.90, color='darkgreen', linestyle='--', linewidth=2, label='Target (90%)')
    ax3.set_xlabel('True PixelRNN Architecture', fontsize=12)
    ax3.set_ylabel('Best Validation SSIM', fontsize=12)
    ax3.set_title('True PixelRNN: Final Performance', fontsize=14, fontweight='bold')
    ax3.set_xticks(range(len(names)))
    ax3.set_xticklabels(names, rotation=0, ha='center', fontsize=9)
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for i, (bar, score, param) in enumerate(zip(bars, ssim_scores, params)):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{score:.3f}\n({score*100:.1f}%)\n{param/1e6:.1f}M params',
                ha='center', va='bottom', fontsize=8, fontweight='bold')
    
    # Plot 4: Architecture comparison
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    summary_text = "TRUE PIXELRNN RESULTS SUMMARY\n" + "="*50 + "\n\n"
    for i, result in enumerate(all_results, 1):
        status = "✅" if result['best_val_ssim'] >= 0.90 else "⚠️"
        arch_name = result['name'].replace('Experiment_TruePixelRNN_', '').replace('_', ' ')
        summary_text += f"{status} {arch_name}:\n"
        summary_text += f"   Model: {result['model_type']}\n"
        summary_text += f"   SSIM: {result['best_val_ssim']:.4f} ({result['best_val_ssim']*100:.1f}%)\n"
        summary_text += f"   MAE: {result['final_val_mae']:.4f}\n"
        summary_text += f"   Params: {result['total_parameters']/1e6:.2f}M\n"
        summary_text += f"   Key: {', '.join(result['techniques'][:2])}\n\n"
    
    summary_text += f"{'='*50}\n"
    summary_text += "ARCHITECTURE FEATURES:\n"
    summary_text += "• Row LSTM: Sequential row-by-row\n"
    summary_text += "• Diagonal BiLSTM: Multi-directional\n"
    summary_text += "• Hybrid: Best of both approaches\n"
    summary_text += "\nAll models use masked convolutions\n"
    summary_text += "to ensure autoregressive dependencies"
    
    ax4.text(0.05, 0.95, summary_text, transform=ax4.transAxes,
            fontsize=9, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    
    plt.tight_layout()
    plot_path = os.path.join(EXPERIMENTS_DIR, 'true_pixelrnn_comparison.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Comparison plots saved: {plot_path}")


def main():
    """Run all True PixelRNN experiments."""
    print("\n" + "="*80)
    print("TRUE PIXELRNN EXPERIMENTAL TRAINING")
    print("Implementing authentic PixelRNN architectures:")
    print("  1. Row LSTM")
    print("  2. Diagonal BiLSTM")
    print("  3. Hybrid (Row + Diagonal)")
    print("="*80 + "\n")
    
    # Load and split data
    print("Loading dataset...")
    occluded_paths, original_paths = load_image_paths(TRAIN_OCCLUDED_DIR, TRAIN_ORIGINAL_DIR)
    train_occ, val_occ, train_ori, val_ori = train_test_split(
        occluded_paths, original_paths, test_size=VAL_SPLIT, random_state=42
    )
    print(f"Train samples: {len(train_occ)}, Validation samples: {len(val_occ)}")
    print(f"Batch size: {BATCH_SIZE} (smaller for memory efficiency)\n")
    
    # Create datasets
    train_ds, val_ds, train_steps, val_steps = create_datasets(
        train_occ, train_ori, val_occ, val_ori, BATCH_SIZE
    )
    
    all_results = []
    
    # Run each experiment
    for i, exp_config in enumerate(PIXELRNN_EXPERIMENTS, 1):
        print(f"\n[{i}/{len(PIXELRNN_EXPERIMENTS)}] Starting {exp_config['name']}...")
        
        result = run_pixelrnn_experiment(exp_config, train_ds, val_ds, train_steps, val_steps)
        all_results.append(result)
        
        # Clear session
        tf.keras.backend.clear_session()
    
    # Create comparison plots
    print("\n" + "="*80)
    print("ALL TRUE PIXELRNN EXPERIMENTS COMPLETED!")
    print("="*80)
    print("\nGenerating comparison plots...")
    plot_pixelrnn_comparison(all_results)
    
    # Print final summary
    print("\n" + "="*80)
    print("TRUE PIXELRNN FINAL RESULTS")
    print("="*80)
    for result in all_results:
        status = "✅ TARGET MET" if result['best_val_ssim'] >= 0.90 else "⚠️  BELOW TARGET"
        arch_name = result['name'].replace('Experiment_TruePixelRNN_', '').replace('_', ' ')
        print(f"\n{arch_name}: {status}")
        print(f"  Architecture: {result['model_type']}")
        print(f"  Parameters: {result['total_parameters']:,}")
        print(f"  Best SSIM: {result['best_val_ssim']:.4f} ({result['best_val_ssim']*100:.1f}%)")
        print(f"  Final MAE: {result['final_val_mae']:.4f}")
        print(f"  Techniques: {', '.join(result['techniques'])}")
    
    print("\n" + "="*80)
    print("KEY DIFFERENCES FROM PREVIOUS MODELS:")
    print("="*80)
    print("✓ Uses masked convolutions (ensures causal dependencies)")
    print("✓ Row LSTM processes sequentially (not parallel)")
    print("✓ Diagonal BiLSTM captures multi-directional context")
    print("✓ True autoregressive architecture")
    print("✓ Follows van den Oord et al. 2016 paper design")
    print("="*80)
    
    print(f"\nAll results saved to: {EXPERIMENTS_DIR}/")
    print(f"Models saved to: {MODEL_SAVE_DIR}/")


if __name__ == '__main__':
    if not os.path.exists(TRAIN_OCCLUDED_DIR) or not os.path.exists(TRAIN_ORIGINAL_DIR):
        print("Error: Training data directories not found.")
        print(f"Please ensure data is in '{TRAIN_OCCLUDED_DIR}' and '{TRAIN_ORIGINAL_DIR}'")
    else:
        main()
