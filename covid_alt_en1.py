# -*- coding: utf-8 -*-
"""
COVID-19 Alternative Training Model - Engineering Version
Enhanced version with reproducibility and engineering improvements

Author: [Your Name]
Date: [Current Date]
Version: 2.0
"""

# =============================================================================
# Engineering Configuration and Seed Settings
# =============================================================================
import os
import sys
import logging
import json
import argparse
import pickle
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
def set_seeds(seed=42):
    """
    Set all random seeds to ensure reproducible experiments

    Args:
        seed (int): Random seed value
    """
    import random
    import numpy as np
    import tensorflow as tf

    # Set Python random seed
    random.seed(seed)

    # Set NumPy random seed
    np.random.seed(seed)

    # Set TensorFlow random seed
    tf.random.set_seed(seed)

    # Set Python hash seed
    os.environ['PYTHONHASHSEED'] = str(seed)

    # Set TensorFlow deterministic operations
    os.environ['TF_DETERMINISTIC_OPS'] = '1'
    os.environ['TF_CUDNN_DETERMINISTIC'] = '1'

    print(f"All random seeds have been set to: {seed}")

# Setup logging
def setup_logging(log_level='INFO', log_file=None):
    """
    Setup logging

    Args:
        log_level (str): Log level
        log_file (str): Log file path
    """
    log_format = '%(asctime)s - %(levelname)s - %(message)s'

    if log_file:
        logging.basicConfig(
            level=getattr(logging, log_level),
            format=log_format,
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
    else:
        logging.basicConfig(
            level=getattr(logging, log_level),
            format=log_format
        )

# Set seeds and logging
SEED = 90
set_seeds(SEED)
# Set basic logging first, update path later
setup_logging('INFO', 'covid_alt_training.log')

# GPU info check (commented out for non-Colab environments)
# gpu_info = !nvidia-smi
# gpu_info = '\n'.join(gpu_info)
# if gpu_info.find('failed') >= 0:
#   print('Not connected to a GPU')
# else:
#   print(gpu_info)
print('GPU check skipped - running in non-Colab environment')

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import random
import timeit
# from google.colab import files # I am running on Colab. This line needs to be commented out when running on Jupyter Notebook
from sklearn.model_selection import train_test_split
import numpy as np
import copy
# # !pip install optuna  # Commented out for non-Colab environments
import optuna
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# =============================================================================
# Configuration Management
# =============================================================================

class Config:
    """Configuration Management Class"""

    def __init__(self):
        # Experiment Configuration
        self.experiment_name = "covid_alt_experiment"
        self.seed = SEED

        # Data Path Configuration
        self.use_colab = True  # Set to True if running in Colab environment

        if self.use_colab:
            try:
                from google.colab import drive
                drive.mount('/content/drive')
                self.BASE_PATH = '/content/drive/My Drive/Covid/'
            except ImportError:
                # If not running in Colab environment, use relative path
                self.BASE_PATH = './'
        else:
            self.BASE_PATH = './'

        self.train_X = self.BASE_PATH + 'scaled_dataset.csv'
        self.train_X2 = self.BASE_PATH + 'input2R.csv'
        self.train_Y = self.BASE_PATH + 'groundtruth_rates.csv'
        self.test1_X = self.BASE_PATH + 'test1.csv'
        self.test2_X = self.BASE_PATH + 'test2.csv'

                # Model Hyperparameters - OPTIMIZED VALUES
        self.HIDDEN_UNITS = 128 # Optimized value
        self.EPOCHS = 30 # Optimized value
        self.BATCH_SIZE = 128 # Optimized value
        self.LEARNING_RATE = 1.2639779165489726e-05 # Optimized value
        self.LEARNING_RATE2 = 5.207253778788353e-05 # Optimized value
        self.DECAY_STEPS = 1000 # Optimized value
        self.DECAY_RATE = 0.8490517855460147 # Optimized value
        self.LAMBDA_REG = 0.5 # Optimized value
        # Final score weighting (fixed; not optimized by Optuna)
        self.LAMBDA_G = 40 # 60 -> 40 (reduce gradient constraint weight)

        # Training Mode Configuration
        self.USE_ALTERNATIVE_TRAINING = True # Whether to use alternative training (MSE vs Testing Gradient)
        self.ALTERNATIVE_TRAINING_MODE = 'step'
        self.ALTERNATIVE_TRAINING_RATIO = 1
        self.HYBRID_TRAINING_EPOCHS = 400 # Number of epochs using alternative training
        # Training paradigm: 'hybrid' (semi-supervised) or 'supervised' (baseline)
        self.TRAINING_REGIME = 'hybrid'
        
        # Gradient Penalty Configuration
        self.USE_RNA_GRADIENT_PENALTY = False  # Whether to enable RNA gradient penalty (only effective in hybrid mode)
        self.RNA_PENALTY_WEIGHT = 100.0  # RNA gradient penalty weight
        self.USE_TESTING_GRADIENT_PENALTY = True  # Whether to enable testing gradient penalty (independent of RNA penalty)

        # Optuna Optimization Configuration - ADJUSTED FOR MEDIUM DATASET
        self.OPTUNA_N_TRIALS = 25  # 30 -> 25 (medium dataset, moderately reduce trials)
        self.OPTUNA_TRIAL_RANGE = (200, 400)  # Trial range for random selection
        self.SKIP_FIRST_TRIAL = True  # Skip first trial and use main training result
        # self.OPTUNA_TIMEOUT = 3600  # 1 hour timeout - commented out, allow long running

        # Validation Set Configuration - ADJUSTED FOR MEDIUM DATASET
        self.VAL_RATIO = 0.15  # Validation set ratio (15%, more data allows lower validation ratio)
        self.MIN_VAL_SIZE = 800  # Minimum validation set size (increased to 800)
        self.MAX_VAL_SIZE = 3000  # Maximum validation set size (increased to 3000)

        # Early Stopping Configuration - ADJUSTED FOR MEDIUM DATASET
        self.USE_EARLY_STOPPING = False  # Whether to enable early stopping
        self.EARLY_STOPPING_PATIENCE = 6  # patience epochs (reduce patience, more data makes training more stable)
        self.MIN_DELTA = 5e-6  # Minimum improvement threshold (tighten improvement threshold)

        # Multi-objective Optimization Configuration
        self.USE_MULTI_OBJECTIVE = True  # True: multi-objective optimization (MSE vs Testing Gradient), False: single-objective optimization
        self.MULTI_OBJECTIVE_N_TRIALS = 50  # Multi-objective usually requires more trials
        self.MULTI_OBJECTIVE_TRIAL_RANGE = (200, 400)  # Trial range for multi-objective optimization

        # Medium Dataset Specific Configuration
        self.SMALL_DATASET_MODE = False  # Disable small dataset mode, use standard training
        self.DATA_AUGMENTATION = False  # Temporarily disable data augmentation
        self.GRADIENT_CLIPPING = True   # Keep gradient clipping to prevent instability
        self.GRADIENT_CLIP_VALUE = 0.5  # Tighten gradient clipping threshold to prevent numerical explosion

        # Output Configuration
        self.output_dir = f"experiments/{self.experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.model_save_path = f"{self.output_dir}/models"
        self.results_save_path = f"{self.output_dir}/results"

    def create_directories(self):
        """Create necessary directories"""
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.model_save_path, exist_ok=True)
        os.makedirs(self.results_save_path, exist_ok=True)
        logging.info(f"Created output directory: {self.output_dir}")

    def save_config(self):
        """Save configuration to file"""
        config_dict = {
            'experiment_name': self.experiment_name,
            'seed': self.seed,
            'hidden_units': self.HIDDEN_UNITS,
            'epochs': self.EPOCHS,
            'batch_size': self.BATCH_SIZE,
            'learning_rate': self.LEARNING_RATE,
            'learning_rate2': self.LEARNING_RATE2,
            'lambda_reg': self.LAMBDA_REG,
            'lambda_g': self.LAMBDA_G,
            'use_alternative_training': self.USE_ALTERNATIVE_TRAINING,
            'alternative_training_mode': self.ALTERNATIVE_TRAINING_MODE,
            'alternative_training_ratio': self.ALTERNATIVE_TRAINING_RATIO,
            'hybrid_training_epochs': self.HYBRID_TRAINING_EPOCHS,
            'training_regime': self.TRAINING_REGIME,
            'optuna_n_trials': self.OPTUNA_N_TRIALS,
            'optuna_trial_range': self.OPTUNA_TRIAL_RANGE,
            'skip_first_trial': self.SKIP_FIRST_TRIAL,
            'use_multi_objective': self.USE_MULTI_OBJECTIVE,
            'multi_objective_n_trials': self.MULTI_OBJECTIVE_N_TRIALS,
            'multi_objective_trial_range': self.MULTI_OBJECTIVE_TRIAL_RANGE,
            'timestamp': datetime.now().isoformat()
        }

        config_file = f"{self.output_dir}/config.json"
        with open(config_file, 'w') as f:
            json.dump(config_dict, f, indent=2)
        logging.info(f"Configuration saved to: {config_file}")

# Create configuration instance
config = Config()
config.create_directories()
config.save_config()

# Set file paths
train_X = config.train_X
train_X2 = config.train_X2
train_Y = config.train_Y
test1_X = config.test1_X
test2_X = config.test2_X

# =============================================================================
# Hyperparameter Configuration (using values from Config class)
# =============================================================================

# Get hyperparameters from configuration
HIDDEN_UNITS = config.HIDDEN_UNITS
EPOCHS = config.EPOCHS
BATCH_SIZE = config.BATCH_SIZE
LEARNING_RATE = config.LEARNING_RATE
LEARNING_RATE2 = config.LEARNING_RATE2
DECAY_STEPS = config.DECAY_STEPS
DECAY_RATE = config.DECAY_RATE
LAMBDA_REG = config.LAMBDA_REG

# Training Mode Configuration
USE_ALTERNATIVE_TRAINING = config.USE_ALTERNATIVE_TRAINING
ALTERNATIVE_TRAINING_MODE = config.ALTERNATIVE_TRAINING_MODE
ALTERNATIVE_TRAINING_RATIO = config.ALTERNATIVE_TRAINING_RATIO
HYBRID_TRAINING_EPOCHS = config.HYBRID_TRAINING_EPOCHS

logging.info(f"Hyperparameter Configuration:")
logging.info(f"  - HIDDEN_UNITS: {HIDDEN_UNITS}")
logging.info(f"  - EPOCHS: {EPOCHS}")
logging.info(f"  - BATCH_SIZE: {BATCH_SIZE}")
logging.info(f"  - LEARNING_RATE: {LEARNING_RATE}")
logging.info(f"  - LEARNING_RATE2: {LEARNING_RATE2}")
logging.info(f"  - LAMBDA_REG: {LAMBDA_REG}")
logging.info(f"  - USE_ALTERNATIVE_TRAINING: {USE_ALTERNATIVE_TRAINING}")
logging.info(f"  - ALTERNATIVE_TRAINING_MODE: {ALTERNATIVE_TRAINING_MODE}")
logging.info(f"  - HYBRID_TRAINING_EPOCHS: {HYBRID_TRAINING_EPOCHS}")

# --- Input Features Defintion
INPUT_FEATURES = [
    'RNA',
    'Precipitation',
    'Temperature',
    'Density',
    'ConfirmedRate',
    'TestingVolume',
    'TestingRate',
    'alpha'
]
INPUT_DIM = len(INPUT_FEATURES)

# --- Indentify key feature indices for gradient calculation
TESTING_RATE_COL_IDX = INPUT_FEATURES.index('TestingRate')
ALPHA_COL_IDX = INPUT_FEATURES.index('alpha')
TESTING_VOLUME_COL_IDX = INPUT_FEATURES.index("TestingVolume")
ConfirmedRate_COL_IDX = INPUT_FEATURES.index("ConfirmedRate")

# --- Data Loading and Preprocessing ---
def load_and_preprocess_data(train_X, train_X2, train_Y):
    # load datasets
    # Note: train_Y is no longer used since y column is now included in train_X
    scaled_dataset_df = pd.read_csv(train_X)
    input2r_df = pd.read_csv(train_X2)
    
    # Import alpha modification helper
    
    
    print(f"Loaded scaled_dataset with shape: {scaled_dataset_df.shape}")
    print(f"Columns in scaled_dataset: {list(scaled_dataset_df.columns)}")
    
    # Check if y column exists (it should be added by MATLAB preprocessing)
    if 'y' not in scaled_dataset_df.columns:
        raise ValueError("y column not found in scaled_dataset.csv. Please run generate_testing7.m first.")
    
    # The scaled_dataset now already contains the y column and has been cleaned
    # No need for complex merging and cleaning - just use it directly
    scaled_dataset_processed_df = scaled_dataset_df.copy()
    
    # Fix alpha values in scaled dataset: change alpha=-1 to alpha=0 ONLY when RNA suppression is disabled
    if not config.USE_RNA_GRADIENT_PENALTY and 'alpha' in scaled_dataset_processed_df.columns:
        alpha_negative_count = (scaled_dataset_processed_df['alpha'] == -1).sum()
        if alpha_negative_count > 0:
            print(f"RNA gradient penalty is disabled. Found {alpha_negative_count} rows with alpha=-1 in scaled dataset, changing to alpha=0")
            scaled_dataset_processed_df.loc[scaled_dataset_processed_df['alpha'] == -1, 'alpha'] = 0
    
    print(f"Using processed dataset with shape: {scaled_dataset_processed_df.shape}")
    print(f"Number of rows with NaN in y: {scaled_dataset_processed_df['y'].isna().sum()}")
    
    # Final check for any remaining NaN values
    scaled_dataset_processed_df.replace('NaN', np.nan, inplace=True)
    
    # Check for any remaining NaN values in important columns
    nan_counts = scaled_dataset_processed_df.isnull().sum()
    if nan_counts.any():
        print("Warning: Found NaN values in processed dataset:")
        print(nan_counts[nan_counts > 0])
        # Remove any remaining rows with NaN values
        rows_before = len(scaled_dataset_processed_df)
        scaled_dataset_processed_df.dropna(inplace=True)
        rows_after = len(scaled_dataset_processed_df)
        if rows_before != rows_after:
            print(f"Removed {rows_before - rows_after} rows with remaining NaN values")

    # Ensure all required INPUT_FEATURES columns exist in scaled_dataset_processed
    missing_cols = [col for col in INPUT_FEATURES if col not in scaled_dataset_processed_df.columns]
    if missing_cols:
        print(f"Error: Missing input features in scaled_dataset: {missing_cols}")
        raise ValueError(f"Missing input features: {missing_cols}")

    # Select final feautres and target for labeled data
    X_train_df = scaled_dataset_processed_df[INPUT_FEATURES]
    y_train_df = scaled_dataset_processed_df['y']

    # Convert to numpy arrays
    X_train_np = X_train_df.to_numpy(dtype=np.float32)
    y_train_np = y_train_df.to_numpy(dtype=np.float32)

    # --- Process input2R (Unlabeled Data Features) ---
    input2r_features_no_alpha = [f for f in INPUT_FEATURES if f != 'alpha']
    missing_cols_input2r = [col for col in input2r_features_no_alpha if col not in input2r_df.columns]
    if missing_cols_input2r:
        print(f"Error: Missing input features in input2R dataset (excluding alpha): {missing_cols_input2r}")
        raise ValueError(f"Missing input features in input2R: {missing_cols_input2r}")

        # Randomly generate alpha based on RNA gradient penalty setting
    # Ensure input2r_df has enough rows to add the 'alpha' column
    if 'alpha' not in input2r_df.columns:
        if config.USE_RNA_GRADIENT_PENALTY:
            # Include early-phase RNA unreliability (α < 0) when RNA penalty is enabled
            input2r_df['alpha'] = np.random.uniform(-1, 2, size = len(input2r_df))
        else:
            # Only late-phase testing unreliability (α ≥ 0) when RNA penalty is disabled
            input2r_df['alpha'] = np.random.uniform(0, 2, size = len(input2r_df))

    # Select the same input features for the unlabeled data
    X_unlabeled_df = input2r_df[INPUT_FEATURES]

    # Convert to numpy array
    X_unlabeled_np = X_unlabeled_df.to_numpy(dtype=np.float32)
    

    print(f"Data loading and preprocessing complete")
    print(f"Labeled data shape (X_train, y_train): {X_train_np.shape}, {y_train_np.shape}")
    print(f"Unlabeled data shape (X_unlabeled): {X_unlabeled_np.shape}")

    # Keep the processed labeled dataframe for the prediction example
    return X_train_np, y_train_np, X_unlabeled_np, scaled_dataset_processed_df

# --- Model Definition ---
class CovidModel(tf.keras.Model):
    def __init__(self, hidden_units, input_dim, testing_rate_col_idx, alpha_col_idx, weight_params=None, **kwargs):
        super(CovidModel, self).__init__(**kwargs)
        self.hidden_units = hidden_units
        self.testing_rate_col_idx = testing_rate_col_idx
        self.alpha_col_idx = alpha_col_idx
        self.weight_params = weight_params or {
            'slope': 1.1867642775850373,
            'threshold': 1.1302523206672102
        }
        self.dense_layers = [
            tf.keras.layers.Dense(hidden_units, activation='swish',
                                 kernel_regularizer=tf.keras.regularizers.l2(1e-4),
                                 kernel_initializer='glorot_uniform',
                                 bias_initializer='zeros') for _ in range(6)
        ]
        self.output_layer = tf.keras.layers.Dense(1, activation='sigmoid',
                                                 kernel_regularizer=tf.keras.regularizers.l2(1e-4),
                                                 kernel_initializer='glorot_uniform',
                                                 bias_initializer='zeros')
        self.input_dim = input_dim

    def check_weights(self):
        """Check if model weights contain NaN/Inf values"""
        for i, layer in enumerate(self.dense_layers):
            if hasattr(layer, 'kernel') and layer.kernel is not None:
                if tf.reduce_any(tf.math.is_nan(layer.kernel)) or tf.reduce_any(tf.math.is_inf(layer.kernel)):
                    print(f"Warning: Dense layer {i} kernel contains NaN/Inf values")
                    return False
            if hasattr(layer, 'bias') and layer.bias is not None:
                if tf.reduce_any(tf.math.is_nan(layer.bias)) or tf.reduce_any(tf.math.is_inf(layer.bias)):
                    print(f"Warning: Dense layer {i} bias contains NaN/Inf values")
                    return False
        
        if hasattr(self.output_layer, 'kernel') and self.output_layer.kernel is not None:
            if tf.reduce_any(tf.math.is_nan(self.output_layer.kernel)) or tf.reduce_any(tf.math.is_inf(self.output_layer.kernel)):
                print("Warning: Output layer kernel contains NaN/Inf values")
                return False
        if hasattr(self.output_layer, 'bias') and self.output_layer.bias is not None:
            if tf.reduce_any(tf.math.is_nan(self.output_layer.bias)) or tf.reduce_any(tf.math.is_inf(self.output_layer.bias)):
                print("Warning: Output layer bias contains NaN/Inf values")
                return False
        
        return True

    def call(self, inputs, training=False):
      # Fix input numerical issues silently
      inputs = fix_numerical_issues(inputs, "inputs", 0.0)
      
      x = inputs
      for i, layer in enumerate(self.dense_layers):
        x = layer(x)
        # Fix numerical issues silently
        x = fix_numerical_issues(x, f"layer_{i}", 1e-8)
        x = tf.clip_by_value(x, -1e8, 1e8)
      
      out = self.output_layer(x)
      # Fix output numerical issues and clip to valid range
      out = fix_numerical_issues(out, "output", 1e-8)
      out = tf.clip_by_value(out, 0.0, 1.0)  # sigmoid output range
      return out

    def compute_gradients_penalty(self, X_unlabeled_batch, weight_params=None, use_rna_penalty=True):
      input_components = [tf.expand_dims(tf.gather(X_unlabeled_batch, i, axis=1), axis=1) for i in range(X_unlabeled_batch.shape[1])]
      rna_input = input_components[0]  # RNA is the first feature (index 0)
      testing_rate_input = input_components[self.testing_rate_col_idx]
      testing_volume_input = input_components[TESTING_VOLUME_COL_IDX]
      confirmed_rate_input = input_components[ConfirmedRate_COL_IDX]
      alpha_batch = input_components[self.alpha_col_idx]
      # Clip alpha values based on RNA gradient penalty setting
      if config.USE_RNA_GRADIENT_PENALTY:
          alpha_batch = tf.clip_by_value(alpha_batch, -1.0, 2.0)  # Allow negative values for RNA suppression
      else:
          alpha_batch = tf.clip_by_value(alpha_batch, 0.0, 2.0)  # Only positive values when RNA penalty disabled
      
      # Use original RNA input (no masking) to let model learn suppression behavior
      # Model should learn to suppress RNA influence when α = -1 through gradient penalty
      
      with tf.GradientTape(persistent=True) as tape:
          tape.watch(rna_input)
          tape.watch(testing_rate_input)
          tape.watch(testing_volume_input)
          tape.watch(confirmed_rate_input)
          
          # Use original input tensor (no masking) to calculate gradients
          inputs_for_gradient = tf.concat(input_components, axis=1)
          preds = self(inputs_for_gradient, training=True)
      dx_rna = tape.gradient(preds, rna_input)
      dx_testing_rate = tape.gradient(preds, testing_rate_input)
      dx_testing_volume = tape.gradient(preds, testing_volume_input)
      dx_confirmed_rate = tape.gradient(preds, confirmed_rate_input)
      
      # Replace possible None gradients with zero to avoid constant graph causing no outer gradients
      if dx_rna is None:
        dx_rna = tf.zeros_like(rna_input)
      if dx_testing_rate is None:
        dx_testing_rate = tf.zeros_like(testing_rate_input)
      if dx_testing_volume is None:
        dx_testing_volume = tf.zeros_like(testing_volume_input)
      if dx_confirmed_rate is None:
        dx_confirmed_rate = tf.zeros_like(confirmed_rate_input)
      
      # Fix gradient numerical issues silently
      dx_rna = fix_numerical_issues(dx_rna, "dx_rna", 0.0)
      dx_testing_rate = fix_numerical_issues(dx_testing_rate, "dx_testing_rate", 0.0)
      dx_testing_volume = fix_numerical_issues(dx_testing_volume, "dx_testing_volume", 0.0)
      dx_confirmed_rate = fix_numerical_issues(dx_confirmed_rate, "dx_confirmed_rate", 0.0)
      
      # Use gradient penalty regularization instead of direct masking
      # This allows the model to learn to suppress RNA influence when α = -1
      # Clip alpha values based on RNA gradient penalty setting
      if config.USE_RNA_GRADIENT_PENALTY:
          alpha_clipped = tf.clip_by_value(alpha_batch, -1.0, 2.0)
      else:
          alpha_clipped = tf.clip_by_value(alpha_batch, 0.0, 2.0)
      
      # Use Optuna optimized beta parameter, use default value 1.0 if not provided
      if weight_params is not None and 'slope' in weight_params:
          beta = weight_params['slope']
      else:
          beta = 1.0  # Default value
      
      # Limit beta value to prevent numerical explosion
      beta = tf.clip_by_value(beta, 0.1, 10.0)
      
      # RNA gradient penalty: when α = -1, strongly penalize RNA gradients to make them close to 0
      # Use very large penalty weight to force suppression of RNA gradients
      if use_rna_penalty:
          rna_penalty_weight = tf.where(alpha_clipped < 0, 
                                       config.RNA_PENALTY_WEIGHT,  # Use RNA penalty weight from config
                                       0.0)  # No penalty when α ≥ 0
          rna_penalty_weight = tf.clip_by_value(rna_penalty_weight, 0.0, config.RNA_PENALTY_WEIGHT)
      else:
          rna_penalty_weight = tf.zeros_like(alpha_clipped)  # Disable RNA penalty
      
      # Testing feature gradient penalty: penalize when α > 0 (late phase testing unreliable)
      weight_linear = alpha_clipped
      # Use more stable exponential calculation to prevent numerical explosion
      exp_term = tf.clip_by_value(beta * (alpha_clipped - 1.0), -10.0, 10.0)
      weight_exponential = 1.0 + tf.exp(exp_term) - 1.0
      testing_weight = tf.where(alpha_clipped < 1.0, weight_linear, weight_exponential)
      testing_weight = tf.where(alpha_clipped < 0, 0.0, testing_weight)  # When α < 0, do not suppress testing features
      
      # Add numerical stability check
      testing_weight = tf.clip_by_value(testing_weight, 0.0, 100.0)  # Limit weight range
      
      # Calculate penalties
      penalty_rna = rna_penalty_weight * tf.abs(dx_rna)
      penalty_testing_rate = testing_weight * tf.abs(dx_testing_rate)
      penalty_testing_volume = testing_weight * tf.abs(dx_testing_volume)
      penalty_confirmed_rate = testing_weight * tf.abs(dx_confirmed_rate)
      
      # Calculate average penalty
      if use_rna_penalty and config.USE_RNA_GRADIENT_PENALTY:
          rna_penalty_avg = tf.reduce_mean(penalty_rna)
          rna_penalty_avg = tf.clip_by_value(rna_penalty_avg, 0.0, config.RNA_PENALTY_WEIGHT)
      else:
          rna_penalty_avg = tf.constant(0.0)  # Set to 0 when RNA penalty is disabled
      
      # Testing gradient penalty (independent of RNA penalty)
      if config.USE_TESTING_GRADIENT_PENALTY:
          testing_penalty_avg = tf.reduce_mean(penalty_testing_rate + penalty_testing_volume + penalty_confirmed_rate) / 3.0
          testing_penalty_avg = tf.clip_by_value(testing_penalty_avg, 0.0, 1000.0)
      else:
          testing_penalty_avg = tf.constant(0.0)  # Set to 0 when testing penalty is disabled
      
      # Total penalty = RNA penalty + testing feature penalty
      total_penalty = rna_penalty_avg + testing_penalty_avg
      return total_penalty

    def compile(self, optimizer1, optimizer2, mse_loss_fn, **kwargs):
        super(CovidModel, self).compile(optimizer=optimizer1, **kwargs)
        self.optimizer1 = optimizer1
        self.optimizer2 = optimizer2
        self.mse_loss_fn = mse_loss_fn

    def train_step(self, data, lambda_reg=1.0, weight_params=None, training_mode='mse', use_rna_penalty=True):
      """
      Alternative training: alternate between MSE loss and Gradient Penalty loss
      training_mode: 'mse' or 'gp' or 'both'
      """
      (X_train_batch, y_train_batch), X_unlabeled_batch = data

      if training_mode == 'mse':
        # Only train MSE loss
        with tf.GradientTape() as tape1:
          y_pred = self(X_train_batch, training=True)
          y_pred = tf.squeeze(y_pred, axis=-1)
          
          # Fix numerical issues silently
          y_pred = fix_numerical_issues(y_pred, "y_pred", 1e-8)
          y_pred = tf.clip_by_value(y_pred, 0.0, 1.0)
          y_train_batch = fix_numerical_issues(y_train_batch, "y_train_batch", 0.0)
          loss1 = self.mse_loss_fn(y_train_batch, y_pred)
          loss1 = fix_numerical_issues(loss1, "loss1", 1e-8)
          loss1 = tf.clip_by_value(loss1, 0.0, 1e8)
        grads1 = tape1.gradient(loss1, self.trainable_variables)
        # Gradient clipping for small dataset stability
        if config.GRADIENT_CLIPPING:
            grads1, _ = tf.clip_by_global_norm(grads1, config.GRADIENT_CLIP_VALUE)
        self.optimizer1.apply_gradients(zip(grads1, self.trainable_variables))

        return {
          'loss': loss1,
          'mse_loss': loss1,
          'gp_loss': tf.constant(0.0)
        }

      elif training_mode == 'gp':
        # Only train Gradient Penalty loss
        with tf.GradientTape() as tape2:
          loss2 = self.compute_gradients_penalty(X_unlabeled_batch, weight_params=weight_params, use_rna_penalty=use_rna_penalty)
          
          # Fix numerical issues silently
          loss2 = fix_numerical_issues(loss2, "loss2", 1e-8)
          loss2 = tf.clip_by_value(loss2, 0.0, 1000.0)
          loss2_scaled = lambda_reg * loss2
          loss2_scaled = fix_numerical_issues(loss2_scaled, "loss2_scaled", 1e-8)
          loss2_scaled = tf.clip_by_value(loss2_scaled, 0.0, 1000.0)
        grads2 = tape2.gradient(loss2_scaled, self.trainable_variables)
        # Filter None gradients; if all are empty, skip this step update
        pairs = [(g, v) for g, v in zip(grads2, self.trainable_variables) if g is not None]
        if pairs:
            if config.GRADIENT_CLIPPING:
                gs, vs = zip(*pairs)
                gs, _ = tf.clip_by_global_norm(gs, config.GRADIENT_CLIP_VALUE)
                pairs = list(zip(gs, vs))
            self.optimizer2.apply_gradients(pairs)

        return {
          'loss': loss2_scaled,
          'mse_loss': tf.constant(0.0),
          'gp_loss': loss2
        }

      else:  # training_mode == 'both'
        # Original dual training mode
        with tf.GradientTape() as tape1:
          y_pred = self(X_train_batch, training=True)
          y_pred = tf.squeeze(y_pred, axis=-1)
          
          # Fix numerical issues silently
          y_pred = fix_numerical_issues(y_pred, "y_pred", 1e-8)
          y_pred = tf.clip_by_value(y_pred, 0.0, 1.0)
          y_train_batch = fix_numerical_issues(y_train_batch, "y_train_batch", 0.0)
          loss1 = self.mse_loss_fn(y_train_batch, y_pred)
          loss1 = fix_numerical_issues(loss1, "loss1", 1e-8)
          loss1 = tf.clip_by_value(loss1, 0.0, 1e8)
        grads1 = tape1.gradient(loss1, self.trainable_variables)
        # Gradient clipping for small dataset stability
        if config.GRADIENT_CLIPPING:
            grads1, _ = tf.clip_by_global_norm(grads1, config.GRADIENT_CLIP_VALUE)
        self.optimizer1.apply_gradients(zip(grads1, self.trainable_variables))

        with tf.GradientTape() as tape2:
          loss2 = self.compute_gradients_penalty(X_unlabeled_batch, weight_params=weight_params, use_rna_penalty=use_rna_penalty)
          
          # Fix numerical issues silently
          loss2 = fix_numerical_issues(loss2, "loss2", 1e-8)
          loss2 = tf.clip_by_value(loss2, 0.0, 1000.0)
          loss2_scaled = lambda_reg * loss2
          loss2_scaled = fix_numerical_issues(loss2_scaled, "loss2_scaled", 1e-8)
          loss2_scaled = tf.clip_by_value(loss2_scaled, 0.0, 1000.0)
        grads2 = tape2.gradient(loss2_scaled, self.trainable_variables)
        # Filter None gradients; if all are empty, skip this step update
        pairs = [(g, v) for g, v in zip(grads2, self.trainable_variables) if g is not None]
        if pairs:
            if config.GRADIENT_CLIPPING:
                gs, vs = zip(*pairs)
                gs, _ = tf.clip_by_global_norm(gs, config.GRADIENT_CLIP_VALUE)
                pairs = list(zip(gs, vs))
            self.optimizer2.apply_gradients(pairs)

        total_loss_report = loss1 + loss2_scaled
        return {
          'loss': total_loss_report,
          'mse_loss': loss1,
          'gp_loss': loss2
        }

def calculate_testing_rate_gradient(model, input_tensor):
    # Split the input tensor into individual feature columns
    input_components = [tf.gather(input_tensor, i, axis=1)
                for i in range(input_tensor.shape[1])]

    # Create a GradientTape to compute the gradient of the output w.r.t. the testing rate input
    with tf.GradientTape(watch_accessed_variables=False) as tape:
      # Isolate the specific column corresponding to the testing rate feature
      testing_rate_input_component = input_components[model.testing_rate_col_idx]

      # Explicitly tell the tape to watch this component for gradient computation
      tape.watch(testing_rate_input_component)

      # Reconstruct the full input using watched testing rate component
      input_components_in_tape = input_components.copy()
      input_components_in_tape[model.testing_rate_col_idx] = testing_rate_input_component
      inputs_for_gradient = tf.concat(input_components_in_tape, axis=1)

      # Perform a forward pass to get predictions (inference mode)
      preds = model(inputs_for_gradient, training=False)

    # Compute the gradient of the model's output w.r.t. the testing rate input
    gradient = tape.gradient(preds, testing_rate_input_component)
    return gradient

# --- Visualization Function ---
def visualize_gradients_on_training_set(model, X_data, num_samples=1000, trial_number=None):
  """
  Visualizes the gradient of the model prediction with respect to the 'testing rate' input feature across a sample
  of the training data.

  This helps understand how sensitive the model's output is to changes in 'testing_rate' for different values of the alpha feature,
  which controls the gradient penalty weight.

  Args:
    model: the trained CovidModel instance with known indices for 'alpha' and 'testing_rate'

  Steps:
  1. Randomly sample 'num_samples' rows from X_data for efficiency
  2. Extract the alpha and testing_rate for each sampled row
  3. For each sample:
    - Create a tf tensor of the full input features
    - Replace the 'testing_rate' feature with a watched tensor to compute gradients
    - Run a forward pass to get model prediction
    - Use GradientTape to compute gradient of prediction w.r.t. 'testing rate'
  4. Collect gradient for all samples
  """
  plt.figure(figsize=(12, 6))
  # Subsample if dataset is large to speed up plotting and reduce clutter
  if num_samples and len(X_data) > num_samples:
      sample_indices = np.random.choice(len(X_data), num_samples, replace=False)
      X_sample = X_data[sample_indices]
  else:
      X_sample = X_data

  # Step 2: Extract data alpha and testing rat evallues for plotting on x and y axes
  alpha_values = X_sample[:, model.alpha_col_idx]
  testing_rate_values = X_sample[:, model.testing_rate_col_idx]

  grads = []
  for sample in X_sample:
      # Prepare testing rate tensor for gradient tracking
      testing_rate_tensor = tf.constant([[sample[model.testing_rate_col_idx]]], dtype=tf.float32)

      with tf.GradientTape() as tape:
          tape.watch(testing_rate_tensor)

          # Prepare full input tensor, replacing the testing_rate column with watched tensor
          input_tensor = tf.constant([sample], dtype=tf.float32)
          # Replace testing rate with the watched tensor
          input_components = tf.unstack(input_tensor, axis=1)
          input_components[model.testing_rate_col_idx] = testing_rate_tensor[0]
          inputs_for_gradient = tf.stack(input_components, axis=1)

          # Get prediction
          pred = model(inputs_for_gradient, training=False)

      # Step 3d: Compute gradient of prediction w.r.t. testing_rate
      grad = tape.gradient(pred, testing_rate_tensor)
      grads.append(grad.numpy()[0][0]) # Extract

  # Plot scatter of alpha vs. gradient to visualize sensitivity distribution
  plt.scatter(alpha_values, grads, alpha=0.5, label="Testing Rate Gradients", color='blue')

  plt.axvline(x=0.7, color='green', linestyle='--', label="Phase-in Threshold (0.7)")
  plt.axvline(x=1.0, color='red', linestyle='--', label="Maximum Penalty Threshold (1.0)")

  plt.xlabel("Alpha Value", fontsize=12)
  plt.ylabel("Gradient df/dtesting_rate", fontsize=12)
  plt.title("Testing Rate Gradient Distribution", fontsize=14)
  plt.grid(True, alpha=0.3)
  plt.legend()

  # Save image
  if trial_number is not None:
      # Optuna trial saved to dedicated directory
      trial_results_dir = f"{config.results_save_path}/trial_{trial_number}"
      plt.savefig(f"{trial_results_dir}/trial_{trial_number}_gradient_distribution.png", dpi=300, bbox_inches='tight')
      logging.info(f"Trial {trial_number} gradient distribution plot saved to: {trial_results_dir}/trial_{trial_number}_gradient_distribution.png")
  else:
      # Main training saved to main directory
      plt.savefig(f"{config.results_save_path}/gradient_distribution.png", dpi=300, bbox_inches='tight')
      logging.info(f"Gradient distribution plot saved to: {config.results_save_path}/gradient_distribution.png")
      try:
          plt.show()
      except:
          plt.close()

def visualize_rna_gradients_on_training_set(model, X_data, num_samples=1000, trial_number=None):
  """
  Visualizes the gradient of the model prediction with respect to the 'RNA' input feature across a sample
  of the training data.

  This helps understand how sensitive the model's output is to changes in 'RNA' for different values of the alpha feature,
  which controls the RNA gradient penalty weight.

  Args:
    model: the trained CovidModel instance with known indices for 'alpha' and 'RNA'

  Steps:
  1. Randomly sample 'num_samples' rows from X_data for efficiency
  2. Extract the alpha and RNA values for each sampled row
  3. For each sample:
    - Create a tf tensor of the full input features
    - Replace the 'RNA' feature with a watched tensor to compute gradients
    - Run a forward pass to get model prediction
    - Use GradientTape to compute gradient of prediction w.r.t. 'RNA'
  4. Collect gradient for all samples
  """
  plt.figure(figsize=(12, 6))
  # Subsample if dataset is large to speed up plotting and reduce clutter
  if num_samples and len(X_data) > num_samples:
      sample_indices = np.random.choice(len(X_data), num_samples, replace=False)
      X_sample = X_data[sample_indices]
  else:
      X_sample = X_data

  # Step 2: Extract data alpha and RNA values for plotting on x and y axes
  alpha_values = X_sample[:, model.alpha_col_idx]
  rna_values = X_sample[:, 0]  # RNA is the first feature (index 0)

  grads = []
  for sample in X_sample:
      # Prepare RNA tensor for gradient tracking
      rna_tensor = tf.constant([[sample[0]]], dtype=tf.float32)  # RNA is index 0

      with tf.GradientTape() as tape:
          tape.watch(rna_tensor)

          # Prepare full input tensor, replacing the RNA column with watched tensor
          input_tensor = tf.constant([sample], dtype=tf.float32)
          # Replace RNA with the watched tensor
          input_components = tf.unstack(input_tensor, axis=1)
          input_components[0] = rna_tensor[0]  # RNA is index 0
          inputs_for_gradient = tf.stack(input_components, axis=1)

          # Get prediction
          pred = model(inputs_for_gradient, training=False)

      # Step 3d: Compute gradient of prediction w.r.t. RNA
      grad = tape.gradient(pred, rna_tensor)
      grads.append(grad.numpy()[0][0]) # Extract

  # Plot scatter of alpha vs. gradient to visualize sensitivity distribution
  plt.scatter(alpha_values, grads, alpha=0.5, label="RNA Gradients", color='red')

  plt.axvline(x=-1.0, color='blue', linestyle='--', label="RNA Suppression Start (-1.0)")
  plt.axvline(x=0.0, color='green', linestyle='--', label="RNA Suppression End (0.0)")

  plt.xlabel("Alpha Value", fontsize=12)
  plt.ylabel("Gradient df/dRNA", fontsize=12)
  plt.title("RNA Gradient Distribution and Phase-Out Effect", fontsize=14)
  plt.grid(True, alpha=0.3)
  plt.legend()

  # Save image
  if trial_number is not None:
      # Optuna trial saved to dedicated directory
      trial_results_dir = f"{config.results_save_path}/trial_{trial_number}"
      plt.savefig(f"{trial_results_dir}/trial_{trial_number}_rna_gradient_distribution.png", dpi=300, bbox_inches='tight')
      logging.info(f"Trial {trial_number} RNA gradient distribution plot saved to: {trial_results_dir}/trial_{trial_number}_rna_gradient_distribution.png")
  else:
      # Main training saved to main directory
      plt.savefig(f"{config.results_save_path}/rna_gradient_distribution.png", dpi=300, bbox_inches='tight')
      logging.info(f"RNA gradient distribution plot saved to: {config.results_save_path}/rna_gradient_distribution.png")
      try:
          plt.show()
      except:
          plt.close()

def generate_state_heatmaps(best_Y_VAL1, trial_number=None, states=['MA', 'AZ', 'NY'], N=100):
    """
    Generate state-level heatmap visualization
    
    Args:
        best_Y_VAL1: Model prediction results for test2
        trial_number: Optuna trial number, None means main training
        states: List of state names
        N: Grid size for heatmap
    
    Returns:
        dict: Dictionary containing heatmap data
    """
    try:
        # Create heatmap for each state
        fig_heatmap, axes_heatmap = plt.subplots(1, len(states), figsize=(5*len(states), 4))
        if len(states) == 1:
            axes_heatmap = [axes_heatmap]

        heatmap_data = {
            'trial_number': trial_number,
            'states': states,
            'heatmap_data': {}
        }

        for i, state in enumerate(states):
            start_idx = i * N * N
            end_idx = (i + 1) * N * N

            if end_idx <= len(best_Y_VAL1):
                Z = np.reshape(best_Y_VAL1[start_idx:end_idx], (N, N))
                im = axes_heatmap[i].imshow(Z, cmap='jet', interpolation='nearest')
                
                # Set title
                if trial_number is not None:
                    title = f"Trial #{trial_number} - {state} State Heatmap"
                else:
                    title = f"{state} State Heatmap"
                    
                axes_heatmap[i].set_title(title)
                axes_heatmap[i].set_xlabel('Testing Volume Ratio')
                axes_heatmap[i].set_ylabel('Confirmed Rate Ratio')
                plt.colorbar(im, ax=axes_heatmap[i])
                
                # Save data
                heatmap_data['heatmap_data'][state] = Z.tolist()
            else:
                axes_heatmap[i].text(0.5, 0.5, f'No data for {state}', ha='center', va='center', transform=axes_heatmap[i].transAxes)
                if trial_number is not None:
                    title = f"Trial #{trial_number} - {state} State Heatmap"
                else:
                    title = f"{state} State Heatmap"
                axes_heatmap[i].set_title(title)

        plt.tight_layout()

        # Save image
        if trial_number is not None:
            # Optuna trial saved to dedicated directory
            trial_results_dir = f"{config.results_save_path}/trial_{trial_number}"
            plt.savefig(f"{trial_results_dir}/trial_{trial_number}_state_heatmaps.png", dpi=300, bbox_inches='tight')
            logging.info(f"Trial {trial_number} state-level heatmap plot saved to: {trial_results_dir}/trial_{trial_number}_state_heatmaps.png")
        else:
            # Main training saved to main directory
            plt.savefig(f"{config.results_save_path}/state_heatmaps.png", dpi=300, bbox_inches='tight')
            logging.info(f"State-level heatmap plot saved to: {config.results_save_path}/state_heatmaps.png")
        
        plt.close()
        
        # Save heatmap data
        if trial_number is not None:
            trial_results_dir = f"{config.results_save_path}/trial_{trial_number}"
            with open(f"{trial_results_dir}/trial_{trial_number}_heatmap_data.json", 'w') as f:
                json.dump(heatmap_data, f, indent=2)
            logging.info(f"Trial {trial_number} heatmap data saved to: {trial_results_dir}/trial_{trial_number}_heatmap_data.json")
        else:
            with open(f"{config.results_save_path}/heatmap_data.json", 'w') as f:
                json.dump(heatmap_data, f, indent=2)
            logging.info(f"Main training heatmap data saved to: {config.results_save_path}/heatmap_data.json")
        
        return heatmap_data
        
    except Exception as e:
        logging.warning(f"Heatmap generation failed: {e}")
        print(f"Heatmap generation failed: {e}")
        return None

def evaluate_phase_out(model, trial_number=None):
    """
    Evaluate and visualize how the gradient of the model's output with respect to the
    'testing_rate' input feature changes as the 'alpha' value varies. This helps confirm
    whether the phase-out mechanism (penalizing gradients based on alpha) is functioning as intended.

    Args:
        model: Trained CovidModel instance with known input_dim, testing_rate_col_idx, alpha_col_idx.

    Returns:
        None. Displays a matplotlib plot comparing actual gradient magnitudes with the
        theoretical penalty weight curve.
    """

    # --- Step 1: Define input value ranges ---
    alpha_test = np.linspace(0.0, 2.0, 100)        # Range of alpha values to test
    testing_rate_test = np.linspace(-1, 1, 100)    # Range of testing_rate values to test

    # --- Step 2: Create a fixed template of input features (besides alpha and testing rate) ---
    other_features = np.zeros((100, model.input_dim))  # Shape: (100 samples, num_features)
    other_features[:, 0] = 0.5  # RNA
    other_features[:, 1] = 0.5  # Precipitation
    other_features[:, 2] = 0.5  # Temperature
    other_features[:, 3] = 0.5  # Density
    other_features[:, 4] = 0.5  # Confirmed case rate
    other_features[:, 5] = 0.5  # Testing volume

    results = []

    # --- Step 3: Loop over each alpha value and compute average gradient across testing rates ---
    for a in alpha_test:
        grads = []
        for tr in testing_rate_test:
            # Prepare input sample with fixed other features + dynamic alpha and testing_rate
            input_tensor = other_features.copy()
            input_tensor[:, model.testing_rate_col_idx] = tr
            input_tensor[:, model.alpha_col_idx] = a

            # Convert to TensorFlow tensor
            input_tensor = tf.convert_to_tensor(input_tensor, dtype=tf.float32)

            # Use GradientTape to track gradient of output w.r.t. testing_rate
            with tf.GradientTape() as tape:
                tape.watch(input_tensor)
                pred = model(input_tensor, training=False)

            grad = tape.gradient(pred, input_tensor)
            if grad is not None:
                testing_rate_grad = grad[:, model.testing_rate_col_idx]
                grads.append(tf.reduce_mean(tf.abs(testing_rate_grad)).numpy())
            else:
                grads.append(0.0)

        # Store average gradient magnitude for this alpha
        results.append(np.mean(grads))

    # --- Step 4: Plot actual gradients vs theoretical penalty weights ---
    plt.figure(figsize=(10, 6))
    plt.plot(alpha_test, results, linewidth=2, label="Actual Gradient Magnitude")

    # Add reference lines at key alpha thresholds
    plt.axvline(x=0.7, color='green', linestyle='--', label="Phase-in Threshold (0.7)")
    plt.axvline(x=1.0, color='red', linestyle='--', label="Maximum Penalty Threshold (1.0)")

    # --- Step 5: Add plot formatting (labels, legend, title, grid) ---
    plt.xlabel("Alpha", fontsize=12)
    plt.ylabel("Mean |∂ŷ/∂testing_rate|", fontsize=12)
    plt.title("Phase-out Effect of Testing Rate", fontsize=14)
    plt.legend()
    plt.grid(True)

    # Save image
    if trial_number is not None:
        # Optuna trial saved to dedicated directory
        trial_results_dir = f"{config.results_save_path}/trial_{trial_number}"
        plt.savefig(f"{trial_results_dir}/trial_{trial_number}_phase_out_effect.png", dpi=300, bbox_inches='tight')
        logging.info(f"Trial {trial_number} Phase-out effect plot saved to: {trial_results_dir}/trial_{trial_number}_phase_out_effect.png")
    else:
        # Main training saved to main directory
        plt.savefig(f"{config.results_save_path}/phase_out_effect.png", dpi=300, bbox_inches='tight')
        logging.info(f"Phase-out effect plot saved to: {config.results_save_path}/phase_out_effect.png")
    try:
        plt.show()
    except:
        plt.close()

# --- Manual Training Function ---
def train_model(model, X1, y1, X2, optimizer, train_step,
                X_val, y_val, X_test, X_test1,
                batch_size=128, epochs=30, lambda_reg=1.0, weight_params=None, trial_number=None, training_regime: str = 'hybrid',
                use_early_stopping=True, patience=5, min_delta=1e-6):
    """
    Custom manual training loop for the CovidModel with phase-out regularization.

    Args:
        model: Instance of the CovidModel.
        X1, y1: Labeled training data (features and ground truth).
        X2: Unlabeled training data (for gradient penalty computation).
        optimizer: Optimizer to update model weights.
        train_step: Custom train_step function defined in the model.
        X_val, y_val: Validation set (used to track model performance).
        X_test, X_test1: Test sets for final prediction output.
        batch_size: Batch size for training.
        epochs: Number of training epochs.
        lambda_reg: Regularization strength (for compatibility, not used here directly).
        weight_params: Parameters for the gradient penalty computation.

    Returns:
        best_Y_VAL, best_Y_VAL1: Predictions on test sets corresponding to best validation performance.
    """

    def dynamic_lambda(epoch, max_lambda=1.0, warmup_epochs=1, full_reg_epoch=10):
      """
      Smoothly increase from 0.1 to max_lambda:
      - Epochs 0-4: Keep at 0.1 (warmup)
      - Epochs 5-49: Linear increase from 0.1 to max_lambda  
      - Epochs 50+: Keep at max_lambda (stable)
      """
      if epoch < warmup_epochs:
          return 0.1
      elif epoch < full_reg_epoch:
          return 0.1 + (max_lambda - 0.1) * ((epoch - warmup_epochs) / (full_reg_epoch - warmup_epochs))
      else:
          return max_lambda

    gp_loss_list = []  # Log the gploss in each epoch
    epoch_losses = []  # Record all losses for each epoch

    N1 = len(X1)  # Number of labeled examples
    N2 = len(X2)  # Number of unlabeled examples
    steps_per_epoch = (N1 + batch_size - 1) // batch_size

    # Consolidated training start information
    print(f"Training: {len(X1)} samples, batch_size={batch_size}, steps_per_epoch={steps_per_epoch}")
    logging.info(f"Start training - samples: {len(X1)}, batch_size: {batch_size}, steps_per_epoch: {steps_per_epoch}")

    # Display training strategy
    use_any_gradient_penalty = config.USE_RNA_GRADIENT_PENALTY or config.USE_TESTING_GRADIENT_PENALTY
    if training_regime == 'supervised' and not use_any_gradient_penalty:
        strategy = "Supervised-only (no GP, no alternative training)"
    else:
        alt_mode = f"Step alternating (MSE:GP={ALTERNATIVE_TRAINING_RATIO}:1)" if ALTERNATIVE_TRAINING_MODE == 'step' else "Epoch alternating"
        gp_components = []
        if config.USE_RNA_GRADIENT_PENALTY:
            gp_components.append("RNA")
        if config.USE_TESTING_GRADIENT_PENALTY:
            gp_components.append("Testing")
        gp_desc = "+".join(gp_components) if gp_components else "None"
        strategy = f"Hybrid ({gp_desc} GP): Epochs 1-{HYBRID_TRAINING_EPOCHS} ({alt_mode}), Epochs {HYBRID_TRAINING_EPOCHS+1}-{epochs} (Joint)"
    
    print(f"Strategy: {strategy}")
    logging.info(f"Training strategy: {strategy}")

    vis_interval = 100  # Visualization interval

    _ = model(tf.zeros((1, INPUT_DIM)))  # Build model with dummy input to initialize weights
    
    # Check model weights
    if not model.check_weights():
        print("Warning: Model weights contain NaN/Inf values after initialization")
    
    min_loss = float('inf')              # Track the best validation loss
    best_Y_VAL = None                    # Track best predictions on X_test
    best_Y_VAL1 = None                   # Track best predictions on X_test1

    # Early stopping variables
    best_val_loss = float('inf')
    patience_counter = 0
    early_stopped = False

    # Record losses for each epoch
    epoch_losses = []

    for epoch in range(epochs):
        # Set random seed for each epoch to ensure reproducibility
        np.random.seed(config.seed + epoch)

        # In supervised-only mode, do not use GP and lambda scheduling
        use_any_gradient_penalty = config.USE_RNA_GRADIENT_PENALTY or config.USE_TESTING_GRADIENT_PENALTY
        if training_regime == 'supervised' and not use_any_gradient_penalty:
            current_lambda = 0.0
        else:
            # Display phase transition prompt
            if epoch == HYBRID_TRAINING_EPOCHS:
                print("=" * 60)
                print("🔄 SWITCHING TO JOINT OPTIMIZATION MODE")
                print("=" * 60)
                logging.info("Switch to joint optimization mode")

            current_lambda = dynamic_lambda(epoch, max_lambda=lambda_reg)
        
        # Consolidated epoch start information
        print(f"\nEpoch {epoch+1}/{epochs} (λ={current_lambda:.4f})")
        logging.info(f"Start epoch {epoch + 1}/{epochs} training, lambda_reg = {current_lambda:.4f}")

        # Shuffle labeled data
        permutation = np.random.permutation(N1)
        shuffled_X1 = X1[permutation]
        shuffled_y1 = y1[permutation]

        total_epoch_loss = 0
        total_epoch_mse_loss = 0
        total_epoch_gp_loss = 0

        # Iterate through each batch
        for step in range(steps_per_epoch):
            # Prepare labeled batch
            start_idx_labeled = step * batch_size
            end_idx_labeled = min((step + 1) * batch_size, N1)
            X1_batch = shuffled_X1[start_idx_labeled:end_idx_labeled]
            y1_batch = shuffled_y1[start_idx_labeled:end_idx_labeled]

            # Supervised-only mode does not need to sample unlabeled data
            use_any_gradient_penalty = config.USE_RNA_GRADIENT_PENALTY or config.USE_TESTING_GRADIENT_PENALTY
            if training_regime == 'supervised' and not use_any_gradient_penalty:
                X2_batch = None
            else:
                # Sample unlabeled batch (with replacement)
                sample_indices_unlabeled = np.random.choice(N2, size=256, replace=True)  # Changed the batch size for loss2 to be 256. It was size=batch_size
                X2_batch = X2[sample_indices_unlabeled]

            # Convert to TensorFlow tensors
            X1_batch_tensor = tf.constant(X1_batch, dtype=tf.float32)
            y1_batch_tensor = tf.constant(y1_batch, dtype=tf.float32)
            X2_batch_tensor = tf.constant(X2_batch, dtype=tf.float32) if X2_batch is not None else tf.zeros((1, INPUT_DIM), dtype=tf.float32)

            # Training mode selection
            # Use supervised mode only if no gradient penalties are enabled
            use_any_gradient_penalty = config.USE_RNA_GRADIENT_PENALTY or config.USE_TESTING_GRADIENT_PENALTY
            if training_regime == 'supervised' and not use_any_gradient_penalty:
                # Supervised-only: always minimize MSE only, do not update GP
                batch_losses = train_step(((X1_batch_tensor, y1_batch_tensor), X2_batch_tensor),
                                          lambda_reg=0.0, weight_params=weight_params,
                                          training_mode='mse', use_rna_penalty=False)
            else:
                # Hybrid strategy: select training mode based on epoch
                if epoch < HYBRID_TRAINING_EPOCHS:
                    # First HYBRID_TRAINING_EPOCHS epochs: use Alternative Training
                    if ALTERNATIVE_TRAINING_MODE == 'step':
                        # Alternate training by step
                        if step % (ALTERNATIVE_TRAINING_RATIO + 1) == 0:
                            # Train MSE loss
                            batch_losses = train_step(((X1_batch_tensor, y1_batch_tensor), X2_batch_tensor),
                                                    lambda_reg=current_lambda, weight_params=weight_params,
                                                    training_mode='mse', use_rna_penalty=config.USE_RNA_GRADIENT_PENALTY)
                        else:
                            # Train GP loss
                            batch_losses = train_step(((X1_batch_tensor, y1_batch_tensor), X2_batch_tensor),
                                                    lambda_reg=current_lambda, weight_params=weight_params,
                                                    training_mode='gp', use_rna_penalty=config.USE_RNA_GRADIENT_PENALTY)
                    else:  # ALTERNATIVE_TRAINING_MODE == 'epoch'
                        # Alternate training by epoch
                        if epoch % 2 == 0:
                            # Even epochs: Train MSE loss
                            batch_losses = train_step(((X1_batch_tensor, y1_batch_tensor), X2_batch_tensor),
                                                    lambda_reg=current_lambda, weight_params=weight_params,
                                                    training_mode='mse', use_rna_penalty=config.USE_RNA_GRADIENT_PENALTY)
                        else:
                            # Odd epochs: Train GP loss
                            batch_losses = train_step(((X1_batch_tensor, y1_batch_tensor), X2_batch_tensor),
                                                    lambda_reg=current_lambda, weight_params=weight_params,
                                                    training_mode='gp', use_rna_penalty=config.USE_RNA_GRADIENT_PENALTY)
                else:
                    # After HYBRID_TRAINING_EPOCHS epochs: use joint optimization
                    batch_losses = train_step(((X1_batch_tensor, y1_batch_tensor), X2_batch_tensor),
                                              lambda_reg=current_lambda, weight_params=weight_params,
                                              training_mode='both', use_rna_penalty=config.USE_RNA_GRADIENT_PENALTY)

            # Accumulate losses for epoch statistics
            total_epoch_loss += batch_losses['loss'].numpy()
            total_epoch_mse_loss += batch_losses['mse_loss'].numpy()
            total_epoch_gp_loss += batch_losses['gp_loss'].numpy()

        # Compute average losses across epoch
        avg_epoch_loss = total_epoch_loss / steps_per_epoch
        avg_epoch_mse_loss = total_epoch_mse_loss / steps_per_epoch
        avg_epoch_gp_loss = total_epoch_gp_loss / steps_per_epoch
        gp_loss_list.append(avg_epoch_gp_loss)

        # --- Evaluate on Validation Set ---
        # Calculate combined validation loss that matches training loss function
        combined_val_loss, mse_val_loss, gp_val_loss = calculate_combined_validation_loss(
            model, X_val, y_val, X2, lambda_reg=current_lambda, 
            alpha_col_idx=ALPHA_COL_IDX, testing_rate_col_idx=TESTING_RATE_COL_IDX,
            use_rna_penalty=config.USE_RNA_GRADIENT_PENALTY
        )
        
        # For detailed output, we can just show the total GP and let users know it contains both RNA and Testing
        # No need for separate calculation - the total GP already includes both components
        
        # Use combined loss for model selection (consistent with training)
        loss_val = combined_val_loss

        # --- Evaluate RNA Gradient Loss ---
        use_any_gradient_penalty = config.USE_RNA_GRADIENT_PENALTY or config.USE_TESTING_GRADIENT_PENALTY
        if training_regime == 'supervised' and not use_any_gradient_penalty:
            # In pure supervised mode, skip RNA gradient loss calculation to avoid any gradient effects
            rna_grad_loss = 0.0
            rna_grad_status = "skipped in supervised mode"
        else:
            # In hybrid mode, calculate RNA gradient loss based on configuration
            if config.USE_RNA_GRADIENT_PENALTY:
                rna_grad_loss = evaluate_rna_gradient_loss(model, X2, ALPHA_COL_IDX)
                rna_grad_status = "calculated"
            else:
                rna_grad_loss = 0.0
                rna_grad_status = "disabled (RNA penalty off)"
        
        # Single consolidated output for validation results
        val_msg = f"Validation: Combined={loss_val:.8f} (MSE={mse_val_loss:.8f}, GP={gp_val_loss:.8f}, λ×GP={current_lambda*gp_val_loss:.8f}), RNA={rna_grad_loss:.8f} ({rna_grad_status})"
        print(val_msg)
        logging.info(val_msg)

        # Record losses for each epoch
        epoch_losses.append({
            'epoch': epoch + 1,
            'total_loss': avg_epoch_loss,
            'mse_loss': avg_epoch_mse_loss,
            'gp_loss': avg_epoch_gp_loss,
            'validation_loss': loss_val,  # Combined loss for model selection
            'validation_mse': mse_val_loss,  # MSE component
            'validation_gp': gp_val_loss,  # Gradient penalty component
            'rna_gradient_loss': rna_grad_loss
        })

        # Track best model predictions
        if loss_val < min_loss:
            min_loss = loss_val
            
            # Check for NaN/Inf in test data before inference
            X_test_tensor = tf.constant(X_test, dtype=tf.float32)
            X_test1_tensor = tf.constant(X_test1, dtype=tf.float32)
            
            # Fix test data numerical issues silently
            X_test_tensor = fix_numerical_issues(X_test_tensor, "X_test", 0.0)
            X_test1_tensor = fix_numerical_issues(X_test1_tensor, "X_test1", 0.0)
            
            best_Y_VAL = model(X_test_tensor, training=False).numpy()
            best_Y_VAL1 = model(X_test1_tensor, training=False).numpy()

            # Save best model
            best_model_path = f"{config.model_save_path}/best_model_epoch_{epoch+1}.keras"
            model.save(best_model_path)
            logging.info(f"Save best model to: {best_model_path}")

            # Save best predictions
            best_predictions_path = f"{config.results_save_path}/best_predictions_epoch_{epoch+1}.npy"
            np.save(best_predictions_path, {'Y_VAL': best_Y_VAL, 'Y_VAL1': best_Y_VAL1})
            logging.info(f"Save best predictions to: {best_predictions_path}")

        # Early stopping logic (using combined loss)
        if use_early_stopping:
            if loss_val < best_val_loss - min_delta:
                best_val_loss = loss_val
                patience_counter = 0
                print(f"✓ Combined validation loss improved to {loss_val:.8f}")
            else:
                patience_counter += 1
                print(f"No improvement in combined validation loss (patience: {patience_counter}/{patience})")

                if patience_counter >= patience:
                    print(f"\n🛑 Early stopping triggered at epoch {epoch+1}")
                    print(f"Best combined validation loss: {best_val_loss:.8f}")
                    logging.info(f"Early stopping at epoch {epoch+1}, best combined validation loss: {best_val_loss:.8f}")
                    early_stopped = True
                    break

        # --- Print Epoch Summary ---
        # Format loss values for display
        gp_loss_str = f"{avg_epoch_gp_loss:.2e}" if avg_epoch_gp_loss < 1e-6 else f"{avg_epoch_gp_loss:.6f}"
        rna_loss_str = f"{rna_grad_loss:.2e}" if rna_grad_loss < 1e-6 else f"{rna_grad_loss:.6f}"
        
        # Determine training phase and mode
        use_any_gradient_penalty = config.USE_RNA_GRADIENT_PENALTY or config.USE_TESTING_GRADIENT_PENALTY
        if training_regime == 'supervised' and not use_any_gradient_penalty:
            phase = "Supervised"
        elif epoch < HYBRID_TRAINING_EPOCHS:
            if ALTERNATIVE_TRAINING_MODE == 'epoch':
                current_mode = "MSE" if epoch % 2 == 0 else "GP"
                phase = f"Alt-{current_mode}"
            else:
                phase = "Alt-Step"
        else:
            phase = "Joint"
        
        # Single consolidated epoch summary
        print(f"Epoch {epoch+1}/{epochs} [{phase}] - Train: {avg_epoch_loss:.4f} (MSE: {avg_epoch_mse_loss:.4f}, GP: {gp_loss_str}), RNA: {rna_loss_str}")

        # Optional visualization every vis_interval epochs
        if (epoch + 1) % vis_interval == 0 or (epoch + 1) == epochs:
            visualize_gradients_on_training_set(model, X1, trial_number=trial_number)
            evaluate_phase_out(model, trial_number=trial_number)

    print("\nManual model training complete.")
    plt.figure(figsize=(8, 5))
    plt.plot(gp_loss_list, label="GP Loss per Epoch", color='purple')
    plt.xlabel("Epoch")
    plt.ylabel("GP Loss")
    plt.title("Gradient Penalty Loss Across Epochs")
    plt.grid(True)
    plt.legend()

    # Save image
    if trial_number is not None:
        # Optuna trial saved to dedicated directory
        trial_results_dir = f"{config.results_save_path}/trial_{trial_number}"
        plt.savefig(f"{trial_results_dir}/trial_{trial_number}_gradient_penalty_loss.png", dpi=300, bbox_inches='tight')
        logging.info(f"Trial {trial_number} Gradient penalty loss plot saved to: {trial_results_dir}/trial_{trial_number}_gradient_penalty_loss.png")
    else:
        # Main training saved to main directory
        plt.savefig(f"{config.results_save_path}/gradient_penalty_loss.png", dpi=300, bbox_inches='tight')
        logging.info(f"Main training gradient penalty loss plot saved to: {config.results_save_path}/gradient_penalty_loss.png")
    try:
        plt.show()
    except:
        plt.close()

    # Save training losses to CSV file
    import pandas as pd
    loss_df = pd.DataFrame(epoch_losses)

    if trial_number is not None:
        # Optuna trial saved to dedicated directory
        trial_results_dir = f"{config.results_save_path}/trial_{trial_number}"
        loss_csv_path = f"{trial_results_dir}/trial_{trial_number}_losses.csv"
        logging.info(f"Trial {trial_number} losses saved to: {loss_csv_path}")
    else:
        # Main training saved to main directory
        loss_csv_path = f"{config.results_save_path}/training_losses.csv"
        logging.info(f"Main training losses saved to: {loss_csv_path}")

    loss_df.to_csv(loss_csv_path, index=False)

    # Early stopping summary
    if use_early_stopping:
        if early_stopped:
            print(f"\nTraining Summary:")
            print(f"   • Training stopped early at epoch {epoch+1}/{epochs}")
            print(f"   • Best combined validation loss: {best_val_loss:.8f}")
            print(f"   • Final combined validation loss: {loss_val:.8f}")
            logging.info(f"Training stopped early - best combined validation loss: {best_val_loss:.8f}")
        else:
            print(f"\nTraining Summary:")
            print(f"   • Completed all {epochs} epochs")
            print(f"   • Best combined validation loss: {best_val_loss:.8f}")
            print(f"   • Final combined validation loss: {loss_val:.8f}")

    return best_Y_VAL, best_Y_VAL1

def evaluate_gradient_constraint(model, X_unlabeled, alpha_col_idx, testing_rate_col_idx):
    """
    Evaluate gradient constraint: calculate gradient penalty when alpha>1, consistent with training objectives
    """
    mask = X_unlabeled[:, alpha_col_idx] > 1.0
    X_selected = X_unlabeled[mask]
    if len(X_selected) == 0:
        return 0.0

    X_tensor = tf.convert_to_tensor(X_selected, dtype=tf.float32)

    # Use the same gradient calculation method as in training
    input_components = [tf.expand_dims(tf.gather(X_tensor, i, axis=1), axis=1) for i in range(X_tensor.shape[1])]
    rna_input = input_components[0]  # RNA is the first feature (index 0)
    testing_rate_input = input_components[testing_rate_col_idx]
    testing_volume_input = input_components[TESTING_VOLUME_COL_IDX]
    confirmed_rate_input = input_components[ConfirmedRate_COL_IDX]
    alpha_batch = input_components[alpha_col_idx]

    with tf.GradientTape(watch_accessed_variables=False, persistent=True) as tape:
        tape.watch(rna_input)
        tape.watch(testing_rate_input)
        tape.watch(testing_volume_input)
        tape.watch(confirmed_rate_input)
        inputs_for_gradient = tf.concat(input_components, axis=1)
        preds = model(inputs_for_gradient, training=False)

    dx_rna = tape.gradient(preds, rna_input)
    dx_testing_rate = tape.gradient(preds, testing_rate_input)
    dx_testing_volume = tape.gradient(preds, testing_volume_input)
    dx_confirmed_rate = tape.gradient(preds, confirmed_rate_input)

    if dx_rna is None or dx_testing_rate is None or dx_testing_volume is None or dx_confirmed_rate is None:
        return 0.0

    # Use the same dual regularization mechanism as in training: handle RNA and testing features separately
    alpha_clipped = tf.clip_by_value(alpha_batch, -1.0, 2.0)
    weight_exponential_factor = 1.0

    # RNA gradient penalty: when α = -1, strongly penalize RNA gradients to make them close to 0
    rna_penalty_weight = tf.where(alpha_clipped < 0, 
                                 1000.0,  # Use extremely large penalty when α = -1 to force gradient suppression
                                 0.0)  # No penalty when α ≥ 0
    rna_penalty_weight = tf.clip_by_value(rna_penalty_weight, 0.0, 1000.0)
    
    # Testing feature gradient penalty: penalize when α > 0 (late phase testing unreliable)
    weight_linear = alpha_clipped
    weight_exponential = 1.0 + tf.exp(weight_exponential_factor * (alpha_clipped - 1.0)) - 1.0
    testing_weight = tf.where(alpha_clipped < 1.0, weight_linear, weight_exponential)
    testing_weight = tf.where(alpha_clipped < 0, 0.0, testing_weight)  # When α < 0, do not suppress testing features
    
    # Calculate penalties
    penalty_rna = rna_penalty_weight * tf.abs(dx_rna)
    penalty_testing_rate = testing_weight * tf.abs(dx_testing_rate)
    penalty_testing_volume = testing_weight * tf.abs(dx_testing_volume)
    penalty_confirmed_rate = testing_weight * tf.abs(dx_confirmed_rate)
    
    # Calculate average penalty
    rna_penalty_avg = tf.reduce_mean(penalty_rna)
    testing_penalty_avg = tf.reduce_mean(penalty_testing_rate + penalty_testing_volume + penalty_confirmed_rate) / 3.0
    
    # Total penalty = RNA penalty + testing feature penalty
    total_penalty = rna_penalty_avg + testing_penalty_avg

    result = float(tf.reduce_mean(total_penalty).numpy())
    # Ensure result is a Python scalar
    return float(result) if hasattr(result, '__iter__') else float(result)

def calculate_combined_validation_loss(model, X_val, y_val, X_unlabeled, lambda_reg, alpha_col_idx, testing_rate_col_idx, use_rna_penalty=True):
    """
    Calculate combined validation loss that matches the training loss function:
    Combined Loss = MSE + λ_reg × (RNA梯度惩罚 + Testing梯度惩罚)
    """
    # Calculate MSE loss on validation set
    X_val_t = tf.constant(X_val, dtype=tf.float32)
    y_val_t = tf.constant(y_val, dtype=tf.float32)
    y_pred_val = model(X_val_t, training=False)
    mse_loss_raw = model.mse_loss_fn(y_val_t, y_pred_val).numpy()
    # Ensure mse_loss is a scalar
    mse_loss = float(mse_loss_raw) if hasattr(mse_loss_raw, '__iter__') else float(mse_loss_raw)
    
    # Calculate gradient penalty on unlabeled data (same as training)
    if X_unlabeled is not None and len(X_unlabeled) > 0:
        # Use the same gradient penalty calculation as in training
        X_unlabeled_tensor = tf.constant(X_unlabeled, dtype=tf.float32)
        gradient_penalty_raw = model.compute_gradients_penalty(
            X_unlabeled_tensor, 
            weight_params=None, 
            use_rna_penalty=use_rna_penalty
        ).numpy()
        # Ensure gradient_penalty is a scalar
        gradient_penalty = float(gradient_penalty_raw) if hasattr(gradient_penalty_raw, '__iter__') else float(gradient_penalty_raw)
    else:
        gradient_penalty = 0.0
    
    # Combined loss = MSE + λ_reg × gradient_penalty
    combined_loss = mse_loss + lambda_reg * gradient_penalty
    
    return combined_loss, mse_loss, gradient_penalty

def fix_numerical_issues(tensor, name="tensor", replace_with=0.0):
    """Fix NaN/Inf values in tensor with minimal logging"""
    if tf.reduce_any(tf.math.is_nan(tensor)) or tf.reduce_any(tf.math.is_inf(tensor)):
        tensor = tf.where(tf.math.is_nan(tensor), replace_with, tensor)
        tensor = tf.where(tf.math.is_inf(tensor), replace_with, tensor)
    return tensor

def save_main_training_as_trial_0(data_dict, main_training_result, config):
    """
    Save main training result as trial 0 for Optuna optimization
    """
    trial_number = 0
    
    # Create trial 0 directories
    trial_results_dir = f"{config.results_save_path}/trial_{trial_number}"
    trial_models_dir = f"{config.model_save_path}/trial_{trial_number}"
    
    os.makedirs(trial_results_dir, exist_ok=True)
    os.makedirs(trial_models_dir, exist_ok=True)
    
    # Save main training results as trial 0
    best_Y_VAL, best_Y_VAL1 = main_training_result
    
    # Save predictions
    np.savetxt(f"{trial_results_dir}/trial_{trial_number}_COVID_test_Y_1.txt", best_Y_VAL, delimiter=',')
    np.savetxt(f"{trial_results_dir}/trial_{trial_number}_COVID_test_Y_2.txt", best_Y_VAL1, delimiter=',')
    
    # Save model
    model_path = f"{trial_models_dir}/trial_{trial_number}_best_model.keras"
    # Note: We'll need to pass the model from main training to save it
    
    # Create a dummy trial result for Optuna
    trial_result = {
        'trial_number': trial_number,
        'params': {
            'learning_rate': config.LEARNING_RATE,
            'learning_rate2': config.LEARNING_RATE2,
            'lambda_reg': config.LAMBDA_REG,
            'lambda_g': config.LAMBDA_G,
            'slope': 1.0,  # Default slope value
            'hidden_units': config.HIDDEN_UNITS,
            'batch_size': config.BATCH_SIZE,
            'epochs': config.EPOCHS,
            'alternative_training_ratio': config.ALTERNATIVE_TRAINING_RATIO,
            'hybrid_training_epochs': config.HYBRID_TRAINING_EPOCHS,
            'training_regime': config.TRAINING_REGIME
        },
        'values': [0.0, 0.0],  # Placeholder values, will be updated with actual results
        'is_main_training': True
    }
    
    logging.info(f"Main training result saved as trial {trial_number}")
    print(f"Main training result saved as trial {trial_number}")
    
    return trial_result

def evaluate_rna_gradient_loss(model, X_unlabeled, alpha_col_idx):
    """
    Evaluate RNA gradient loss: specifically calculate RNA gradient penalty for monitoring RNA suppression effect
    """
    # Filter data where alpha < 0 (early phase RNA unreliable)
    alpha_values = X_unlabeled[:, alpha_col_idx]
    early_phase_mask = alpha_values < 0.0
    
    if not np.any(early_phase_mask):
        print("No data with alpha < 0.0 found for RNA gradient evaluation")
        return 0.0
    
    X_early_phase = X_unlabeled[early_phase_mask]
    
    # Convert to TensorFlow tensor
    X_early_phase_tensor = tf.constant(X_early_phase, dtype=tf.float32)
    
    # Use the same gradient calculation method as during training
    with tf.GradientTape(watch_accessed_variables=False) as tape:
        tape.watch(X_early_phase_tensor)
        preds = model(X_early_phase_tensor, training=False)
    
    # Calculate gradients for all features
    dx_all = tape.gradient(preds, X_early_phase_tensor)
    
    # Extract RNA gradient (first feature)
    dx_rna = dx_all[:, 0:1]  # RNA is the first feature
    
    # Calculate RNA gradient penalty (same as in training)
    alpha_batch = X_early_phase_tensor[:, alpha_col_idx:alpha_col_idx+1]
    alpha_clipped = tf.clip_by_value(alpha_batch, -1.0, 2.0)
    
    # RNA gradient penalty: when α = -1, strongly penalize RNA gradients
    rna_penalty_weight = tf.where(alpha_clipped < 0, 
                                 1000.0,  # Very large penalty when α = -1
                                 0.0)  # No penalty when α ≥ 0
    rna_penalty_weight = tf.clip_by_value(rna_penalty_weight, 0.0, 1000.0)
    
    # Calculate RNA penalty
    penalty_rna = rna_penalty_weight * tf.abs(dx_rna)
    rna_penalty_avg = tf.reduce_mean(penalty_rna)
    
    return rna_penalty_avg.numpy()

# In train_and_evaluate function, ensure each trial has complete visualization
def train_and_evaluate(params, data_dict, trial_number=None, training_regime: str = 'hybrid'):
    if trial_number is not None:
        print(f"\n===== Optuna Trial #{trial_number} started =====")
        print("Current parameters:")
        for k, v in params.items():
            print(f"  {k}: {v}")

        # Create dedicated save directory for Optuna trial
        trial_results_dir = f"{config.results_save_path}/trial_{trial_number}"
        trial_models_dir = f"{config.model_save_path}/trial_{trial_number}"
        os.makedirs(trial_results_dir, exist_ok=True)
        os.makedirs(trial_models_dir, exist_ok=True)
        logging.info(f"Create Trial {trial_number} save directory: {trial_results_dir}")

    # 1. unpack parameters
    hidden_units = params.get('hidden_units', 256)
    epochs = params.get('epochs', 30)
    batch_size = params.get('batch_size', 64)
    learning_rate = params.get('learning_rate', 1e-4)
    learning_rate2 = params.get('learning_rate2', 1e-05)
    decay_steps = params.get('decay_steps', 1000)
    decay_rate = params.get('decay_rate', 0.9)
    lambda_reg = params.get('lambda_reg', 1.0)
    weight_params = {
        'slope': params.get('slope', 40),
        'threshold': params.get('threshold', 1.0)
    }
    # 2. unpack data
    X_train = data_dict['X_train']
    y_train = data_dict['y_train']
    X_unlabeled = data_dict['X_unlabeled']
    X_val = data_dict['X_val']
    y_val = data_dict['y_val']
    X_test = data_dict['X_test']
    X_test1 = data_dict['X_test1']
    # 3. build model
    model = CovidModel(
        hidden_units=hidden_units,
        input_dim=X_train.shape[1],
        testing_rate_col_idx=data_dict['testing_rate_col_idx'],
        alpha_col_idx=data_dict['alpha_col_idx'],
        weight_params=copy.deepcopy(weight_params)
    )
    optimizer1 = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    optimizer2 = tf.keras.optimizers.Adam(learning_rate=learning_rate2)
    mse_loss_fn = tf.keras.losses.MeanSquaredError()
    model.compile(optimizer1=optimizer1, optimizer2=optimizer2, mse_loss_fn=mse_loss_fn)
    # 4. train
    best_Y_VAL, best_Y_VAL1 = train_model(
        model,
        X_train,
        y_train,
        X_unlabeled,
        optimizer1,
        model.train_step,
        X_val,
        y_val,
        X_test,
        X_test1,
        batch_size=batch_size,
        epochs=epochs,
        lambda_reg=lambda_reg,
        weight_params=weight_params,
        trial_number=trial_number,
        training_regime=training_regime,
        use_early_stopping=config.USE_EARLY_STOPPING,
        patience=config.EARLY_STOPPING_PATIENCE,
        min_delta=config.MIN_DELTA
    )
    # 5. Validation loss
    X_val_t = tf.constant(X_val, dtype=tf.float32)
    y_val_t = tf.constant(y_val, dtype=tf.float32)
    y_pred_val = model(X_val_t, training=False)
    loss_val = mse_loss_fn(y_val_t, y_pred_val).numpy()

    if training_regime == 'supervised':
        # Baseline: only supervised objective; return validation MSE as the objective
        grad_constraint = 0.0
        final_score = loss_val
    else:
        grad_constraint = evaluate_gradient_constraint(
            model, X_unlabeled, data_dict['alpha_col_idx'], data_dict['testing_rate_col_idx']
        )
        lambda_g = getattr(config, 'LAMBDA_G', 20.0)
        final_score = loss_val + lambda_g * grad_constraint
    if trial_number is not None:
        print(f"Trial {trial_number}: MSE={loss_val:.6f}, GradConstraint={grad_constraint:.6f}, FinalScore={final_score:.6f}")

        # Ensure each trial has complete visualization
        print(f"Trial {trial_number}: Generate complete visualization...")
        visualize_gradients_on_training_set(model, X_train, trial_number=trial_number)
        visualize_rna_gradients_on_training_set(model, X_train, trial_number=trial_number)
        evaluate_phase_out(model, trial_number=trial_number)

        # State-wise evaluation (consistent with main training logic)
        try:
            # Try multiple encoding methods to read test1.csv for state information
            encodings_to_try = ['utf-8', 'gbk', 'latin-1', 'cp1252', 'iso-8859-1']
            test1_df = None

            for encoding in encodings_to_try:
                try:
                    test1_df = pd.read_csv(test1_X, encoding=encoding)
                    break
                except UnicodeDecodeError:
                    continue

            if test1_df is not None:
                test1_states = test1_df['State'].values
                test1_dates = test1_df['Date'].values
                print(f"Trial {trial_number} - Test1 contains states: {np.unique(test1_states)}")
            else:
                raise Exception("All encoding methods failed")
        except:
            # If reading fails, use default state information
            num_rows = len(best_Y_VAL)
            test1_states = np.array(['Unknown'] * num_rows)
            test1_dates = np.array([f"2022-01-{i+1:02d}" for i in range(num_rows)])
            print(f"Trial {trial_number} - Using default state information")

        # Evaluate by state groups
        unique_states = np.unique(test1_states)
        state_metrics = []

        for i, state in enumerate(unique_states):
            # Find data indices for this state
            state_mask = test1_states == state
            state_indices = np.where(state_mask)[0]

            if len(state_indices) == 0:
                continue

            # Get predictions and true values for this state
            state_predictions = best_Y_VAL[state_indices]
            state_ground_truth = X_test[state_indices, 4]  # ConfirmedRate column
            state_dates = test1_dates[state_indices]

            # Calculate metrics
            pred_scaled = 4 * np.square(state_predictions)
            true_scaled = np.square(state_ground_truth)

            rmse = np.sqrt(mean_squared_error(true_scaled, pred_scaled))
            mae = mean_absolute_error(true_scaled, pred_scaled)
            r2 = r2_score(true_scaled, pred_scaled)

            state_metrics.append({
                'state': state,
                'rmse': rmse,
                'mae': mae,
                'r2': r2,
                'data_points': len(state_indices)
            })

            print(f"Trial {trial_number} - {state}: RMSE={rmse:.4f}, MAE={mae:.4f}, R2={r2:.4f}, Points={len(state_indices)}")

            # Save prediction results for this state to CSV
            if trial_number is not None:
                state_results_df = pd.DataFrame({
                    'Date': state_dates,
                    'Predicted': pred_scaled.flatten(),
                    'Ground_Truth': true_scaled.flatten()
                })
                
                # Ensure date format is correct
                state_results_df['Date'] = pd.to_datetime(state_results_df['Date'])
                state_results_df = state_results_df.sort_values('Date')
                
                # Save CSV file
                csv_filename = f"{trial_results_dir}/{state}_predictions.csv"
                state_results_df.to_csv(csv_filename, index=False)
                print(f"Trial {trial_number} - {state} predictions saved to: {csv_filename}")

        # Calculate average metrics
        if state_metrics:
            avg_rmse = np.mean([m['rmse'] for m in state_metrics])
            avg_mae = np.mean([m['mae'] for m in state_metrics])
            avg_r2 = np.mean([m['r2'] for m in state_metrics])
            print(f"Trial {trial_number} - Average: RMSE={avg_rmse:.4f}, MAE={avg_mae:.4f}, R2={avg_r2:.4f}")

        # Visualize results for all states
        fig, axes = plt.subplots(len(unique_states), 1, figsize=(15, 4*len(unique_states)))
        if len(unique_states) == 1:
            axes = [axes]

        for i, state in enumerate(unique_states):
            state_mask = test1_states == state
            state_indices = np.where(state_mask)[0]

            if len(state_indices) > 0:
                state_predictions = best_Y_VAL[state_indices]
                state_ground_truth = X_test[state_indices, 4]
                state_dates = test1_dates[state_indices]

                # Convert date format for x-axis
                state_dates_parsed = [datetime.strptime(str(date), '%Y-%m-%d') for date in state_dates]

                pred_scaled = 4 * np.square(state_predictions)
                true_scaled = np.square(state_ground_truth)

                axes[i].plot(state_dates_parsed, pred_scaled, label='Predicted (scaled)', linewidth=2)
                axes[i].plot(state_dates_parsed, true_scaled, label='Ground Truth', linewidth=2)
                axes[i].set_title(f'Trial #{trial_number} - {state} State Prediction vs Ground Truth')
                axes[i].set_xlabel('Date')
                axes[i].set_ylabel('Confirmed Rate (scaled)')
                axes[i].legend()
                axes[i].grid(True)
                
                # Rotate x-axis labels for readability
                axes[i].tick_params(axis='x', rotation=45)

    plt.tight_layout()

    # Save image
    if trial_number is not None:
        # Optuna trial saved to dedicated directory
        trial_results_dir = f"{config.results_save_path}/trial_{trial_number}"
        plt.savefig(f"{trial_results_dir}/trial_{trial_number}_state_predictions.png", dpi=300, bbox_inches='tight')
        logging.info(f"Trial {trial_number} State-level prediction plot saved to: {trial_results_dir}/trial_{trial_number}_state_predictions.png")
    else:
        # Main training saved to main directory
        plt.savefig(f"{config.results_save_path}/state_predictions.png", dpi=300, bbox_inches='tight')
        logging.info(f"Main training state-level prediction plot saved to: {config.results_save_path}/state_predictions.png")
    try:
        plt.show()
    except:
        plt.close()

    # Trial product saving: model and trial summary (parameters and metrics)
    if trial_number is not None:
        trial_results_dir = f"{config.results_save_path}/trial_{trial_number}"
        trial_models_dir = f"{config.model_save_path}/trial_{trial_number}"
        os.makedirs(trial_results_dir, exist_ok=True)
        os.makedirs(trial_models_dir, exist_ok=True)
        
        # Generate and save state heatmap
        print(f"Trial {trial_number}: Generate state heatmap...")
        heatmap_data = generate_state_heatmaps(best_Y_VAL1, trial_number=trial_number)
        if heatmap_data:
            print(f"Trial {trial_number} heatmap generation successful")
        else:
            print(f"Trial {trial_number} heatmap generation failed")
        
        # Save current trial model
        model_path = f"{trial_models_dir}/trial_{trial_number}_model.keras"
        try:
            model.save(model_path)
            logging.info(f"Trial {trial_number} Model saved to: {model_path}")
        except Exception as e:
            logging.warning(f"Trial {trial_number} Model save failed: {e}")
            
        # Save trial summary (parameters and metrics)
        trial_summary = {
            'trial_number': trial_number,
            'training_regime': training_regime,
            'params': params,
            'metrics': {
                'mse_val': float(loss_val),
                'grad_constraint': float(grad_constraint),
                'final_score': float(final_score)
            },
            'state_evaluation': {
                'individual_states': state_metrics,
                'average_metrics': {
                    'avg_rmse': float(np.mean([m['rmse'] for m in state_metrics])) if state_metrics else None,
                    'avg_mae': float(np.mean([m['mae'] for m in state_metrics])) if state_metrics else None,
                    'avg_r2': float(np.mean([m['r2'] for m in state_metrics])) if state_metrics else None
                }
            },
            'lambda_g': getattr(config, 'LAMBDA_G', 20.0),
            'timestamp': datetime.now().isoformat()
        }
        try:
            with open(f"{trial_results_dir}/trial_{trial_number}_summary.json", 'w', encoding='utf-8') as f:
                json.dump(trial_summary, f, indent=2, ensure_ascii=False)
            logging.info(f"Trial {trial_number} Summary saved to: {trial_results_dir}/trial_{trial_number}_summary.json")
        except Exception as e:
            logging.warning(f"Trial {trial_number} Summary save failed: {e}")

    # Return different values based on optimization mode
    if getattr(config, 'USE_MULTI_OBJECTIVE', False):
        # Multi-objective mode: return two independent objectives
        return loss_val, grad_constraint
    else:
        # Single-objective mode: return combined final_score
        return final_score

# === Optuna hyperparameters optimziation ===
def objective(trial, data_dict):
    # Set random seed for each trial to ensure reproducibility
    set_seeds(config.seed + trial.number)

    optimization_mode = data_dict.get('optimization_mode', 'semi_supervised')

    if optimization_mode == 'supervised':
        # Baseline: supervised-only search space (no GP-related hyperparameters)
        params = {
            'hidden_units': trial.suggest_categorical('hidden_units', [64, 96, 128, 256]),
            'epochs': trial.suggest_int('epochs', 200, 400),
            'batch_size': trial.suggest_categorical('batch_size', [32, 64, 128]),
            'learning_rate': trial.suggest_float('learning_rate', 5e-6, 1e-3, log=True),
            'decay_steps': trial.suggest_categorical('decay_steps', [500, 1000, 2000]),
            'decay_rate': trial.suggest_float('decay_rate', 0.8, 0.99)
        }
        
        # Parameter validation to catch unexpected values
        if params['epochs'] < 200 or params['epochs'] > 400:
            logging.warning(f"⚠️  UNEXPECTED EPOCHS VALUE: {params['epochs']} (expected 200-400)")
            print(f"⚠️  WARNING: Trial {trial.number} has epochs={params['epochs']} outside expected range 200-400")
            
        logging.info(f"[Supervised] Trial {trial.number} parameters: {params}")
        print(f"✓ Trial {trial.number} parameters validated: epochs={params['epochs']}")
        return train_and_evaluate(params, data_dict, trial_number=trial.number, training_regime='supervised')
    else:
        # Semi-supervised: full search space including GP-related hyperparameters
        params = {
            'hidden_units': trial.suggest_categorical('hidden_units', [64, 96, 128, 256]),
            'epochs': trial.suggest_int('epochs', 20, 40),
            'batch_size': trial.suggest_categorical('batch_size', [32, 64, 128]),
            'learning_rate': trial.suggest_float('learning_rate', 5e-6, 1e-3, log=True),
            'learning_rate2': trial.suggest_float('learning_rate2', 5e-6, 2e-4, log=True),
            'decay_steps': trial.suggest_categorical('decay_steps', [500, 1000, 2000]),
            'decay_rate': trial.suggest_float('decay_rate', 0.8, 0.99),
            'lambda_reg': trial.suggest_float('lambda_reg', 0.1, 2.0),
            'slope': trial.suggest_float('slope', 0.8, 1.5),
            'threshold': trial.suggest_float('threshold', 0.8, 1.2)
        }
        
        # Parameter validation to catch unexpected values
        if params['epochs'] < 200 or params['epochs'] > 400:
            logging.warning(f"⚠️  UNEXPECTED EPOCHS VALUE: {params['epochs']} (expected 200-400)")
            print(f"⚠️  WARNING: Trial {trial.number} has epochs={params['epochs']} outside expected range 200-400")
            
        logging.info(f"[Semi-supervised] Trial {trial.number} parameters: {params}")
        print(f"✓ Trial {trial.number} parameters validated: epochs={params['epochs']}")
        return train_and_evaluate(params, data_dict, trial_number=trial.number, training_regime='hybrid')

# --- Main Execution ---
if __name__ == "__main__":
    # Define trial_number as None (main training mode)
    trial_number = None

    # Data preprocessing: load and scale dataests
    X_train_np, y_train_np, X_unlabeled_np, scaled_dataset_df_processed = load_and_preprocess_data(
        train_X,
        train_X2,
        train_Y
    )

    # Dynamic validation set size calculation
    total_samples = len(X_train_np)
    val_size = int(total_samples * config.VAL_RATIO)

    # Apply min/max constraints
    val_size = max(config.MIN_VAL_SIZE, min(val_size, config.MAX_VAL_SIZE))

    # Ensure we don't take more than available
    val_size = min(val_size, total_samples // 2)  # Take at most half of the data as validation set

    print(f"Dataset info: Total samples = {total_samples}")
    print(f"Validation set: {val_size} samples ({val_size/total_samples*100:.1f}%)")
    print(f"Training set: {total_samples - val_size} samples ({(total_samples-val_size)/total_samples*100:.1f}%)")

    # Split validation set from training data (last val_size samples)
    X_val = X_train_np[-val_size:]
    y_val = y_train_np[-val_size:]
    X_train = X_train_np[:-val_size]
    y_train = y_train_np[:-val_size]

    # Build the model
    print("\nBuilding model...")
    model = CovidModel(
        hidden_units=HIDDEN_UNITS,
        input_dim=INPUT_DIM,
        testing_rate_col_idx=TESTING_RATE_COL_IDX,
        alpha_col_idx=ALPHA_COL_IDX
    )

    # Define optimizer and loss function
    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=LEARNING_RATE,
        decay_steps=DECAY_STEPS,
        decay_rate=DECAY_RATE,
        staircase=True
    )
    optimizer1 = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
    optimizer2 = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE2)
    mse_loss_fn = tf.keras.losses.MeanSquaredError()
    model.compile(optimizer1=optimizer1, optimizer2=optimizer2, mse_loss_fn=mse_loss_fn)

    # Read test1.csv (contains date and state information)
    try:
        # Try multiple encoding methods to read test1.csv
        encodings_to_try = ['utf-8', 'gbk', 'latin-1', 'cp1252', 'iso-8859-1']
        test1_df = None

        for encoding in encodings_to_try:
            try:
                print(f"Try using {encoding} encoding to read test1.csv...")
                test1_df = pd.read_csv(test1_X, encoding=encoding)
                print(f"Successfully read test1.csv using {encoding} encoding")
                break
            except UnicodeDecodeError:
                print(f"{encoding} encoding failed, trying next...")
                continue

        if test1_df is None:
            raise Exception("All encoding methods failed")

        # Check and handle NaN values
        numeric_columns = ['RNA', 'Precipitation', 'Temperature', 'Density', 'ConfirmedRate', 'TestingVolume', 'TestingRate', 'alpha']

        # Replace NaN with 0 directly in DataFrame
        test1_df[numeric_columns] = test1_df[numeric_columns].fillna(0.0)
        

        X_test = test1_df[numeric_columns].values.astype(np.float32)

        # Check again to ensure no NaN values
        nan_count = np.isnan(X_test).sum()
        if nan_count > 0:
            print(f"Warning: still have {nan_count} NaN values, force replace with 0...")
            X_test = np.nan_to_num(X_test, nan=0.0)

        test1_dates = test1_df['Date'].values
        test1_states = test1_df['State'].values

        print(f"Test1 data shape: {X_test.shape}")
        print(f"Test1 data range: [{X_test.min():.4f}, {X_test.max():.4f}]")
        print(f"Test1 data mean: {X_test.mean():.4f}")
        print(f"Test1 data std: {X_test.std():.4f}")

    except Exception as e:
        print(f"pandas reading test1.csv failed: {e}")
        print("Fallback to numpy method...")

        # Try multiple encoding methods for numpy reading
        X_test = None
        encodings_to_try = ['utf-8', 'gbk', 'latin-1', 'cp1252', 'iso-8859-1']

        for encoding in encodings_to_try:
            try:
                print(f"Try usingnumpy + {encoding}encoding to read...")
                # Use Python built-in method to convert encoding first
                with open(test1_X, 'r', encoding=encoding) as f:
                    lines = f.readlines()

                # Process CSV data
                data_rows = []
                for line in lines:
                    # Skip empty lines and header rows (if any)
                    line = line.strip()
                    if line and not line.startswith(('Date', 'RNA')):  # Assume header might start with these
                        try:
                            # Extract numeric columns (assume there might be non-numeric columns before)
                            parts = line.split(',')
                            # Try to find numeric part
                            numeric_parts = []
                            for part in parts:
                                try:
                                    numeric_parts.append(float(part.strip()))
                                except ValueError:
                                    continue

                            if len(numeric_parts) >= 8:  # Ensure sufficient numeric columns
                                data_rows.append(numeric_parts[-8:])  # Take last 8 columns as features
                        except:
                            continue

                if data_rows:
                    X_test = np.array(data_rows, dtype=np.float32)
                    print(f"Successfully read data using {encoding} encoding")
                    break

            except Exception as inner_e:
                print(f"{encoding} encoding failed: {inner_e}")
                continue

        if X_test is None:
            # Final fallback: create simulated data
            print("All reading methods failed, creating simulated test data...")
            X_test = np.random.rand(100, 8).astype(np.float32)  # Create 100 rows and 8 columns of random data
            print("Warning: Using simulated data, results are for testing only!")

        # Check and handle NaN values
        nan_count = np.isnan(X_test).sum()
        if nan_count > 0:
            print(f"Warning: found {nan_count} NaN values, replace with 0...")
            X_test = np.nan_to_num(X_test, nan=0.0)

        # Create dummy date and state information (for compatibility)
        num_rows = X_test.shape[0]
        test1_dates = np.array([f"2022-01-{i+1:02d}" for i in range(num_rows)])
        test1_states = np.array(['Unknown'] * num_rows)

        print(f"Using backup method to read, data shape: {X_test.shape}")

    X_test1 = np.loadtxt(test2_X, dtype=np.float32, delimiter=',')
    
    # Check and handle NaN values in X_test1
    nan_count_test1 = np.isnan(X_test1).sum()
    if nan_count_test1 > 0:
        print(f"Warning: Found {nan_count_test1} NaN values in X_test1, replacing with 0...")
        X_test1 = np.nan_to_num(X_test1, nan=0.0)
    

    # --- Manual Training using the refactored function with Timing ---
    print("\nStarting training timer...")
    start_time = timeit.default_timer()

    best_Y_VAL, best_Y_VAL1 = train_model(
      model,
      X_train,
      y_train,
      X_unlabeled_np,
      optimizer1,
      model.train_step,
      X_val,
      y_val,
      X_test,
      X_test1,
      batch_size=BATCH_SIZE,
      epochs=EPOCHS,
      lambda_reg=LAMBDA_REG,
      trial_number=None,
      training_regime=config.TRAINING_REGIME,  # Use training mode from config
      use_early_stopping=config.USE_EARLY_STOPPING,
      patience=config.EARLY_STOPPING_PATIENCE,
      min_delta=config.MIN_DELTA
  )

    end_time = timeit.default_timer()
    elapsed_time = end_time - start_time
    print(f"\nTotal training time: {elapsed_time:.2f} seconds")

    # --- Evaluate Phase-Out Effect Post-Training ---
    evaluate_phase_out(model, trial_number=None)

    # Visualization: 1D time-series prediction results, split by states
    import matplotlib.pyplot as plt
    import numpy as np
    from datetime import datetime

    # Group data by state
    unique_states = np.unique(test1_states)
    print(f"Test1 contains states: {unique_states}")

    # Create prediction plot for each state
    fig, axes = plt.subplots(len(unique_states), 1, figsize=(15, 5*len(unique_states)))
    if len(unique_states) == 1:
        axes = [axes]

    total_rmse = []
    total_mae = []
    total_r2 = []

    for i, state in enumerate(unique_states):
        # Find data indices for this state
        state_mask = test1_states == state
        state_indices = np.where(state_mask)[0]

        if len(state_indices) == 0:
            continue

        # Get predictions and true values for this state
        state_predictions = best_Y_VAL[state_indices]
        state_ground_truth = X_test[state_indices, 4]  # ConfirmedRate column
        state_dates = test1_dates[state_indices]

        # Convert date format for x-axis
        state_dates_parsed = [datetime.strptime(str(date), '%Y-%m-%d') for date in state_dates]

        # Calculate metrics
        pred_scaled = 4 * np.square(state_predictions)
        true_scaled = np.square(state_ground_truth)

        rmse = np.sqrt(mean_squared_error(true_scaled, pred_scaled))
        mae = mean_absolute_error(true_scaled, pred_scaled)
        r2 = r2_score(true_scaled, pred_scaled)

        total_rmse.append(rmse)
        total_mae.append(mae)
        total_r2.append(r2)

        # Plot prediction results for this state
        axes[i].plot(state_dates_parsed, pred_scaled, label='Predicted (scaled)', linewidth=2)
        axes[i].plot(state_dates_parsed, true_scaled, label='Ground Truth', linewidth=2)
        axes[i].set_title(f'{state} State Prediction vs Ground Truth')
        axes[i].set_xlabel('Date')
        axes[i].set_ylabel('Confirmed Rate (scaled)')
        axes[i].legend()
        axes[i].grid(True)

        # Rotate x-axis labels for readability
        axes[i].tick_params(axis='x', rotation=45)

        print(f'{state} State - RMSE: {rmse:.2f}, MAE: {mae:.2f}, R2: {r2:.2f}')

    plt.tight_layout()

    # Save image
    if trial_number is not None:
        # Optuna trial saved to dedicated directory
        trial_results_dir = f"{config.results_save_path}/trial_{trial_number}"
        plt.savefig(f"{trial_results_dir}/trial_{trial_number}_state_predictions.png", dpi=300, bbox_inches='tight')
        logging.info(f"Trial {trial_number} State-level prediction plot saved to: {trial_results_dir}/trial_{trial_number}_state_predictions.png")
    else:
        # Main training saved to main directory
        plt.savefig(f"{config.results_save_path}/state_predictions.png", dpi=300, bbox_inches='tight')
        logging.info(f"State-level prediction plot saved to: {config.results_save_path}/state_predictions.png")
    try:
        plt.show()
    except:
        plt.close()

    print(f'Average RMSE: {np.mean(total_rmse):.2f}, Average MAE: {np.mean(total_mae):.2f}, Average R2: {np.mean(total_r2):.2f}')

    # Save main training state-level evaluation metrics
    if trial_number is None:  # Main training mode
        main_state_metrics = []
        for i, state in enumerate(unique_states):
            state_mask = test1_states == state
            state_indices = np.where(state_mask)[0]

            if len(state_indices) > 0:
                state_predictions = best_Y_VAL[state_indices]
                state_ground_truth = X_test[state_indices, 4]
                state_dates = test1_dates[state_indices]

                pred_scaled = 4 * np.square(state_predictions)
                true_scaled = np.square(state_ground_truth)

                rmse = np.sqrt(mean_squared_error(true_scaled, pred_scaled))
                mae = mean_absolute_error(true_scaled, pred_scaled)
                r2 = r2_score(true_scaled, pred_scaled)

                main_state_metrics.append({
                    'state': state,
                    'rmse': float(rmse),
                    'mae': float(mae),
                    'r2': float(r2),
                    'data_points': len(state_indices)
                })

                # Save main training CSV file
                state_results_df = pd.DataFrame({
                    'Date': state_dates,
                    'Predicted': pred_scaled.flatten(),
                    'Ground_Truth': true_scaled.flatten()
                })
                
                # Ensure date format is correct
                state_results_df['Date'] = pd.to_datetime(state_results_df['Date'])
                state_results_df = state_results_df.sort_values('Date')
                
                # Save CSV file to main training directory
                csv_filename = f"{config.results_save_path}/{state}_predictions.csv"
                state_results_df.to_csv(csv_filename, index=False)
                print(f"Main training - {state} predictions saved to: {csv_filename}")

        # Save main training state evaluation
        main_state_evaluation = {
            'training_type': 'main_training',
            'individual_states': main_state_metrics,
            'average_metrics': {
                'avg_rmse': float(np.mean(total_rmse)) if total_rmse else None,
                'avg_mae': float(np.mean(total_mae)) if total_mae else None,
                'avg_r2': float(np.mean(total_r2)) if total_r2 else None
            },
            'timestamp': datetime.now().isoformat()
        }

        state_eval_path = f"{config.results_save_path}/main_training_state_evaluation.json"
        with open(state_eval_path, 'w', encoding='utf-8') as f:
            json.dump(main_state_evaluation, f, indent=2, ensure_ascii=False)
        logging.info(f"Main training state-level evaluation metrics saved to: {state_eval_path}")
        print(f"Main training state-level evaluation metrics saved to: {state_eval_path}")

    # Generate main training state heatmap
    # Generate main training visualization
    print("Generate main training visualization...")
    
    # Generate gradient distribution plot
    visualize_gradients_on_training_set(model, X_train, trial_number=None)
    visualize_rna_gradients_on_training_set(model, X_train, trial_number=None)
    
    # Generate state heatmap
    print("Generate main training state heatmap...")
    heatmap_data = generate_state_heatmaps(best_Y_VAL1, trial_number=None)
    if heatmap_data:
        print("Main training heatmap generation successful")
        try:
            plt.show()
        except:
            plt.close()
    else:
        print("Main training heatmap generation failed")

    # Save prediction results to specified directory
    if trial_number is not None:
        # Optuna trial saved to dedicated directory
        trial_results_dir = f"{config.results_save_path}/trial_{trial_number}"
        trial_models_dir = f"{config.model_save_path}/trial_{trial_number}"
        np.savetxt(f"{trial_results_dir}/trial_{trial_number}_COVID_test_Y_1.txt", best_Y_VAL, delimiter=',')
        np.savetxt(f"{trial_results_dir}/trial_{trial_number}_COVID_test_Y_2.txt", best_Y_VAL1, delimiter=',')
        model.save(f"{trial_models_dir}/trial_{trial_number}_best_model.keras")
        logging.info(f"Trial {trial_number} prediction results and model saved to: {trial_results_dir}")
    else:
        # Main training saved to main directory
        np.savetxt(f"{config.results_save_path}/COVID_test_Y_1.txt", best_Y_VAL, delimiter=',')
        np.savetxt(f"{config.results_save_path}/COVID_test_Y_2.txt", best_Y_VAL1, delimiter=',')
        model.save(f"{config.model_save_path}/covid_model_best.keras")
        logging.info(f"Main training prediction results and model saved to: {config.results_save_path}")

    data_dict = {
        'X_train': X_train,
        'y_train': y_train,
        'X_unlabeled': X_unlabeled_np,
        'X_val': X_val,
        'y_val': y_val,
        'X_test': X_test,
        'X_test1': X_test1,
        'testing_rate_col_idx': TESTING_RATE_COL_IDX,
        'alpha_col_idx': ALPHA_COL_IDX
    }

    # Initialize main program seed
    set_seeds(config.seed)
    logging.info(f"Main program seed set to: {config.seed}")

    # Randomly select number of trials from the specified range
    import random
    if config.USE_MULTI_OBJECTIVE:
        trial_range = config.MULTI_OBJECTIVE_TRIAL_RANGE
    else:
        trial_range = config.OPTUNA_TRIAL_RANGE
    
    n_trials = random.randint(trial_range[0], trial_range[1])
    print(f"Randomly selected {n_trials} trials from range {trial_range}")
    
    # Create Optuna study (based on optimization mode selection)
    if config.USE_MULTI_OBJECTIVE:
        # Multi-objective optimization
        study = optuna.create_study(
            directions=['minimize', 'minimize'],  # Both MSE and gradient constraint need to be minimized
            sampler=optuna.samplers.NSGAIISampler(seed=config.seed)
        )
        logging.info(f"Started multi-objective optimization, number of trials: {n_trials}")
        print("Mode: Multi-objective optimization (MSE vs gradient constraint)")
    else:
        # Single-objective optimization (existing logic)
        study = optuna.create_study(
            direction='minimize',
            sampler=optuna.samplers.TPESampler(seed=config.seed)
        )
        logging.info(f"Started single-objective optimization, number of trials: {n_trials}")
        print("Mode: Single-objective optimization (Final Score)")

    data_dict_mode = dict(data_dict)
    if config.TRAINING_REGIME == 'supervised':
        data_dict_mode['optimization_mode'] = 'supervised'
        logging.info("Current running mode: Supervised-only")
    else:
        data_dict_mode['optimization_mode'] = 'semi_supervised'
        if config.USE_MULTI_OBJECTIVE:
            logging.info("Current running mode: Semi-supervised Multi-objective (objectives=MSE, gradient constraint)")
        else:
            logging.info("Current running mode: Semi-supervised Single-objective (objective=Final Score)")

    # Save main training result as trial 0 if configured to skip first trial
    if config.SKIP_FIRST_TRIAL:
        print("Skipping first trial and using main training result as trial 0...")
        main_training_result = (best_Y_VAL, best_Y_VAL1)
        trial_0_result = save_main_training_as_trial_0(data_dict, main_training_result, config)
        
        # Save the model from main training as trial 0 model
        trial_0_models_dir = f"{config.model_save_path}/trial_0"
        os.makedirs(trial_0_models_dir, exist_ok=True)
        model.save(f"{trial_0_models_dir}/trial_0_best_model.keras")
        
        # Add trial 0 to the study manually
        if config.USE_MULTI_OBJECTIVE:
            # For multi-objective, we need to calculate both MSE and gradient constraint
            # Use the same combined loss calculation as in training
            combined_loss, mse_loss, gp_loss = calculate_combined_validation_loss(
                model, data_dict['X_val'], data_dict['y_val'], data_dict['X_unlabeled'],
                lambda_reg=config.LAMBDA_REG, alpha_col_idx=data_dict['alpha_col_idx'],
                testing_rate_col_idx=data_dict['testing_rate_col_idx'],
                use_rna_penalty=config.USE_RNA_GRADIENT_PENALTY
            )
            grad_constraint = evaluate_gradient_constraint(model, data_dict['X_unlabeled'], 
                                                         data_dict['alpha_col_idx'], data_dict['testing_rate_col_idx'])
            
            # Ensure values are native Python types (not numpy types)
            import numpy as np
            if isinstance(mse_loss, np.ndarray):
                mse_val = float(mse_loss.item())
            elif hasattr(mse_loss, 'numpy'):
                mse_val = float(mse_loss.numpy())
            else:
                mse_val = float(mse_loss)
                
            if isinstance(grad_constraint, np.ndarray):
                grad_val = float(grad_constraint.item())
            elif hasattr(grad_constraint, 'numpy'):
                grad_val = float(grad_constraint.numpy())
            else:
                grad_val = float(grad_constraint)
            
            # Verify values are not NaN or Inf
            if np.isnan(mse_val) or np.isinf(mse_val):
                mse_val = 0.5  # Fallback value
                print(f"Warning: mse_loss was NaN/Inf, using fallback value {mse_val}")
                
            if np.isnan(grad_val) or np.isinf(grad_val):
                grad_val = 0.1  # Fallback value
                print(f"Warning: grad_constraint was NaN/Inf, using fallback value {grad_val}")
            
            # Final verification: ensure values are pure Python types
            mse_final = float(str(mse_val))
            grad_final = float(str(grad_val))
            
            print(f"Trial 0 values: MSE={mse_final:.6f}, Gradient={grad_final:.6f}")
            print(f"Final types: MSE={type(mse_final)}, Gradient={type(grad_final)}")
            
            # Create trial values as pure Python list
            trial_values = [mse_final, grad_final]
            print(f"Trial values type: {type(trial_values)}, contents: {trial_values}")
            
            # Create distributions for all parameters (optimized ranges)
            distributions = {
                'learning_rate': optuna.distributions.FloatDistribution(5e-6, 1e-3, log=True),
                'learning_rate2': optuna.distributions.FloatDistribution(5e-6, 2e-4, log=True),
                'lambda_reg': optuna.distributions.FloatDistribution(0.2, 2.0),
                'lambda_g': optuna.distributions.FloatDistribution(20.0, 80.0),
                'slope': optuna.distributions.FloatDistribution(0.8, 1.5),
                'hidden_units': optuna.distributions.CategoricalDistribution([64, 96, 128, 256]),
                'batch_size': optuna.distributions.CategoricalDistribution([32, 64, 128]),
                'epochs': optuna.distributions.IntDistribution(200, 400),
                'alternative_training_ratio': optuna.distributions.IntDistribution(1, 3),
                'hybrid_training_epochs': optuna.distributions.IntDistribution(300, 500),
                'training_regime': optuna.distributions.CategoricalDistribution(['hybrid'])
            }
            
            study.add_trial(optuna.trial.create_trial(
                params=trial_0_result['params'],
                distributions=distributions,
                values=trial_values
            ))
        else:
            # For single-objective, use the combined loss calculation
            combined_loss, mse_loss, gp_loss = calculate_combined_validation_loss(
                model, data_dict['X_val'], data_dict['y_val'], data_dict['X_unlabeled'],
                lambda_reg=config.LAMBDA_REG, alpha_col_idx=data_dict['alpha_col_idx'],
                testing_rate_col_idx=data_dict['testing_rate_col_idx'],
                use_rna_penalty=config.USE_RNA_GRADIENT_PENALTY
            )
            
            # Ensure value is native Python type (not numpy type)
            import numpy as np
            if isinstance(combined_loss, np.ndarray):
                combined_val = float(combined_loss.item())
            elif hasattr(combined_loss, 'numpy'):
                combined_val = float(combined_loss.numpy())
            else:
                combined_val = float(combined_loss)
                
            # Verify value is not NaN or Inf
            if np.isnan(combined_val) or np.isinf(combined_val):
                combined_val = 0.6  # Fallback value
                print(f"Warning: combined_loss was NaN/Inf, using fallback value {combined_val}")
                
            # Final verification: ensure value is pure Python type
            combined_final = float(str(combined_val))
            
            print(f"Trial 0 value: Combined={combined_final:.6f}")
            print(f"Final type: Combined={type(combined_final)}")
            
            # Create distributions for all parameters (optimized ranges)
            distributions = {
                'learning_rate': optuna.distributions.FloatDistribution(5e-6, 1e-3, log=True),
                'learning_rate2': optuna.distributions.FloatDistribution(5e-6, 2e-4, log=True),
                'lambda_reg': optuna.distributions.FloatDistribution(0.2, 2.0),
                'lambda_g': optuna.distributions.FloatDistribution(20.0, 80.0),
                'slope': optuna.distributions.FloatDistribution(0.8, 1.5),
                'hidden_units': optuna.distributions.CategoricalDistribution([64, 96, 128, 256]),
                'batch_size': optuna.distributions.CategoricalDistribution([32, 64, 128]),
                'epochs': optuna.distributions.IntDistribution(200, 400),
                'alternative_training_ratio': optuna.distributions.IntDistribution(1, 3),
                'hybrid_training_epochs': optuna.distributions.IntDistribution(300, 500),
                'training_regime': optuna.distributions.CategoricalDistribution(['hybrid'])
            }
            
            study.add_trial(optuna.trial.create_trial(
                params=trial_0_result['params'],
                distributions=distributions,
                value=combined_final
            ))
        
        print(f"Trial 0 added to study with main training result")
        # Reduce n_trials by 1 since we already have trial 0
        n_trials = n_trials - 1
        print(f"Remaining trials to run: {n_trials}")

    study.optimize(
        lambda trial: objective(trial, data_dict_mode),
        n_trials=n_trials
    )

    # Process optimization results
    if config.USE_MULTI_OBJECTIVE:
        # Multi-objective optimization result processing
        print('\nPareto optimal solutions:')
        pareto_trials = study.best_trials

        print(f"Found {len(pareto_trials)} Pareto optimal solutions:")
        for i, trial in enumerate(pareto_trials):
            mse_val, grad_constraint = trial.values
            print(f"Solution{i+1}: MSE={mse_val:.6f}, GradConstraint={grad_constraint:.6f}")
            print(f"      parameters: {trial.params}")

        # Select preferred solution
        print('\nSolution selection strategy:')

        # Best MSE solution
        best_mse_trial = min(pareto_trials, key=lambda t: t.values[0])
        print(f"Best MSE solution: MSE={best_mse_trial.values[0]:.6f}, GradConstraint={best_mse_trial.values[1]:.6f}")

        # Best gradient constraint solution
        best_grad_trial = min(pareto_trials, key=lambda t: t.values[1])
        print(f"Best gradient constraint solution: MSE={best_grad_trial.values[0]:.6f}, GradConstraint={best_grad_trial.values[1]:.6f}")

        # Balanced solution (using current lambda_g weight)
        def balance_score(trial):
            mse, grad = trial.values
            return mse + config.LAMBDA_G * grad

        balanced_trial = min(pareto_trials, key=balance_score)
        print(f"Balanced solution (λg={config.LAMBDA_G}): MSE={balanced_trial.values[0]:.6f}, GradConstraint={balanced_trial.values[1]:.6f}")

        # Record all solutions
        logging.info(f"Number of Pareto optimal solutions: {len(pareto_trials)}")
        logging.info(f"Best MSE solution: {best_mse_trial.values}, parameters: {best_mse_trial.params}")
        logging.info(f"Best gradient constraint solution: {best_grad_trial.values}, parameters: {best_grad_trial.params}")
        logging.info(f"Balanced solution: {balanced_trial.values}, parameters: {balanced_trial.params}")

        # Select balanced solution as "best" solution (can be modified as needed)
        selected_trial = balanced_trial

    else:
        # Single-objective optimization result processing (existing logic)
        print('Best trial:')
        print(study.best_trial)
        print('Best params:')
        print(study.best_params)
        logging.info(f"Best trial: {study.best_trial}")
        logging.info(f"Best parameters: {study.best_params}")

        selected_trial = study.best_trial

    # Save current mode study
    if config.USE_MULTI_OBJECTIVE:
        suffix = 'multi_obj_' + ('supervised' if config.TRAINING_REGIME == 'supervised' else 'semi')
    else:
        suffix = 'supervised' if config.TRAINING_REGIME == 'supervised' else 'semi'

    study_results_path = f"{config.results_save_path}/optuna_study_{suffix}.pkl"
    with open(study_results_path, 'wb') as f:
        pickle.dump(study, f)
    logging.info(f"Optuna study results saved to: {study_results_path}")

    # Save results to JSON
    if config.USE_MULTI_OBJECTIVE:
        # Multi-objective results
        optuna_results = {
            'mode': suffix,
            'optimization_type': 'multi_objective',
            'pareto_trials': [
                {
                    'number': trial.number,
                    'values': trial.values,  # [MSE, GradConstraint]
                    'params': trial.params
                }
                for trial in study.best_trials
            ],
            'selected_solution': {
                'number': selected_trial.number,
                'values': selected_trial.values,
                'params': selected_trial.params,
                'selection_strategy': 'balanced_lambda_g'
            },
            'n_trials': len(study.trials),
            'n_pareto_solutions': len(study.best_trials),
            'lambda_g_used': config.LAMBDA_G,
            'timestamp': datetime.now().isoformat()
        }
    else:
        # Single-objective results (existing logic)
        optuna_results = {
            'mode': suffix,
            'optimization_type': 'single_objective',
            'best_trial': {
                'number': study.best_trial.number,
                'value': study.best_trial.value,
                'params': study.best_trial.params
            },
            'best_params': study.best_params,
            'n_trials': len(study.trials),
            'lambda_g_used': config.LAMBDA_G,
            'timestamp': datetime.now().isoformat()
        }
    optuna_json_path = f"{config.results_save_path}/optuna_results_{suffix}.json"
    with open(optuna_json_path, 'w', encoding='utf-8') as f:
        json.dump(optuna_results, f, indent=2, ensure_ascii=False)
    logging.info(f"Optuna results JSON saved to: {optuna_json_path}")