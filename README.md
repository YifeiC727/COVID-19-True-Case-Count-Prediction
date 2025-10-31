# COVID-19 True Case Count Prediction (Neural Network with Temporal Feature Regularization)

## Overview
This project predicts the true daily COVID-19 case rate using a neural network that integrates wastewater RNA concentration, testing data, environmental factors, and population statistics. A key contribution is a temporal feature trust mechanism that suppresses unreliable features over time via gradient-based regularization.

This repository contains code, datasets, and outputs used to train and evaluate the model.

## Motivation
- Testing data reliability degrades after widespread adoption of at-home antigen tests (late 2021–2022).
- Wastewater SARS-CoV-2 RNA is a policy-invariant biological signal reflecting active infections but was less calibrated early (2020–early 2021).
- We propose a semi-supervised training framework with a time-dependent control parameter (alpha) to phase out unreliable features at different periods.

## Core Idea: Temporal Feature Trust via Gradient Suppression
We introduce a piecewise function α(t) to encode feature reliability over time:
- α < 0: RNA data less reliable (early phase); penalize RNA gradients
- 0 ≤ α ≤ 1: transition period
- α ≥ 1: testing-related features less reliable; penalize gradients for confirmed cases, testing volume, and testing rate

During training, unlabeled data carry α values and contribute a dual gradient penalty loss that selectively suppresses gradients for unreliable inputs. Labeled data optimize MSE on ground-truth true case rates.

## Model
- Architecture: 6 hidden layers × 512 units, swish activation
- Regularization: L2 weight decay (1e-4) + α-driven gradient penalty on selected inputs
- Inputs: wastewater RNA (W), precipitation (P), temperature (T), population density (Pop), testing volume (Tv), testing rate (Tr), confirmed case rate (Cc), and α
- Output: estimated true daily case rate C_t

## Data
- Wastewater RNA: MWRA, Biobot, CDC (aggregated from plant/county to state level with population weighting)
- Testing data: volume, rate, confirmed case rate
- Weather: daily average temperature and precipitation (NOAA)
- Time window: 2020–2023 (training windows selected where trends align with recovered true cases)

Data preprocessing highlights:
- Standardize date formats; handle missing values conservatively
- Aggregate wastewater plant-level data to state-level with population weights
- Select consistent temporal segments where RNA trends match recovered true cases

## Repository Structure
- `covid_alt_en1.py`: main training/inference script with temporal feature regularization
- `datasets_for_model/`: processed datasets for model input
- `datasets+code_matlab/`: data and scripts used for intermediate processing
- `baseline_output/`, `mechanism_output/`: metrics, predictions, and plots for baseline vs. regularized models
- `time_series/`, `Graphs_Covid/`: visualizations and state-level comparisons

## Results (Summary)
- Across 22 states, the gradient phase-out mechanism achieves:
  - 12.8% MSE reduction
  - 15.4% MAE improvement
- Stronger improvements observed in states with more continuous data segments (e.g., AZ, NY)
- Gradient analyses validate selective suppression: testing-related gradients decrease as α ≥ 1; RNA gradients are suppressed when α < 0

## How to Run
1. Prepare Python environment (Python 3.9+ recommended) and install required packages (see your environment file or pip installs inside the scripts).
2. Place inputs under `datasets_for_model/` as structured here.
3. Execute `covid_alt_en1.py` to train/evaluate the model.
4. Outputs (metrics, CSVs, plots) will be written to the corresponding output folders.

Example:
```bash
python covid_alt_en1.py
```

## Acknowledgments
- Biobot Analytics for wastewater RNA data (2021–2023)
- NOAA for weather data
- Collaborators for early data processing and evaluation