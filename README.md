# Biomass-LOSO-XAI
Source code for the paper "Diagnosing Spatial Generalization and Shortcut Learning in Pasture Biomass Estimation: A LOSO and XAI Approach".
Code for: Diagnosing Spatial Generalization and Shortcut Learning in Pasture Biomass Estimation
This repository contains the official source code for the article: Hechavarria-Hernandez, J.R. (2025). "Diagnosing Spatial Generalization and Shortcut Learning in Pasture Biomass Estimation: A LOSO and XAI Approach". Remote Sensing.

Reproducibility
The loso_experiment.py script executes the Leave-One-State-Out (LOSO) validation protocol and generates the metrics and heatmaps (Grad-CAM) presented in the study.

To ensure full reproducibility, a global seed (seed=42) was used, and deterministic cuDNN algorithms were configured.

Dataset
The model was trained and evaluated on the public CSIRO – Image2Biomass Prediction dataset, available on Kaggle: https://www.kaggle.com/competitions/csiro-biomass
