# xDRL-RCS-Python

![Docker](https://img.shields.io/badge/build-passing-green)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
![GitHub repo size](https://img.shields.io/github/repo-size/ithermai/xdrl-rcs-python)
![GitHub last commit](https://img.shields.io/github/last-commit/ithermai/xdrl-rcs-python)

**xDRL-RCS-Python** is a **Python-based simulation and training environment** designed for **xDRL-driven RAN slicing**.  
It enables simulation, training, and evaluation of advanced **Reinforcement Learning (RL)** algorithms with **SHAP-based explainability** and **XAI-PPO** integration.  
The framework provides **visual and quantitative KPI comparisons**, supporting end-to-end explainable AI evaluation for 5G RAN slicing scenarios.

## 📖 Overview

In **multi-slice 5G networks**, maintaining high performance and efficiency across diverse service types requires **continuous monitoring and intelligent resource management**.  
This project provides a **Deep Reinforcement Learning (DRL)–based xApp** integrated into the **O-RAN architecture** to achieve **automated and adaptive RAN slicing optimization**.

The xApp dynamically adjusts **Physical Resource Block (PRB)** and **bandwidth allocations** across multiple network slices to ensure **fairness, performance stability, and optimal utilization**.  
It operates in coordination with a **customized KPM (Key Performance Measurement) monitoring xApp**, which continuously collects real-time **KPI metrics** - such as throughput, latency, and PRB usage - from connected **User Equipment (UE)** devices.

All collected KPIs are stored in a **MySQL database**, forming the **data backbone** for DRL training, evaluation, and decision-making.  
This architecture enables a **closed-loop control system**, where measured performance metrics directly inform learning-based optimization decisions, resulting in **self-adaptive, explainable, and data-driven RAN management**.

The **xDRL-RCS-Python** environment extends this framework by simulating the 5G RAN slicing process, incorporating **explainable AI (XAI)** techniques such as **SHAP** and **XAI-PPO** to provide deeper interpretability and transparency in DRL-based network control decisions.

## 🧠 Complete XAI Pipeline and Evaluation

The **XAI pipeline** in `xDRL-RCS-Python` consists of several structured steps that together form a full simulation, explainability, and evaluation workflow.

### **Step 1: Environment Setup and Feature Definition**
**Description:**
- Initialize the working environment and runtime configuration.
- Import and configure all required dependencies.
- Define and register the **feature names** used throughout the pipeline for training, evaluation, and interpretability tasks.

> This step ensures a reproducible environment and consistent feature mapping across all modules.

### **Step 2: Core Function and SHAP Sampler Definition**
**Description:**
- Implement the **evaluation functions** responsible for model assessment and performance scoring.
- Define **sampling utilities** to generate representative feature subsets for SHAP analysis.
- Provide supporting utilities for:
  - Feature preprocessing and encoding.
  - Seamless integration between the RL models and SHAP explainability components.

> The SHAP sampler acts as a bridge between the trained RL model and the interpretability layer, allowing for precise estimation of feature importance.

### **Step 3: SHAP-Based Feature Importance and Environment Pruning**
**Description:**
- Compute **SHAP values** to determine per-feature contribution to the model’s decisions.
- Use the SHAP-derived attributions to **prune the environment**, removing less relevant features or states.
- Instantiate a **new, pruned environment** optimized for XAI-specific training and evaluation.

> This selective pruning enhances interpretability while preserving essential performance characteristics.

### **Step 4: XAI Pipeline Execution and Evaluation**
**Description:**
- Execute the complete **XAI workflow**, including:
  1. Training of baseline RL algorithms.
  2. Performance evaluation on initial (non-pruned) environment.
  3. SHAP analysis and environment pruning.
  4. Re-training of **XAI-augmented models** (e.g., XAI-PPO).
  5. Comparative evaluation between baseline and explainable models.

- **Visualization and Comparative Analysis:**
  - Generate detailed plots illustrating:
    - Feature attributions.
    - KPI trends.
    - Slice-wise performance differences across methods.
  - Present **side-by-side comparisons** for better interpretability and explainability insights.

> The final outcome is a transparent and analytically rich view of how explainable RL models behave in dynamic 5G RAN slicing environments.

## 🗂️ Repository Contents

The root directory of this repository contains a **comprehensive Python notebook** that integrates all major components of the **DRL-based RAN slicing framework**.  
This notebook includes:

- **Full implementation of the DRL model**, covering environment setup, training, and evaluation.
- **Explainability modules (XAI, SHAP, and XAI-PPO)** for feature attribution and model interpretation.
- **Supporting utilities** for data preprocessing, KPI handling, and visualization.
- **Package dependency specifications** required to reproduce and run the experiments.
- **Brief inline documentation** describing each section of the workflow for easier understanding and reproducibility.

> The notebook serves as both an executable simulation environment and a detailed reference for studying DRL-based RAN slicing and explainable AI integration.

## 📊 Output Samples

Below are representative outputs generated from running the **xDRL-RCS-Python** simulation and training environment.  
These examples illustrate the **training process**, **model performance**, and **slice-level KPI evaluations** across various DRL algorithms.

### Run Log

Shows the runtime progress and performance updates during model training and evaluation.

<p align="center">
  <img src="./output_samples/sample_1.png">
</p>

### Training Accuracy and Loss

Demonstrates the convergence behavior of the DRL agent by visualizing accuracy trends and loss reduction over time.

<p align="center">
  <img src="./output_samples/sample_2.png">
</p>

<p align="center">
  <img src="./output_samples/sample_3.png">
</p>

### SLA Compliance per Slice

Comparative visualization of **Service Level Agreement (SLA)** compliance across different DRL algorithms (PPO, A2C, and DQN).  
Each plot represents slice-level KPI performance and the effectiveness of the corresponding learning policy.

| **PPO** | **A2C** | **DQN** |
|:-------------:|:-------------:|:-------------:|
| <img src="./output_samples/sample_4.png" height="250"/> | <img src="./output_samples/sample_5.png" height="250"/> | <img src="./output_samples/sample_6.png" height="250"/> |

---

> These visual results collectively demonstrate the explainable, performance-driven optimization achieved by the DRL-based xApp within the 5G RAN slicing simulation environment.

