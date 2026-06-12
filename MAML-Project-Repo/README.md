# MAML for Wireless Channel Estimation: Low-Resource Adaptation Study

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/get-started/locally/)

A comprehensive implementation and performance study of Model-Agnostic Meta-Learning (MAML) and Reptile algorithms applied to Wireless Channel Estimation in MIMO systems.

## 🚀 Project Overview

Channel estimation is a critical task in wireless communication. Traditional methods often require significant pilot overhead. This project demonstrates how **Meta-Learning** enables a neural network to adapt to new channel conditions (Multipath fading, Doppler shifts, and Gaussian noise) using as few as **5 pilot samples (5-shot learning)**.

### Key Highlights
- **Comparison Study**: Benchmark MAML and Reptile against a standard Deep Learning baseline.
- **Robustness**: Specially tuned for "starvation-mode" adaptation (5-shot accuracy).
- **GPU Acceleration Study**: An advanced experiment in bypassing CPU-GPU bus bottlenecks to achieve raw hardware-accelerated training.

## 📂 Repository Structure

| Folder | Description |
| :--- | :--- |
| [`official-project-submission/`](./official-project-submission) | The primary codebase for the wireless channel estimation task, including data generation, training, and evaluation scripts. |
| [`high-performance-optimization/`](./high-performance-optimization) | **Above & Beyond**: An experimental pipeline utilizing VRAM preloading and custom CUDA profiles to maximize GPU throughput. |

## 📊 Performance Benchmark (Summary)

*Final results based on 20 test tasks with limited pilot signals.*

| Method | 5-shot NMSE | 10-shot NMSE | 20-shot NMSE |
| :--- | :---: | :---: | :---: |
| **Baseline (Scratch)** | 0.0894 | 0.0859 | 0.0832 |
| **MAML (Ours)** | **[TBD]** | **[TBD]** | **[TBD]** |
| **Reptile** | [TBD] | [TBD] | [TBD] |

> [!NOTE]
> Values marked as [TBD] will be updated shortly after final training convergence.

## ⚡ The "Above and Beyond" Experiment: GPU Native Pipeline

In most machine learning pipelines, the GPU spends up to 60% of its time idling, waiting for the CPU to send the next batch of data. In our `high-performance-optimization` study, we achieved a sustained **40%+ Compute Utilization** on a mobile RTX 2050 by:
1.  **VRAM Preloading**: Moving the entire synthetic dataset directly into GPU memory before the loop starts.
2.  **Interpreter Bypass**: Minimizing Python-to-C++ context switches.
3.  **Live Monitoring**: Implementation of a custom `plot_gpu.py` dashboard for real-time compute analysis.

---
*Created as part of the Wireless Communication & Meta-Learning End-Term Project.*
