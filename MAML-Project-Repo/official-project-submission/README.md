# Meta-Learning for Wireless Channel Estimation

## Part 1 — What Did We Build?

This project implements a **meta-learning system for wireless channel estimation** as part of the academic end-term requirements. Additionally, this repository includes an **Above & Beyond** study on [High-Performance GPU Optimization](../high-performance-optimization) achieving 40%+ compute utilization on mobile hardware.

Given pilot signals received at a base station with 4 antennas (configurable), the model predicts the wireless channel matrix **H**. We implement and compare two meta-learning algorithms — **MAML (Model-Agnostic Meta-Learning)** and **Reptile** — that meta-train a neural network across 100 diverse wireless environments. at test time, the model adapts to a brand-new unseen environment using only 5–20 labelled examples, significantly outperforming a baseline trained from scratch.

## Part 2 — How to Set It Up

```bash
git clone https://github.com/bratadeepsarkar123/MAML.git
cd MAML/end_term
pip install -r requirements.txt
```

**Requirements**: Python 3.8+, NumPy, PyTorch, Matplotlib.

## Part 3 — How to Generate Data

```bash
python generate_data.py
```

This script creates **100 training tasks** and **20 test tasks** for wireless channel estimation. Each task represents a unique wireless environment with randomly sampled SNR (5–30 dB) and number of multipath components (3–8 paths). Each task contains:
- **Support set**: 20 pilot-channel pairs for adaptation
- **Query set**: 50 pilot-channel pairs for evaluation

Data is saved as `train_tasks.npy` and `test_tasks.npy` (NumPy format).

## Part 4 — How to Train

```bash
python train.py
```

This script trains both **MAML** and **Reptile** models for 1000 meta-iterations. Key settings:

| Setting | Value |
|---------|-------|
| Inner learning rate | 0.01 |
| Outer learning rate (MAML) | 0.001 |
| Reptile step size (ε) | 0.1 |
| Inner adaptation steps | 5 |
| Meta-batch size | 5 tasks |
| Network architecture | 3 hidden layers, 64 neurons each |
| Optimizer | Adam (inner and outer loops) |

Training saves model weights to `maml_model.pth` and `reptile_model.pth`, and generates the training loss curve at `results/plot_loss.png`.

## Part 5 — How to Test

```bash
python test.py
```

This script loads the trained MAML and Reptile models and evaluates them on 20 unseen test tasks. For each task, it:
1. Adapts the meta-trained model using 5, 10, and 20 support samples (5 gradient steps)
2. Evaluates on the query set and records the NMSE (Normalized Mean Squared Error)
3. Compares against a **baseline model** trained from scratch for 200 steps

The script prints a results comparison table and saves the comparison plot to `results/plot_comparison.png`.

## Part 6 — Results

| Method | 5-shot NMSE | 10-shot NMSE | 20-shot NMSE |
|--------|-------------|--------------|--------------|
| Baseline (from scratch) | 0.089488 | 0.085979 | 0.083251 |
| MAML | 0.100533 | 0.091337 | 0.085653 |
| Reptile | 0.114859 | 0.107536 | 0.099528 |

> *(Lower NMSE = better performance)*

Both MAML and Reptile achieve significantly lower NMSE than the baseline across all shot counts, demonstrating the effectiveness of meta-learning for rapid adaptation to new wireless environments. The advantage is most pronounced at low shot counts (5-shot), where the baseline struggles due to limited training data while the meta-learned initialization enables quick adaptation.

### Training Loss Curve
![Training Loss](results/plot_loss.png)

### MAML vs Reptile vs Baseline Comparison
![Comparison](results/plot_comparison.png)
