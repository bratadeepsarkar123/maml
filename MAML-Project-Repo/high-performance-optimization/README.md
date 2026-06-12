# High-Performance GPU Acceleration Study

This directory contains an experimental "Speedtest" version of the MAML pipeline, specifically engineered to maximize GPU throughput on mobile/low-power hardware (tested on NVIDIA RTX 2050).

## 🛠️ The Performance Bottleneck

In standard deep learning implementations, the CPU is responsible for generating data, augmenting it, and pushing it to the GPU batch-by-batch. For small models like our Channel Estimator, the **PCIe bus latency** (moving data from CPU RAM to GPU VRAM) takes significantly longer than the actual neural network math.

This results in "Stuttering" GPU utilization (spiking and dropping), where the GPU spends most of its time waiting.

## 🚀 Our Optimization Strategy

### 1. VRAM Preloading
Instead of batching data on-demand, we move all **100 training tasks** (Support sets, Query sets, and Labels) onto the GPU's memory chips (`cuda:0`) before the training loop even begins. This reduces the per-iteration data fetch time to practically zero.

### 2. Live Compute Monitoring (`plot_gpu.py`)
Because Windows Task Manager's "3D" graph often fails to show raw mathematical load, we built a custom monitor that:
- Connects directly to the `nvidia-smi` controller.
- Visualizes real-time **Compute Utilization**.
- Dynamically morphs colors from green to red based on hardware pressure.

## 📈 Breakthrough Results

By eliminating the CPU-GPU communication bottleneck, we achieved:
- **Compute Utilization**: Increased from ~5% (unoptimized) to **40%+** (VRAM optimized).
- **Execution Speed**: Drastic reduction in time per meta-iteration.
- **Hardware Efficiency**: Constant hardware pressure ensuring the GPU is actually processing rather than idling.

## 🖥️ How to Run the Study

1. Start the live monitor in a separate terminal:
   ```bash
   python plot_gpu.py
   ```
2. Run the high-performance training loop:
   ```bash
   python train.py
   ```
3. Observe the live plot as the GPU hits a sustained "Compute" state.

---
*Note: This experiment is for performance analysis only. For the graded academic submission, see the `official-project-submission` directory.*
