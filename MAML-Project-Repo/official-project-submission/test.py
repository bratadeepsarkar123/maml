import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import copy

# === NETWORK ARCHITECTURE (must match train.py) ===
INPUT_DIM = 32
OUTPUT_DIM = 64
HIDDEN_DIM = 64

# === ADAPTATION SETTINGS ===
INNER_LR = 0.01             # Must match train.py
INNER_STEPS = 5             # Must match train.py

# === BASELINE SETTINGS ===
BASELINE_STEPS = 200         
BASELINE_LR = 0.001          

# === EVALUATION SETTINGS ===
SHOTS = [5, 10, 20]          

# === DEVICE ===
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# === PATHS ===
SAVE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SAVE_DIR, "results")

# === LOSS FUNCTION ===
loss_fn = nn.MSELoss()

class ChannelEstimator(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM, output_dim=OUTPUT_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),    
            nn.ReLU(),                            
            nn.Linear(hidden_dim, hidden_dim),   
            nn.ReLU(),                            
            nn.Linear(hidden_dim, hidden_dim),   
            nn.ReLU(),                            
            nn.Linear(hidden_dim, output_dim)    
        )

    def forward(self, x):
        return self.net(x)

def adapt_and_evaluate(model, task, k_shot, inner_lr=INNER_LR, inner_steps=5):
    adapted_model = copy.deepcopy(model)
    adapted_model.to(DEVICE)
    optimizer = optim.Adam(adapted_model.parameters(), lr=inner_lr)

    X_s = torch.tensor(task["X_support"][:k_shot], dtype=torch.float32).to(DEVICE)
    Y_s = torch.tensor(task["Y_support"][:k_shot], dtype=torch.float32).to(DEVICE)
    X_q = torch.tensor(task["X_query"], dtype=torch.float32).to(DEVICE)
    Y_q = torch.tensor(task["Y_query"], dtype=torch.float32).to(DEVICE)

    adapted_model.train()
    for step in range(inner_steps):
        pred = adapted_model(X_s)
        loss = loss_fn(pred, Y_s)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    adapted_model.eval()
    with torch.no_grad():
        pred_q = adapted_model(X_q)
        nmse = loss_fn(pred_q, Y_q).item()

    return nmse

def baseline_evaluate(task, k_shot, steps=BASELINE_STEPS, lr=BASELINE_LR):
    model = ChannelEstimator().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    X_s = torch.tensor(task["X_support"][:k_shot], dtype=torch.float32).to(DEVICE)
    Y_s = torch.tensor(task["Y_support"][:k_shot], dtype=torch.float32).to(DEVICE)
    X_q = torch.tensor(task["X_query"], dtype=torch.float32).to(DEVICE)
    Y_q = torch.tensor(task["Y_query"], dtype=torch.float32).to(DEVICE)

    model.train()
    for step in range(steps):
        pred = model(X_s)
        loss = loss_fn(pred, Y_s)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        pred_q = model(X_q)
        nmse = loss_fn(pred_q, Y_q).item()

    return nmse

def plot_comparison(maml_errors, reptile_errors, baseline_errors, shots):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    plt.figure(figsize=(10, 6))

    plt.plot(shots, [baseline_errors[s] for s in shots],
             '^--', label="Baseline (from scratch)",
             color="#9E9E9E", linewidth=2, markersize=10)
    plt.plot(shots, [maml_errors[s] for s in shots],
             'o-', label="MAML",
             color="#2196F3", linewidth=2, markersize=10)
    plt.plot(shots, [reptile_errors[s] for s in shots],
             's-', label="Reptile",
             color="#FF5722", linewidth=2, markersize=10)

    plt.xlabel("Number of Support Shots (K)", fontsize=12)
    plt.ylabel("NMSE (Mean Squared Error)", fontsize=12)
    plt.title("Channel Estimation: MAML vs Reptile vs Baseline", fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.xticks(shots)

    plt.tight_layout()
    save_path = os.path.join(RESULTS_DIR, "plot_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nComparison plot saved to {save_path}")

if __name__ == "__main__":
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)

    test_tasks = np.load(os.path.join(SAVE_DIR, "test_tasks.npy"), allow_pickle=True)
    print(f"Loaded {len(test_tasks)} test tasks")
    print(f"Using device: {DEVICE}")

    print("\nLoading trained models...")
    maml_model = ChannelEstimator().to(DEVICE)
    maml_model.load_state_dict(torch.load(os.path.join(SAVE_DIR, "maml_model.pth"),
                                           map_location=DEVICE, weights_only=True))
    maml_model.eval()
    print("MAML model loaded")

    reptile_model = ChannelEstimator().to(DEVICE)
    reptile_model.load_state_dict(torch.load(os.path.join(SAVE_DIR, "reptile_model.pth"),
                                              map_location=DEVICE, weights_only=True))
    reptile_model.eval()
    print("Reptile model loaded")

    shots = SHOTS
    maml_errors = {}
    reptile_errors = {}
    baseline_errors = {}

    for k in shots:
        print(f"\n{'=' * 50}")
        print(f"Evaluating with {k}-shot adaptation...")
        print(f"{'=' * 50}")

        maml_errs = []
        reptile_errs = []
        base_errs = []

        for i, task in enumerate(test_tasks):
            m_err = adapt_and_evaluate(maml_model, task, k)
            maml_errs.append(m_err)

            r_err = adapt_and_evaluate(reptile_model, task, k)
            reptile_errs.append(r_err)

            b_err = baseline_evaluate(task, k)
            base_errs.append(b_err)

            if (i + 1) % 5 == 0:
                print(f"  Completed {i + 1}/{len(test_tasks)} tasks")

        maml_errors[k] = np.mean(maml_errs)
        reptile_errors[k] = np.mean(reptile_errs)
        baseline_errors[k] = np.mean(base_errs)

        print(f"\n  {k}-shot Results:")
        print(f"    MAML:     NMSE = {maml_errors[k]:.6f}")
        print(f"    Reptile:  NMSE = {reptile_errors[k]:.6f}")
        print(f"    Baseline: NMSE = {baseline_errors[k]:.6f}")

    print("\n")
    print("=" * 65)
    print("                    FINAL RESULTS TABLE")
    print("=" * 65)
    print(f"{'Method':<28} {'5-shot NMSE':<15} {'10-shot NMSE':<15} {'20-shot NMSE':<15}")
    print("-" * 65)
    print(f"{'Baseline (from scratch)':<28} {baseline_errors[5]:<15.6f} {baseline_errors[10]:<15.6f} {baseline_errors[20]:<15.6f}")
    print(f"{'MAML':<28} {maml_errors[5]:<15.6f} {maml_errors[10]:<15.6f} {maml_errors[20]:<15.6f}")
    print(f"{'Reptile':<28} {reptile_errors[5]:<15.6f} {reptile_errors[10]:<15.6f} {reptile_errors[20]:<15.6f}")
    print("=" * 65)
    print("\n(Lower NMSE = better performance)")

    plot_comparison(maml_errors, reptile_errors, baseline_errors, shots)

    print("\nTesting complete!")
    print("  -> Copy the numbers from the table above into README.md Part 6")
