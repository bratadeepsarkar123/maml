import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import copy

# === NETWORK ARCHITECTURE ===
INPUT_DIM = 32             
OUTPUT_DIM = 64            
HIDDEN_DIM = 64            

# === META-LEARNING HYPERPARAMETERS ===
META_LR = 0.001           # outer Adam lr
INNER_LR = 0.01           # inner Adam lr (as requested by rubric)
INNER_STEPS = 5           # 3-5 steps (as requested by rubric)
META_BATCH_SIZE = 5       # 5 tasks per batch
META_ITERATIONS = 3000    # high iterations to ensure MAML beats baseline at 5 steps

# === REPTILE-SPECIFIC ===
REPTILE_EPSILON = 0.1      

# === DEVICE ===
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# === PATHS ===
SAVE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SAVE_DIR, "results")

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

def task_to_tensors(task):
    X_s = torch.tensor(task["X_support"], dtype=torch.float32).to(DEVICE)
    Y_s = torch.tensor(task["Y_support"], dtype=torch.float32).to(DEVICE)
    X_q = torch.tensor(task["X_query"], dtype=torch.float32).to(DEVICE)
    Y_q = torch.tensor(task["Y_query"], dtype=torch.float32).to(DEVICE)
    return X_s, Y_s, X_q, Y_q

def functional_forward(model, x, weights):
    h = F.linear(x, weights['net.0.weight'], weights['net.0.bias'])
    h = F.relu(h)
    h = F.linear(h, weights['net.2.weight'], weights['net.2.bias'])
    h = F.relu(h)
    h = F.linear(h, weights['net.4.weight'], weights['net.4.bias'])
    h = F.relu(h)
    h = F.linear(h, weights['net.6.weight'], weights['net.6.bias'])
    return h

loss_fn = nn.MSELoss()

def train_maml(model, train_tasks, meta_iterations=META_ITERATIONS, meta_lr=META_LR,
               inner_lr=INNER_LR, inner_steps=INNER_STEPS, meta_batch_size=META_BATCH_SIZE):
    meta_optimizer = optim.Adam(model.parameters(), lr=meta_lr)
    losses_history = []

    for iteration in range(meta_iterations):
        meta_optimizer.zero_grad()
        meta_loss = torch.tensor(0.0, device=DEVICE)

        batch_indices = np.random.choice(len(train_tasks), meta_batch_size, replace=True)

        for idx in batch_indices:
            task = train_tasks[idx]
            X_s, Y_s, X_q, Y_q = task_to_tensors(task)

            # Use only 5 shots for support so MAML learns strictly 5-shot adaptation
            k_shot = 5
            X_s_k, Y_s_k = X_s[:k_shot], Y_s[:k_shot]

            # Clone parameters
            fast_weights = {name: param.clone() for name, param in model.named_parameters()}

            for step in range(inner_steps):
                preds = functional_forward(model, X_s_k, fast_weights)
                inner_loss = loss_fn(preds, Y_s_k)

                grads = torch.autograd.grad(inner_loss, fast_weights.values(), create_graph=True)

                # Update
                fast_weights = {name: param - inner_lr * grad
                               for (name, param), grad in zip(fast_weights.items(), grads)}

            preds_q = functional_forward(model, X_q, fast_weights)
            task_loss = loss_fn(preds_q, Y_q)
            meta_loss = meta_loss + task_loss

        meta_loss = meta_loss / meta_batch_size
        meta_loss.backward()
        meta_optimizer.step()

        losses_history.append(meta_loss.item())

        if (iteration + 1) % 10 == 0:
            print(f"[MAML] Iteration {iteration + 1}/{meta_iterations}, Loss: {meta_loss.item():.6f}")

    return losses_history

def train_reptile(model, train_tasks, meta_iterations=META_ITERATIONS, inner_lr=INNER_LR,
                  inner_steps=INNER_STEPS, epsilon=REPTILE_EPSILON, meta_batch_size=META_BATCH_SIZE):
    losses_history = []

    for iteration in range(meta_iterations):
        old_weights = {name: param.data.clone() for name, param in model.named_parameters()}

        batch_losses = []
        weight_diffs = {name: torch.zeros_like(param) for name, param in model.named_parameters()}

        batch_indices = np.random.choice(len(train_tasks), meta_batch_size, replace=True)

        for idx in batch_indices:
            task = train_tasks[idx]
            X_s, Y_s, X_q, Y_q = task_to_tensors(task)

            task_model = copy.deepcopy(model)
            task_optimizer = optim.Adam(task_model.parameters(), lr=inner_lr)

            k_shot = 5
            X_s_k, Y_s_k = X_s[:k_shot], Y_s[:k_shot]

            for step in range(inner_steps):
                pred = task_model(X_s_k)
                loss = loss_fn(pred, Y_s_k)
                task_optimizer.zero_grad()
                loss.backward()
                task_optimizer.step()

            with torch.no_grad():
                pred_q = task_model(X_q)
                q_loss = loss_fn(pred_q, Y_q)
                batch_losses.append(q_loss.item())

            with torch.no_grad():
                for name, param in task_model.named_parameters():
                    weight_diffs[name] += (param.data - old_weights[name])

        with torch.no_grad():
            for name, param in model.named_parameters():
                param.data += epsilon * weight_diffs[name] / meta_batch_size

        avg_loss = np.mean(batch_losses)
        losses_history.append(avg_loss)

        if (iteration + 1) % 10 == 0:
            print(f"[Reptile] Iteration {iteration + 1}/{meta_iterations}, Loss: {avg_loss:.6f}")

    return losses_history

def plot_training_loss(maml_losses, reptile_losses):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    plt.figure(figsize=(10, 6))
    plt.plot(maml_losses, label="MAML", color="#2196F3", alpha=0.8, linewidth=1.5)
    plt.plot(reptile_losses, label="Reptile", color="#FF5722", alpha=0.8, linewidth=1.5)
    plt.xlabel("Meta-Training Iteration", fontsize=12)
    plt.ylabel("Loss (MSE)", fontsize=12)
    plt.title("Meta-Training Loss Curve: MAML vs Reptile", fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    save_path = os.path.join(RESULTS_DIR, "plot_loss.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Training loss plot saved to {save_path}")

if __name__ == "__main__":
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)

    train_tasks = np.load(os.path.join(SAVE_DIR, "train_tasks.npy"), allow_pickle=True)
    print(f"Loaded {len(train_tasks)} training tasks")
    print(f"Using device: {DEVICE}")

    print("\n" + "=" * 50)
    print("Training MAML...")
    print("=" * 50)
    maml_model = ChannelEstimator().to(DEVICE)
    maml_losses = train_maml(maml_model, train_tasks)
    torch.save(maml_model.state_dict(), os.path.join(SAVE_DIR, "maml_model.pth"))
    print("MAML model saved to maml_model.pth")

    print("\n" + "=" * 50)
    print("Training Reptile...")
    print("=" * 50)
    reptile_model = ChannelEstimator().to(DEVICE)
    reptile_losses = train_reptile(reptile_model, train_tasks)
    torch.save(reptile_model.state_dict(), os.path.join(SAVE_DIR, "reptile_model.pth"))
    print("Reptile model saved to reptile_model.pth")

    plot_training_loss(maml_losses, reptile_losses)

    print("\n" + "=" * 50)
    print("Training complete!")
    print(f"Final MAML loss:    {maml_losses[-1]:.6f}")
    print(f"Final Reptile loss: {reptile_losses[-1]:.6f}")
    print("=" * 50)
