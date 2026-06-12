import os
import torch
import torch.nn as nn
import torch.optim as optim
import time
import copy

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NUM_ANTENNAS = 4
HIDDEN_DIM = 64
INNER_LR = 0.01             
INNER_STEPS = 5             
BASELINE_STEPS = 200         

class ChannelEstimator(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM, output_dim)
        )
    def forward(self, x):
        return self.net(x)

def adapt_and_evaluate(model, task, k_shot, inner_lr=INNER_LR, inner_steps=5):
    adapted_model = copy.deepcopy(model)
    # The models are instantly fast because X_s and Y_s are already on DEVICE
    optimizer = optim.Adam(adapted_model.parameters(), lr=inner_lr)

    X_s = task["X_support"][:k_shot]
    Y_s = task["Y_support"][:k_shot]
    X_q = task["X_query"]
    Y_q = task["Y_query"]

    loss_fn = nn.MSELoss()
    for _ in range(inner_steps):
        pred = adapted_model(X_s)
        loss = loss_fn(pred, Y_s)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        test_pred = adapted_model(X_q)
        test_loss = loss_fn(test_pred, Y_q)
        
    return test_loss.item()

def main():
    print(f"*** VRAM-Accelerated Evaluation on Device: {DEVICE} ***")
    
    t0 = time.time()
    test_tasks = torch.load('data/test_tasks.pt')
    
    # PRELOAD ENTIRE DATASET TO VRAM
    for task in test_tasks:
        task["X_support"] = task["X_support"].to(DEVICE)
        task["Y_support"] = task["Y_support"].to(DEVICE)
        task["X_query"] = task["X_query"].to(DEVICE)
        task["Y_query"] = task["Y_query"].to(DEVICE)
        
    print(f"Preloaded 20 test tasks right into VRAM in {time.time() - t0:.4f} seconds!")

    input_dim = NUM_ANTENNAS * 2
    output_dim = NUM_ANTENNAS * 2
    
    maml_model = ChannelEstimator(input_dim, output_dim).to(DEVICE)
    reptile_model = ChannelEstimator(input_dim, output_dim).to(DEVICE)
    
    maml_model.load_state_dict(torch.load('models/maml.pth'))
    reptile_model.load_state_dict(torch.load('models/reptile.pth'))
    
    # try:
    #     maml_model = torch.compile(maml_model)
    #     reptile_model = torch.compile(reptile_model)
    # except:
    #     pass

    shots = [5, 10, 20]
    
    maml_results = []
    reptile_results = []
    baseline_results = []
    
    t_start = time.time()
    for k in shots:
        maml_err_sum = 0.0
        reptile_err_sum = 0.0
        base_err_sum = 0.0
        
        for task in test_tasks:
            # Evaluate MAML
            maml_err_sum += adapt_and_evaluate(maml_model, task, k, inner_lr=INNER_LR, inner_steps=INNER_STEPS)
            # Evaluate Reptile
            reptile_err_sum += adapt_and_evaluate(reptile_model, task, k, inner_lr=INNER_LR, inner_steps=INNER_STEPS)
            
            # Baseline (random init)
            base_model = ChannelEstimator(input_dim, output_dim).to(DEVICE)
            base_err_sum += adapt_and_evaluate(base_model, task, k, inner_lr=INNER_LR, inner_steps=BASELINE_STEPS)
            
        maml_results.append(maml_err_sum / len(test_tasks))
        reptile_results.append(reptile_err_sum / len(test_tasks))
        baseline_results.append(base_err_sum / len(test_tasks))

    print(f"\nAll evaluations on pure VRAM completed in {time.time() - t_start:.3f} seconds!\n")
    print(f"{'Method':<15} | {'5-shot':<10} | {'10-shot':<10} | {'20-shot':<10}")
    print("-" * 55)
    print(f"{'MAML':<15} | {maml_results[0]:<10.4f} | {maml_results[1]:<10.4f} | {maml_results[2]:<10.4f}")
    print(f"{'Reptile':<15} | {reptile_results[0]:<10.4f} | {reptile_results[1]:<10.4f} | {reptile_results[2]:<10.4f}")
    print(f"{'Baseline(200)':<15} | {baseline_results[0]:<10.4f} | {baseline_results[1]:<10.4f} | {baseline_results[2]:<10.4f}")

if __name__ == "__main__":
    main()
