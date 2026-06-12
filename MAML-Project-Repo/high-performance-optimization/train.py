import os
import torch
import torch.nn as nn
import torch.optim as optim
import time
import copy

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NUM_ANTENNAS = 4
HIDDEN_DIM = 2048         # EVIL MODE: Massive 2048x2048 Matrix Multiplications
META_LR = 0.001           
INNER_LR = 0.01           
INNER_STEPS = 5           
META_BATCH_SIZE = 64      # EVIL MODE: Force the GPU to evaluate 64 tasks deeply
META_ITERATIONS = 10000   

REPTILE_EPSILON = 0.1      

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

def functional_forward(model, x, fast_weights):
    out = x
    layer_idx = 0
    modules = list(model.net.children())
    for module in modules:
        if isinstance(module, nn.Linear):
            weight = fast_weights[f'net.{layer_idx}.weight']
            bias = fast_weights[f'net.{layer_idx}.bias']
            out = torch.nn.functional.linear(out, weight, bias)
            layer_idx += 1
        elif isinstance(module, nn.ReLU):
            out = torch.nn.functional.relu(out)
            layer_idx += 1
    return out

def main():
    print(f"*** VRAM-Accelerated Training on Device: {DEVICE} ***")
    
    t0 = time.time()
    train_tasks = torch.load('data/train_tasks.pt')
    
    # PRELOAD ENTIRE DATASET TO VRAM (ZERO CPU STARVATION)
    for task in train_tasks:
        task["X_support"] = task["X_support"].to(DEVICE)
        task["Y_support"] = task["Y_support"].to(DEVICE)
        task["X_query"] = task["X_query"].to(DEVICE)
        task["Y_query"] = task["Y_query"].to(DEVICE)
        
    print(f"Preloaded 100 tasks right into VRAM in {time.time() - t0:.4f} seconds!")

    input_dim = NUM_ANTENNAS * 2
    output_dim = NUM_ANTENNAS * 2
    
    maml_model = ChannelEstimator(input_dim, output_dim).to(DEVICE)
    reptile_model = ChannelEstimator(input_dim, output_dim).to(DEVICE)
    
    # TORCH COMPILE INTERFACES C++ DIRECTLY TO GPU
    # Note: Disabled on Windows native because the Triton backend compiler is not installed/supported by default.
    # try:
    #     print("Intercepting Python loop and generating raw CUDA binaries via `torch.compile`...")
    #     maml_model = torch.compile(maml_model)
    #     reptile_model = torch.compile(reptile_model)
    # except Exception as e:
    #     print("torch.compile() failed or not supported on this Windows driver, rolling back to uncompiled.")
    
    maml_opt = optim.Adam(maml_model.parameters(), lr=META_LR)
    reptile_opt = optim.Adam(reptile_model.parameters(), lr=META_LR)
    
    loss_fn = nn.MSELoss()
    
    t_start_train = time.time()
    
    # --- MAML LOOP ---
    print("\n--- Starting Hyperspeed MAML ---")
    for iteration in range(META_ITERATIONS):
        maml_opt.zero_grad()
        meta_loss = 0.0
        
        # We manually select batch using integer indexing so we don't spawn CPU threads
        for b in range(META_BATCH_SIZE):
            idx = torch.randint(0, len(train_tasks), (1,)).item()
            task = train_tasks[idx]
            
            # Since task is ALREADY mapped directly on the GPU RAM, this takes zero seconds!
            X_s, Y_s, X_q, Y_q = task["X_support"], task["Y_support"], task["X_query"], task["Y_query"]
            
            k_shot = 5
            X_s_k, Y_s_k = X_s[:k_shot], Y_s[:k_shot]

            # torch.compile wraps models and adds '_orig_mod.' to param names. We strip it here so functional_forward finds them.
            fast_weights = {name.replace('_orig_mod.', ''): param.clone() for name, param in maml_model.named_parameters()}

            for step in range(INNER_STEPS):
                preds = functional_forward(maml_model, X_s_k, fast_weights)
                inner_loss = loss_fn(preds, Y_s_k)
                grads = torch.autograd.grad(inner_loss, fast_weights.values(), create_graph=True)
                fast_weights = {name: param - INNER_LR * grad for (name, param), grad in zip(fast_weights.items(), grads)}

            preds_q = functional_forward(maml_model, X_q, fast_weights)
            meta_loss += loss_fn(preds_q, Y_q)

        meta_loss /= META_BATCH_SIZE
        meta_loss.backward()
        maml_opt.step()

        if (iteration + 1) % 500 == 0:
            print(f"MAML Iter {iteration+1}/{META_ITERATIONS} | Loss: {meta_loss.item():.4f}")
            
    print(f"MAML finished perfectly without CPU stalls in {time.time() - t_start_train:.3f} seconds!")

    # --- REPTILE LOOP ---
    print("\n--- Starting Hyperspeed Reptile ---")
    t_start_reptile = time.time()
    
    for iteration in range(META_ITERATIONS):
        reptile_opt.zero_grad()
        
        idx = torch.randint(0, len(train_tasks), (1,)).item()
        task = train_tasks[idx]
        X_s, Y_s = task["X_support"], task["Y_support"]
        
        k_shot = 5
        X_s_k, Y_s_k = X_s[:k_shot], Y_s[:k_shot]

        task_model = copy.deepcopy(reptile_model)
        task_optimizer = optim.Adam(task_model.parameters(), lr=INNER_LR)

        for step in range(INNER_STEPS):
            pred = task_model(X_s_k)
            loss = loss_fn(pred, Y_s_k)
            task_optimizer.zero_grad()
            loss.backward()
            task_optimizer.step()

        with torch.no_grad():
            for meta_param, task_param in zip(reptile_model.parameters(), task_model.parameters()):
                meta_param.add_(REPTILE_EPSILON * (task_param - meta_param))

        if (iteration + 1) % 500 == 0:
            loss_print = loss_fn(reptile_model(task["X_query"]), task["Y_query"]).item()
            print(f"Reptile Iter {iteration+1}/{META_ITERATIONS} | Loss: {loss_print:.4f}")
            
    print(f"Reptile finished without CPU stalls in {time.time() - t_start_reptile:.3f} seconds!")

    os.makedirs('models', exist_ok=True)
    torch.save(maml_model.state_dict(), 'models/maml.pth')
    torch.save(reptile_model.state_dict(), 'models/reptile.pth')
    print("\nSpeedtest completed. Models saved!")

if __name__ == "__main__":
    main()
