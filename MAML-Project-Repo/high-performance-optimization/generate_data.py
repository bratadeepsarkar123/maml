import torch
import os
import time

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"*** Data Generation Device: {DEVICE} ***")

NUM_TRAIN = 100
NUM_TEST = 20
K_SUPPORT = 20
K_QUERY = 50
TOTAL_SAMPLES = K_SUPPORT + K_QUERY
NUM_ANTENNAS = 4
NUM_PATHS = 3

t0 = time.time()

def generate_tasks_gpu(num_tasks):
    tasks = []
    for _ in range(num_tasks):
        # Everything executes directly on the VRAM
        angles = torch.rand(NUM_PATHS, device=DEVICE) * torch.pi
        gains = (torch.randn(NUM_PATHS, device=DEVICE) + 1j * torch.randn(NUM_PATHS, device=DEVICE)) / torch.sqrt(torch.tensor(2.0, device=DEVICE))
        
        antennas = torch.arange(NUM_ANTENNAS, device=DEVICE).float()
        A = torch.exp(-1j * torch.pi * antennas.unsqueeze(1) * torch.cos(angles))
        
        H = torch.matmul(A, gains)
        
        real_part = torch.randn(TOTAL_SAMPLES, NUM_ANTENNAS, device=DEVICE)
        imag_part = torch.randn(TOTAL_SAMPLES, NUM_ANTENNAS, device=DEVICE)
        pilots = torch.complex(real_part, imag_part)
        
        noise_var = 0.01
        noise = (torch.randn_like(pilots) + 1j * torch.randn_like(pilots)) * torch.sqrt(torch.tensor(noise_var / 2.0, device=DEVICE))
        Y = pilots * H.unsqueeze(0) + noise
        
        # Convert to real representation
        X_real = torch.cat([pilots.real, pilots.imag], dim=1).float()
        H_real = torch.cat([H.real, H.imag], dim=0).float()
        Y_target = H_real.unsqueeze(0).expand(TOTAL_SAMPLES, -1)
        
        # Transfer batch back to CPU RAM briefly just so we can write to the physical SSD
        tasks.append({
            "X_support": X_real[:K_SUPPORT].cpu(),
            "Y_support": Y_target[:K_SUPPORT].cpu(),
            "X_query": X_real[K_SUPPORT:].cpu(),
            "Y_query": Y_target[K_SUPPORT:].cpu()
        })
    return tasks

print("Generating train tasks natively in GPU...")
train_tasks = generate_tasks_gpu(NUM_TRAIN)
print("Generating test tasks natively in GPU...")
test_tasks = generate_tasks_gpu(NUM_TEST)

os.makedirs('data', exist_ok=True)
torch.save(train_tasks, 'data/train_tasks.pt')
torch.save(test_tasks, 'data/test_tasks.pt')

print(f"Data generation completely bypassed CPU maths! Time taken: {time.time() - t0:.4f} seconds")
