import numpy as np
import os

# === CONFIGURATION ===
NUM_ANTENNAS = 32          # Number of receive antennas (determines channel dimension)
NUM_PILOTS = 16            # Number of pilot signals (determines input dimension)
NUM_TRAIN_TASKS = 100      # Total training tasks (environments)
NUM_TEST_TASKS = 20        # Total test tasks (unseen environments)
K_SUPPORT = 20             # Support set size per task (for few-shot adaptation)
K_QUERY = 50               # Query set size per task (for evaluation)
NUM_PATHS_RANGE = [3, 4, 5, 6, 7, 8]  # Possible number of multipath components
SNR_MIN = 5                # Minimum SNR in dB
SNR_MAX = 30               # Maximum SNR in dB
SEED = 42                  # Random seed for reproducibility

def generate_steering_vector(angle, num_antennas):
    n = np.arange(num_antennas)                          
    steering = np.exp(1j * np.pi * n * np.sin(angle))    
    steering = steering / np.sqrt(num_antennas)           
    return steering

def generate_task(num_antennas, num_pilots, k_support, k_query, snr_db, num_paths):
    P = (np.random.randn(num_pilots, num_antennas) + 1j * np.random.randn(num_pilots, num_antennas)) / np.sqrt(2 * num_pilots)

    total_samples = k_support + k_query  
    X_list = []  
    Y_list = []  

    for _ in range(total_samples):
        angles = np.random.uniform(-np.pi / 2, np.pi / 2, num_paths)  
        gains = (np.random.randn(num_paths) + 1j * np.random.randn(num_paths)) / np.sqrt(2)  

        H = np.zeros(num_antennas, dtype=complex)  
        for i in range(num_paths):
            sv = generate_steering_vector(angles[i], num_antennas)  
            H += gains[i] * sv

        signal = P @ H  

        signal_power = np.linalg.norm(signal) ** 2 / num_pilots
        noise_power = signal_power / (10 ** (snr_db / 10))
        noise = np.sqrt(noise_power / 2) * (np.random.randn(num_pilots) + 1j * np.random.randn(num_pilots))

        y = signal + noise  

        X_list.append(y)
        Y_list.append(H)

    X_all = np.stack(X_list)  
    Y_all = np.stack(Y_list)  

    X_real = np.concatenate([X_all.real, X_all.imag], axis=-1)  
    Y_real = np.concatenate([Y_all.real, Y_all.imag], axis=-1)  

    task = {
        "X_support": X_real[:k_support].astype(np.float32),    
        "Y_support": Y_real[:k_support].astype(np.float32),    
        "X_query":   X_real[k_support:].astype(np.float32),    
        "Y_query":   Y_real[k_support:].astype(np.float32),    
    }
    return task

def generate_dataset(num_tasks, num_antennas, num_pilots, k_support, k_query):
    tasks = []
    for i in range(num_tasks):
        snr_db = np.random.uniform(SNR_MIN, SNR_MAX)
        num_paths = np.random.choice(NUM_PATHS_RANGE)
        task = generate_task(num_antennas, num_pilots, k_support, k_query, snr_db, num_paths)
        tasks.append(task)
        if (i + 1) % 20 == 0:
            print(f"  Generated {i + 1}/{num_tasks} tasks")
    return tasks

if __name__ == "__main__":
    np.random.seed(SEED)
    save_dir = os.path.dirname(os.path.abspath(__file__))

    print("Generating training tasks...")
    train_tasks = generate_dataset(NUM_TRAIN_TASKS, NUM_ANTENNAS, NUM_PILOTS, K_SUPPORT, K_QUERY)
    print(f"Generated {len(train_tasks)} training tasks")

    print("\nGenerating test tasks...")
    test_tasks = generate_dataset(NUM_TEST_TASKS, NUM_ANTENNAS, NUM_PILOTS, K_SUPPORT, K_QUERY)
    print(f"Generated {len(test_tasks)} test tasks")

    train_path = os.path.join(save_dir, "train_tasks.npy")
    test_path = os.path.join(save_dir, "test_tasks.npy")
    np.save(train_path, train_tasks, allow_pickle=True)
    np.save(test_path, test_tasks, allow_pickle=True)
    print(f"\nTraining data saved to {train_path}")
    print(f"Test data saved to {test_path}")

    sample = train_tasks[0]
    print(f"\n--- Data Shape Verification ---")
    print(f"X_support shape: {sample['X_support'].shape}  (expected: ({K_SUPPORT}, {2 * NUM_PILOTS}))")
    print(f"Y_support shape: {sample['Y_support'].shape}  (expected: ({K_SUPPORT}, {2 * NUM_ANTENNAS}))")
    print(f"X_query shape:   {sample['X_query'].shape}  (expected: ({K_QUERY}, {2 * NUM_PILOTS}))")
    print(f"Y_query shape:   {sample['Y_query'].shape}  (expected: ({K_QUERY}, {2 * NUM_ANTENNAS}))")
    print(f"X dtype: {sample['X_support'].dtype}  (expected: float32)")
    print(f"Y dtype: {sample['Y_support'].dtype}  (expected: float32)")
