import subprocess
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import collections

# Store the last 60 seconds (half-second intervals = 120 points)
points = 120
utilization_data = collections.deque([0] * points, maxlen=points)

# Setup the aesthetic Dark Mode graph
plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(8, 4))
fig.canvas.manager.set_window_title('NVIDIA Live Compute Monitor')

line, = ax.plot(list(range(points)), utilization_data, color='#76b900', linewidth=2.5) # NVIDIA Green
ax.fill_between(list(range(points)), 0, utilization_data, color='#76b900', alpha=0.3)

ax.set_ylim(-2, 105)
ax.set_xlim(0, points)
ax.set_ylabel('GPU Compute Utilization (%)', fontsize=10, fontweight='bold')
ax.set_title('Real-time RTX 2050 Core Status', fontsize=12, fontweight='bold')
ax.set_xticks([])  # Hide x-axis ticks
ax.grid(True, linestyle='--', alpha=0.2)

def get_gpu_utilization():
    try:
        result = subprocess.run(
            'nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits',
            shell=True, capture_output=True, text=True
        )
        out = result.stdout.strip()
        if out.isdigit():
            return int(out)
        return 0
    except Exception as e:
        print(f"Error reading GPU: {e}")
        return 0

def update(frame):
    util = get_gpu_utilization()
    utilization_data.append(util)
    
    line.set_ydata(utilization_data)
    
    # Live Color Morphing based on load intensity
    if util >= 80:
        line.set_color('#ff2a2a') # Red = Bottleneck/Max Load
    elif util >= 30:
        line.set_color('#ffb833') # Yellow = Active Compute
    else:
        line.set_color('#76b900') # Green = Idle/Light
        
    # We redraw the shaded area below the line as well
    for c in ax.collections:
        c.remove()
    if util >= 80:
        ax.fill_between(list(range(points)), 0, utilization_data, color='#ff2a2a', alpha=0.3)
    elif util >= 30:
        ax.fill_between(list(range(points)), 0, utilization_data, color='#ffb833', alpha=0.3)
    else:
        ax.fill_between(list(range(points)), 0, utilization_data, color='#76b900', alpha=0.3)

    return line, ax.collections

print("Connecting to NVIDIA Drivers and generating live compute visualizer...")
print("Close the graph window when you are done monitoring.")

# Ping the GPU every 400 milliseconds for very fluid animation
ani = FuncAnimation(fig, update, interval=400, cache_frame_data=False)

plt.tight_layout()
plt.show()
