import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# Config
MODEL_PATH = "pet_model.pth"
OUT_FILE = "pet_simulation.gif"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Dummy model structure (replace with your model definition)
class PETModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(10, 10)
    def forward(self, x):
        return self.fc(x)

# Load model
model = PETModel().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()
print(f"Loaded trained model from {MODEL_PATH}")

# Example synthetic trajectory
T, N = 301, 62
trajectory = np.cumsum(np.random.randn(T, N, 2) * 0.1, axis=0)
print(f"Generated trajectory: {trajectory.shape}")

# Visualization setup
fig, ax = plt.subplots(figsize=(6, 6))
ax.set_xlim(-5, 5)
ax.set_ylim(-5, 5)
scat = ax.scatter([], [])

def init():
    scat.set_offsets([])
    return (scat,)

def update(frame):
    scat.set_offsets(trajectory[frame])
    ax.set_title(f"Frame {frame}/{T}")
    return (scat,)

ani = animation.FuncAnimation(fig, update, frames=T, init_func=init, interval=40, blit=True)

# Save as GIF using PillowWriter (no FFmpeg)
writer = animation.PillowWriter(fps=25)
ani.save(OUT_FILE, writer=writer)
print(f"Saved animation to {OUT_FILE}")
