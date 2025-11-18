import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# --- Load data ---
data = np.load('trapped_swimmer_data_N62.npy')
N, DIM = 62, 2
positions = data[:, :N*DIM].reshape(-1, N, DIM)

# --- Setup plot ---
fig, ax = plt.subplots(figsize=(6, 6))
scat = ax.scatter([], [], s=40, c='lime', alpha=0.7)
ax.set_xlim(positions[:, :, 0].min(), positions[:, :, 0].max())
ax.set_ylim(positions[:, :, 1].min(), positions[:, :, 1].max())
ax.set_aspect('equal')
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("Active Particle Simulation (N=62)")

# --- Update function ---
def update(frame):
    scat.set_offsets(positions[frame])
    ax.set_title(f"Frame {frame + 1}/{len(positions)}")
    return scat,

# --- Create animation ---
ani = FuncAnimation(fig, update, frames=len(positions), interval=30, blit=True)

# --- Save animation ---
print("Saving animation... this may take some time.")
try:
    ani.save("trapped_swimmer_N62.gif", writer='pillow', fps=30)
    print("Saved as trapped_swimmer_N62.gif")
except Exception as e:
    print("GIF save failed:", e)

plt.close(fig)
