# visualize_trapped_swimmer_save.py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import os

# --- Config ---
DATA_PATH = "trapped_swimmer_data_N1000.npy"
OUTPUT_MP4 = "trapped_swimmer_animation.mp4"
OUTPUT_GIF = "trapped_swimmer_animation.gif"
INTERVAL_MS = 60
DOT_SIZE = 6

# --- Load & reshape data ---
data_flat = np.load(DATA_PATH)
n_snapshots, total_dim = data_flat.shape
N = total_dim // 4
data = data_flat.reshape(n_snapshots, N, 4)
positions = data[..., :2]

print(f"Loaded {DATA_PATH}: {n_snapshots} snapshots, N={N}")

# --- Figure setup ---
fig, ax = plt.subplots(figsize=(6, 6))
scat = ax.scatter([], [], s=DOT_SIZE, c='lime', alpha=0.7)
ax.set_xlim(np.min(positions[..., 0]) * 1.2, np.max(positions[..., 0]) * 1.2)
ax.set_ylim(np.min(positions[..., 1]) * 1.2, np.max(positions[..., 1]) * 1.2)
ax.set_xlabel("x")
ax.set_ylabel("y")

# --- Initialization ---
def init():
    scat.set_offsets(np.empty((0, 2)))
    return scat,

# --- Update per frame ---
def update(frame):
    scat.set_offsets(positions[frame])
    ax.set_title(f"Active Trapped Swimmers – Frame {frame+1}/{n_snapshots}")
    return scat,

# --- Animation ---
ani = animation.FuncAnimation(
    fig, update, frames=n_snapshots,
    init_func=init, blit=True, interval=INTERVAL_MS, repeat=False
)

# --- Save video or gif ---
# Requires ffmpeg (for MP4) or imagemagick (for GIF)
print("Rendering animation... this may take time.")
try:
    ani.save(OUTPUT_MP4, writer='ffmpeg', fps=int(1000 / INTERVAL_MS))
    print(f"Saved video: {OUTPUT_MP4}")
except Exception as e:
    print("MP4 save failed:", e)
    try:
        ani.save(OUTPUT_GIF, writer='pillow', fps=int(1000 / INTERVAL_MS))
        print(f"Saved GIF: {OUTPUT_GIF}")
    except Exception as e2:
        print("GIF save failed:", e2)

plt.close(fig)
