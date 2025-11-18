# infer_1000.py
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

# -------------------------
# Match your training model
# -------------------------
N_PARTICLES_TRAIN = 62  # training original; kept only for sanity
STATE_DIM = 4
LATENT_DIM = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class ParticleMLP(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.GELU(),
            nn.Linear(128, out_dim)
        )
    def forward(self, x):
        return self.net(x)

class LocalPET(nn.Module):
    def __init__(self, input_dim=STATE_DIM, latent_dim=LATENT_DIM, output_dim=STATE_DIM):
        super().__init__()
        self.x_embed = ParticleMLP(2, latent_dim // 2)
        self.g_embed = ParticleMLP(2, latent_dim // 2)
        self.equiv_block = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.GELU(),
            nn.Linear(64, output_dim)
        )
    def forward(self, r_particles):
        x_in = r_particles[:, :2]
        g_in = r_particles[:, 2:]
        z = torch.cat([self.x_embed(x_in), self.g_embed(g_in)], dim=-1)
        z = self.equiv_block(z)
        per_particle = self.decoder(z)
        return per_particle.flatten()

# -------------------------
# Divergence (Hutchinson)
# -------------------------
def divergence_hutchinson(output_vec, input_vec, n_samples=1):
    # output_vec: (D,), input_vec: (D,) requires_grad=True
    div_est = 0.0
    for _ in range(n_samples):
        z = torch.randint(0,2,input_vec.shape, device=input_vec.device, dtype=output_vec.dtype) * 2.0 - 1.0
        Jv = torch.autograd.grad(outputs=output_vec, inputs=input_vec,
                                    grad_outputs=z, retain_graph=True, create_graph=True)[0]
        div_est = div_est + (Jv * z).sum()
    return div_est / float(n_samples)

# -------------------------
# Physics drift (must replace with your real torch drift)
# -------------------------
def calculate_drift_torch(positions, orientations):
    # Placeholder; replace with real physics implemented in torch.
    drift_pos = -0.1 * positions + 0.01 * orientations
    drift_orient = -0.05 * orientations
    return torch.cat([drift_pos, drift_orient], dim=-1)

# -------------------------
# Inference / metrics
# -------------------------
def load_model(path, device):
    model = LocalPET().to(device)
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model

def infer_snapshot(model, r_np, epsilon=0.1, gamma=0.1, hutchinson_samples=2):
    """
    r_np: numpy (N,4) for any N. returns dict with b_hat, v_hat, div_v (scalar), s_tot_per_particle (N,)
    """
    r_t = torch.tensor(r_np, dtype=torch.float32, device=DEVICE)
    r_flat = r_t.flatten()
    # ensure gradients for divergence
    r_flat = r_flat.clone().detach().requires_grad_(True)

    N = r_np.shape[0]
    # forward b_hat
    r_particles = r_flat.view(N, STATE_DIM)
    b_hat = model(r_particles)          # shape (N*4,)
    b_hat = b_hat.view(-1)             # already vector

    # D inverse diag
    per_particle = torch.tensor([1.0/epsilon, 1.0/epsilon, 1.0/gamma, 1.0/gamma],
                                device=DEVICE, dtype=r_flat.dtype)
    D_inv_diag = per_particle.repeat(N)   # (N*4,)
    D_diag = 1.0 / D_inv_diag

    # compute B_vector with torch physics
    positions = r_particles[:, :2]
    orientations = r_particles[:, 2:]
    Bvec = calculate_drift_torch(positions, orientations).flatten().to(DEVICE)

    # v_hat
    v_hat = Bvec - D_diag * b_hat

    # divergence of v_hat
    div_v = divergence_hutchinson(v_hat, r_flat, n_samples=hutchinson_samples).item()

    # per-particle s_tot: v_i^T D_inv_block v_i
    v_hat_particles = v_hat.view(N, STATE_DIM)
    D_inv_block = torch.diag(per_particle).to(DEVICE)  # 4x4
    # compute v_i^T D_inv v_i for each particle
    s_tot_per_particle = (v_hat_particles @ D_inv_block * v_hat_particles).sum(dim=1).detach().cpu().numpy()  # (N,)

    # return
    return {
        "b_hat": b_hat.detach().cpu().numpy(),
        "v_hat": v_hat.detach().cpu().numpy(),
        "div_v": div_v,
        "s_tot_per_particle": s_tot_per_particle,
        "positions": positions.detach().cpu().numpy()
    }

# -------------------------
# Grid mapping helper
# -------------------------
def spatial_map(positions, weights, bins=200, range_xy=None):
    """
    positions: (N,2) numpy
    weights: (N,) numpy
    returns 2D grid, xedges, yedges
    """
    if range_xy is None:
        minx, miny = positions.min(axis=0) - 1e-6
        maxx, maxy = positions.max(axis=0) + 1e-6
        range_xy = [[minx, maxx], [miny, maxy]]
    H, xedges, yedges = np.histogram2d(positions[:,0], positions[:,1],
                                        bins=bins, range=range_xy, weights=weights)
    counts, _, _ = np.histogram2d(positions[:,0], positions[:,1],
                                    bins=bins, range=range_xy)
    # avoid divide by zero
    avg = np.zeros_like(H)
    mask = counts > 0
    avg[mask] = H[mask] / counts[mask]
    return avg.T, xedges, yedges  # transpose for imshow correct orientation

# -------------------------
# Main script
# -------------------------
if __name__ == "__main__":
    # USER EDITS:
    MODEL_PATH = "pet_model.pth"                 # trained 62-particle state dict
    DATA_PATH = "trapped_swimmer_data_N1000.npy" # expected shape (N_snapshots, 1000*4)
    N_TARGET = 1000
    EPSILON = 0.1
    GAMMA = 0.1
    HUTCH_SAMPLES = 2
    BATCH_SNAPSHOTS = 10   # process this many snapshots to average heatmap
    GRID_BINS = 300

    assert os.path.exists(MODEL_PATH), f"model not found: {MODEL_PATH}"
    model = load_model(MODEL_PATH, DEVICE)
    print("Model loaded.", MODEL_PATH)

    # load data if available; otherwise synthesize fallback
    if os.path.exists(DATA_PATH):
        data_np = np.load(DATA_PATH)
        assert data_np.ndim == 2 and data_np.shape[1] == N_TARGET * STATE_DIM
        print("Loaded dataset:", DATA_PATH, "snapshots:", data_np.shape[0])
    else:
        print("DATA_PATH not found. Generating synthetic test snapshots (not physical).")
        NS = BATCH_SNAPSHOTS
        # synthetic: uniform positions in [-10,10]^2, small random orientations
        positions = np.random.uniform(-10,10,size=(NS, N_TARGET, 2)).astype(np.float32)
        orientations = np.random.normal(scale=0.1, size=(NS, N_TARGET, 2)).astype(np.float32)
        data_np = np.concatenate([positions, orientations], axis=2).reshape(NS, N_TARGET*4)

    # iterate snapshots (limit to BATCH_SNAPSHOTS for speed)
    n_snap = min(BATCH_SNAPSHOTS, data_np.shape[0])
    s_tot_accum = None
    div_vs = []
    for i in range(n_snap):
        r_flat = data_np[i]
        r_particles = r_flat.reshape(N_TARGET, STATE_DIM)
        out = infer_snapshot(model, r_particles, epsilon=EPSILON, gamma=GAMMA, hutchinson_samples=HUTCH_SAMPLES)
        s_tot = out["s_tot_per_particle"]
        pos = out["positions"]
        div_vs.append(out["div_v"])

        # accumulate per-snapshot spatial map
        grid, xe, ye = spatial_map(pos, s_tot, bins=GRID_BINS)
        if s_tot_accum is None:
            s_tot_accum = grid
        else:
            s_tot_accum += grid

    # average maps and print diagnostic
    avg_map = s_tot_accum / float(n_snap)
    mean_div_v = float(np.mean(div_vs))
    print(f"Processed {n_snap} snapshots. mean(div v) ~ {mean_div_v:.6e}")

    # Save and plot
    out_img = "epr_map_1000.png"
    plt.figure(figsize=(6,6))
    plt.imshow(avg_map, origin='lower', aspect='equal')
    plt.colorbar(label=r'$\dot s_{tot}$ (avg per cell)')
    plt.title(f"EPR spatial map (N={N_TARGET}) avg over {n_snap} snapshots\nmean(div v)={mean_div_v:.2e}")
    plt.tight_layout()
    plt.savefig(out_img, dpi=200)
    print("Saved spatial EPR map to", out_img)
    plt.show()
