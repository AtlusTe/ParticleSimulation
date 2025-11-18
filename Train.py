# physics_pet_training.py
import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# Optional PyG imports if you use graph convs / radius_graph later
try:
    from torch_geometric.data import Data as GeomData
    from torch_geometric.nn import radius_graph
except Exception:
    GeomData = None
    radius_graph = None

# --------------------------
# User constants (edit)
# --------------------------
N_PARTICLES = 62
STATE_DIM = 4   # (x, y, gx, gy)
INPUT_DIM = N_PARTICLES * STATE_DIM
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------------------------
# Dataset wrapper
# --------------------------
class SnapshotDataset(Dataset):
    def __init__(self, np_array):
        # np_array shape: (N_samples, INPUT_DIM)
        self.data = torch.tensor(np_array, dtype=torch.float32)

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        # return flattened vector (INPUT_DIM,)
        return self.data[idx]

# --------------------------
# Simple per-particle MLP and PET stub
# --------------------------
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
    """
    Simplified local permutation-equivariant transformer.
    Input: r (N_PARTICLES, STATE_DIM)
    Output: flattened per-particle score (N_PARTICLES * STATE_DIM,)
    """
    def __init__(self, input_dim=STATE_DIM, latent_dim=128, output_dim=STATE_DIM):
        super().__init__()
        self.x_embed = ParticleMLP(2, latent_dim // 2)
        self.g_embed = ParticleMLP(2, latent_dim // 2)
        # simple equivariant-like block. Replace with real local attention/TransformerConv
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
        # r_particles: (N_PARTICLES, STATE_DIM)
        x_in = r_particles[:, :2]
        g_in = r_particles[:, 2:]
        z = torch.cat([self.x_embed(x_in), self.g_embed(g_in)], dim=-1)  # (N_PARTICLES, latent)
        z = self.equiv_block(z)  # placeholder for local attention
        per_particle = self.decoder(z)  # (N_PARTICLES, STATE_DIM)
        return per_particle.flatten()   # (INPUT_DIM,)

# --------------------------
# Divergence utilities
# --------------------------
def divergence_hutchinson(output_vec, input_vec, n_samples=1):
    """
    Hutchinson estimator for divergence: E[z^T J z] where J = dF/dr.
    output_vec: tensor shape (INPUT_DIM,)
    input_vec: tensor shape (INPUT_DIM,) requires_grad=True
    n_samples: number of Hutchinson samples to average
    Returns scalar divergence estimate (torch scalar)
    """
    div_est = 0.0
    for _ in range(n_samples):
        # Use Rademacher (±1) or gaussian; Rademacher often lower variance
        z = torch.randint(0, 2, input_vec.shape, device=input_vec.device, dtype=output_vec.dtype) * 2.0 - 1.0
        Jv = torch.autograd.grad(outputs=output_vec, inputs=input_vec,
                                grad_outputs=z, retain_graph=True, create_graph=True)[0]
        div_est = div_est + (Jv * z).sum()
    return div_est / float(n_samples)

# Optional exact divergence (costly) for small dims
def divergence_exact(output_vec, input_vec):
    # torch.autograd.functional.jacobian could be used but expensive.
    J = torch.autograd.functional.jacobian(lambda y: output_vec, input_vec, create_graph=True)
    # J shape (INPUT_DIM, INPUT_DIM)
    return torch.trace(J)

# --------------------------
# Placeholder: implement physics drift in torch
# --------------------------
def calculate_drift_torch(positions, orientations):
    """
    positions: (N_PARTICLES, 2)
    orientations: (N_PARTICLES, 2)
    Return: per-particle drift vector shape (N_PARTICLES, STATE_DIM)
    Replace with the true physics from your simulator, implemented with torch ops.
    """
    N = positions.shape[0]
    # Example simple drift: push particles toward origin and small coupling from orientation
    drift_pos = -0.1 * positions + 0.01 * orientations
    drift_orient = -0.05 * orientations
    return torch.cat([drift_pos, drift_orient], dim=-1)

# --------------------------
# Composite loss
# --------------------------
def calculate_physics_loss(r_alpha_flat, model,
                            epsilon=0.1, gamma=0.1, hutchinson_samples=1):
    """
    r_alpha_flat: (INPUT_DIM,) flattened, requires_grad=True
    model: LocalPET instance
    Returns: scalar loss
    """
    # reshape
    r_particles = r_alpha_flat.view(N_PARTICLES, STATE_DIM)

    # forward: predicted score b_hat (INPUT_DIM,)
    b_hat = model(r_particles)  # returns flat
    # ensure grad graph
    # Score matching loss L_sm = |b|^2 + 2 * div b
    div_b = divergence_hutchinson(b_hat, r_alpha_flat, n_samples=hutchinson_samples)
    L_sm = torch.sum(b_hat**2) + 2.0 * div_b

    # FPE residual
    # Build D_inv_diag: pattern [1/epsilon, 1/epsilon, 1/gamma, 1/gamma, ...] per particle
    # We'll make D_inv_diag as shape (INPUT_DIM,)
    per_particle = torch.tensor([1.0/epsilon, 1.0/epsilon, 1.0/gamma, 1.0/gamma], device=r_alpha_flat.device, dtype=r_alpha_flat.dtype)
    D_inv_diag = per_particle.repeat(N_PARTICLES)  # (INPUT_DIM,)
    D_diag = 1.0 / D_inv_diag  # D (diagonal)

    # compute B_vector from physics (flattened)
    r_reshaped = r_particles
    positions = r_reshaped[:, :2]
    orientations = r_reshaped[:, 2:]
    B_vector = calculate_drift_torch(positions, orientations).flatten()

    # v_hat = b(r) - D * b_hat
    v_hat = B_vector - D_diag * b_hat

    div_v = divergence_hutchinson(v_hat, r_alpha_flat, n_samples=hutchinson_samples)
    v_dot_b = torch.sum(v_hat * b_hat)
    L_FPE = (div_v + v_dot_b)**2

    return L_sm + L_FPE

# --------------------------
# Training loop
# --------------------------
def train(dataset_np,
            epochs=50,
            batch_size=16,
            lr=1e-4,
            hutchinson_samples=1,
            device=DEVICE):
    dataset = SnapshotDataset(dataset_np)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=0)

    model = LocalPET().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs+1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for batch in loader:
            # batch shape (B, INPUT_DIM)
            batch = batch.to(device)
            optimizer.zero_grad()
            batch_loss = 0.0
            # compute per-sample losses because divergence uses per-sample grad
            for i in range(batch.shape[0]):
                r = batch[i].clone().detach().requires_grad_(True)
                loss_i = calculate_physics_loss(r, model,
                                                hutchinson_samples=hutchinson_samples)
                batch_loss = batch_loss + loss_i
            avg_loss = batch_loss / float(batch.shape[0])
            avg_loss.backward()
            optimizer.step()

            total_loss += avg_loss.item()
            n_batches += 1

        avg_epoch_loss = total_loss / max(1, n_batches)
        print(f"Epoch {epoch}/{epochs}  avg_loss={avg_epoch_loss:.6e}")

    return model

# --------------------------
# Example usage
# --------------------------
if __name__ == "__main__":
    import numpy as np
    # Replace with your path
    path = "trapped_swimmer_data_N62.npy"
    assert os.path.exists(path), f"data not found: {path}"
    data_np = np.load(path)   # expected shape (N_samples, INPUT_DIM)
    assert data_np.ndim == 2 and data_np.shape[1] == INPUT_DIM

    model_trained = train(data_np,
                            epochs=10,
                            batch_size=8,
                            lr=1e-4,
                            hutchinson_samples=1,
                            device=DEVICE)
    torch.save(model_trained.state_dict(), "pet_model.pth")
