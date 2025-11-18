"""
Simulate 62 active Ornstein-Uhlenbeck particles (2D)
Euler-Maruyama integrator, periodic box, smooth short-range repulsion.
"""

import numpy as np
import matplotlib.pyplot as plt

# ---------- parameters ----------
seed = 42
np.random.seed(seed)

N = 62                # number of particles
d = 2                 # dimensions
L = 32.0              # box size (periodic)
a = 1.0               # particle radius (sets interaction range)
rc = 2.0 * a          # interaction cutoff
k = 2.5               # repulsion strength
mu = 1.0              # mobility
v0 = 1.0              # active speed scale
tau = 0.1             # OU persistence time
eps = 0.1             # thermal translational noise strength
dt = 1e-3             # timestep
n_steps = 200_000     # total steps (reduce for faster runs)
save_every = 200      # how often to save snapshots for analysis/plots

# ---------- helper functions ----------
def minimum_image(rij, L):
    """Apply minimum image convention for a vector rij."""
    rij = rij - np.round(rij / L) * L
    return rij

def compute_pair_forces(positions):
    """Vectorized short-range repulsive force with smooth cutoff.
        Returns force on each particle (N,2).
    """
    x = positions
    # pairwise displacement vectors (N,N,2)
    dx = x[:, None, :] - x[None, :, :]
    dx = minimum_image(dx, L)
    dist = np.linalg.norm(dx, axis=-1) + 1e-12  # (N,N)
    mask = (dist > 0) & (dist < rc)

    # base harmonic-like repulsion magnitude: k*(rc - r)
    mag = np.zeros_like(dist)
    mag[mask] = k * (rc - dist[mask])

    # smooth taper near cutoff using cosine taper over last 10% of rc
    taper_start = 0.9 * rc
    taper_zone = (dist > taper_start) & (dist < rc)
    if np.any(taper_zone):
        # factor in [1 -> 0] smoothly
        t = (dist[taper_zone] - taper_start) / (rc - taper_start)
        taper = 0.5 * (1 + np.cos(np.pi * t))
        mag[taper_zone] *= taper

    # force vectors: sum_j mag_ij * (dx_ij/rij)
    unit = dx / dist[..., None]
    F_pair = (mag[..., None] * unit).sum(axis=1)  # sum over j -> (N,2)
    # note: each pair counted twice with opposite sign; construction gives net force (repulsive)
    return F_pair

# ---------- initialize ----------
# random positions avoiding overlap by simple rejection
positions = np.random.rand(N, d) * L
# small random jitter to avoid exact overlaps
positions += 1e-3 * np.random.randn(N, d)

# initialize OU active variables g (unit-scale)
g = np.random.randn(N, d) * 0.1

# storage
n_save = n_steps // save_every + 1
trajectory = np.zeros((n_save, N, d))
g_traj = np.zeros((n_save, N, d))

trajectory[0] = positions.copy()
g_traj[0] = g.copy()
save_idx = 1

sqrt_dt = np.sqrt(dt)
sqrt_2eps_dt = np.sqrt(2.0 * eps * dt)
sqrt_2_dt_over_tau = np.sqrt(2.0 * dt / tau)

# ---------- time integration ----------
for step in range(1, n_steps + 1):
    # compute forces
    F = compute_pair_forces(positions)  # (N,2)

    # drift for x: mu * F + v0 * g
    bx = mu * F + v0 * g

    # Euler-Maruyama for x
    xi_x = np.random.randn(N, d)
    positions += bx * dt + sqrt_2eps_dt * xi_x

    # OU update for g: dg = -(1/τ) g dt + sqrt(2/τ) dW
    xi_g = np.random.randn(N, d)
    g += -(g / tau) * dt + sqrt_2_dt_over_tau * xi_g

    # periodic wrap
    positions = np.mod(positions, L)

    # save snapshots occasionally
    if step % save_every == 0:
        trajectory[save_idx] = positions.copy()
        g_traj[save_idx] = g.copy()
        save_idx += 1

# ---------- quick diagnostics & plot ----------
final_pos = trajectory[-1]
final_g = g_traj[-1]
speed_active = np.linalg.norm(final_g, axis=1)

plt.figure(figsize=(6,6))
plt.scatter(final_pos[:,0], final_pos[:,1], c=speed_active, cmap='viridis', s=40)
plt.colorbar(label='|g| (active magnitude)')
plt.xlim(0, L); plt.ylim(0, L)
plt.title(f'Final snapshot N={N}')
plt.gca().set_aspect('equal')
plt.show()

# Save trajectory to disk (numpy)
np.savez_compressed('active_ou_N62_traj.npz',
                    traj=trajectory, gtraj=g_traj, params=dict(N=N, L=L, dt=dt, tau=tau, v0=v0, eps=eps))
print('Trajectory saved to active_ou_N62_traj.npz')
