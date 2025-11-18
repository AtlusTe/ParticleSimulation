# generate_trapped_swimmer_N1000.py
"""
Generates stationary snapshots for N=1000 active particles with harmonic trap
and short-range repulsion. Vectorized, saves npy file of shape (n_snapshots, N*4).

Usage:
    python generate_trapped_swimmer_N1000.py
Output:
    trapped_swimmer_data_N1000.npy
"""
import os
import math
import time
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------
# Simulation parameters (edit)
# ----------------------------
N = 1000                       # target particle count
STATE_DIM = 4                  # (x,y,gx,gy) where g is unit orientation vector
OUT_PATH = "trapped_swimmer_data_N1000.npy"

DT = 1e-4                      # time step (reduce if unstable)
STEPS = 20000                  # total integration steps
EQUIL_STEPS = 5000             # steps to discard as equilibration
SNAP_INTERVAL = 500            # collect snapshot every this many steps after equilibration
SEED = 42

# Physical parameters (keep same as N=62 run)
A_trap = 0.05                  # harmonic trap coefficient F_trap = -A * x
v0 = 1.0                       # self-propulsion speed magnitude
k_rep = 20.0                   # repulsion strength
sigma = 0.5                    # repulsion length scale (particles "soft radius")
cutoff = 1.0                   # interaction cutoff distance
D_trans = 0.01                 # translational diffusion coefficient
D_rot = 0.1                    # rotational diffusion coefficient (for orientations)

# Diagnostics
PRINT_EVERY = 500

# ----------------------------
# Utilities
# ----------------------------
rng = np.random.default_rng(SEED)

def unit_vectors_from_angles(angles):
    return np.stack([np.cos(angles), np.sin(angles)], axis=1)  # shape (N,2)

def compute_pairwise_repulsion(positions, k_rep, sigma, cutoff, eps=1e-8):
    """
    Vectorized pairwise short-range repulsion.
    positions: (N,2)
    Returns forces shape (N,2)
    Force model (soft linear): for r < sigma: F = k_rep * (sigma - r) * (r_vec / r)
    Only consider r < cutoff (>= sigma may still be used depending on model)
    """
    # pairwise displacements: (N, N, 2)
    disp = positions[:, None, :] - positions[None, :, :]   # r_i - r_j
    dist2 = np.sum(disp*disp, axis=-1)                    # (N,N)
    # avoid self interaction
    np.fill_diagonal(dist2, np.inf)
    dist = np.sqrt(dist2 + eps)
    # mask of interacting pairs
    mask = dist < cutoff
    # compute magnitude only where dist < sigma (you can choose sigma=cutoff behavior)
    # We'll apply repulsion when dist < sigma (strong short-range repulsion)
    mask_rep = mask & (dist < sigma)
    if not np.any(mask_rep):
        return np.zeros_like(positions)

    # (sigma - dist) where mask_rep else 0
    magn = np.zeros_like(dist)
    magn[mask_rep] = (sigma - dist[mask_rep])   # positive when overlapping
    # unit vectors r_ij (i <- j displacement direction): use disp / dist[...,None]
    # force on i is sum_j k_rep * magn_ij * (disp_ij / dist_ij)
    disp_unit = np.zeros_like(disp)
    disp_unit[mask_rep] = disp[mask_rep] / dist[mask_rep][..., None]
    # force matrix on i from each j
    F_pair = k_rep * (magn[..., None] * disp_unit)  # (N,N,2)
    # sum over j
    F_on_i = np.sum(F_pair, axis=1)
    return F_on_i

# ----------------------------
# Main integration
# ----------------------------
def run_simulation():
    print(f"Sim start N={N} DT={DT} STEPS={STEPS} seed={SEED}")
    # initialize positions in a box small enough to encourage clustering
    positions = rng.uniform(low=-1.0, high=1.0, size=(N,2)).astype(np.float64)
    angles = rng.uniform(0.0, 2*math.pi, size=(N,))
    orientations = unit_vectors_from_angles(angles)   # (N,2)

    snapshots = []
    t0 = time.time()
    last_print = t0
    for step in range(1, STEPS+1):
        # compute forces
        # harmonic trap
        F_trap = -A_trap * positions           # (N,2)

        # pairwise repulsion
        F_rep = compute_pairwise_repulsion(positions, k_rep, sigma, cutoff)

        # self propulsion velocity
        v_self = v0 * orientations             # (N,2)

        # stochastic noise increments (Euler-Maruyama)
        noise_pos = np.sqrt(2.0 * D_trans * DT) * rng.standard_normal((N,2))
        noise_theta = np.sqrt(2.0 * D_rot * DT) * rng.standard_normal((N,))

        # deterministic velocity for position: v_self + F_trap + F_rep
        velocity = v_self + F_trap + F_rep    # (N,2)

        # update positions
        positions += velocity * DT + noise_pos

        # update angles (simple rotational diffusion)
        angles += noise_theta
        # keep angles in [-pi,pi] optionally
        angles = (angles + math.pi) % (2*math.pi) - math.pi
        orientations = unit_vectors_from_angles(angles)

        # diagnostics & snapshots after equilibration
        if step > EQUIL_STEPS and (step - EQUIL_STEPS) % SNAP_INTERVAL == 0:
            # snapshot shape (N,4) -> flatten later
            snapshot = np.concatenate([positions, orientations], axis=1)  # (N,4)
            snapshots.append(snapshot.astype(np.float32))

        # print basic diagnostics occasionally
        if step % PRINT_EVERY == 0:
            # mean radius from origin
            mean_r = np.mean(np.linalg.norm(positions, axis=1))
            # approximate pairwise overlap measure
            # compute fraction of pairs within sigma
            # to save time compute only 500 random samples if N large
            sample_idx = rng.choice(N, size=min(N,500), replace=False)
            pos_sample = positions[sample_idx]
            disp_samp = pos_sample[:, None, :] - positions[None, :, :]
            dist_samp = np.sqrt(np.sum(disp_samp*disp_samp, axis=-1) + 1e-12)
            frac_close = np.mean(dist_samp < sigma)
            now = time.time()
            print(f"step {step}/{STEPS}  mean_r={mean_r:.4f}  frac_close_sample={frac_close:.4f}  time_elapsed={(now-t0):.1f}s")
            last_print = now

    # finalize snapshots into numpy array shape (n_snapshots, N*4)
    if len(snapshots) == 0:
        raise RuntimeError("No snapshots collected. Increase STEPS or reduce EQUIL_STEPS/SNAP_INTERVAL.")

    arr = np.stack(snapshots, axis=0)   # (n_snapshots, N, 4)
    arr_flat = arr.reshape(arr.shape[0], N * 4)
    np.save(OUT_PATH, arr_flat)
    print(f"Saved {OUT_PATH} shape={arr_flat.shape}")

    # Quick visualization of last snapshot cluster
    last = snapshots[-1]
    plt.figure(figsize=(5,5))
    plt.scatter(last[:,0], last[:,1], s=4)
    plt.title(f"Last snapshot (N={N})  mean r={np.mean(np.linalg.norm(last[:,:2],axis=1)):.3f}")
    plt.xlabel("x"); plt.ylabel("y"); plt.axis("equal")
    plt.tight_layout()
    plt.savefig("last_snapshot_N1000.png", dpi=200)
    print("Saved last_snapshot_N1000.png")
    plt.show()

if __name__ == "__main__":
    run_simulation()
