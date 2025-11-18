import numpy as np
import time
import argparse

# I. System and Simulation Parameters [1]

N_PARTICLES = 62  # Number of active swimmers
DIMENSION = 2     # Spatial dimension (2D)

# Physical parameters for the Trapped Active Swimmer system
MU = 1.0          # Mobility (mu)
GAMMA = 0.1       # Orientational noise rate (gamma)
EPSILON = 0.1     # Translational noise scale (epsilon)
V0 = 0.2          # Self-propulsion speed (v0) - Example value [1]
A = 0.5           # Harmonic trap coefficient (A) - increased default strength
K = 2.5           # Repulsive force stiffness (k)
A_RAD = 1.0       # Particle radius (a)

# Numerical integration parameters
DT = 1e-3         # Time step (Delta t)
T_EQUILIBRATION = 10.0  # Time for system to reach steady state (10 / gamma is a good estimate)
N_STEPS_EQUIL = int(T_EQUILIBRATION / DT)
N_SAMPLES = 1000  # Number of data snapshots to collect
SAMPLE_INTERVAL = 100 # Steps between collecting samples (to ensure statistical independence)

# II. Force and Drift Calculation

def calculate_repulsive_force(positions):
    """
    Calculates the short-range repulsive force (F_rep) based on the potential V(x).
    """
    # Positions has shape (N, 2)
    
    # Calculate all pairwise difference vectors (r_ij = x_i - x_j)
    r_ij = positions[:, np.newaxis, :] - positions[np.newaxis, :, :] # Shape (N, N, 2)
    
    # Calculate distances |r_ij|
    dist_ij = np.sqrt(np.sum(r_ij**2, axis=-1)) # Shape (N, N)

    # Identify interacting pairs: where distance is less than 2*a and not self-interaction
    interaction_mask = (dist_ij < 2 * A_RAD) & (dist_ij > 1e-10) 

    # Calculate magnitude of the repulsive force for interacting pairs
    # Force magnitude |F_ij| = k * (2*a - |r_ij|)
    force_magnitude = K * (2 * A_RAD - dist_ij)
    
    # Pre-calculate the unit vector r_ij / |r_ij|
    dist_ij_safe = np.where(dist_ij == 0, 1e-10, dist_ij) 
    unit_vector = r_ij / dist_ij_safe[:, :, np.newaxis] # Shape (N, N, 2)

    # Total force vector F_ij = magnitude * unit_vector
    # Mask to keep only forces from actual interacting pairs
    total_force_matrix = force_magnitude[:, :, np.newaxis] * unit_vector
    total_force_matrix[~interaction_mask, :] = 0.0

    # Sum up forces exerted on particle i from all other particles j
    total_rep_force = np.sum(total_force_matrix, axis=1)

    return total_rep_force

def calculate_drift(positions, orientations):
    """
    Calculates the deterministic drift vector b(r) = (b_x, b_g).
    """
    # 1. Conservative Forces (Trap + Repulsive)
    F_rep = calculate_repulsive_force(positions)
    F_trap = -A * positions # Harmonic trap force F = -A * x
    
    # Total conservative force
    F_cons = F_trap + F_rep
    
    # 2. Translational Drift (b_x)
    # b_x^i = mu * F_cons^i + v0 * g^i
    b_x = MU * F_cons + V0 * orientations

    # 3. Orientational Drift (b_g)
    # b_g^i = -gamma * g^i
    b_g = -GAMMA * orientations

    return b_x, b_g

# III. SDE Integration (Euler-Maruyama)

def step_sde(positions, orientations):
    """
    Performs one step of the Euler-Maruyama integration for both x and g dynamics.
    """
    # Calculate deterministic drift
    b_x, b_g = calculate_drift(positions, orientations)

    # 1. Noise Terms
    # Translational noise: sqrt(2*epsilon) * eta_x * sqrt(dt)
    noise_x = np.sqrt(2 * EPSILON * DT) * np.random.normal(size=positions.shape)
    
    # Orientational noise: sqrt(2*gamma) * eta_g * sqrt(dt)
    noise_g = np.sqrt(2 * GAMMA * DT) * np.random.normal(size=orientations.shape)

    # 2. Update x positions
    positions += b_x * DT + noise_x

    # 3. Update g orientations
    orientations += b_g * DT + noise_g

    return positions, orientations

# IV. Data Generation and Main Loop

def generate_training_data():
    """
    Initializes the system and runs the simulation to generate a dataset of 
    stationary configurations.
    """
    print(f"Starting simulation for N={N_PARTICLES} AOU particles (4N={4*N_PARTICLES} dimensions)")
    
    # Initialize state: positions (x) and orientations (g)
    initial_radius = 5.0
    initial_positions = initial_radius * (2 * np.random.rand(N_PARTICLES, DIMENSION) - 1.0)
    initial_orientations = 2 * np.random.rand(N_PARTICLES, DIMENSION) - 1.0
    
    # Normalize orientations to set initial propulsion direction
    norms = np.linalg.norm(initial_orientations, axis=1, keepdims=True)
    initial_orientations = initial_orientations / np.where(norms == 0, 1.0, norms)
    
    positions = initial_positions
    orientations = initial_orientations
    
    print(f"1. Equilibration Phase: Running for {T_EQUILIBRATION} time units ({N_STEPS_EQUIL} steps) at dt={DT}")
    
    start_time = time.time()
    
    # Run equilibration steps
    for step in range(N_STEPS_EQUIL):
        positions, orientations = step_sde(positions, orientations)
        if step % 10000 == 0:
            print(f"  > Equilibration step {step}/{N_STEPS_EQUIL}")

    end_time = time.time()
    print(f"Equilibration complete. Time elapsed: {end_time - start_time:.2f} s")

    # Start collecting stationary data
    data_samples = []# <-- CORRECTION APPLIED: Initializing as an empty list
    print(f"\n2. Data Collection Phase: Collecting {N_SAMPLES} samples.")

    total_collection_steps = N_SAMPLES * SAMPLE_INTERVAL
    start_time = time.time()
    
    for i in range(total_collection_steps):
        positions, orientations = step_sde(positions, orientations)
        
        if i % SAMPLE_INTERVAL == 0:
            # Combine x and g into a single state vector r = (x1, g1, x2, g2,...)
            r_alpha = np.concatenate((positions, orientations), axis=1).flatten()
            data_samples.append(r_alpha)
            
            if len(data_samples) % 100 == 0:
                print(f"  > Collected {len(data_samples)}/{N_SAMPLES} samples.")

            if len(data_samples) >= N_SAMPLES:
                break
    
    end_time = time.time()
    print(f"Collection complete. Time elapsed: {end_time - start_time:.2f} s")

    # Convert list of arrays to a final NumPy matrix
    dataset = np.stack(data_samples)
    print(f"Final dataset shape: {dataset.shape}")
    
    # np.save('trapped_swimmer_data_N62.npy', dataset)

    return dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run trapped swimmer simulation or validation.')
    parser.add_argument('--A', type=float, default=A, help='Harmonic trap coefficient (overrides default in file)')
    parser.add_argument('--validate', action='store_true', help='Run single-particle trap validation instead of full dataset generation')
    parser.add_argument('--save', action='store_true', help='Save generated dataset to .npy when generating data')
    args = parser.parse_args()

    # Override harmonic trap coefficient
    A = args.A

    if args.validate:
        def validate_single_particle_trap(runtime=50.0, dt=DT):
            """Validate trap strength by comparing simulated steady-state variance
            of a single particle (V0=0, no interactions) to the analytic OU result.

            Analytic result per component: Var(x) = epsilon / (mu * A)
            """
            print(f"Running single-particle trap validation with A={A}, DT={dt}")

            # Backup globals that we'll temporarily change
            N_backup = globals().get('N_PARTICLES')
            V0_backup = globals().get('V0')
            K_backup = globals().get('K')

            # Temporarily set single-particle, no self-propulsion, no repulsion
            globals()['N_PARTICLES'] = 1
            globals()['V0'] = 0.0
            globals()['K'] = 0.0

            n_steps = int(runtime / dt)

            # Initialize particle near origin
            positions = np.zeros((1, DIMENSION))
            orientations = np.zeros((1, DIMENSION))

            # Warm up to steady state (short burn-in)
            for _ in range(max(10, n_steps // 10)):
                positions, orientations = step_sde(positions, orientations)

            # Collect statistics
            samples = []
            for _ in range(n_steps):
                positions, orientations = step_sde(positions, orientations)
                samples.append(positions.copy())

            samples = np.vstack(samples).reshape(-1, DIMENSION)
            empirical_var = np.var(samples, axis=0)

            analytic_var = EPSILON / (MU * A)

            print(f"Analytic per-component variance = {analytic_var:.6e}")
            print(f"Empirical var (per component) = {empirical_var}")

            # Restore globals
            globals()['N_PARTICLES'] = N_backup
            globals()['V0'] = V0_backup
            globals()['K'] = K_backup

            return analytic_var, empirical_var

        validate_single_particle_trap()
    else:
        simulation_data = generate_training_data()
        if args.save:
            np.save('trapped_swimmer_data_N62.npy', simulation_data)
            print("Saved to trapped_swimmer_data_N62.npy")
