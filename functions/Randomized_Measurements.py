import functions.Properties as properties
import numpy as np
import functions.Matrix as matrix
from scipy.linalg import expm
import functions.Haar as haar
from tqdm import tqdm

sx = np.array([[0, 1], [1, 0]])
sy = np.array([[0, -1j], [1j, 0]])
sz = np.array([[1, 0], [0, -1]])
id2 = np.eye(2)

sigma_plus = np.array([[0, 1], [0, 0]])
sigma_minus = np.array([[0, 0], [1, 0]])

def hamming_distance(a, b):
    return sum(x != y for x, y in zip(a, b))

# Hamiltonian

J0 = 420
alpha = 1.24
B = 4.18

def Jij(i, j):
    return J0 / abs(i - j) ** alpha

def build_H_XY(J0=420, alpha=1.24, B=4.18, N=6):
    H = np.zeros((2**N, 2**N), dtype=complex)

    for i in range(N):
        for j in range(i+1, N):
            J = Jij(i, j)
            ops = [id2] * N
            ops[i] = sigma_plus
            ops[j] = sigma_minus
            H += J * matrix.kron_n(*ops)

            ops[i] = sigma_minus
            ops[j] = sigma_plus
            H += J * matrix.kron_n(*ops)
        
    for j in range(N):
        ops = [id2] * N
        ops[j] = sz
        H += B * matrix.kron_n(*ops)

    return H

# Prepare Neel Ordered State

def prepare_neel_state(N):
    psi_0 = np.array([1, 0]) # |down>
    psi_1 = np.array([0, 1]) # |up>

    psi = psi_0
    for n in range(1, N):
        psi = np.kron(psi, psi_1 if n % 2 else psi_0)

    return psi


# Time Evolution

def time_evolve(rho0, H, t):
    U = expm(-1j * H * t)
    return U @ rho0 @ U.conj().T

# Estimation of Purity with Randomized Measurements

def estimate_purity_randomized(rho_A, num_unitaries=150, num_measurements=500):
    d = rho_A.shape[0]
    N_A = int(np.log2(d))
    # print(f"Subsystem size: {N_A} qubits")
    # print(f"Subsystem dimension: {d} (2^{N_A})")
    purity_estimates = []

    for _ in range(num_unitaries):
        # Haar random unitary (full)
        U = np.array([haar.generate_double_random_local_unitary() for _ in range(N_A)])
        U_full = matrix.kron_n(*U)

        # Rotate rho_A
        rotated_rho = U_full @ rho_A @ U_full.conj().T
        probs = np.real(np.diagonal(rotated_rho))  # diagonal = measurement probs in z-basis

        # z-basis 샘플링
        measured_counts = np.random.multinomial(num_measurements, probs) # <sA|rho_A'|sA>
        estimated_probs = measured_counts / num_measurements

        # Eq. (2): purity estimate
        s_range = range(d)
        sum_term = 0
        for s in s_range:
            for st in s_range:
                s_bin = bin(s)[2:].zfill(N_A)
                st_bin = bin(st)[2:].zfill(N_A)
                D = hamming_distance(s_bin, st_bin)
                sum_term += ((-2) ** -D) * estimated_probs[s] * estimated_probs[st]
        
        purity_estimates.append(d * sum_term)

    return np.mean(purity_estimates)#, np.std(purity_estimates)

def simulate_total_purity_vs_time(N=6, times=np.linspace(0, 0.01, 30), noise_level=0.0):
    dims = [2]*N
    H = build_H_XY(N)
    psi0 = prepare_neel_state(N)
    rho0 = np.outer(psi0, psi0.conj())

    keep = [0, 1, 2]

    true_purities = []
    estimated_purities = []

    for t in tqdm(times):
        rho_t = time_evolve(rho0, H, t)
        
        # Noise 추가 (if needed)
        if noise_level > 0:
            rho_t = properties.add_depolarizing_noise(rho_t, noise_level)
                
        # purity = calculate_purity(rho_t)
        rho_sub = matrix.partial_trace(rho_t, keep=keep, dims=dims)
        true_purity = properties.calculate_purity(rho_sub)
        estimated_purity = estimate_purity_randomized(rho_sub, 300, 2000)
        true_purities.append(true_purity)
        estimated_purities.append(estimated_purity)

    return true_purities, estimated_purities
