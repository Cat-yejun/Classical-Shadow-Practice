import numpy as np
from scipy.linalg import ishermitian
from scipy.linalg import eigh
import functions.Classical_Shadows as CS
import functions.Matrix as mat
import functions.Properties as prop
import matplotlib.pyplot as plt
import torch
from scipy.linalg import expm

# np.random.seed(42)

def XXZ_random_field_hamiltonian(J, delta, h_strength, N, seed=None):
    # Pauli matrices
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    id2 = np.eye(2, dtype=complex)

    # Random seed for reproducibility
    if seed is not None:
        np.random.seed(seed)

    # Generate random field h_i ∈ [-h_strength, h_strength]
    h_list = np.random.uniform(-h_strength, h_strength, size=N)

    # Build Hamiltonian
    H = np.zeros((2**N, 2**N), dtype=complex)

    # Interaction terms: XX, YY, ZZ
    for i in range(N - 1):  # open boundary
        for (pauli1, pauli2, coeff) in [(sx, sx, J), (sy, sy, J), (sz, sz, J * delta)]:
            ops = [id2] * N
            ops[i] = pauli1
            ops[i + 1] = pauli2
            H += coeff * mat.kron_n(*ops)

    # On-site disorder field: h_i * Z_i
    for i in range(N):
        ops = [id2] * N
        ops[i] = sz
        H += h_list[i] * mat.kron_n(*ops)

    return H, h_list

def diagonalize(H):
    eigvals, eigvecs = eigh(H)
    return eigvals, eigvecs

qubits = 6
mat_size = 2**qubits
num_repeats = 1
all_runs = []
all_runs_delocal = []

R1 = np.random.rand(mat_size, mat_size) - 0.5 * np.ones([mat_size, mat_size])
R2 = np.random.rand(mat_size, mat_size) - 0.5 * np.ones([mat_size, mat_size])

hamiltonian = (R1 + R1.conj().T) / 2 + 1j * (R2 - R2.conj().T) / 2

print("number of qubits:", qubits)
print("is the hamiltonian hermitian? :", ishermitian(hamiltonian))

eigvals, eigvecs = diagonalize(hamiltonian)

# print("Ground state energy:", eigvals[0])
# print("Ground state:", eigvecs[:, 3])

Z = np.array([[1, 0], [0, -1]])
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
observables = [Z, X, Y]

num_snapshots, _ = CS.shadow_bound(error=0.05, observables=observables, failure_rate=0.01)
psi_ground = eigvecs[:, 0]
rho_ground = np.outer(psi_ground, psi_ground.conj())

psi_delocalized = eigvecs[:, qubits//2 - 1]
rho_delocalized = np.outer(psi_delocalized, psi_delocalized.conj())

rho_A_exact = mat.partial_trace(rho_ground, keep=list(range(qubits//2)), dims=[2]*qubits)
S_exact = prop.Renyi_Entropy(prop.Purity(rho_A_exact))
# S_exact = prop.von_neumann_entropy(rho_ground)

rho_A_exact_delocal = mat.partial_trace(rho_delocalized, keep=list(range(qubits//2)), dims=[2]*qubits)
S_exact_delocal = prop.Renyi_Entropy(prop.Purity(rho_A_exact_delocal))
# S_exact_delocal = prop.von_neumann_entropy(rho_delocalized)

H, H_list = XXZ_random_field_hamiltonian(J=420.0, delta=1.0, h_strength=1260.0, N=qubits)
U = expm(-1j * H * 10)

rho_t = U @ rho_delocalized @ U.conj().T

# -----------------------| Classical Shadow Construction |-------------------------------

for _ in range(num_repeats):
    shadow_data = CS.simulate_shadow_with_depth(rho_delocalized, num_snapshots//20, L=1)
    rho_shadow = CS.shadow_state_reconstruction_with_depth(shadow_data)

    # shadow_data_delocal = CS.simulate_shadow_with_depth(rho_delocalized, num_snapshots//20, L=1)
    # rho_shadow_delocal = CS.shadow_state_reconstruction_with_depth(shadow_data_delocal)

    shadow_data_delocal = CS.simulate_shadow_with_depth(rho_t, num_snapshots//20, L=1)
    rho_shadow_delocal = CS.shadow_state_reconstruction_with_depth(shadow_data_delocal)

    # shadow_data_delocal = CS.simulate_shadow_from_rho_global_clifford(rho_ground, num_snapshots//20)
    # rho_shadow_delocal = CS.shadow_state_reconstruction_global(shadow_data_delocal)

    rho_A_shadow = mat.partial_trace(rho_shadow, keep=list(range(qubits//2)), dims=[2]*qubits)
    S_shadow = prop.Renyi_Entropy(prop.Purity(rho_A_shadow))
    # S_shadow = prop.von_neumann_entropy(rho_shadow)
    all_runs.append(S_shadow)

    rho_A_shadow_delocal = mat.partial_trace(rho_shadow_delocal, keep=list(range(qubits//2)), dims=[2]*qubits)
    S_shadow_delocal = prop.Renyi_Entropy(prop.Purity(rho_A_shadow_delocal))
    # S_shadow_delocal = prop.von_neumann_entropy(rho_shadow_delocal)
    all_runs_delocal.append(S_shadow_delocal)

print("S_vN (exact_ground):", S_exact)
print("S_vN (exact_delocal):", S_exact_delocal)
print("S_vN (shadow_ground):", np.mean(all_runs))
print("S_vN (shadow_delocalized):", np.mean(all_runs_delocal))
print("Absolute error(ground state):", abs((S_exact - np.mean(all_runs))/S_exact)*100)
print("Absolute error(delocalized):", abs((S_exact_delocal - np.mean(all_runs_delocal))/S_exact_delocal)*100)
# sys.stdout.close()

plt.boxplot(all_runs, positions=[0], widths=0.4, boxprops=dict(color='r'), medianprops=dict(color='r'))
plt.boxplot(all_runs_delocal, positions=[0], widths=0.4, boxprops=dict(color='b'), medianprops=dict(color='b'))
plt.scatter(0, S_exact, color='red', label="Exact Entropy ground", zorder=10)
plt.scatter(0, S_exact_delocal, color='blue', label="Exact Entropy delocalized", zorder=10)
plt.xticks([0], ["Shadow Estimation"])
plt.ylim(0, max(S_exact, S_exact_delocal) + abs(max(S_exact, S_exact_delocal) - max(np.max(all_runs), np.max(all_runs_delocal))) * 1.2)
plt.ylabel("von Neumann Entropy")
plt.title("Shadow vs Exact Entropy")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()