import functions.Clifford_Measurement as clifford
from itertools import product
import numpy as np
from tqdm import tqdm
from scipy.linalg import expm
from scipy.stats import unitary_group
import matplotlib.pyplot as plt
import pennylane as qml
from functions.Clifford_Measurement import build_canonical_clifford, random_clifford_matrix
from qiskit.quantum_info import Operator, random_clifford
import functions.Matrix as mat
import functions.Classical_Shadows as CS



np.random.seed(666)

# --- Core functions for shadow estimation ---
def renyi_entropy_2(rho):
    purity = np.real(np.trace(rho @ rho))
    return -np.log(purity)

def trace_purity(rho):
    return np.real(np.trace(rho @ rho))

def partial_trace(rho, keep, dims):
    num_qubits = len(dims)
    trace_out = [i for i in range(num_qubits) if i not in keep]
    reshaped = rho.reshape([2]*num_qubits*2)
    perm = keep + trace_out + [i + num_qubits for i in keep + trace_out]
    reshaped = reshaped.transpose(perm)
    kept_dim = 2 ** len(keep)
    traced_dim = 2 ** len(trace_out)
    reshaped = reshaped.reshape((kept_dim, traced_dim, kept_dim, traced_dim))
    return np.einsum('ijik->jk', reshaped)

# --- Shadow bound utility ---
def shadow_bound(error, observables, failure_rate=0.01):
    M = len(observables)
    K = 2 * np.log(2 * M / failure_rate)
    shadow_norm = (
        lambda op: np.linalg.norm(
            op - np.trace(op) / 2 ** int(np.log2(op.shape[0])), ord=np.inf
        ) ** 2
    )
    N = 34 * max(shadow_norm(o) for o in observables) / error ** 2
    return int(np.ceil(N * K)), int(K)

# --- System setup ---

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


def XY_hamiltonian(J0, alpha, B, N):
    sx = np.array([[0, 1], [1, 0]])
    sy = np.array([[0, -1j], [1j, 0]])
    sz = np.array([[1, 0], [0, -1]])
    id2 = np.eye(2)
    sigma_plus = np.array([[0, 1], [0, 0]])
    sigma_minus = np.array([[0, 0], [1, 0]])

    def Jij(i, j):
        return J0 / abs(i - j) ** alpha

    def kron_n(*ops):
        result = np.array([[1]])
        for op in ops:
            result = np.kron(result, op)
        return result

    H = np.zeros((2**N, 2**N), dtype=complex)

    for i in range(N):
        for j in range(i + 1, N):
            J = Jij(i, j)
            ops = [id2] * N
            ops[i] = sigma_plus
            ops[j] = sigma_minus
            H += J * kron_n(*ops)
            ops[i] = sigma_minus
            ops[j] = sigma_plus
            H += J * kron_n(*ops)

    for j in range(N):
        ops = [id2] * N
        ops[j] = sz
        H += B * kron_n(*ops)

    return H


def XY_hamiltonian_with_disorder(J0, alpha, B, N):
    sx = np.array([[0, 1], [1, 0]])
    sy = np.array([[0, -1j], [1j, 0]])
    sz = np.array([[1, 0], [0, -1]])
    id2 = np.eye(2)
    sigma_plus = np.array([[0, 1], [0, 0]])
    sigma_minus = np.array([[0, 0], [1, 0]])

    def Jij(i, j):
        return J0 / abs(i - j) ** alpha

    def kron_n(*ops):
        result = np.array([[1]])
        for op in ops:
            result = np.kron(result, op)
        return result

    H = np.zeros((2**N, 2**N), dtype=complex)

    for i in range(N):
        for j in range(i + 1, N):
            J = Jij(i, j)
            ops = [id2] * N
            ops[i] = sigma_plus
            ops[j] = sigma_minus
            H += J * kron_n(*ops)
            ops[i] = sigma_minus
            ops[j] = sigma_plus
            H += J * kron_n(*ops)

    dB = 3 * J0  # disorder strength

    for j in range(N):
        Bj = B + np.random.uniform(-dB, dB)
        ops = [id2] * N
        ops[j] = sz
        H += Bj * kron_n(*ops)

    return H

def prepare_neel_state(N):
    state = np.array([1, 0])
    alt = np.array([0, 1])
    psi = state
    for i in range(1, N):
        psi = np.kron(psi, alt if i % 2 else state)
    return psi

def add_depolarizing_noise(rho, noise_level):
    d = rho.shape[0]
    return (1 - noise_level) * rho + noise_level * np.eye(d) / d




# --- Shadow simulation from global Clifford unitaries ---

def simulate_shadow_from_rho_global_clifford(rho, num_snapshots=1000):
    num_qubits = int(np.log2(rho.shape[0]))
    outcomes = np.zeros(num_snapshots, dtype=int)
    # b_lists = np.zeros((num_snapshots, num_qubits), dtype=int)
    obs_unitaries = []

    for n in tqdm(range(num_snapshots)):
        # U = Operator(build_canonical_clifford(num_qubits)).data
        # circuit, U = random_clifford_matrix(num_qubits, 10)
        U = Operator(random_clifford(num_qubits)).data
        obs_unitaries.append(U)
        rotated = U @ rho @ U.conj().T
        probs = np.real(np.diag(rotated))
        probs = np.clip(probs, 0, 1)
        probs /= np.sum(probs)
        idx = np.random.choice(2**num_qubits, p=probs)
        outcomes[n] = idx
        # b_lists[n] = [int(bit) for bit in bin(idx)[2:].zfill(num_qubits)]
    return outcomes, obs_unitaries

def shadow_state_reconstruction_global(shadow):
    outcomes, unitaries = shadow

    n = int(np.log2(unitaries[0].shape[0]))  # number of qubits
    dim = 2 ** n
    rho_est = np.zeros((dim, dim), dtype=complex)

    for idx, U in zip(outcomes, unitaries):
        # |b⟩⟨b| in computational basis
        ket = np.zeros((dim, 1), dtype=complex)
        ket[idx, 0] = 1
        proj = ket @ ket.conj().T

        # Apply reconstruction formula
        rho_i = (dim + 1) * U.conj().T @ proj @ U - np.eye(dim)#/(dim + 1)) @ U
        rho_est += rho_i

    rho_est /= len(outcomes)
    return rho_est





# --- Shadow simulation with Deep Local Clifford unitaries ---

def simulate_shadow_from_rho_local_clifford(rho, num_snapshots=1000, L=3):
    num_qubits = int(np.log2(rho.shape[0]))
    # phase_z = np.array([[1, 0], [0, -1j]])
    # H = qml.matrix(qml.Hadamard(0))
    I = np.eye(2)
    # pauli_rotations = [H @ phase_z @ H, H @ phase_z, I]

    H = qml.matrix(qml.Hadamard(0))
    S = np.array([[1, 0], [0, 1j]])
    cliffords = [H, S, S @ H, H @ S, I]

    b_lists = np.zeros((num_snapshots, num_qubits), dtype=int)
    obs_lists = np.zeros((num_snapshots, num_qubits, L), dtype=int)

    for n in tqdm(range(num_snapshots)):
        U = 1

        for q in range(num_qubits):
            U_q = I
            for l in range(L):
                p = np.random.randint(0, 5)
                obs_lists[n, q, l] = p
                U_q = cliffords[p] @ U_q

            U = np.kron(U, U_q)

        rotated = U @ rho @ U.conj().T
        probs = np.real(np.diag(rotated))
        probs = np.clip(probs, 0, 1)
        probs /= np.sum(probs)
        idx = np.random.choice(2**num_qubits, p=probs)
        b_lists[n] = [int(bit) for bit in bin(idx)[2:].zfill(num_qubits)]
    return b_lists, obs_lists

def snapshot_state_with_Layers(b_list, obs_list, L=3):
    zero = np.array([[1, 0], [0, 0]])
    one = np.array([[0, 0], [0, 1]])
    # phase_z = np.array([[1, 0], [0, -1j]])
    H = qml.matrix(qml.Hadamard(0))
    I = np.eye(2)
    S = np.array([[1, 0], [0, 1j]])
    cliffords = [H, S, S @ H, H @ S, I]

    # pauli_rotations = [H @ phase_z @ H, H @ phase_z, I]
    rho = [1]
    num_qubits = len(b_list)

    for q in range(num_qubits):
        state = zero if b_list[q] == 1 else one
        U = I

        for l in reversed(range(L)):
            gate_idx = obs_list[q, l]
            U = cliffords[gate_idx] @ U

        local = 3 * (U.conj().T @ state @ U) - I
        rho = np.kron(rho, local)

    return rho


def shadow_state_reconstruction_with_Layers(shadow, L=3):
    b_lists, obs_lists = shadow
    n = b_lists.shape[0]
    dim = 2 ** b_lists.shape[1]
    rho = np.zeros((dim, dim), dtype=complex)
    for i in range(n):
        rho += snapshot_state_with_Layers(b_lists[i], obs_lists[i], L=L)
    return rho / n






# --- Randomized measurement estimation ---
def randomized_purity_estimate(rho, subsystem, num_unis=100, num_measurements=1000):
    d_sub = 2 ** len(subsystem)
    rho_sub = partial_trace(rho, keep=subsystem, dims=[2]*int(np.log2(rho.shape[0])))
    purity_vals = []
    for _ in range(num_unis):
        U = unitary_group.rvs(d_sub)
        rho_rot = U @ rho_sub @ U.conj().T
        probs = np.real(np.diagonal(rho_rot))
        probs = probs / np.sum(probs)
        counts = np.random.multinomial(num_measurements, probs)
        est_probs = counts / num_measurements
        total = 0
        for s in range(d_sub):
            for st in range(d_sub):
                hamming = sum(a != b for a, b in zip(bin(s)[2:].zfill(len(subsystem)), bin(st)[2:].zfill(len(subsystem))))
                total += ((-2) ** -hamming) * est_probs[s] * est_probs[st]
        purity_vals.append(d_sub * total)
    return np.mean(purity_vals)




# --- Shadow snapshot simulation ---

def simulate_shadow_from_rho(rho, num_snapshots=1000):
    num_qubits = int(np.log2(rho.shape[0]))
    phase_z = np.array([[1, 0], [0, -1j]])
    H = qml.matrix(qml.Hadamard(0))
    I = np.eye(2)
    inverses = [H @ phase_z @ H, H @ phase_z, I]

    b_lists = np.zeros((num_snapshots, num_qubits), dtype=int)
    obs_lists = np.zeros((num_snapshots, num_qubits), dtype=int)

    for n in tqdm(range(num_snapshots)):
        paulis = np.random.randint(0, 3, size=num_qubits)
        obs_lists[n] = paulis
        U = inverses[paulis[0]]
        for i in range(1, num_qubits):
            U = np.kron(U, inverses[paulis[i]])
        rotated = U @ rho @ U.conj().T
        probs = np.real(np.diag(rotated))
        probs = np.clip(probs, 0, 1)
        probs /= np.sum(probs)
        idx = np.random.choice(2**num_qubits, p=probs)
        b_lists[n] = [int(bit) for bit in bin(idx)[2:].zfill(num_qubits)]
    return b_lists, obs_lists

def snapshot_state(b_list, obs_list):
    zero = np.array([[1, 0], [0, 0]])
    one = np.array([[0, 0], [0, 1]])
    phase_z = np.array([[1, 0], [0, -1j]])
    H = qml.matrix(qml.Hadamard(0))
    I = np.eye(2)
    unitaries = [H @ phase_z @ H, H @ phase_z, I]
    rho = [1]
    for b, o in zip(b_list, obs_list):
        state = zero if b == 1 else one
        U = unitaries[o]
        local = 3 * (U.conj().T @ state @ U) - I
        rho = np.kron(rho, local)
    return rho


def shadow_state_reconstruction(shadow):
    b_lists, obs_lists = shadow
    n = b_lists.shape[0]
    dim = 2 ** b_lists.shape[1]
    rho = np.zeros((dim, dim), dtype=complex)
    for i in range(n):
        rho += snapshot_state(b_lists[i], obs_lists[i])
    return rho / n




# --- Main simulation ---
def simulate_all_entropy_comparisons(N=6, subsystem=list(range(3)), times=np.linspace(0, 0.01, 10), error=0.05, failure_rate=0.01, noise_level=0.1):
    J0 = 420
    alpha = 1.24
    B = 4.18
    H, h_list = XXZ_random_field_hamiltonian(J=420.0, delta=1.0, h_strength=0.0, N=N, seed=666)
    random_H, random_h_list = XXZ_random_field_hamiltonian(J=420.0, delta=1.0, h_strength=1260.0, N=N, seed=666)
    # H = XY_hamiltonian(J0, alpha, B, N)
    # random_H = XY_hamiltonian_with_disorder(J0, alpha, B, N)
    psi0 = prepare_neel_state(N)
    rho0 = np.outer(psi0, psi0.conj())
    
    np.set_printoptions(precision=3, suppress=True)
    print("Norm difference:", np.linalg.norm(H - random_H))

    Z = np.array([[1, 0], [0, -1]])
    X = np.array([[0, 1], [1, 0]])
    Y = np.array([[0, -1j], [1j, 0]])
    observables = [Z, X, Y]

    snapshots, _ = shadow_bound(error, observables, failure_rate)
    print(f"Number of snapshots needed: {snapshots}")
    print(f"Number of measurements needed: {snapshots * len(observables)}")

    result = {"time": [], "true": [], "local": [], "local_disordered": [], "true_disordered": []}#, "local_deep_4":[]}

    for t in tqdm(times):
        U = expm(-1j * H * t)
        disordered_U = expm(-1j * random_H * t)

        rho_t = U @ rho0 @ U.conj().T
        disordered_rho_t = disordered_U @ rho0 @ disordered_U.conj().T

        rho_sub = partial_trace(rho_t, keep=subsystem, dims=[2]*N)
        disordered_rho_sub = partial_trace(disordered_rho_t, keep=subsystem, dims=[2]*N)
        purity_true = trace_purity(rho_sub)
        result["true"].append(renyi_entropy_2(rho_sub))
        result["true_disordered"].append(renyi_entropy_2(disordered_rho_sub))
        
        # result["true"].append(purity_true)

        # haar_shadow = CS.simulate_shadow_with_Haar(rho_t, snapshots//20)
        # haar_rho_shadow = CS.shadow_state_reconstruction_with_Haar(haar_shadow)
        # haar_shadow_sub = partial_trace(haar_rho_shadow, keep=subsystem, dims=[2]*N)
        # result["haar"].append(renyi_entropy_2(haar_shadow_sub))

        deep_local_shadow = CS.simulate_shadow_with_depth(rho_t, snapshots//20, L=1)
        deep_rho_shadow_local = CS.shadow_state_reconstruction_with_depth(deep_local_shadow)
        deep_shadow_sub_local = partial_trace(deep_rho_shadow_local, keep=subsystem, dims=[2]*N)
        result["local"].append(renyi_entropy_2(deep_shadow_sub_local))


        # deep_local_shadow2 = CS.simulate_shadow_with_depth(rho_t, snapshots//20, L=2)
        # deep_rho_shadow_local2 = CS.shadow_state_reconstruction_with_depth(deep_local_shadow2)
        # deep_shadow_sub_local2 = partial_trace(deep_rho_shadow_local2, keep=subsystem, dims=[2]*N)
        # result["local_deep_2"].append(renyi_entropy_2(deep_shadow_sub_local2))

        # deep_local_shadow3 = CS.simulate_shadow_with_depth(rho_t, snapshots//20, L=4)
        # deep_rho_shadow_local3 = CS.shadow_state_reconstruction_with_depth(deep_local_shadow3)
        # deep_shadow_sub_local3 = partial_trace(deep_rho_shadow_local3, keep=subsystem, dims=[2]*N)
        # result["local_deep_3"].append(renyi_entropy_2(deep_shadow_sub_local3))

        # deep_local_shadow4 = CS.simulate_shadow_with_depth(rho_t, snapshots//20, L=8)
        # deep_rho_shadow_local4 = CS.shadow_state_reconstruction_with_depth(deep_local_shadow4)
        # deep_shadow_sub_local4 = partial_trace(deep_rho_shadow_local4, keep=subsystem, dims=[2]*N)
        # result["local_deep_4"].append(renyi_entropy_2(deep_shadow_sub_local4))

        # shadow_global = simulate_shadow_from_rho_global_clifford(rho_t, snapshots//20)
        # rho_shadow_global = shadow_state_reconstruction_global(shadow_global)
        # shadow_sub_global = partial_trace(rho_shadow_global, keep=subsystem, dims=[2]*N)
        # result["global"].append(renyi_entropy_2(shadow_sub_global))
        # shadow_local = simulate_shadow_from_rho(rho_t, snapshots//20)
        # rho_shadow_local = shadow_state_reconstruction(shadow_local)
        # shadow_sub_local = partial_trace(rho_shadow_local, keep=subsystem, dims=[2]*N)
        # result["local"].append(renyi_entropy_2(shadow_sub_local))

        # disordered_purity_true = trace_purity(disordered_rho_sub)
        # result["true_disordered"].append(renyi_entropy_2(disordered_rho_sub))

        # disordered_global_shadow = simulate_shadow_from_rho_global_clifford(disordered_rho_t, snapshots//20)
        # disordered_rho_shadow_global = shadow_state_reconstruction_global(disordered_global_shadow)
        # disordered_shadow_sub_global = partial_trace(disordered_rho_shadow_global, keep=subsystem, dims=[2]*N)
        # result["global_disordered"].append(renyi_entropy_2(disordered_shadow_sub_global))
        disordered_shadow_local = CS.simulate_shadow_with_depth(disordered_rho_t, snapshots//20, L=1)
        disordered_rho_shadow_local = CS.shadow_state_reconstruction_with_depth(disordered_shadow_local)
        disordered_shadow_sub_local = partial_trace(disordered_rho_shadow_local, keep=subsystem, dims=[2]*N)
        result["local_disordered"].append(renyi_entropy_2(disordered_shadow_sub_local))


        rho0_sub = partial_trace(rho0, keep=subsystem, dims=[2]*N)

        print("Initial entropy:", renyi_entropy_2(rho0_sub))  # 이게 0이면 진짜 product state
        print("Entropy at t=", t, ": ", renyi_entropy_2(rho_sub))  # 이게 계속 0이면 얽힘 안 생긴거
        # print("Disordered entropy at t=", t, ": ", renyi_entropy_2(disordered_rho_sub))  # 이게 계속 0이면 얽힘 안 생긴거   

        # shadow_local = simulate_shadow_from_rho(rho_t, snapshots//20)
        # rho_shadow_local = shadow_state_reconstruction(shadow_local)
        # shadow_sub_local = partial_trace(rho_shadow_local, keep=subsystem, dims=[2]*N)
        # result["local"].append(renyi_entropy_2(shadow_sub_local))
        # result["randomized"].append(purity_rand)

        # rho_noisy = add_depolarizing_noise(rho_sub, noise_level=noise_level)
        # result["noisy"].append(renyi_entropy_2(rho_noisy))
        # result["noisy"].append(trace_purity(rho_noisy))

        result["time"].append(t * 1000)

    return result

# Execute and plot
if __name__ == "__main__":
    res = simulate_all_entropy_comparisons(N=4, subsystem=list(range(2)))
    plt.plot(res["time"], res["true"], label="True", marker='o')
    plt.plot(res["time"], res["local"], label="Local", marker='s')
    plt.plot(res["time"], res["true_disordered"], label="True Disordered", marker='d')
    plt.plot(res["time"], res["local_disordered"], label="Local Disordered", marker='x')
    # plt.plot(res["time"], res["local_deep_2"], label="local_deep_2", marker='^')
    # plt.plot(res["time"], res["local_deep_3"], label="local_deep_3", marker='x')
    # plt.plot(res["time"], res["local_deep_4"], label="local_deep_4", marker='d')
    plt.xlabel("Time (ms)")
    plt.ylabel("2nd Rényi Entropy S2")
    plt.legend()
    plt.grid(True)
    plt.title("Entropy Comparison: True vs Shadow vs Randomized vs Noisy")
    plt.tight_layout()
    plt.show()

    # plot error vs time
    absolute_error = np.abs(np.array(res["true"]) - np.array(res["local"]))/ np.array(res["true"])*100
    absolute_error_disordered = np.abs(np.array(res["true_disordered"]) - np.array(res["local_disordered"]))/ np.array(res["true_disordered"])*100
    plt.plot(res["time"], absolute_error, label="Absolute Error", marker='o')
    plt.plot(res["time"], absolute_error_disordered, label="Absolute Error Disordered", marker='x')
    plt.xlabel("Time (ms)")
    plt.ylabel("Absolute Error")
    plt.legend()
    plt.grid(True)
    plt.title("Absolute Error between True and Local Shadow Entropy")
    plt.tight_layout()
    plt.show() 

    # compare true and global
    # plt.plot(res["time"], res["true"], label="True", marker='o')
    # plt.plot(res["time"], res["global"], label="Global Shadow", marker='s')
    # plt.xlabel("Time (ms)")
    # plt.ylabel("2nd Rényi Entropy S2")
    # plt.legend()
    # plt.grid(True)
    # plt.title("Global Shadow vs True Entropy")
    # plt.tight_layout()
    # plt.show()
    # print("Global Shadow vs True Entropy:")
    # print("Time:", res["time"])
    # print("True Entropy:", res["true"])
    # print("Global Shadow Entropy:", res["global"])

