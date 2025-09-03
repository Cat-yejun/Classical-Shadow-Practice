import numpy as np
from tqdm import tqdm
import pennylane as qml
import functions.Haar as haar, functions.Matrix as mat, functions.Properties as prop
from qiskit.quantum_info import Operator, random_clifford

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

def simulate_shadow(rho, num_snapshots=1000):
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



def simulate_shadow_with_Haar(rho, num_snapshots=1000):
    num_qubits = int(np.log2(rho.shape[0]))

    b_lists = np.zeros((num_snapshots, num_qubits), dtype=int)
    obs_lists = []

    for n in tqdm(range(num_snapshots)):
        obs_lists.append([haar.generate_double_random_local_unitary() for _ in range(num_qubits)])
        U = mat.kron_n(*obs_lists[n])
        rotated = U @ rho @ U.conj().T
        probs = np.real(np.diag(rotated))
        probs = np.clip(probs, 0, 1)
        probs /= np.sum(probs)
        idx = np.random.choice(2**num_qubits, p=probs)
        b_lists[n] = [int(bit) for bit in bin(idx)[2:].zfill(num_qubits)]
    return b_lists, obs_lists

def snapshot_state_with_Haar(b_list, obs_list):
    zero = np.array([[1, 0], [0, 0]])
    one = np.array([[0, 0], [0, 1]])
    I = np.eye(2)

    rho = [1]
    for b, o in zip(b_list, obs_list):
        state = zero if b == 1 else one
        U = o
        local = 3 * (U.conj().T @ state @ U) - I
        rho = np.kron(rho, local)
    return rho

def shadow_state_reconstruction_with_Haar(shadow):
    b_lists, obs_lists = shadow
    n = b_lists.shape[0]
    dim = 2 ** b_lists.shape[1]
    rho = np.zeros((dim, dim), dtype=complex)
    for i in range(n):
        rho += snapshot_state_with_Haar(b_lists[i], obs_lists[i])
    return rho / n



def simulate_shadow_with_depth(rho, num_snapshots=1000, L=1):
    num_qubits = int(np.log2(rho.shape[0]))
    S = np.array([[1, 0], [0, 1j]])
    H = qml.matrix(qml.Hadamard(0))
    I = np.eye(2)
    ensemble = [
                    H @ S @ H,  # Y-basis rotation
                    H @ S,      # X-basis rotation
                    I           # Z-basis rotation
                ]

    b_lists = np.zeros((num_snapshots, num_qubits), dtype=int)
    obs_lists = []

    for n in tqdm(range(num_snapshots)):
        U_temp = I
        obs_temp = []
        for _ in range(num_qubits):
            for _ in range(L):
                temp = ensemble[np.random.randint(3)]
                U_temp = U_temp @ temp
            obs_temp.append(U_temp)
        obs_lists.append(obs_temp)
        U = mat.kron_n(*obs_lists[n])
        rotated = U @ rho @ U.conj().T
        probs = np.real(np.diag(rotated))
        probs = np.clip(probs, 0, 1)
        probs /= np.sum(probs)
        idx = np.random.choice(2**num_qubits, p=probs)
        b_lists[n] = [int(bit) for bit in bin(idx)[2:].zfill(num_qubits)]
    return b_lists, obs_lists

def snapshot_state_with_depth(b_list, obs_list):
    zero = np.array([[1, 0], [0, 0]])
    one = np.array([[0, 0], [0, 1]])
    I = np.eye(2)
    rho = [1]
    for b, o in zip(b_list, obs_list):
        state = zero if b == 1 else one
        U = o
        local = 3 * (U.conj().T @ state @ U) - I
        rho = np.kron(rho, local)
    return rho

def shadow_state_reconstruction_with_depth(shadow):
    b_lists, obs_lists = shadow
    n = b_lists.shape[0]
    dim = 2 ** b_lists.shape[1]
    rho = np.zeros((dim, dim), dtype=complex)
    for i in range(n):
        rho += snapshot_state_with_depth(b_lists[i], obs_lists[i])
    return rho / n

def all_shadow_states_with_depth(shadow):
    """
    shadow: (b_lists, obs_lists)
    return: list of shadow states (rho_hat_1, ..., rho_hat_N)
    """
    b_lists, obs_lists = shadow
    N = b_lists.shape[0]
    shadow_states = []
    for i in range(N):
        rho_hat = snapshot_state_with_depth(b_lists[i], obs_lists[i])
        shadow_states.append(rho_hat)
    return shadow_states

def swap_operator(dim_A, dim_B):
    # 전체 힐베르트공간: (A,B)x(A,B)
    dim = dim_A * dim_B
    swap_A = np.zeros((dim*dim, dim*dim))
    # swap_A: subsystem A swap, B는 identity
    for a1 in range(dim_A):
        for a2 in range(dim_A):
            for b1 in range(dim_B):
                for b2 in range(dim_B):
                    # |a1,b1>⊗|a2,b2> → |a2,b1>⊗|a1,b2>
                    i = ((a1 * dim_B + b1) * dim + (a2 * dim_B + b2))
                    j = ((a2 * dim_B + b1) * dim + (a1 * dim_B + b2))
                    swap_A[i, j] = 1
    return swap_A

def shadow_subsystem_purity(snapshots, dim_A, dim_B):
    N = len(snapshots)
    S_A = swap_operator(dim_A, dim_B)
    purity = 0.0
    count = 0
    for i in tqdm(range(N)):
        for j in range(N):
            if i != j:
                rho_i = snapshots[i]
                rho_j = snapshots[j]
                kron = np.kron(rho_i, rho_j)
                purity += np.trace(S_A @ kron)
                count += 1
    return purity / count

def shadow_subsystem_renyi2(snapshots, dim_A, dim_B):
    purity = shadow_subsystem_purity(snapshots, dim_A, dim_B)
    return -np.log(purity)


def shadow_purity_from_snapshots(snapshots):
    N = len(snapshots)
    purity = 0.0
    count = 0
    for i in tqdm(range(N)):
        for j in range(N):
            if i != j:
                purity += np.trace(snapshots[i] @ snapshots[j])
                count += 1
    return purity / count

def shadow_renyi2_from_snapshots(snapshots):
    purity = shadow_purity_from_snapshots(snapshots)
    return -np.log(purity)

import numpy as np

def renyi2_entropy_shadow(snapshots, subsystem):
    """
    snapshots: numpy array, shape (num_snapshots, num_qubits)
      - 각 row는 0/1(binary outcome, e.g. computational basis에서 측정결과)
    subsystem: 리스트 (e.g. [0,1,2]) — subsystem으로 볼 qubit 인덱스
    """
    # 1. 각 snapshot마다 subsystem 측정결과만 뽑아서, tuple로 저장
    subsystem_outcomes = [tuple(s[ss] for ss in subsystem) for s in snapshots]
    n = len(subsystem_outcomes)
    if n < 2:
        raise ValueError("At least two snapshots are required.")

    # 2. 모든 서로 다른 쌍(i != j)에 대해, 두 outcome이 같으면 1, 다르면 0
    matches = 0
    total = 0
    for i in tqdm(range(n)):
        for j in range(n):
            if i != j:
                if subsystem_outcomes[i] == subsystem_outcomes[j]:
                    matches += 1
                total += 1

    purity = matches / total if total > 0 else 0.0
    # 3. Renyi-2 entropy
    S2 = -np.log2(purity) if purity > 0 else float('inf')
    return S2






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





def simulate_shadow_with_hamiltonian(rho, num_snapshots=1000, L=1):
    num_qubits = int(np.log2(rho.shape[0]))
    S = np.array([[1, 0], [0, 1j]])
    H = qml.matrix(qml.Hadamard(0))
    I = np.eye(2)
    ensemble = [
                    H @ S @ H,  # Y-basis rotation
                    H @ S,      # X-basis rotation
                    I           # Z-basis rotation
                ]

    b_lists = np.zeros((num_snapshots, num_qubits), dtype=int)
    obs_lists = []

    for n in tqdm(range(num_snapshots)):
        U_temp = I
        obs_temp = []
        for _ in range(num_qubits):
            for _ in range(L):
                temp = ensemble[np.random.randint(3)]
                U_temp = U_temp @ temp
            obs_temp.append(U_temp)
        obs_lists.append(obs_temp)
        U = mat.kron_n(*obs_lists[n])
        rotated = U @ rho @ U.conj().T
        probs = np.real(np.diag(rotated))
        probs = np.clip(probs, 0, 1)
        probs /= np.sum(probs)
        idx = np.random.choice(2**num_qubits, p=probs)
        b_lists[n] = [int(bit) for bit in bin(idx)[2:].zfill(num_qubits)]
    return b_lists, obs_lists

def snapshot_state_with_hamiltonian(b_list, obs_list):
    zero = np.array([[1, 0], [0, 0]])
    one = np.array([[0, 0], [0, 1]])
    I = np.eye(2)
    rho = [1]
    for b, o in zip(b_list, obs_list):
        state = zero if b == 1 else one
        U = o
        local = 3 * (U.conj().T @ state @ U) - I
        rho = np.kron(rho, local)
    return rho

def shadow_state_reconstruction_with_hamiltonian(shadow):
    b_lists, obs_lists = shadow
    n = b_lists.shape[0]
    dim = 2 ** b_lists.shape[1]
    rho = np.zeros((dim, dim), dtype=complex)
    for i in range(n):
        rho += snapshot_state_with_hamiltonian(b_lists[i], obs_lists[i])
    return rho / n