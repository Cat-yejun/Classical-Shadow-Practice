import numpy as np
import torch
from tqdm import tqdm
import pennylane as qml
import functions.Haar as haar
import functions.Matrix as mat
import functions.Properties as prop



def complex_matmul(A_r, A_i, B_r, B_i):
    real = torch.matmul(A_r, B_r) - torch.matmul(A_i, B_i)
    imag = torch.matmul(A_r, B_i) + torch.matmul(A_i, B_r)
    return real, imag

def complex_kron(A_r, A_i, B_r, B_i):
    real = torch.kron(A_r, B_r) - torch.kron(A_i, B_i)
    imag = torch.kron(A_r, B_i) + torch.kron(A_i, B_r)
    return real, imag

def complex_dagger(A_r, A_i):
    return A_r.t(), -A_i.t()



# --- Shadow bound utility (numpy로 유지) ---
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

def simulate_shadow_with_Haar(rho, num_snapshots=1000, device=None):
    num_qubits = int(np.log2(rho.shape[0]))
    b_lists = np.zeros((num_snapshots, num_qubits), dtype=int)
    obs_lists = []

    rho_torch = torch.from_numpy(rho.astype(np.complex64)).to(device)
    dim = rho_torch.shape[0]

    for n in tqdm(range(num_snapshots)):
        obs = [torch.from_numpy(haar.generate_double_random_local_unitary().astype(np.complex64)).to(device)
               for _ in range(num_qubits)]
        obs_lists.append(obs)
        U = obs[0]
        for i in range(1, num_qubits):
            U = torch.kron(U, obs[i])
        U_dagger = U.conj().T
        rotated = U @ rho_torch @ U_dagger
        probs = torch.real(torch.diag(rotated)).cpu().numpy()
        probs = np.clip(probs, 0, 1)
        probs /= np.sum(probs)
        idx = np.random.choice(2 ** num_qubits, p=probs)
        b_lists[n] = [int(bit) for bit in bin(idx)[2:].zfill(num_qubits)]
    return b_lists, obs_lists

def snapshot_state_with_Haar(b_list, obs_list, device=None):
    zero = torch.tensor([[1, 0], [0, 0]], dtype=torch.complex64, device=device)
    one = torch.tensor([[0, 0], [0, 1]], dtype=torch.complex64, device=device)
    I = torch.eye(2, dtype=torch.complex64, device=device)
    rho = torch.tensor([1], dtype=torch.complex64, device=device)
    for b, U in zip(b_list, obs_list):
        state = zero if b == 1 else one
        local = 3 * (U.conj().T @ state @ U) - I
        rho = torch.kron(rho, local)
    return rho.cpu().numpy()

def shadow_state_reconstruction_with_Haar(shadow, device=None):
    b_lists, obs_lists = shadow
    n = b_lists.shape[0]
    dim = 2 ** b_lists.shape[1]
    rho = torch.zeros((dim, dim), dtype=torch.complex64, device=device)
    for i in range(n):
        rho += torch.from_numpy(snapshot_state_with_Haar(b_lists[i], obs_lists[i])).to(device)
    return (rho / n).cpu().numpy()



# --- GPU 가속: Pauli depth 측정용 ---
def simulate_shadow_with_depth_GPU(rho_r, rho_i, num_snapshots=1000, L=1, device=None):
    num_qubits = int(torch.log2(torch.tensor(rho_r.shape[0], dtype=torch.float32)).item())

    H = torch.tensor([[1, 1], [1, -1]], dtype=torch.float32, device=device) / torch.sqrt(torch.tensor(2.))
    H_i = torch.zeros_like(H)

    S_r = torch.tensor([[1,0],[0,0]], dtype=torch.float32, device=device)
    S_i = torch.tensor([[0,0],[0,1]], dtype=torch.float32, device=device)

    Y = complex_matmul(H, H_i, S_r, S_i)
    Y = complex_matmul(*Y, H, H_i)
    X = complex_matmul(H, H_i, S_r, S_i)
    Z = (torch.eye(2, dtype=torch.float32, device=device), torch.zeros((2,2), dtype=torch.float32, device=device))
    ensemble = [Y, X, Z]

    b_lists = torch.zeros((num_snapshots, num_qubits), dtype=torch.int64, device='cpu')
    obs_lists = []

    for n in tqdm(range(num_snapshots)):
        obs_temp = []
        for _ in range(num_qubits):
            U_r, U_i = torch.eye(2, dtype=torch.float32, device=device), torch.zeros((2,2), dtype=torch.float32, device=device)
            for _ in range(L):
                idx = torch.randint(0, 3, (1,)).item()
                rot_r, rot_i = ensemble[idx]
                U_r, U_i = complex_matmul(U_r, U_i, rot_r, rot_i)
            obs_temp.append((U_r, U_i))
        obs_lists.append(obs_temp)
        U_r, U_i = obs_temp[0]
        for q in range(1, num_qubits):
            U_r, U_i = complex_kron(U_r, U_i, *obs_temp[q])
        U_dag_r, U_dag_i = complex_dagger(U_r, U_i)
        tmp_r, tmp_i = complex_matmul(U_r, U_i, rho_r, rho_i)
        rotated_r, rotated_i = complex_matmul(tmp_r, tmp_i, U_dag_r, U_dag_i)

        probs = torch.real(torch.diag(rotated_r))
        probs = torch.clamp(probs, 0, 1)
        probs /= torch.sum(probs)
        idx = torch.multinomial(probs, 1).item()
        bits = [int(bit) for bit in bin(idx)[2:].zfill(num_qubits)]
        b_lists[n] = torch.tensor(bits, dtype=torch.int64)
    return b_lists.numpy(), obs_lists


def snapshot_state_with_depth_GPU(b_list, obs_list, device=None):
    zero_r = torch.tensor([[1, 0], [0, 0]], dtype=torch.float32, device=device)
    zero_i = torch.zeros_like(zero_r)
    one_r = torch.tensor([[0, 0], [0, 1]], dtype=torch.float32, device=device)
    one_i = torch.zeros_like(one_r)
    I = torch.eye(2, dtype=torch.float32, device=device)
    I_i = torch.zeros_like(I)
    rho_r = torch.tensor([[1]], dtype=torch.float32, device=device)
    rho_i = torch.zeros_like(rho_r)
    for b, (U_r, U_i) in zip(b_list, obs_list):
        state_r, state_i = (zero_r, zero_i) if b == 1 else (one_r, one_i)
        U_dag_r, U_dag_i = complex_dagger(U_r, U_i)
        tmp_r, tmp_i = complex_matmul(U_dag_r, U_dag_i, state_r, state_i)
        local_r, local_i = complex_matmul(tmp_r, tmp_i, U_r, U_i)
        local_r = 3 * local_r - I
        local_i = 3 * local_i - I_i
        rho_r, rho_i = complex_kron(rho_r, rho_i, local_r, local_i)
    return rho_r, rho_i

def shadow_state_reconstruction_with_depth_GPU(shadow, device=None):
    b_lists, obs_lists = shadow
    n = b_lists.shape[0]
    dim = 2 ** b_lists.shape[1]
    rho_r = torch.zeros((dim, dim), dtype=torch.float32, device=device)
    rho_i = torch.zeros((dim, dim), dtype=torch.float32, device=device)
    for i in range(n):
        r, im = snapshot_state_with_depth_GPU(b_lists[i], obs_lists[i], device=device)
        rho_r += r
        rho_i += im
    return rho_r / n, rho_i / n