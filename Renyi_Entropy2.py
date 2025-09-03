import numpy as np
from scipy.linalg import expm
import matplotlib.pyplot as plt
from tqdm import tqdm

sx = np.array([[0, 1], [1, 0]])
sy = np.array([[0, -1j], [1j, 0]])
sz = np.array([[1, 0], [0, -1]])
id2 = np.eye(2)

sigma_plus = np.array([[0, 1], [0, 0]])
sigma_minus = np.array([[0, 0], [1, 0]])


def kron_n(*args):
    result = np.array([[1.0]])
    for op in args:
        result = np.kron(result, op)
    return result


def hamming_distance(a, b):
    return sum(x != y for x, y in zip(a, b))


# Hamiltonian

J0 = 420
alpha = 1.24
B = 4.18

def Jij(i, j):
    return J0 / abs(i - j) ** alpha

def build_H_XY(N):
    H = np.zeros((2**N, 2**N), dtype=complex)

    for i in range(N):
        for j in range(i+1, N):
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


# Randomized Local Unitary

def Haar_Random_Unitary_Single_Qubit():
    z = (np.random.randn(2,2) + 1j * np.random.randn(2,2)) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    ph = d / np.abs(d)
    q = q * ph
    return q

def Extract_Rotation_Angles(U):
    U1 = U[0,0]
    U2 = U[0,1]
    
    # Eq (S9) and following expressions
    theta1 = np.real(
        np.arctan2(-np.imag(U1) + np.imag(U2), np.real(U1) + np.real(U2))
        - np.arctan2(-np.imag(U2) + np.imag(U1), np.real(U2) + np.real(U1))
    )
    
    theta2 = np.real(
        2 * np.arctan2(np.abs(U2), np.abs(U1))
    )
    
    theta3 = np.real(
        np.arctan2(-np.imag(U1) + np.imag(U2), np.real(U1) + np.real(U2))
        + np.arctan2(-np.imag(U2) + np.imag(U1), np.real(U2) + np.real(U1))
    )
    
    return theta1, theta2, theta3

# Rotation matrices
def Rz(theta):
    return np.array([
        [np.exp(-1j*theta/2), 0],
        [0, np.exp(1j*theta/2)]
    ])

def Ry(theta):
    return np.array([
        [np.cos(theta/2), -np.sin(theta/2)],
        [np.sin(theta/2), np.cos(theta/2)]
    ])

# U = Rz(theta3) @ Ry(theta2) @ Rz(theta1)
def reconstruct_unitary(theta1, theta2, theta3):
    return Rz(theta3) @ Ry(theta2) @ Rz(theta1)

# # 하나의 random unitary 생성 및 복원
# def generate_random_local_unitary():
#     U = Haar_Random_Unitary_Single_Qubit()
#     theta1, theta2, theta3 = Extract_Rotation_Angles(U)
#     U_reconstructed = reconstruct_unitary(theta1, theta2, theta3)
#     return U_reconstructed

# # 두 개 연속 적용
# def generate_double_random_local_unitary():
#     U1 = generate_random_local_unitary()
#     U2 = generate_random_local_unitary()
#     return U2 @ U1  # 두 번째를 먼저 적용

# U = generate_double_random_local_unitary()

def generate_double_random_local_unitary():
    U1 = Haar_Random_Unitary_Single_Qubit()
    U2 = Haar_Random_Unitary_Single_Qubit()
    return U2 @ U1

def generate_full_local_random_unitary(N):
    U_list = [generate_double_random_local_unitary() for _ in range(N)]
    U_full = kron_n(*U_list)
    return U_full

def randomized_measurement(rho_t, N_U=50, N_M=200):
    outcomes = []
    for _ in range(N_U):
        U = generate_full_local_random_unitary(N)
        rotated_rho = U @ rho_t @ U.conj().T
        probs = np.real(np.diag(rotated_rho))

        for _ in range(N_M):
            outcome = np.random.choice(2**N, p=probs)
            outcomes.append(outcome)

    return outcomes


# Subsystem Trace

def partial_trace(rho, keep, dims):
    num_qubits = len(dims)
    idx_trace = [i for i in range(num_qubits) if i not in keep]

    if len(keep) == num_qubits:
        return rho  # 전체 시스템이면 trace 안 함

    reshaped_rho = rho.reshape(dims + dims)
    permute_order = keep + idx_trace + [i + num_qubits for i in keep + idx_trace]
    reshaped_rho = reshaped_rho.transpose(permute_order)

    kept_dims = [dims[i] for i in keep]
    traced_dims = [dims[i] for i in idx_trace]

    reshaped_rho = reshaped_rho.reshape(
        int(np.prod(kept_dims)),
        int(np.prod(traced_dims)),
        int(np.prod(kept_dims)),
        int(np.prod(traced_dims))
    )

    traced_rho = np.einsum('ijik->jk', reshaped_rho)
    return traced_rho


# Purity

def calculate_purity(rho):
    return np.real(np.trace(rho @ rho))


# Renyi Entropy

def calculate_renyi_entropy(purity):
    return -np.log2(purity)


# Estimation of Purity with Randomized Measurements

def estimate_purity_randomized(rho_A, num_unitaries=100, num_measurements=500):
    d = rho_A.shape[0]
    N_A = int(np.log2(d))
    # print(f"Subsystem size: {N_A} qubits")
    # print(f"Subsystem dimension: {d} (2^{N_A})")
    purity_estimates = []

    for _ in range(num_unitaries):
        # Haar random unitary (full)
        U = np.array([generate_double_random_local_unitary() for _ in range(N_A)])
        U_full = kron_n(*U)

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


def add_depolarizing_noise(rho, noise_level):
    """ depolarizing channel: ρ → (1-p)ρ + p * I/d """
    d = rho.shape[0]
    return (1 - noise_level) * rho + noise_level * np.eye(d) / d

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
            rho_t = add_depolarizing_noise(rho_t, noise_level)
                
        # purity = calculate_purity(rho_t)
        rho_sub = partial_trace(rho_t, keep=keep, dims=dims)
        true_purity = calculate_purity(rho_sub)
        estimated_purity = estimate_purity_randomized(rho_sub, 300, 2000)
        true_purities.append(true_purity)
        estimated_purities.append(estimated_purity)

    return true_purities, estimated_purities






# # 설정
# N = 8  # qubit 수
# times = np.linspace(0, 0.01, 50)  # 0 ~ 10ms
# keep_qubits = [0, 1]  # subsystem
# dims = [2]*N

# H = build_H_XY(N)

# psi0 = prepare_neel_state(N)
# rho0 = np.outer(psi0, psi0.conj()) # |psi0> <psi0|

# purities = []
# entropies = []

# for t in times:
#     rho_t = time_evolve(rho0, H, t)
#     rho_sub = partial_trace(rho_t, keep=keep_qubits, dims=dims)
#     purity = calculate_purity(rho_sub)
#     entropy = calculate_renyi_entropy(purity)
#     purities.append(purity)
#     entropies.append(entropy)

# # 시각화
# plt.figure(figsize=(12, 5))
# plt.subplot(1, 2, 1)
# plt.plot(times*1000, purities, label='Purity')
# plt.xlabel('Time (ms)')
# plt.ylabel('Purity')
# plt.title(f'Purity vs Time (N={N})')
# plt.grid()

# plt.subplot(1, 2, 2)
# plt.plot(times*1000, entropies, label='Rényi S₂')
# plt.xlabel('Time (ms)')
# plt.ylabel('Rényi Entropy')
# plt.title(f'Renyi Entropy vs Time (N={N})')
# plt.grid()
# plt.tight_layout()
# plt.show()





# t = 5e-3
# rho_t = time_evolve(rho0, H, t)

# rho_subsystem = partial_trace(rho_t, keep=[0, 1], dims=[2]*N)

# purity = calculate_purity(rho_subsystem)
# renyi_entropy = calculate_renyi_entropy(purity)

# print("Purity: ", purity)
# print("Renyi Entropy: ", renyi_entropy)

# outcomes = randomized_measurement(rho_t, N_U=50, N_M=200)

# print("Total Measurements: ", len(outcomes))


# N=6
# keep = [0, 1, 2, 3, 4]
# dims = [2]*N
# H = build_H_XY(N)
# psi0 = prepare_neel_state(N)
# rho0 = np.outer(psi0, psi0.conj()) # |psi0> <psi0|

# t = 0.005
# rho_t = time_evolve(rho0, H, t)
# rho_sub = partial_trace(rho_t, keep=keep, dims=dims)

# true_purity = calculate_purity(rho_t)
# true_entropy = calculate_renyi_entropy(true_purity)

# estimated_purity = estimate_purity_randomized(rho_t, num_unitaries=150, num_measurements=500)
# estimated_entropy = calculate_renyi_entropy(estimated_purity)

# print(f"[Direct]     Purity: {true_purity:.4f}, Rényi S2: {true_entropy:.4f}")
# print(f"[Randomized] Purity: {estimated_purity:.4f}, Rényi S2: {estimated_entropy:.4f}")





times = np.linspace(0, 0.05, 150)

pure_true, pure_estimated = simulate_total_purity_vs_time(N=6, times=times, noise_level=0.0)
true, estimated = simulate_total_purity_vs_time(N=6, times=times, noise_level=0.15)

difference = np.array(pure_true) - np.array(true)
difference_estimated = np.array(pure_estimated) - np.array(estimated)


std_dev_true_pure = np.std(pure_true)
std_dev_estimated_pure = np.std(pure_estimated)

std_dev_true = np.std(true)
# std_err_pure = std_dev_pure / np.sqrt(len(pure))

std_dev_estimated = np.std(estimated)
# std_err_noisy = std_dev_noisy / np.sqrt(len(noisy))

print(f"Pure True system purity: {np.mean(pure_true):.4f} ± {std_dev_true}")
print(f"Pure Estimated system purity: , {np.mean(pure_estimated):.4f} ± {std_dev_estimated}")
print(f"Noisy True system purity: {np.mean(true):.4f} ± {std_dev_true_pure}")
print(f"Noisy Estimated system purity: {np.mean(estimated):.4f} ± {std_dev_estimated_pure}")

plt.figure(figsize=(8,5))
# plt.plot(times*1000, true, label="Noisy True", linewidth=2)
# plt.plot(times*1000, estimated, label="Noisy Estimated", linewidth=2, linestyle="--")
# plt.plot(times*1000, pure_true, label="Pure True", linewidth=2)
# plt.plot(times*1000, pure_estimated, label="Pure Estimated", linewidth=2, linestyle="--")
plt.plot(times*1000, difference, label="Noisy True", linewidth=2)
plt.plot(times*1000, difference_estimated, label="Noisy Estimated", linewidth=2, linestyle="--")


plt.xlabel("Time (ms)")
plt.ylabel("Total system purity: Tr[$\\rho^2$]")
plt.title("Purity decay due to decoherence")
plt.grid()
plt.legend()
plt.show()






# 시뮬레이션 파라미터
# N = 6
# times = [0.0, 0.001, 0.002, 0.003, 0.004, 0.005]  # in seconds
# dims = [2]*N
# subsystem_sizes = list(range(1, N+1))  # i = 1~10

# # 초기화
# H = build_H_XY(N)
# psi0 = prepare_neel_state(N)
# rho0 = np.outer(psi0, psi0.conj())

# # 시간에 따른 purity 추정
# purity_results = {}  # time: [mean_purities]
# purity_errors = {}   # time: [std_purities]

# for t in times:
#     rho_t = time_evolve(rho0, H, t)

#     time_purities = []
#     time_errors = []

#     for i in tqdm(subsystem_sizes):
#         keep = list(range(i))  # qubit 0~(i-1)
#         rho_sub = partial_trace(rho_t, keep=keep, dims=dims)
#         mean_purity, std_purity = estimate_purity_randomized(rho_sub, num_unitaries=150, num_measurements=500)
#         time_purities.append(mean_purity)
#         time_errors.append(std_purity)

#     purity_results[t] = time_purities
#     purity_errors[t] = time_errors

# colors = plt.cm.viridis(np.linspace(0, 1, len(times)))
# plt.figure(figsize=(8,5))
# for idx, t in enumerate(times):
#     means = purity_results[t]
#     stds = purity_errors[t]
#     plt.errorbar(subsystem_sizes, means, yerr=stds, fmt='o', color=colors[idx], label=f'{int(t*1000)} ms')
# plt.xlabel("i (qubits from 1→i)")
# plt.ylabel("Tr(ρ₁→ᵢ²)")
# plt.title("Figure 2A: Subsystem Purity vs i (Randomized Measurement)")
# plt.ylim(0, 1.1)
# plt.legend()
# plt.grid()
# plt.show()







# N = 10
# t_fixed = 0.005  # 5ms
# rho_t = time_evolve(np.outer(prepare_neel_state(N), prepare_neel_state(N).conj()), build_H_XY(N), t_fixed)

# num_unitaries = 200
# num_measurements = 500

# # 저장용
# entropy_samples_by_size = {}

# for NA in tqdm(range(1, N+1)):
#     if NA == N:
#         rho_sub = rho_t
#     else:
#         rho_sub = partial_trace(rho_t, keep=list(range(NA)), dims=[2]*N)

#     entropy_samples = []
#     for _ in range(num_unitaries):

#         # 추출된 서브시스템의 qubit 수
#         sub_dim = rho_sub.shape[0]
#         num_qubits_sub = int(np.log2(sub_dim))

#         U_list = [generate_double_random_local_unitary() for _ in range(num_qubits_sub)]
#         # assert len(U_list) == NA
#         U = kron_n(*U_list)
#         # assert U.shape[0] == rho_sub.shape[0], f"U shape {U.shape} does not match rho_sub {rho_sub.shape}"
#         rotated_rho = U @ rho_sub @ U.conj().T
#         probs = np.real(np.diag(rotated_rho))
#         probs = np.clip(probs, 0, 1)
#         probs /= np.sum(probs)
#         counts = np.random.multinomial(num_measurements, probs)
#         est_probs = counts / num_measurements

#         d = len(est_probs)  # 정확히 확률 벡터의 길이 기반으로 루프 돌기
#         N_qubit_sub = int(np.log2(d))
#         purity_est = 0
#         for s in range(d):
#             for st in range(d):
#                 bin_s = bin(s)[2:].zfill(N_qubit_sub)
#                 bin_st = bin(st)[2:].zfill(N_qubit_sub)
#                 D = hamming_distance(bin_s, bin_st)
#                 purity_est += ((-d)**(-D)) * est_probs[s] * est_probs[st]
#         purity_est *= d
#         entropy_est = -np.log2(np.clip(purity_est, 1e-10, 1.0))
#         entropy_samples.append(entropy_est)

#     entropy_samples_by_size[NA] = entropy_samples


# plt.figure(figsize=(10, 5))

# for NA in range(1, N+1):
#     samples = entropy_samples_by_size[NA]
#     xs = [NA] * len(samples)
#     plt.scatter(xs, samples, color='dodgerblue', s=10, alpha=0.6)

#     # 평균선 추가
#     mean = np.mean(samples)
#     plt.hlines(mean, NA-0.3, NA+0.3, color='blue', linewidth=2)

# plt.xlabel("Subsystem size $N_A$")
# plt.ylabel("Rényi entropy $S_2(\\rho_A)$")
# plt.title("Figure 2C: Entropy distribution vs subsystem size")
# plt.grid(True)
# plt.xlim(0.5, N+0.5)
# plt.ylim(0, None)
# plt.show()