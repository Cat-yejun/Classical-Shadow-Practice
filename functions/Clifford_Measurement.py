import numpy as np
import matplotlib.pyplot as plt
from itertools import product
from qiskit import transpile
from qiskit.quantum_info import Operator, random_clifford
from qiskit import QuantumCircuit
from math import log2, ceil
from qiskit.circuit.library import Permutation


H_single = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
S_single = np.array([[1, 0], [0, 1j]], dtype=complex)
I_single = np.eye(2, dtype=complex)

def kron_n(*mats):
    result = np.array([[1]], dtype=complex)
    for m in mats:
        result = np.kron(result, m)
    return result

def single_qubit_gate(gate, qubit, n_qubits):
    ops = [I_single] * n_qubits
    ops[qubit] = gate
    return kron_n(*ops)

def cnot(control, target, n_qubits):
    dim = 2**n_qubits
    U = np.zeros((dim, dim), dtype=complex)
    for i in range(dim):
        bits = [(i >> b) & 1 for b in range(n_qubits)]
        # print(f"i: {i}, bits: {list(reversed(bits))}, control: {control}, target: {target}")
        if bits[control] == 0:
            j = i
        else:
            flipped = bits.copy()
            flipped[target] ^= 1 # XOR 연산
            j = sum(bit << b for b, bit in enumerate(flipped)) # 다시 10진수로 바꿈
        U[j, i] = 1
    return U

def random_clifford_matrix(n_qubits, depth):
    circuit = []
    U = np.eye(2**n_qubits, dtype=complex)
    for _ in range(depth):
        gate_type = np.random.choice(['H', 'S', 'CNOT'])
        if gate_type in ['H', 'S']:
            q = np.random.randint(0, n_qubits)
            circuit.append((gate_type, q))
            G = single_qubit_gate(H_single if gate_type == 'H' else S_single, q, n_qubits)
        else:
            c, t = np.random.choice(n_qubits, size=2, replace=False)
            circuit.append((gate_type, c, t))
            G = cnot(c, t, n_qubits)
        U = G @ U
    return circuit, U

# Example
# if __name__ == "__main__":
#     n, depth = 3, 10
#     U_rand = random_clifford_matrix(n, depth)
#     print("Random Clifford-like unitary:\n", U_rand)
#     print("Unitarity check ||U†U − I|| =", np.linalg.norm(U_rand.conj().T @ U_rand - np.eye(2**n)))

# def random_permutation(n):
#     """
#     Generate a random permutation of n qubits.
#     """
#     perm = np.random.permutation(n)
#     return perm

# def apply_permutation_layer(circuit, perm):
#     """
#     Apply a permutation of qubits as SWAP gates to the circuit.
#     """
#     swaps = []
#     visited = [False] * len(perm)
#     for i in range(len(perm)):
#         if visited[i] or perm[i] == i:
#             continue
#         j = i
#         cycle = []
#         while not visited[j]:
#             visited[j] = True
#             cycle.append(j)
#             j = perm[j]
#         for k in range(len(cycle) - 1):
#             swaps.append((cycle[k], cycle[k+1]))
#     for (q1, q2) in swaps:
#         circuit.append(f"SWAP({q1}, {q2})")
#     return circuit

# def apply_random_hadamard_layer(circuit, n):
#     """
#     Apply a Hadamard gate randomly to each qubit with 50% probability.
#     """
#     for i in range(n):
#         if np.random.rand() < 0.5:
#             circuit.append(f"H({i})")
#     return circuit

# def apply_random_phase_layer(circuit, n):
#     """
#     Apply a Phase (S) gate randomly to each qubit with 50% probability.
#     """
#     for i in range(n):
#         if np.random.rand() < 0.5:
#             circuit.append(f"S({i})")
#     return circuit

# def apply_random_cnot_layer(circuit, n):
#     """
#     Apply CNOT gates between random pairs of qubits with 50% probability.
#     """
#     for i in range(n):
#         for j in range(n):
#             if i != j and np.random.rand() < 0.3:
#                 circuit.append(f"CNOT({i}, {j})")
#     return circuit

# def generate_random_clifford_circuit(n, depth=3):
#     """
#     Generate a random Clifford circuit with given number of qubits and depth.
#     """
#     circuit = []
#     for _ in range(depth):
#         # 1. Random permutation layer
#         perm = random_permutation(n)
#         circuit = apply_permutation_layer(circuit, perm)
#         # 2. Random Hadamard layer
#         circuit = apply_random_hadamard_layer(circuit, n)
#         # 3. Random Phase layer
#         circuit = apply_random_phase_layer(circuit, n)
#         # 4. Random CNOT layer
#         circuit = apply_random_cnot_layer(circuit, n)
#     return circuit

# perm = random_permutation(5)
# print("Random permutation of 5 qubits:", perm)

# circuit = apply_random_hadamard_layer([], 5)
# print("Circuit after applying random Hadamard layer:", circuit)





def reindex_matrix(mat, S):
    n = len(S)
    new = np.zeros_like(mat)
    for i in range(n):
        for j in range(n):
            new[i,j] = mat[S[i], S[j]]
    return new

#──────────────────────────────────────────────────────────────────────────────
# 1) quantum Mallows 분포로 h∈{0,1}ⁿ, S∈Sₙ 뽑기 (Alg. 1)
#──────────────────────────────────────────────────────────────────────────────
def sample_h_S(n):
    h = np.zeros(n, dtype=int)
    S = np.zeros(n, dtype=int)
    A = list(range(n))  # 아직 뽑히지 않은 큐빗 목록
    for i in range(n):
        m = n - i 
        r = np.random.uniform(0, 1)
        index = int(np.ceil(np.log2(1+(1-r)*(4**(-m)))))
        h[i] = 1*(index<m)
        if index < m:
            k = index
        else:
            k = 2*m - index - 1
        S[i] = A[k]
        del A[k]
        
    return h, S

#──────────────────────────────────────────────────────────────────────────────
# 2) Alg. 2: Gamma, Delta, Gamma', Delta' 그리고 Pauli O' 샘플링
#──────────────────────────────────────────────────────────────────────────────

def sample_canonical_params(n, h, S):
    # Gamma, Gamma' 은 symmetric, Delta, Delta' 은 lower‐triangular & diag=1
    gamma = np.zeros((n,n), dtype=int)
    delta  = np.eye(n, dtype=int)
    gamma_p = np.zeros((n,n), dtype=int)
    delta_p = np.eye(n, dtype=int)
    # 먼저 대각성분
    for i in range(n):
        gamma_p[i,i] = np.random.randint(2)
        if h[i]==1:
            gamma[i,i] = np.random.randint(2)
    # i<j 일 때
    for i in range(n):
        for j in range(i+1,n):
            # Gamma'
            gamma_p[i,j] = gamma_p[j,i] = np.random.randint(2)
            # Delta'
            delta_p[i,j] = np.random.randint(2)
            # Gamma
            if (h[i]==1 and h[j]==1) or \
               (h[i]==1 and h[j]==0 and S[i]<S[j]) or \
               (h[i]==0 and h[j]==1 and S[i]>S[j]):
                gamma[i,j] = gamma[j,i] = np.random.randint(2)
            # Delta
            if (h[i]==1 and h[j]==0) or \
               (h[i]==0 and h[j]==0 and S[i]>S[j]) or \
               (h[i]==1 and h[j]==1 and S[i]<S[j]):
                delta[j,i] = np.random.randint(2)
    # Pauli O' ∈ Pₙ: X^a Z^b 형태 랜덤
    a = np.random.randint(2, size=n)
    b = np.random.randint(2, size=n)
    return gamma, delta, gamma_p, delta_p, a, b

#──────────────────────────────────────────────────────────────────────────────
# 3) Eq.(2) 에 따라 F(Id, Γ, Δ) 회로로 구현
#──────────────────────────────────────────────────────────────────────────────
def apply_Fid(qc, gamma, delta):
    n = qc.num_qubits

    # (1) phases p = S gate
    for i in range(n):
        if gamma[i,i]:
            qc.s(i)  # phase gate S = p

    # (2) cz
    for i in range(n):
        for j in range(i+1,n):
            if gamma[i,j]:
                qc.cz(i,j)

    # (3) cnot, Eq.(2) 에선 Δ_{j,i} on cnot(i,j)
    for i in range(n):
        for j in range(i+1,n):
            if delta[j,i]:
                qc.cx(i,j)
    
    

#──────────────────────────────────────────────────────────────────────────────
# 4) Hadamard‐layer, permutation, 그리고 두 번째 F‐stage
#──────────────────────────────────────────────────────────────────────────────

def build_canonical_clifford(n):
    # 1) h, S
    h, S = sample_h_S(n)
    # 2) canonical 파라미터
    gamma, delta, gamma_p, delta_p, a, b = sample_canonical_params(n, h, S)

    qc = QuantumCircuit(n)

    # apply_Fid(qc, gamma_p, delta_p)

    # for i in range(n):
    #     if a[i]:
    #         qc.x(i)
    #     if b[i]:
    #         qc.z(i)

    # pos = list(range(n))
    # for i in range(n):
    #     target = S[i]
    #     k = pos.index(target)
    #     if k!=i:
    #         qc.swap(i,k)
    #         pos[i], pos[k] = pos[k], pos[i]

    # for i in range(n):
    #     if h[i]:
    #         qc.h(i)

    # gamma_r = reindex_matrix(gamma, S)
    # delta_r = reindex_matrix(delta, S)

    # apply_Fid(qc, gamma_r, delta_r)


    # Left F
    apply_Fid(qc, gamma, delta)
    # H‐layer
    for i in range(n):
        if h[i]:
            qc.h(i)
    # Permutation S via swap network
    pos = list(range(n))
    for i in range(n):
        target = S[i]
        k = pos.index(target)
        if k!=i:
            qc.swap(i,k)
            pos[i], pos[k] = pos[k], pos[i]
    # perm = Permutation(n,list(S))
    # qc.append(perm, range(n))

    # Right F ′ = F(O′, Γ′, Δ′)
    # (0) Pauli‐stage O′ = X^a Z^b
    for i in range(n):
        if a[i]:
            qc.x(i)
        if b[i]:
            qc.z(i)

    gamma_p_r = reindex_matrix(gamma_p, S)
    delta_p_r = reindex_matrix(delta_p, S)

    apply_Fid(qc, gamma_p_r, delta_p_r)

    return qc

def is_clifford_circuit(n, U):
    paulis = {
        'I': np.array([[1,0],[0,1]]),
        'X': np.array([[0,1],[1,0]]),
        'Y': np.array([[0,-1j],[1j,0]]),
        'Z': np.array([[1,0],[0,-1]]),
    }

    def all_n_qubit_paulis(n):
        for labels in product(paulis.keys(), repeat=n):
            P = paulis[labels[0]]
            for lab in labels[1:]:
                P = np.kron(P, paulis[lab])
            yield P

    ok = True
    for P in all_n_qubit_paulis(n):
        Pp = U @ P @ U.conj().T
        # 절댓값 1 위상만 남기고 나머지 값이 모두 0 또는 +-1
        M = Pp / (np.abs(Pp).max())
        if not np.allclose(M @ M, np.eye(2**n), atol=1e-6):
            ok = False
            break

    print("Is the circuit a Clifford?", ok)


if __name__ == "__main__":
    n = 5
    qc = build_canonical_clifford(n)
    qc.draw('mpl')
    plt.show()

    U = Operator(qc).data
    is_clifford_circuit(n, U)
    # print(U)

    # CNOT = cnot(0, 1, 2)
    # print(CNOT)
    # qc = QuantumCircuit(2)
    # # CNOT (control=0, target=1)
    # qc.cx(0, 1)
    # print(Operator(qc).data)

    circuit, U = random_clifford_matrix(5, 20)

    n_qubits = 5
    qc = QuantumCircuit(n_qubits)

    for gate in circuit:
        print(gate[0])
        if gate[0] == 'H':
            qc.h(gate[1])
        elif gate[0] == 'S':
            qc.s(gate[1])
        elif gate[0] == 'CNOT':
            qc.cx(gate[1], gate[2])

    qc.draw('mpl')
    plt.show()
    is_clifford_circuit(n_qubits, U)

    ran_Clifford = random_clifford(n_qubits)
    qc: QuantumCircuit = ran_Clifford.to_circuit()
    qc.draw('mpl')
    plt.show()
    is_clifford_circuit(n_qubits, Operator(qc).data)

