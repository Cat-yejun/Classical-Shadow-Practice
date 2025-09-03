import numpy as np
import functions.Matrix as m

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


def generate_double_random_local_unitary():
    U1 = Haar_Random_Unitary_Single_Qubit()
    U2 = Haar_Random_Unitary_Single_Qubit()
    return U2 @ U1

def generate_full_local_random_unitary(N):
    U_list = [generate_double_random_local_unitary() for _ in range(N)]
    U_full = m.kron_n(*U_list)
    return U_full