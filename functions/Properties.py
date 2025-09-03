import numpy as np
from scipy.linalg import logm
import torch

# Purity

def Purity(rho):
    if isinstance(rho, torch.Tensor):
        rho = rho.cpu().numpy()
    purity = np.real(np.trace(rho @ rho))
    return purity

# Renyi Entropy

def Renyi_Entropy(purity):
    return -np.log2(purity)

# Von Neumann Entropy

def von_neumann_entropy(rho):
    log_rho = logm(rho)
    entropy = -np.trace(rho @ log_rho)
    return np.real(entropy)

# add noise

def add_depolarizing_noise(rho, noise_level):
    """ depolarizing channel: ρ → (1-p)ρ + p * I/d """
    d = rho.shape[0]
    return (1 - noise_level) * rho + noise_level * np.eye(d) / d