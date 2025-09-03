import numpy as np
import torch

def kron_n(*args):
    result = np.array([[1.0]])
    for op in args:
        result = np.kron(result, op)
    return result

def partial_trace(rho, keep, dims):
    num_qubits = len(dims)
    idx_trace = [i for i in range(num_qubits) if i not in keep]

    if len(keep) == num_qubits:
        return rho  # 전체 시스템이면 trace 안 함

    reshaped_rho = rho.reshape(dims + dims)
    permute_order = keep + idx_trace + [i + num_qubits for i in keep + idx_trace]
    if isinstance(reshaped_rho, torch.Tensor):
        reshaped_rho = reshaped_rho.permute(permute_order)
    else:
        reshaped_rho = reshaped_rho.transpose(permute_order)

    kept_dims = [dims[i] for i in keep]
    traced_dims = [dims[i] for i in idx_trace]

    reshaped_rho = reshaped_rho.reshape(
        int(np.prod(kept_dims)),
        int(np.prod(traced_dims)),
        int(np.prod(kept_dims)),
        int(np.prod(traced_dims))
    )
    if isinstance(reshaped_rho, torch.Tensor):
        traced_rho = torch.einsum('ijik->jk', reshaped_rho)
    else:
        traced_rho = np.einsum('ijik->jk', reshaped_rho)
    return traced_rho