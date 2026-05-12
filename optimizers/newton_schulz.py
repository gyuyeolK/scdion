"""
Newton-Schulz orthogonalization (Muon/Dion 공통 핵심).

논문 표기에 맞춰 q회 반복, 5차 다항식 (Jordan et al. 2024 Muon 기본값).
"""
import torch


@torch.compile
def _ns_polynomial(X: torch.Tensor, a: float, b: float, c: float) -> torch.Tensor:
    """X <- a*X + b*(X X^T) X + c*(X X^T)^2 X  (5차 NS polynomial step)"""
    A = X @ X.transpose(-2, -1)
    B = b * A + c * (A @ A)
    return a * X + B @ X


def newton_schulz(G: torch.Tensor, num_steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """
    Newton-Schulz orthogonalization. 입력 G의 polar factor U를 근사.
    
    Args:
        G: shape (..., m, n). 마지막 두 축이 행렬.
        num_steps: NS iteration 수 (q in paper).
        eps: Frobenius 정규화 안정성.
    
    Returns:
        U: orthogonalized matrix, same shape.
    """
    # Frobenius normalize for spectral norm <= 1
    X = G.float()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.transpose(-2, -1)
    
    # Pre-scale so spectral norm of X is <= 1
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    
    # Standard Muon coefficients (Jordan et al. 2024)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(num_steps):
        X = _ns_polynomial(X, a, b, c)
    
    if transposed:
        X = X.transpose(-2, -1)
    return X.to(G.dtype)


def is_2d_param(p: torch.nn.Parameter) -> bool:
    """Muon/Dion은 2D 행렬 파라미터에만 적용. 1D/임베딩은 AdamW로."""
    return p.ndim == 2 and min(p.shape) >= 2
