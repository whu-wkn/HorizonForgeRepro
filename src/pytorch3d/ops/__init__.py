import torch


def knn_points(
    p1: torch.Tensor,
    p2: torch.Tensor,
    K: int = 1,
    return_nn: bool = False,
):
    if p1.ndim != 3 or p2.ndim != 3:
        raise ValueError(f"expected [B,N,D] and [B,M,D], got {p1.shape} and {p2.shape}")
    dists = torch.cdist(p1, p2, p=2) ** 2
    knn_dists, knn_idx = torch.topk(dists, k=K, dim=-1, largest=False, sorted=True)
    knn_nn = None
    if return_nn:
        expanded = p2[:, None, :, :].expand(p1.shape[0], p1.shape[1], p2.shape[1], p2.shape[2])
        knn_nn = torch.gather(
            expanded,
            dim=2,
            index=knn_idx[..., None].expand(knn_idx.shape + (p2.shape[-1],)),
        )
    return knn_dists, knn_idx, knn_nn


__all__ = ["knn_points"]
