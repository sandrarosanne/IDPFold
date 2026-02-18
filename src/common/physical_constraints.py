import torch

def steric_clash_loss(atom_pos: torch.Tensor, threshold: float = 2.0) -> torch.Tensor:
    return torch.tensor(0.0, device=atom_pos.device)

def backbone_continuity_loss(ca_pos: torch.Tensor, target_dist: float = 3.8) -> torch.Tensor:
    return torch.tensor(0.0, device=ca_pos.device)

def rg_prior_loss(ca_pos: torch.Tensor, rg_target: float | None = None) -> torch.Tensor:
    return torch.tensor(0.0, device=ca_pos.device)

def physical_loss(ca_pos: torch.Tensor, atom_pos: torch.Tensor | None = None, weights: dict | None = None) -> torch.Tensor:
    weights = weights or {"clash": 1.0, "bb": 1.0, "rg": 0.1}
    loss = 0.0
    if atom_pos is not None:
        loss = loss + weights.get("clash", 0.0) * steric_clash_loss(atom_pos)
    loss = loss + weights.get("bb", 0.0) * backbone_continuity_loss(ca_pos)
    loss = loss + weights.get("rg", 0.0) * rg_prior_loss(ca_pos)
    return loss
