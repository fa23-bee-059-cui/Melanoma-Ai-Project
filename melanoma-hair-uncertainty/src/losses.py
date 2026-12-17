import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedBCE(nn.Module):
    """L = -[ w_+ y log p + (1-y) log(1-p) ],  w_+ = N_neg / N_pos  (Eq. 3 in the paper)."""
    def __init__(self, pos_weight: float):
        super().__init__()
        self.register_buffer("pw", torch.tensor(float(pos_weight)))

    def forward(self, logits, y):
        return F.binary_cross_entropy_with_logits(logits, y, pos_weight=self.pw)


class BinaryFocal(nn.Module):
    """Optional alternative: focal loss (gamma=2)."""
    def __init__(self, gamma=2.0, alpha=0.75):
        super().__init__()
        self.g, self.a = gamma, alpha

    def forward(self, logits, y):
        bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        pt = torch.exp(-bce)
        at = self.a * y + (1 - self.a) * (1 - y)
        return (at * (1 - pt) ** self.g * bce).mean()
