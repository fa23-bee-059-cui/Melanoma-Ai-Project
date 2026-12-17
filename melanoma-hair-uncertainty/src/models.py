"""ResNet-50 with an MC-Dropout classification head.

The backbone is deterministic; dropout lives only in the head and is kept *active* at test time to
draw T stochastic predictions from the cached 2048-d feature vector (cheap MC Dropout)."""
import torch
import torch.nn as nn
import torchvision


class MCResNet50(nn.Module):
    def __init__(self, pretrained=True, p=0.3, hidden=512):
        super().__init__()
        w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        bb = torchvision.models.resnet50(weights=w)
        bb.fc = nn.Identity()
        self.backbone = bb
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(2048, hidden), nn.ReLU(inplace=True),
                                  nn.Dropout(p), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.head(self.backbone(x)).squeeze(1)

    @torch.no_grad()
    def predict(self, x, T=20):
        """Returns (p_det [B], p_mc [T,B]). Deterministic = dropout off; MC = dropout on."""
        was = self.training
        self.backbone.eval()
        f = self.backbone(x)
        self.head.eval()
        p_det = torch.sigmoid(self.head(f).squeeze(1))
        self.head.train()
        p_mc = torch.stack([torch.sigmoid(self.head(f).squeeze(1)) for _ in range(T)])
        self.train(was)
        return p_det, p_mc
