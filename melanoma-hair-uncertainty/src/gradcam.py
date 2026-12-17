import cv2
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    """Grad-CAM on the last ResNet stage for the single melanoma logit."""
    def __init__(self, model, layer=None):
        self.m = model.eval()
        self.layer = layer or model.backbone.layer4[-1]
        self.a = self.g = None
        self.layer.register_forward_hook(lambda m, i, o: setattr(self, "a", o))
        self.layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "g", go[0]))

    def __call__(self, x):
        """x: [1,3,H,W] normalised tensor -> (cam in [0,1] HxW, melanoma prob)."""
        x = x.requires_grad_(True)
        self.m.zero_grad()
        logit = self.m(x)[0]
        logit.backward()
        w = self.g.mean((2, 3), keepdim=True)
        cam = F.relu((w * self.a).sum(1, keepdim=True))
        cam = F.interpolate(cam, x.shape[-2:], mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, torch.sigmoid(logit).item()


def overlay(rgb_uint8, cam, alpha=0.45):
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    return (rgb_uint8 * (1 - alpha) + heat * alpha).astype(np.uint8)
