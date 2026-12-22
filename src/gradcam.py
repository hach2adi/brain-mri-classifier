import matplotlib
import numpy as np
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    """Grad-CAM: which image regions pushed the model toward its prediction?"""

    def __init__(self, model, target_layer):
        self.model = model.eval()
        self.acts, self.grads = None, None
        target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inp, out):
        self.acts = out.detach()                                   # feature maps of the layer
        out.register_hook(lambda g: setattr(self, "grads", g.detach()))  # their gradients

    def __call__(self, x, class_idx=None):
        """x: tensor (1,3,H,W). Returns (heatmap HxW in [0,1], predicted class, probabilities)."""
        self.model.zero_grad()
        logits = self.model(x)
        probs = logits.softmax(1)[0].detach().cpu().numpy()
        if class_idx is None:
            class_idx = int(logits.argmax(1))
        logits[0, class_idx].backward()

        weights = self.grads.mean(dim=(2, 3), keepdim=True)        # importance of each channel
        cam = F.relu((weights * self.acts).sum(1, keepdim=True))   # weighted sum, keep positives
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.cpu().numpy(), class_idx, probs


def overlay(pil_img, heatmap, alpha=0.45):
    """Blend the heatmap (red = important) on top of the original image."""
    img = np.asarray(pil_img.convert("RGB").resize(heatmap.shape[::-1]), dtype=np.float32) / 255
    colored = matplotlib.colormaps["jet"](heatmap)[..., :3]
    blended = (1 - alpha) * img + alpha * colored
    return Image.fromarray((blended * 255).astype(np.uint8))
