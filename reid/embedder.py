"""Turns person crops into unit-length appearance vectors."""

import hashlib
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch

from .osnet import OSNetX025

WEIGHTS = Path(__file__).parent.parent / "weights" / "osnet_x0_25_msmt17.pth"
URL = ("https://huggingface.co/kaiyangzhou/osnet/resolve/main/"
       "osnet_x0_25_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_"
       "b64_fb10_softmax_labelsmooth_flip_jitter.pth")
SHA256 = "cf55163d78fc44c62c82f85ab62d39f10438679b5abe8c698ae08cfa84aa6e18"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class Embedder:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = OSNetX025()
        self.net.load_state_dict(_load_weights())
        self.net.eval().to(self.device)

    def __call__(self, frame, boxes):
        """frame: BGR image; boxes: (N, 4) xyxy inside it. Returns (N, 512)."""
        crops = []
        for x1, y1, x2, y2 in np.asarray(boxes).astype(int):
            crop = cv2.resize(frame[y1:y2, x1:x2], (128, 256))[..., ::-1]
            crops.append((crop.astype(np.float32) / 255 - MEAN) / STD)
        batch = torch.from_numpy(np.stack(crops).transpose(0, 3, 1, 2)).to(self.device)
        with torch.inference_mode():
            return torch.nn.functional.normalize(self.net(batch)).cpu().numpy()


def _load_weights():
    if not WEIGHTS.exists():
        print(f"Downloading ReID weights to {WEIGHTS}")
        WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        part = WEIGHTS.with_suffix(".part")
        urllib.request.urlretrieve(URL, part)
        part.replace(WEIGHTS)
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != SHA256:
        raise RuntimeError(f"{WEIGHTS} has an unexpected checksum; delete it and retry")
    # This old file format cannot be read with weights_only=True, and unpickling
    # can run code. The checksum pins the one file whose contents were inspected.
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    return {k: v for k, v in state.items() if not k.startswith("classifier.")}
