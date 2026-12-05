"""Checkpoint loading and inference precision used for the reported models."""

from contextlib import nullcontext
from pathlib import Path
import hashlib
import json
import torch
from .model import BandPhaseNet, SpatialBandPhaseNet

PROTOCOL = Path(__file__).parent / "protocol"


def checksum(path):
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load_checkpoint(path, device):
    digest = checksum(path)
    records = json.loads((PROTOCOL / "checkpoints.json").read_text())
    record = next((v for v in records if v["sha256"] == digest), None)
    state = torch.load(path, map_location="cpu", weights_only=True)
    spatial = "centers" in state
    model = SpatialBandPhaseNet() if spatial else BandPhaseNet()
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device).eval(), record


def autocast(device):
    return (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if torch.device(device).type == "cuda"
        else nullcontext()
    )


def environment(seed):
    import random
    import numpy as np
    import cv2

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = True


def resolve_cut(supplied, record):
    cut = supplied if supplied is not None else (record["cut"] if record else None)
    if cut is None or not 1 <= cut <= 255:
        raise ValueError(
            "Supply an integer --cut from 1 to 255 chosen on validation data for this checkpoint."
        )
    return cut
