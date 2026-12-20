"""Names in the archived run logs, in the row order of Table 8."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PROTOCOL = ROOT / "protocol"
SEEDS = (17, 29, 47)
ROADS = ("deep", "crack500", "cfd")
ARMS = (
    "plain_off",
    "plain",
    "classic",
    "classic_on",
    "no_dir",
    "no_rank",
    "shared",
    "phase",
)
CENTERED = {"plain", "classic_on", "no_dir", "shared", "phase"}
ARCH = {"plain_off": "plain", "classic_on": "classic"}
SIZES = {"plain": 1230, "classic": 1224}
MODES = ("direct", "aspect", "tiles")
MODELS = ("own", "linknet18", "snake")
