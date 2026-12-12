"""Experiment directory management, config snapshots and milestone checkpoints.

Layout of one experiment (created by `train.py`, consumed by `evaluate.py`)::

    outputs/<stl_name>_run_<nr>/
    ├── config_snapshot.yaml
    ├── train/                     <- Modulus `network_dir`
    │   ├── flow_network.0.pth     <- rolling Modulus checkpoint (resume pair)
    │   ├── optim_checkpoint.0.pth
    │   ├── checkpoints/           <- step_010000.pt ... final_model.pt (never overwritten)
    │   ├── monitors/              <- *.csv (forces, residuals, loss_history)
    │   └── tensorboard/
    └── evaluate/
        └── eval_final | eval_step_030000 | eval_latest/
            ├── data/
            └── plots/

The Hydra run directory *is* the experiment root; it is produced by the
`experiment_dir` OmegaConf resolver registered in this module, so both scripts
automatically run inside the right folder.
"""

from __future__ import annotations

import datetime as _dt
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger(__name__)

RUN_DIR_PATTERN = re.compile(r"^(?P<stem>.+)_run_(?P<nr>\d+)$")
FINAL_CHECKPOINT = "final_model.pt"
MILESTONE_PATTERN = re.compile(r"^(?:(?P<stage>.+)_)?step_(?P<step>\d+)\.pt$")
MODULUS_MODEL_FILE = "flow_network.0.pth"


# --------------------------------------------------------------------------- #
# Naming
# --------------------------------------------------------------------------- #
def sanitize_stl_name(stl_path: str) -> str:
    """'geometry/ag25 - 120cm.stl' -> 'ag25_120cm'."""
    stem = Path(str(stl_path)).stem.lower()
    stem = re.sub(r"[^a-z0-9]+", "_", stem)
    stem = re.sub(r"_+", "_", stem).strip("_")
    return stem or "model"


def _existing_runs(outputs_root: Path, stl_name: str) -> Dict[int, Path]:
    runs: Dict[int, Path] = {}
    if not outputs_root.is_dir():
        return runs
    for p in outputs_root.iterdir():
        m = RUN_DIR_PATTERN.match(p.name)
        if p.is_dir() and m and m.group("stem") == stl_name:
            runs[int(m.group("nr"))] = p
    return runs


def next_run_dir(outputs_root: Path, stl_name: str) -> Path:
    runs = _existing_runs(outputs_root, stl_name)
    nr = (max(runs) if runs else 0) + 1
    return outputs_root / f"{stl_name}_run_{nr:03d}"


def latest_run_dir(outputs_root: Path, stl_name: str) -> Optional[Path]:
    runs = _existing_runs(outputs_root, stl_name)
    return runs[max(runs)] if runs else None


# --------------------------------------------------------------------------- #
# OmegaConf resolver used for `hydra.run.dir`
# --------------------------------------------------------------------------- #
_RESOLVED: Dict[Tuple[Any, ...], str] = {}


def _none_if_null(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return None if text.lower() in ("", "none", "null", "~") else text


def resolve_experiment_dir(
    mode: str,
    stl_path: str,
    name: Any = None,
    resume: Any = False,
    resume_dir: Any = None,
    run_dir: Any = None,
    outputs_root: Any = "outputs",
) -> str:
    """Return the experiment root (relative to the project root).

    train    : resume_dir (if resume) > name > next free `<stl>_run_<nr>`
    evaluate : run_dir > name > latest existing `<stl>_run_<nr>`
    The result is cached per argument tuple: Hydra evaluates the interpolation
    several times and the auto-incremented number has to be stable.
    """
    key = (mode, str(stl_path), str(name), str(resume), str(resume_dir), str(run_dir), str(outputs_root))
    if key in _RESOLVED:
        return _RESOLVED[key]

    root = Path(_none_if_null(outputs_root) or "outputs")
    stl_name = sanitize_stl_name(stl_path)
    name_s, resume_dir_s, run_dir_s = _none_if_null(name), _none_if_null(resume_dir), _none_if_null(run_dir)
    resume_flag = str(resume).lower() in ("1", "true", "yes")

    if mode == "train":
        if resume_flag:
            if resume_dir_s is None:
                raise ValueError("custom.experiment.resume=true requires custom.experiment.resume_dir")
            result = Path(resume_dir_s)
        elif name_s is not None:
            result = root / name_s
        else:
            result = next_run_dir(root, stl_name)
    else:
        if run_dir_s is not None:
            result = Path(run_dir_s)
        elif name_s is not None:
            result = root / name_s
        else:
            latest = latest_run_dir(root, stl_name)
            if latest is None:
                raise FileNotFoundError(
                    f"No experiment '{stl_name}_run_*' under '{root}'. Run train.py first or pass run_dir=..."
                )
            result = latest

    _RESOLVED[key] = result.as_posix()
    return _RESOLVED[key]


def register_resolvers() -> None:
    if not OmegaConf.has_resolver("experiment_dir"):
        OmegaConf.register_new_resolver("experiment_dir", resolve_experiment_dir, use_cache=False)


register_resolvers()


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ExperimentPaths:
    root: Path

    @property
    def train(self) -> Path:
        return self.root / "train"

    @property
    def checkpoints(self) -> Path:
        return self.train / "checkpoints"

    @property
    def monitors(self) -> Path:
        return self.train / "monitors"

    @property
    def tensorboard(self) -> Path:
        return self.train / "tensorboard"

    @property
    def evaluate(self) -> Path:
        return self.root / "evaluate"

    @property
    def config_snapshot(self) -> Path:
        return self.root / "config_snapshot.yaml"

    def eval_dir(self, tag: str) -> Path:
        return self.evaluate / tag

    def make_train_dirs(self) -> None:
        for p in (self.train, self.checkpoints, self.monitors, self.tensorboard):
            p.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_run_dir(cls, run_dir: str | Path) -> "ExperimentPaths":
        return cls(root=Path(run_dir).resolve())


def write_config_snapshot(cfg: DictConfig, paths: ExperimentPaths, resume: bool = False) -> Path:
    """Save the resolved config; on resume keep the original and add a numbered copy."""
    target = paths.config_snapshot
    if target.exists() and resume:
        n = 1
        while (paths.root / f"config_snapshot_resume_{n}.yaml").exists():
            n += 1
        target = paths.root / f"config_snapshot_resume_{n}.yaml"
    try:
        container = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=False)
    except Exception:  # unresolved `${hydra:...}` interpolations etc.
        container = OmegaConf.to_container(cfg, resolve=False)
    container.pop("hydra", None)  # type: ignore[union-attr]
    OmegaConf.save(OmegaConf.create(container), target)
    return target


# --------------------------------------------------------------------------- #
# Milestone checkpoints (.pt)
# --------------------------------------------------------------------------- #
def save_milestone(
    model: torch.nn.Module,
    path: Path,
    step: int,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Self-describing checkpoint; existing files are never overwritten."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.name != FINAL_CHECKPOINT:
        logger.info("Milestone %s already exists - keeping the existing file", path.name)
        return path
    payload: Dict[str, Any] = {
        "step": int(step),
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "saved_at": _dt.datetime.now().isoformat(timespec="seconds"),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    return path


def milestone_name(step: int, stage: Optional[str] = None) -> str:
    base = f"step_{int(step):06d}.pt"
    return f"{stage}_{base}" if stage else base


def peek_checkpoint_meta(path: Path, map_location: Any = "cpu") -> Dict[str, Any]:
    """Read checkpoint metadata without loading weights into a model."""
    payload = torch.load(path, map_location=map_location, weights_only=False)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        meta = {k: v for k, v in payload.items() if k != "model_state_dict"}
    else:
        meta = {"step": step_from_modulus_dir(path.parent)}
    meta["path"] = str(path)
    return meta


def load_checkpoint(model: torch.nn.Module, path: Path, map_location: Any = "cpu") -> Dict[str, Any]:
    """Load either a milestone `.pt` (dict) or a raw Modulus `*.pth` state dict."""
    payload = torch.load(path, map_location=map_location, weights_only=False)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        model.load_state_dict(payload["model_state_dict"])
        meta = {k: v for k, v in payload.items() if k != "model_state_dict"}
    else:
        model.load_state_dict(payload)
        meta = {"step": step_from_modulus_dir(path.parent)}
    meta["path"] = str(path)
    return meta


def step_from_modulus_dir(train_dir: Path) -> Optional[int]:
    """Step stored in Modulus' optimizer checkpoint next to `flow_network.0.pth`."""
    optim = train_dir / "optim_checkpoint.0.pth"
    if not optim.is_file():
        return None
    try:
        return int(torch.load(optim, map_location="cpu", weights_only=False)["step"])
    except Exception:  # pragma: no cover - defensive
        return None


def list_milestones(paths: ExperimentPaths) -> Dict[int, Path]:
    found: Dict[int, Path] = {}
    if paths.checkpoints.is_dir():
        for p in paths.checkpoints.glob("*.pt"):
            m = MILESTONE_PATTERN.match(p.name)
            if m:
                found[int(m.group("step"))] = p
    return found


def find_default_checkpoint(paths: ExperimentPaths) -> Path:
    """final_model.pt > newest step_*.pt > rolling Modulus checkpoint."""
    final = paths.checkpoints / FINAL_CHECKPOINT
    if final.is_file():
        return final
    milestones = list_milestones(paths)
    if milestones:
        return milestones[max(milestones)]
    rolling = paths.train / MODULUS_MODEL_FILE
    if rolling.is_file():
        return rolling
    raise FileNotFoundError(f"No checkpoint found in {paths.checkpoints} or {paths.train}")


def resolve_checkpoint(paths: ExperimentPaths, requested: Optional[str]) -> Path:
    """Explicit path (absolute, relative to run dir, or relative to train/) or default."""
    if requested is None:
        return find_default_checkpoint(paths)
    req = Path(requested)
    candidates = [req] if req.is_absolute() else [paths.root / req, paths.train / req, paths.checkpoints / req, req]
    for c in candidates:
        if c.is_file():
            return c.resolve()
    raise FileNotFoundError(f"Checkpoint '{requested}' not found (looked in {[str(c) for c in candidates]})")


def eval_tag_for(checkpoint: Path, step: Optional[int]) -> str:
    """Folder name under evaluate/ for a given checkpoint."""
    if checkpoint.name == FINAL_CHECKPOINT:
        return "eval_final"
    if MILESTONE_PATTERN.match(checkpoint.name):
        return f"eval_step_{int(step):06d}" if step is not None else f"eval_{checkpoint.stem}"
    return "eval_latest"
