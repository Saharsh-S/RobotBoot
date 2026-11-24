"""Load and validate a robot YAML config with readable error messages."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import ValidationError

from robotboot.embodiment.schema import RobotConfig


class RobotConfigError(ValueError):
    """A robot config file is missing, malformed, or fails schema validation."""


def load_robot_config(path: Path | str) -> RobotConfig:
    p = Path(path)
    if not p.is_file():
        raise RobotConfigError(f"robot config not found: {p}")
    try:
        raw = yaml.safe_load(p.read_text())
    except yaml.YAMLError as e:
        raise RobotConfigError(f"{p}: not valid YAML: {e}") from e
    if not isinstance(raw, dict):
        raise RobotConfigError(f"{p}: top level must be a mapping, got {type(raw).__name__}")
    try:
        return RobotConfig.model_validate(raw)
    except ValidationError as e:
        lines = [f"{p}: {e.error_count()} problem(s):"]
        for err in e.errors():
            loc = ".".join(str(x) for x in err["loc"])
            lines.append(f"  - {loc}: {err['msg']}")
        raise RobotConfigError("\n".join(lines)) from None
