from pathlib import Path
import yaml


def load_yaml_config(config_path):
    p = Path(config_path)
    if not p.is_file():
        raise FileNotFoundError(f"config file not found: {p}")

    with p.open('r', encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if cfg is None:
        return {}
    return cfg