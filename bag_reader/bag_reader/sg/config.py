"""配置加载：默认 YAML + 用户 YAML 覆盖 + 命令行 --set 点分路径覆盖。"""
import copy
from pathlib import Path

import yaml


DEFAULT_CONFIG_PATH = Path(__file__).with_name("default_config.yaml")


def deep_merge(base, override):
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def apply_overrides(cfg, overrides):
    result = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--set 参数格式应为 key.sub=value，收到: {item}")
        dotted, raw_val = item.split("=", 1)
        keys = [k.strip() for k in dotted.split(".") if k.strip()]
        if not keys:
            raise ValueError(f"无效配置路径: {item}")
        parsed = yaml.safe_load(raw_val)
        cursor = result
        for key in keys[:-1]:
            if key not in cursor or not isinstance(cursor[key], dict):
                cursor[key] = {}
            cursor = cursor[key]
        cursor[keys[-1]] = parsed
    return result


def load_config(config_path=None, overrides=None):
    cfg = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    if config_path:
        user_cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        cfg = deep_merge(cfg, user_cfg)
    if overrides:
        cfg = apply_overrides(cfg, overrides)
    return cfg
