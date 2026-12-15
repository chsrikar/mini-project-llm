"""Configuration package for M1."""

from M1.configs.debug_config import DebugConfig, get_debug_config
from M1.configs.m1_config import M1Config, get_m1_config

__all__ = ["DebugConfig", "M1Config", "get_debug_config", "get_m1_config"]
