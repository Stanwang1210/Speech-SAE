"""Configuration utilities for Speech-SAE.

This module provides functions for loading and saving configuration files.
"""

import json
from typing import Dict, Any, Optional, Union
from pathlib import Path
from dataclasses import asdict, is_dataclass


def load_config(path: Union[str, Path]) -> Dict[str, Any]:
    """Load configuration from a JSON or YAML file.
    
    Args:
        path: Path to configuration file.
        
    Returns:
        Configuration dictionary.
        
    Raises:
        FileNotFoundError: If config file does not exist.
        ValueError: If file format is not supported.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    
    suffix = path.suffix.lower()
    
    if suffix == ".json":
        with open(path, "r") as f:
            return json.load(f)
    elif suffix in (".yaml", ".yml"):
        try:
            import yaml
            with open(path, "r") as f:
                return yaml.safe_load(f)
        except ImportError:
            raise ImportError(
                "PyYAML is required for YAML config files. "
                "Install with: pip install pyyaml"
            )
    else:
        raise ValueError(f"Unsupported config file format: {suffix}")


def save_config(
    config: Union[Dict[str, Any], Any],
    path: Union[str, Path],
    format: Optional[str] = None,
) -> None:
    """Save configuration to a file.
    
    Args:
        config: Configuration dictionary or dataclass.
        path: Path to save configuration to.
        format: Output format ('json' or 'yaml'). If None, inferred from path.
    """
    path = Path(path)
    
    # Convert dataclass to dict if necessary
    if is_dataclass(config) and not isinstance(config, dict):
        config = asdict(config)
    
    # Determine format
    if format is None:
        suffix = path.suffix.lower()
        if suffix == ".json":
            format = "json"
        elif suffix in (".yaml", ".yml"):
            format = "yaml"
        else:
            format = "json"  # Default to JSON
    
    # Ensure parent directory exists
    path.parent.mkdir(parents=True, exist_ok=True)
    
    if format == "json":
        with open(path, "w") as f:
            json.dump(config, f, indent=2, default=str)
    elif format == "yaml":
        try:
            import yaml
            with open(path, "w") as f:
                yaml.dump(config, f, default_flow_style=False)
        except ImportError:
            raise ImportError(
                "PyYAML is required for YAML config files. "
                "Install with: pip install pyyaml"
            )


def merge_configs(
    base: Dict[str, Any],
    override: Dict[str, Any],
) -> Dict[str, Any]:
    """Merge two configurations with override taking precedence.
    
    Args:
        base: Base configuration.
        override: Override configuration.
        
    Returns:
        Merged configuration.
    """
    result = base.copy()
    
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_configs(result[key], value)
        else:
            result[key] = value
    
    return result


def validate_config(
    config: Dict[str, Any],
    required_keys: Optional[list] = None,
) -> bool:
    """Validate configuration has required keys.
    
    Args:
        config: Configuration to validate.
        required_keys: List of required key paths (dot-separated).
        
    Returns:
        True if valid.
        
    Raises:
        ValueError: If required keys are missing.
    """
    if required_keys is None:
        return True
    
    missing = []
    for key_path in required_keys:
        keys = key_path.split(".")
        current = config
        
        for key in keys:
            if not isinstance(current, dict) or key not in current:
                missing.append(key_path)
                break
            current = current[key]
    
    if missing:
        raise ValueError(f"Missing required configuration keys: {missing}")
    
    return True
