"""Tests for utility functions."""

import pytest
import json
import tempfile
from pathlib import Path

from speech_sae.utils.config import (
    load_config,
    save_config,
    merge_configs,
    validate_config,
)


class TestLoadConfig:
    """Test suite for load_config."""
    
    def test_load_json(self, tmp_path):
        """Test loading JSON config."""
        config_path = tmp_path / "config.json"
        config_data = {"model": {"name": "whisper-base"}}
        
        with open(config_path, "w") as f:
            json.dump(config_data, f)
        
        loaded = load_config(config_path)
        
        assert loaded == config_data
    
    def test_load_missing_file(self, tmp_path):
        """Test loading non-existent file raises error."""
        with pytest.raises(FileNotFoundError):
            load_config(tmp_path / "missing.json")
    
    def test_load_unsupported_format(self, tmp_path):
        """Test loading unsupported format raises error."""
        config_path = tmp_path / "config.txt"
        config_path.write_text("some content")
        
        with pytest.raises(ValueError, match="Unsupported"):
            load_config(config_path)


class TestSaveConfig:
    """Test suite for save_config."""
    
    def test_save_json(self, tmp_path):
        """Test saving JSON config."""
        config_path = tmp_path / "config.json"
        config_data = {"model": {"name": "whisper-base"}}
        
        save_config(config_data, config_path)
        
        with open(config_path) as f:
            loaded = json.load(f)
        
        assert loaded == config_data
    
    def test_save_creates_parent_dirs(self, tmp_path):
        """Test saving creates parent directories."""
        config_path = tmp_path / "nested" / "dir" / "config.json"
        config_data = {"key": "value"}
        
        save_config(config_data, config_path)
        
        assert config_path.exists()
    
    def test_save_explicit_format(self, tmp_path):
        """Test saving with explicit format."""
        config_path = tmp_path / "config.txt"  # Non-standard extension
        config_data = {"key": "value"}
        
        save_config(config_data, config_path, format="json")
        
        with open(config_path) as f:
            loaded = json.load(f)
        
        assert loaded == config_data


class TestMergeConfigs:
    """Test suite for merge_configs."""
    
    def test_simple_merge(self):
        """Test simple config merge."""
        base = {"a": 1, "b": 2}
        override = {"b": 3, "c": 4}
        
        result = merge_configs(base, override)
        
        assert result == {"a": 1, "b": 3, "c": 4}
    
    def test_nested_merge(self):
        """Test nested config merge."""
        base = {"model": {"name": "whisper-base", "layers": 6}}
        override = {"model": {"layers": 12}}
        
        result = merge_configs(base, override)
        
        assert result["model"]["name"] == "whisper-base"
        assert result["model"]["layers"] == 12
    
    def test_override_does_not_modify_base(self):
        """Test that merge does not modify base config."""
        base = {"a": 1}
        override = {"a": 2}
        
        merge_configs(base, override)
        
        assert base["a"] == 1


class TestValidateConfig:
    """Test suite for validate_config."""
    
    def test_valid_config(self):
        """Test validation of valid config."""
        config = {"model": {"name": "whisper-base"}}
        
        assert validate_config(config, ["model.name"])
    
    def test_missing_required_key(self):
        """Test validation fails for missing key."""
        config = {"model": {"name": "whisper-base"}}
        
        with pytest.raises(ValueError, match="Missing required"):
            validate_config(config, ["model.version"])
    
    def test_no_required_keys(self):
        """Test validation passes when no keys required."""
        config = {"anything": "here"}
        
        assert validate_config(config)
    
    def test_nested_missing_key(self):
        """Test validation catches nested missing keys."""
        config = {"model": {"name": "test"}}
        
        with pytest.raises(ValueError):
            validate_config(config, ["model.config.hidden_dim"])
