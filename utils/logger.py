import os
import logging
import datetime
import json
import copy
from pathlib import Path
from logging import FileHandler
from zoneinfo import ZoneInfo
import matplotlib.pyplot as plt

def setup_logger(log_dir: str = "logs", log_file: str = "preprocess.log", level=logging.INFO):
    log_dir = Path(log_dir) / 'logs'
    base, ext = os.path.splitext(log_file)
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(f"{base}")
    logger.setLevel(level)

    try:
        tz = ZoneInfo("America/Los_Angeles")
    except Exception:
        tz = None

    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    if tz is not None:
        fmt.converter = lambda *args: datetime.datetime.now(tz).timetuple()

    now = datetime.datetime.now(tz) if tz is not None else datetime.datetime.now()
    ts = now.strftime("%Y%m%d_%H%M%S")
    logfile_name = f"{base}_{ts}{ext}"
    log_path = os.path.join(log_dir, logfile_name)

    # Clear existing handlers
    if logger.handlers:
        for h in logger.handlers[:]:
            logger.removeHandler(h)

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    fh = FileHandler(log_path, mode='a', encoding='utf-8')
    fh.setFormatter(fmt)

    latest_log_path = os.path.join(str(log_dir), f"{base}_latest.log")
    latest_fh = FileHandler(latest_log_path, mode='w', encoding='utf-8')
    latest_fh.setFormatter(fmt)
    
    logger.addHandler(sh)
    logger.addHandler(fh)
    logger.addHandler(latest_fh)
    setup_exception_hook(logger)
    return logger

def setup_exception_hook(logger: logging.Logger):
    """Log unhandled exceptions to the configured logger."""
    import sys

    def _log_unhandled(exc_type, exc, tb):
        logger.error("Unhandled exception", exc_info=(exc_type, exc, tb))

    sys.excepthook = _log_unhandled
    
class CurveLogger:

    def __init__(self, expdir):
        self.expdir = expdir
        os.makedirs(self.expdir, exist_ok=True)
        self.record_dict = {}
        self.register_key = set()

    def register(self, key):
        if key in self.register_key:
            return
        self.register_key.add(key)
        self.record_dict[key] = []
    
    def save(self):
        with open(self.expdir / "record_dict.json", "w") as f:
            json.dump(self.record_dict, f, indent=4)
                
    def load(self):
        with open(self.expdir / "record_dict.json", "r") as f:
            self.record_dict = json.load(f)
            
        self.register_key = set(self.record_dict.keys())
    
    def get_xlabel(self, key):

        if "train" in key:
            return "Steps"
        elif "valid" in key:
            return "Epochs"
        else:
            return "Steps"

    def get_ylabel(self, key):

        return "_".join(key.split("_")[1:])

    def logkv(self, key, value):

        if key not in self.register_key:
            self.register(key)
        self.record_dict[key].append(value)

    def draw(self):
        for key in self.register_key:
            plt.plot(self.record_dict[key], label=key)
            plt.xlabel(self.get_xlabel(key))
            plt.ylabel(key)
            plt.ylim((0, 1.0))
            plt.title(f"{key}")
            plt.grid()
            plt.savefig(self.expdir / f"{key}.png")
            plt.clf()
            plt.cla()