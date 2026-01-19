import os
import logging
import datetime
from pathlib import Path
from logging import FileHandler
from zoneinfo import ZoneInfo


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
    
    return logger