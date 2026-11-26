import logging
from pathlib import Path

LOG_PATH = Path(__file__).resolve().parents[2] / "logs" / "indexing.log"


def configure_file_logging(
    logger: logging.Logger, log_path: Path | None = None
) -> None:
    """Gắn một file handler ghi nối tiếp các lỗi, kèm ngày giờ."""
    log_path = (log_path or LOG_PATH).resolve()
    if any(
        isinstance(handler, logging.FileHandler)
        and handler.baseFilename == str(log_path)
        for handler in logger.handlers
    ):
        return

    log_path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(log_path, mode="a", encoding="utf-8", delay=True)
    handler.setLevel(logging.ERROR)
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S %z",
        )
    )
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
