"""diallog: crash-safe rotary-table zero-position calibration log."""

from .core import (
    BLOCKS,
    PAGE_SIZE,
    PAGES_PER_BLOCK,
    DialLog,
)
from .card import FileCard, FaultCard

__all__ = ["open", "DialLog", "FileCard", "FaultCard",
           "PAGE_SIZE", "BLOCKS", "PAGES_PER_BLOCK"]

__version__ = "1.0.0"


def open(card) -> DialLog:
    """Open (or reopen) a calibration log over *card*.

    Reopening the same card continues every receipt already issued: the
    durable log is scanned and the next calibration is signed from the
    recovered version and angle.
    """
    return DialLog(card)
