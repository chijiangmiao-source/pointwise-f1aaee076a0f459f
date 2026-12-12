"""File-backed card implementing the raw page/block interface.

The card geometry matches the task: 8 blocks x 8 pages x 512 bytes = 32 KiB.
A successful program/erase is fsync'ed, hence durable.  :class:`FaultCard`
adds one-shot "hard stop" injection: an in-flight program or erase leaves an
arbitrary-length prefix change starting at the page/block beginning, then
raises, modeling a process killed while the operation is in transit.
"""

from __future__ import annotations

import os

PAGE_SIZE = 512
PAGES_PER_BLOCK = 8
BLOCKS = 8
BLOCK_SIZE = PAGE_SIZE * PAGES_PER_BLOCK
CARD_SIZE = BLOCK_SIZE * BLOCKS  # 32 KiB


class FileCard:
    """A single regular file pretending to be a NOR-style flash card."""

    page_size = PAGE_SIZE
    pages_per_block = PAGES_PER_BLOCK
    blocks = BLOCKS

    def __init__(self, path):
        self.path = os.fspath(path)
        if not os.path.exists(self.path):
            with open(self.path, "wb") as f:
                f.truncate(CARD_SIZE)
                f.flush()
                os.fsync(f.fileno())
        if os.path.getsize(self.path) != CARD_SIZE:
            raise ValueError("card file has an unexpected size")
        self._f = open(self.path, "r+b", buffering=0)

    # ------------------------------------------------------------- raw ops
    def read_page(self, b, p):
        self._check(b, p)
        self._f.seek(b * BLOCK_SIZE + p * PAGE_SIZE)
        data = self._f.read(PAGE_SIZE)
        if len(data) != PAGE_SIZE:
            raise OSError("short read on card")
        return data

    def program(self, b, p, data):
        """Write a whole 512-byte page; the page must currently be all zero."""
        self._check(b, p)
        if not isinstance(data, (bytes, bytearray)) or len(data) != PAGE_SIZE:
            raise ValueError("program needs exactly one page (%d bytes)" % PAGE_SIZE)
        self._f.seek(b * BLOCK_SIZE + p * PAGE_SIZE)
        current = self._f.read(PAGE_SIZE)
        if current != b"\x00" * PAGE_SIZE:
            raise OSError("page (%d,%d) is not all zero" % (b, p))
        self._f.seek(b * BLOCK_SIZE + p * PAGE_SIZE)
        self._f.write(bytes(data))
        self._f.flush()
        os.fsync(self._f.fileno())

    def erase(self, b):
        """Reset a whole block to zero."""
        if not isinstance(b, int) or not (0 <= b < self.blocks):
            raise ValueError("block number out of range")
        self._f.seek(b * BLOCK_SIZE)
        self._f.write(b"\x00" * BLOCK_SIZE)
        self._f.flush()
        os.fsync(self._f.fileno())

    def close(self):
        if self._f is not None:
            self._f.close()
            self._f = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _check(self, b, p):
        if not isinstance(b, int) or not (0 <= b < self.blocks):
            raise ValueError("block number out of range")
        if not isinstance(p, int) or not (0 <= p < self.pages_per_block):
            raise ValueError("page number out of range")


class FaultCard(FileCard):
    """FileCard with one-shot torn-program / torn-erase injection.

    A fault models a hard stop during an in-flight operation: only a prefix
    starting at the page/block beginning is persisted, then :class:`OSError`
    is raised as if the process vanished mid-operation.
    """

    def __init__(self, path):
        super().__init__(path)
        # A pending fault applies to the next program/erase call; a queued
        # fault applies to the call with the given absolute ordinal instead.
        self._pending_program_tear = None
        self._pending_erase_tear = None
        self._program_tears = {}
        self._erase_tears = {}
        self._program_ordinal = 0
        self._erase_ordinal = 0
        # Cumulative counts of torn operations actually performed on media.
        self.program_tears = 0
        self.erase_tears = 0

    @property
    def total_tears(self):
        return self.program_tears + self.erase_tears

    def stalled(self):
        """Whether a program is currently stalled in flight.

        A plain file card never blocks inside ``program`` -- an armed torn
        program raises immediately -- so it is never *stalled*.  Wrappers
        that can hold an in-flight write override this to report a genuine
        stall (held write that is physically doomed to leave only a prefix).
        """
        return False

    def tear_armed(self):
        """Whether the next program is armed to tear at a strict prefix."""
        return self._pending_program_tear is not None

    def arm_torn_program(self, prefix_len, ordinal=None):
        """Tear a program after prefix_len bytes.

        With no *ordinal*, the very next program is torn; otherwise the
        program at the given absolute ordinal (0-based, snapshots included)
        is torn.  Each armed fault fires exactly once.
        """
        if not (0 < prefix_len < PAGE_SIZE):
            raise ValueError("torn prefix must be a strict page prefix")
        if ordinal is None:
            self._pending_program_tear = prefix_len
        else:
            self._program_tears[ordinal] = prefix_len

    def arm_torn_erase(self, prefix_len, ordinal=None):
        """Tear an erase after prefix_len bytes (same arming rules)."""
        if not (0 < prefix_len < BLOCK_SIZE):
            raise ValueError("torn erase prefix must be a strict block prefix")
        if ordinal is None:
            self._pending_erase_tear = prefix_len
        else:
            self._erase_tears[ordinal] = prefix_len

    def write_torn_prefix(self, b, p, data, prefix_len):
        """Persist only a strict prefix of *data* to an all-zero page.

        Models a hard stop mid-program: the page ends with an arbitrary
        prefix change starting at its beginning, then the call raises.
        """
        if not (0 < prefix_len < PAGE_SIZE):
            raise ValueError("torn prefix must be a strict page prefix")
        self._check(b, p)
        if len(data) != PAGE_SIZE:
            raise ValueError("program needs exactly one page")
        self._f.seek(b * BLOCK_SIZE + p * PAGE_SIZE)
        current = self._f.read(PAGE_SIZE)
        if current != b"\x00" * PAGE_SIZE:
            raise OSError("page (%d,%d) is not all zero" % (b, p))
        self._f.seek(b * BLOCK_SIZE + p * PAGE_SIZE)
        self._f.write(bytes(data[:prefix_len]))
        self._f.flush()
        os.fsync(self._f.fileno())
        self.program_tears += 1
        raise OSError("hard stop: torn program at (%d,%d), %d bytes"
                      % (b, p, prefix_len))

    def program(self, b, p, data):
        ordinal = self._program_ordinal
        self._program_ordinal += 1
        prefix_len = self._pending_program_tear
        self._pending_program_tear = None
        if prefix_len is None:
            prefix_len = self._program_tears.pop(ordinal, None)
        if prefix_len is None:
            return super().program(b, p, data)
        self.write_torn_prefix(b, p, data, prefix_len)

    def erase(self, b):
        ordinal = self._erase_ordinal
        self._erase_ordinal += 1
        prefix_len = self._pending_erase_tear
        self._pending_erase_tear = None
        if prefix_len is None:
            prefix_len = self._erase_tears.pop(ordinal, None)
        if prefix_len is None:
            return super().erase(b)
        if not isinstance(b, int) or not (0 <= b < self.blocks):
            raise ValueError("block number out of range")
        self._f.seek(b * BLOCK_SIZE)
        self._f.write(b"\x00" * prefix_len)
        self._f.flush()
        os.fsync(self._f.fileno())
        self.erase_tears += 1
        raise OSError("hard stop: torn erase of block %d, %d bytes"
                      % (b, prefix_len))
