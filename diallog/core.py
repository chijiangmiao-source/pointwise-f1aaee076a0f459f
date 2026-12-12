"""Crash-safe zero-position calibration log for rotary-table verification.

A :class:`DialLog` instance is opened over a *card* object that exposes the
three raw operations described in the task::

    card.read_page(b, p) -> bytes   # one 512-byte page
    card.program(b, p, data)        # program a whole, all-zero page
    card.erase(b)                   # erase a whole block to all-zero bytes

Every successful calibration is made durable by exactly one whole-page
program.  A page either carries a complete, checksummed record ending with a
commit marker (durable) or is ignored on recovery, so a write that stops after
an arbitrary prefix can never make a calibration half-visible.  Recovery is
a full scan: the valid record with the greatest version number determines the
current (version, angle); all-zero pages are free space.

Concurrency inside one process: each station may hold at most one calibration
at a time.  Healthy page programs are serialized, so successful versions are
always contiguous.  When the card reports that a program is stalled in flight
(``card.stalled()`` -- the physical guarantee being that only a page prefix
can ever remain), the other station does not wait for it: it builds its own
record against the still-committed state and signs it first.  Once the
stalled station is released, its torn page is discarded and it retries
against the new committed state, continuing the serial history.
"""

from __future__ import annotations

import struct
import threading
import zlib
from typing import Any, List, Tuple

PAGE_SIZE = 512
BLOCKS = 8
PAGES_PER_BLOCK = 8

_MAGIC = b"DL"
_COMMIT = b"\xd1\xa1"
# The commit marker and CRC live at the very END of the page.  A hard stop can
# only leave a strict page prefix, so a torn write never reaches these bytes
# and can never masquerade as a complete record.
_MARKER_OFF = PAGE_SIZE - 2          # 510
_CRC_OFF = PAGE_SIZE - 6             # 506
# CRC covers the fixed header in bytes 2..16 (the rest up to the CRC is a
# deterministic zero tail).
_CRC_START = 2
_CRC_END = 16
# layout: magic[0:2] | version u32 | angle i32 | station u8 | op u8 | d i32
#         | zero reserved[16:506] | crc32[506:510] | commit marker[510:512]
_HEADER_STRUCT = struct.Struct(">Iibbi")

_STATION_SNAPSHOT = 0
_STATION_JIA = 1
_STATION_YI = 2
_OP_SNAPSHOT = 0
_OP_SHIFT = 1
_OP_MIRROR = 2

_STATION_CODES = {"甲": _STATION_JIA, "乙": _STATION_YI}
_OP_CODES = {"shift": _OP_SHIFT, "mirror": _OP_MIRROR}

_ZERO_PAGE = b"\x00" * PAGE_SIZE


def _build_record(version: int, angle: int, station: int, op: int, d: int) -> bytes:
    page = bytearray(PAGE_SIZE)
    page[0:2] = _MAGIC
    _HEADER_STRUCT.pack_into(page, 2, version, angle, station, op, d)
    # CRC over the fixed header; commit marker written at the page tail.
    crc = zlib.crc32(bytes(page[_CRC_START:_CRC_END])) & 0xFFFFFFFF
    struct.pack_into(">I", page, _CRC_OFF, crc)
    page[_MARKER_OFF:_MARKER_OFF + 2] = _COMMIT
    return bytes(page)


def _parse_record(page: bytes):
    """Return (version, angle, station, op, d) for a committed page else None."""
    if len(page) != PAGE_SIZE or page[0:2] != _MAGIC:
        return None
    if page[_MARKER_OFF:_MARKER_OFF + 2] != _COMMIT:
        return None
    version, angle, station, op, d = _HEADER_STRUCT.unpack_from(page, 2)
    (crc,) = struct.unpack_from(">I", page, _CRC_OFF)
    if (zlib.crc32(bytes(page[_CRC_START:_CRC_END])) & 0xFFFFFFFF) != crc:
        return None
    if not (0 <= angle < 360):
        return None
    if station not in (_STATION_SNAPSHOT, _STATION_JIA, _STATION_YI):
        return None
    if op not in (_OP_SNAPSHOT, _OP_SHIFT, _OP_MIRROR):
        return None
    if station == _STATION_SNAPSHOT and op != _OP_SNAPSHOT:
        return None
    return version, angle, station, op, d


class DialLog:
    """Shared, crash-safe calibration log backed by one card."""

    def __init__(self, card: Any):
        self._card = card
        self._blocks = int(getattr(card, "blocks", BLOCKS))
        self._ppb = int(getattr(card, "pages_per_block", PAGES_PER_BLOCK))
        self._lock = threading.RLock()
        self._io_done = threading.Condition(self._lock)
        # Stations that currently hold an in-flight calibration.
        self._busy = set()
        # Stations whose program is stalled in flight (the write can only
        # leave a page prefix and can never commit).  While non-empty,
        # compaction waits and other stations may overtake the stalled ones.
        self._stalled_holders = set()
        self._loaded = False
        self._version = 0
        self._angle = 10
        self._free_pages: List[Tuple[int, int]] = []
        self._dirty_blocks = set()
        self._rescan()

    # ------------------------------------------------------------------ scan
    def _rescan(self) -> None:
        """Rebuild all cached state from the card itself."""
        free: List[Tuple[int, int]] = []
        dirty = set()
        best_version = 0
        best_angle = 10  # an all-zero card starts at version 0, angle 10
        for b in range(self._blocks):
            block_dirty = False
            for p in range(self._ppb):
                page = self._card.read_page(b, p)
                if page == _ZERO_PAGE:
                    free.append((b, p))
                    continue
                block_dirty = True
                rec = _parse_record(page)
                if rec is not None and rec[0] > best_version:
                    best_version, best_angle = rec[0], rec[1]
            if block_dirty:
                dirty.add(b)
        self._free_pages = free
        self._dirty_blocks = dirty
        self._version = best_version
        self._angle = best_angle
        self._loaded = True

    def _card_stalled(self) -> bool:
        """Whether the card knows a program is stalled mid-page."""
        marker = getattr(self._card, "stalled", None)
        return bool(marker()) if callable(marker) else False

    # -------------------------------------------------------------- compaction
    def _compact_locked(self) -> None:
        """Persist a snapshot of the current state, then reclaim old blocks.

        The snapshot program happens *before* any erase, so an interruption
        during erasing can never remove the only durable copy of the latest
        version.  Torn snapshot programs and torn erases are retried on
        another free page/block, so compaction is self-healing and never
        leaks pages or breaks the surrounding calibration.  Runs
        exclusively: callers wait for in-flight programs to settle.
        """
        while self._stalled_holders:
            self._io_done.wait()
        if not self._loaded:
            self._rescan()
        # Phase 1: land a durable snapshot, retrying torn programs on fresh
        # free pages.  No block is erased until a snapshot has committed.
        snapshot_committed = False
        while not snapshot_committed:
            if not self._free_pages:
                raise RuntimeError("card has no free page for a snapshot")
            snap_block, snap_page = self._free_pages[0]
            snapshot = _build_record(
                self._version, self._angle,
                _STATION_SNAPSHOT, _OP_SNAPSHOT, 0,
            )
            try:
                self._card.program(snap_block, snap_page, snapshot)
                snapshot_committed = True
            except BaseException:
                # The page may hold a torn prefix; rebuild the free/dirty
                # view from the medium and try another page.
                self._rescan()
        self._rescan()

        # Phase 2: erase every other dirty block, retrying torn erases.  A
        # torn erase only zeroes a prefix; re-erasing the same block is safe
        # because the snapshot lives in a different block.
        for b in list(self._dirty_blocks):
            if b == snap_block:
                continue
            while True:
                try:
                    self._card.erase(b)
                    break
                except BaseException:
                    self._rescan()
        self._rescan()

    # ---------------------------------------------------------------- public
    def read(self) -> Tuple[int, int]:
        """Return (version, angle) as of some moment during the call."""
        with self._lock:
            if not self._loaded:
                self._rescan()
            return (self._version, self._angle)

    def edit(self, station: str, op: str, d: int = 0) -> Tuple[int, int]:
        """Run one calibration and return the receipt ``(next_version, angle)``.

        ``op='shift'`` adds the integer ``d`` degrees; ``op='mirror'``
        negates the angle and requires integer ``d == 0``.  Angles wrap into
        [0, 360).  Invalid arguments raise :class:`ValueError` before the card
        is touched, so version, angle and card bytes all stay unchanged.
        """
        station_code = _STATION_CODES.get(station)
        if station_code is None:
            raise ValueError("station must be '甲' or '乙'")
        op_code = _OP_CODES.get(op)
        if op_code is None:
            raise ValueError("op must be 'shift' or 'mirror'")
        if isinstance(d, bool) or not isinstance(d, int):
            raise ValueError("d must be an integer number of degrees")
        if op_code == _OP_MIRROR and d != 0:
            raise ValueError("mirror requires d == 0")

        with self._lock:
            if station_code in self._busy:
                raise RuntimeError(
                    "station %r already has a calibration in flight" % station
                )
            self._busy.add(station_code)
        try:
            # Retry loop: a stalled/torn page program leaves only a prefix, so
            # the calibration is rebuilt against the newer state each pass.
            while True:
                with self._lock:
                    plan = self._build_plan(station_code, op_code, d)
                    (block, page, record, base_version,
                     next_version, next_angle) = plan

                    if not self._card_stalled():
                        # Healthy path: plan, program and commit all happen in
                        # this one critical section, so calibrations are
                        # strictly serialized and committed versions are
                        # contiguous.  A healthy program is a short synchronous
                        # call that never blocks other stations for long.
                        try:
                            self._card.program(block, page, record)
                        except BaseException:
                            self._rescan()
                            continue
                        self._version = next_version
                        self._angle = next_angle
                        return (next_version, next_angle)

                    # Stalled program: release the lock while blocked inside
                    # the card so the other station can overtake, then
                    # re-acquire to finish against the newer committed state.
                    self._stalled_holders.add(station_code)
                    self._io_done.notify_all()

                try:
                    self._card.program(block, page, record)
                    stalled_failed = False
                except BaseException:
                    stalled_failed = True
                with self._lock:
                    self._stalled_holders.discard(station_code)
                    self._io_done.notify_all()
                    if stalled_failed or self._version != base_version:
                        # The held write tore, or the other station overtook
                        # us: discard this record and re-run against the
                        # committed successor state.
                        self._rescan()
                        continue
                    self._version = next_version
                    self._angle = next_angle
                    return (next_version, next_angle)
        finally:
            with self._lock:
                self._busy.discard(station_code)
                self._io_done.notify_all()

    def _build_plan(self, station_code, op_code, d):
        """Under the lock, pick the next page and build its record."""
        with self._lock:
            if not self._loaded:
                self._rescan()
            # Keep at least one whole block of slack so a snapshot can always
            # be programmed before any block is erased.
            if len(self._free_pages) < self._ppb:
                self._compact_locked()
            base_version = self._version
            next_version = base_version + 1
            if op_code == _OP_SHIFT:
                next_angle = (self._angle + d) % 360
            else:
                next_angle = (-self._angle) % 360
            block, page = self._free_pages[0]
            record = _build_record(
                next_version, next_angle, station_code, op_code, d
            )
            self._free_pages.pop(0)
            self._dirty_blocks.add(block)
            return (block, page, record, base_version,
                    next_version, next_angle)

    def compact(self) -> Tuple[int, int]:
        """Reclaim space exclusively; on return at most two blocks are nonzero.

        Returns the (version, angle) captured by the compaction snapshot.
        """
        with self._lock:
            if not self._loaded:
                self._rescan()
            self._compact_locked()
            return (self._version, self._angle)

    # ------------------------------------------------------------- inspection
    def scan_records(self):
        """Test/diagnostic helper: all committed records in version order."""
        records = []
        with self._lock:
            for b in range(self._blocks):
                for p in range(self._ppb):
                    page = self._card.read_page(b, p)
                    rec = _parse_record(page)
                    if rec is not None:
                        records.append(rec)
        records.sort(key=lambda r: r[0])
        return records

    @property
    def free_page_count(self) -> int:
        with self._lock:
            if not self._loaded:
                self._rescan()
            return len(self._free_pages)
