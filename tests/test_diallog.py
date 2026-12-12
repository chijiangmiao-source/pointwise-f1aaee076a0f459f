"""Regression tests for diallog.

Run with:  python3 -B -m unittest discover -s tests -v
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest

import diallog
from diallog.card import FileCard, FaultCard, BLOCKS, BLOCK_SIZE, PAGE_SIZE
from diallog.core import _parse_record, _build_record


def card_path(testcase, name="card.bin"):
    return os.path.join(testcase.tmp, name)


class HaltCard:
    """Card wrapper that holds the next program until :meth:`release`.

    Mirrors a page write stalled in flight.  The inner card decides whether
    the held write later completes or tears at a prefix.
    """

    page_size = PAGE_SIZE
    pages_per_block = 8
    blocks = BLOCKS

    def __init__(self, inner):
        self.inner = inner
        self.entered = threading.Event()
        self._gate = threading.Event()
        # Armed: the *next* program will be held (lets the log decide to
        # release its lock before calling program).  Held: a program is
        # currently blocked here.  Only the armed first program is held; a
        # later overtaking program passes straight through.
        self._hold_armed = False
        self._held = False
        # If set, the held program tears after this many bytes on release.
        self._tear_on_release = None

    def hold_next(self, tear_prefix=None):
        self._hold_armed = True
        self._tear_on_release = tear_prefix

    def release(self):
        self._gate.set()

    def read_page(self, b, p):
        return self.inner.read_page(b, p)

    def program(self, b, p, data):
        if self._hold_armed:
            self._hold_armed = False
            self._held = True
            self.entered.set()
            self._gate.wait(5)
            self._held = False
            tear = self._tear_on_release
            self._tear_on_release = None
            if tear is not None:
                # The held write is confirmed torn: only a prefix survives.
                return self.inner.write_torn_prefix(b, p, data, tear)
        return self.inner.program(b, p, data)

    def erase(self, b):
        return self.inner.erase(b)

    def stalled(self):
        # True while the next program is (or is about to be) held in flight.
        return self._hold_armed or self._held

    def __getattr__(self, name):
        return getattr(self.inner, name)


class DialLogTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="diallog_test_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def open_fault(self, name="card.bin"):
        card = FaultCard(os.path.join(self.tmp, name))
        return card, diallog.open(card)

    def open_plain(self, name="card.bin"):
        card = FileCard(os.path.join(self.tmp, name))
        return card, diallog.open(card)

    def reopen(self, cls=FileCard, name="card.bin"):
        card = cls(os.path.join(self.tmp, name))
        return card, diallog.open(card)


class TestBasic(DialLogTestBase):
    def test_all_zero_card_starts_at_version_zero_ten_degrees(self):
        card, log = self.open_plain()
        self.assertEqual(log.read(), (0, 10))
        for b in range(BLOCKS):
            for p in range(8):
                self.assertEqual(card.read_page(b, p), b"\x00" * PAGE_SIZE)

    def test_shift_wraps_and_returns_next_version(self):
        card, log = self.open_plain()
        self.assertEqual(log.edit("甲", "shift", 3), (1, 13))
        self.assertEqual(log.edit("甲", "shift", -13), (2, 0))
        self.assertEqual(log.edit("乙", "shift", 359), (3, 359))
        self.assertEqual(log.edit("乙", "shift", 2), (4, 1))
        self.assertEqual(log.edit("甲", "shift", -1), (5, 0))
        self.assertEqual(log.edit("甲", "shift", -1), (6, 359))
        self.assertEqual(log.read(), (6, 359))

    def test_mirror_negates_and_requires_zero(self):
        card, log = self.open_plain()
        self.assertEqual(log.edit("乙", "mirror"), (1, 350))
        self.assertEqual(log.edit("乙", "mirror", 0), (2, 10))
        with self.assertRaises(ValueError):
            log.edit("乙", "mirror", 1)
        self.assertEqual(log.edit("乙", "mirror", -0), (3, 350))

    def test_statement_example_orderings(self):
        # 乙 signs version 1 at 350, then 甲 continues at 353.
        card, log = self.open_plain("a.bin")
        self.assertEqual(log.edit("乙", "mirror", 0), (1, 350))
        self.assertEqual(log.edit("甲", "shift", 3), (2, 353))
        # 甲 signs version 1 at 13, then 乙 mirrors to 347.
        card2, log2 = self.open_plain("b.bin")
        self.assertEqual(log2.edit("甲", "shift", 3), (1, 13))
        self.assertEqual(log2.edit("乙", "mirror", 0), (2, 347))

    def test_invalid_arguments_raise_valueerror_and_change_nothing(self):
        card, log = self.open_plain()
        digest = hashlib.sha256(open(card.path, "rb").read()).digest()
        before = log.read()
        bad = [
            ("丙", "shift", 3),
            ("", "shift", 3),
            ("甲", "rotate", 1),
            ("甲", "SHIFT", 3),
            ("甲", "shift", 1.0),
            ("甲", "shift", "3"),
            ("甲", "shift", None),
            ("乙", "mirror", 0.0),
            ("乙", "mirror", -1),
            (1, "shift", 3),
        ]
        for args in bad:
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    log.edit(*args)
        self.assertEqual(log.read(), before)
        after = hashlib.sha256(open(card.path, "rb").read()).digest()
        self.assertEqual(digest, after)

    def test_boolean_d_is_rejected(self):
        card, log = self.open_plain()
        with self.assertRaises(ValueError):
            log.edit("甲", "shift", True)


class TestRecordFormat(DialLogTestBase):
    def test_roundtrip(self):
        rec = _build_record(7, 359, 1, 1, -13)
        self.assertEqual(len(rec), PAGE_SIZE)
        parsed = _parse_record(rec)
        self.assertEqual(parsed, (7, 359, 1, 1, -13))

    def test_torn_prefixes_never_parse(self):
        rec = _build_record(7, 359, 1, 1, -13)
        # Every strict prefix (including ones spanning the header, CRC and the
        # bytes just before the tail commit marker) must be rejected.
        lengths = list(range(1, 20)) + [16, 100, 255, 505, 506, 509, 510, 511]
        for length in lengths:
            torn = rec[:length] + b"\x00" * (PAGE_SIZE - length)
            self.assertIsNone(_parse_record(torn), length)

    def test_corrupted_commit_or_crc_rejected(self):
        rec = bytearray(_build_record(7, 10, 1, 1, 3))
        rec[3] ^= 0xFF  # header byte inside the CRC-covered region
        self.assertIsNone(_parse_record(bytes(rec)))
        rec2 = bytearray(_build_record(7, 10, 1, 1, 3))
        rec2[510] ^= 0xFF  # the tail commit marker
        self.assertIsNone(_parse_record(bytes(rec2)))
        rec3 = bytearray(_build_record(7, 10, 1, 1, 3))
        rec3[507] ^= 0xFF  # the CRC word
        self.assertIsNone(_parse_record(bytes(rec3)))

    def test_zero_page_is_not_a_record(self):
        self.assertIsNone(_parse_record(b"\x00" * PAGE_SIZE))


class TestPersistence(DialLogTestBase):
    def test_reopen_continues_all_receipts(self):
        card, log = self.open_plain()
        for i in range(10):
            log.edit("甲" if i % 2 == 0 else "乙",
                     "shift" if i % 3 else "mirror",
                     0 if i % 3 == 0 else (i - 5))
        expected = log.read()
        card.close()
        card2, log2 = self.reopen()
        self.assertEqual(log2.read(), expected)
        next_v, next_a = expected
        self.assertEqual(log2.edit("甲", "shift", 3),
                         (next_v + 1, (next_a + 3) % 360))

    def test_reopen_after_256_workload(self):
        card, log = self.open_plain()
        for i in range(256):
            if i % 2 == 0:
                log.edit("甲", "shift", 3)
            else:
                log.edit("乙", "mirror", 0)
            if (i + 1) % 64 == 0:
                log.compact()
        self.assertEqual(log.read(), (256, 10))
        card.close()
        card2, log2 = self.reopen()
        self.assertEqual(log2.read(), (256, 10))
        self.assertEqual(log2.edit("甲", "shift", 3), (257, 13))

    def test_mirror_keeps_zero_at_zero_and_wraps(self):
        card, log = self.open_plain()
        log.edit("甲", "shift", -10)      # 10 -> 0
        self.assertEqual(log.read(), (1, 0))
        self.assertEqual(log.edit("乙", "mirror", 0), (2, 0))  # -0 wraps to 0
        log.edit("甲", "shift", 1)        # 0 -> 1
        self.assertEqual(log.edit("乙", "mirror", 0), (4, 359))  # -1 wraps
        card.close()
        _, log2 = self.reopen()
        self.assertEqual(log2.read(), (4, 359))


class TestTornProgram(DialLogTestBase):
    def test_torn_program_not_committed_and_reusable_after_rescan(self):
        card, log = self.open_fault()
        card.arm_torn_program(16)
        # edit() absorbs the torn write and retries to a successful receipt.
        self.assertEqual(log.edit("甲", "shift", 3), (1, 13))
        # But the first page still carries only the torn prefix on medium.
        torn_pages = 0
        for b in range(BLOCKS):
            for p in range(8):
                page = card.read_page(b, p)
                if page != b"\x00" * PAGE_SIZE and _parse_record(page) is None:
                    torn_pages += 1
        self.assertEqual(torn_pages, 1)
        # New process view: same card, torn prefix is ignored, history kept.
        card.close()
        card2, log2 = self.reopen(cls=FaultCard)
        self.assertEqual(log2.read(), (1, 13))
        self.assertEqual(log2.edit("甲", "shift", 3), (2, 16))

    def test_retry_after_in_process_torn_write(self):
        card, log = self.open_fault()
        card.arm_torn_program(32)
        # The first program tears; edit retries internally and still returns
        # the contiguous next receipt without exposing the fault.
        self.assertEqual(log.edit("甲", "shift", 3), (1, 13))
        self.assertEqual(log.read(), (1, 13))
        self.assertEqual(log.edit("乙", "mirror", 0), (2, 347))

    def test_many_torn_writes_never_lose_history(self):
        card, log = self.open_fault()
        # The first 20 program attempts (record pages, snapshots included)
        # each tear at a varying prefix; edit keeps retrying internally until
        # the calibration finally commits, still as version 1 with angle 15.
        for i in range(20):
            card.arm_torn_program((i * 7) % 500 + 1, ordinal=i)
        self.assertEqual(log.edit("甲", "shift", 5), (1, 15))
        self.assertEqual(log.read(), (1, 15))
        card.close()
        _, log2 = self.reopen(cls=FaultCard)
        self.assertEqual(log2.read(), (1, 15))

    def test_other_station_completes_while_one_is_blocked_in_page_write(self):
        card, log = self.open_fault()
        gate = HaltCard(card)
        log2 = diallog.open(gate)
        result = []
        # The held program is physically doomed to leave a 16-byte prefix.
        gate.hold_next(tear_prefix=16)

        def jia():
            # The library absorbs the torn write and retries this calibration
            # against the newer state, returning only the final receipt.
            result.append(log2.edit("甲", "shift", 3))

        t = threading.Thread(target=jia)
        t.start()
        self.assertTrue(gate.entered.wait(5))
        # 乙 finishes a full calibration and reads before 甲 is released.
        self.assertEqual(log2.edit("乙", "mirror", 0), (1, 350))
        self.assertEqual(log2.read(), (1, 350))
        gate.release()
        t.join(5)
        self.assertEqual(result, [(2, 353)])
        self.assertEqual(log2.read(), (2, 353))

    def test_same_station_cannot_have_two_in_flight_calibrations(self):
        card, log = self.open_fault()
        gate = HaltCard(card)
        log2 = diallog.open(gate)
        # A held (stalled) but healthy write: the second same-station call is
        # rejected while the first is still in flight.
        gate.hold_next()
        errors = []

        def hold():
            errors.append(log2.edit("甲", "shift", 1))

        t = threading.Thread(target=hold)
        t.start()
        self.assertTrue(gate.entered.wait(5))
        with self.assertRaises(RuntimeError):
            log2.edit("甲", "shift", 1)
        gate.release()
        t.join(5)
        self.assertEqual(errors, [(1, 11)])
        self.assertEqual(log2.edit("乙", "mirror"), (2, 349))

    def test_invalid_argument_after_reopen_leaves_state_and_bytes(self):
        card, log = self.open_fault()
        log.edit("甲", "shift", 3)
        log.edit("乙", "mirror", 0)
        card.close()
        card2, log2 = self.reopen(cls=FaultCard)
        digest = hashlib.sha256(open(card2.path, "rb").read()).digest()
        with self.assertRaises(ValueError):
            log2.edit("乙", "mirror", 5)
        self.assertEqual(
            hashlib.sha256(open(card2.path, "rb").read()).digest(), digest)

    def test_inflight_calibration_either_commits_once_or_not_at_all(self):
        # A torn in-flight edit leaves zero extra versions on reopen; the next
        # successful edit continues from exactly the recovered version.
        card, log = self.open_fault()
        log.edit("甲", "shift", 3)
        card.arm_torn_program(200)
        self.assertEqual(log.edit("乙", "mirror", 0), (2, 347))
        card.close()
        _, log2 = self.reopen(cls=FaultCard)
        self.assertEqual(log2.read(), (2, 347))
        # The next receipt is version 3, never a duplicate of version 2.
        self.assertEqual(log2.edit("甲", "shift", 1), (3, 348))


class TestCompaction(DialLogTestBase):
    def _nonzero(self, card):
        n = 0
        for b in range(BLOCKS):
            if any(card.read_page(b, p) != b"\x00" * PAGE_SIZE for p in range(8)):
                n += 1
        return n

    def test_explicit_compact_leaves_at_most_two_blocks(self):
        card, log = self.open_fault()
        for i in range(40):
            log.edit("甲", "shift", 1)
        self.assertGreater(self._nonzero(card), 1)
        v, a = log.compact()
        self.assertEqual((v, a), log.read())
        self.assertLessEqual(self._nonzero(card), 2)
        card.close()
        _, log2 = self.reopen(cls=FaultCard)
        self.assertEqual(log2.read(), (v, a))

    def test_automatic_compaction_keeps_workload_on_card(self):
        card, log = self.open_plain()
        for i in range(70):
            v, a = log.edit("甲", "shift", 1)
        self.assertEqual(log.read(), (70, (10 + 70) % 360))
        # Card never ran out of free pages.
        self.assertGreater(log.free_page_count, 0)

    def test_compact_during_block_boundary_preserves_state(self):
        card, log = self.open_plain()
        # 56 edits fill seven pages of each first block chain; the 57th
        # triggers internal compaction.
        for i in range(70):
            log.edit("乙" if i % 2 else "甲",
                     "mirror" if i % 2 else "shift",
                     0 if i % 2 else 1)
        expected = log.read()
        card.close()
        _, log2 = self.reopen()
        self.assertEqual(log2.read(), expected)

    def test_torn_erase_during_compact_keeps_every_receipt(self):
        card, log = self.open_fault()
        for i in range(20):
            log.edit("甲", "shift", 1)
        before = log.read()
        # The first block erase tears halfway; compact retries and finishes.
        card.arm_torn_erase(BLOCK_SIZE // 2)
        returned = log.compact()
        self.assertEqual(returned, before)
        self.assertLessEqual(self._nonzero(card), 2)
        # Reopen: every receipt survived the interrupted erase.
        card.close()
        _, log2 = self.reopen(cls=FaultCard)
        self.assertEqual(log2.read(), before)
        self.assertEqual(log2.edit("乙", "mirror", 0),
                         (before[0] + 1, (-before[1]) % 360))

    def test_torn_snapshot_program_aborts_before_any_erase(self):
        card, log = self.open_fault()
        for i in range(20):
            log.edit("甲", "shift", 1)
        before = log.read()
        nonzero_before = self._nonzero(card)
        # The first snapshot program tears; compact lands the snapshot on
        # another free page before it erases any block, then completes.
        card.arm_torn_program(48)
        returned = log.compact()
        self.assertEqual(returned, before)
        # The torn snapshot page is non-erased garbage but compaction still
        # leaves at most two nonzero blocks overall.
        self.assertLessEqual(self._nonzero(card), 2)
        card.close()
        _, log2 = self.reopen(cls=FaultCard)
        self.assertEqual(log2.read(), before)

    def test_full_256_workload_with_manual_compact(self):
        card, log = self.open_plain()
        for i in range(256):
            if i % 2 == 0:
                r = log.edit("甲", "shift", 3)
            else:
                r = log.edit("乙", "mirror", 0)
            if (i + 1) % 64 == 0:
                log.compact()
                self.assertLessEqual(self._nonzero(card), 2)
        self.assertEqual(r, (256, 10))
        self.assertEqual(os.path.getsize(card.path), 32 * 1024)

    def test_full_256_workload_with_injected_faults(self):
        card, log = self.open_fault()
        # Three record-page tears and one half-block erase tear.  The library
        # absorbs each one internally (retry / re-erase), so no OSError
        # reaches the caller and the serial history still ends at (256, 10).
        card.arm_torn_program(32, ordinal=32)
        card.arm_torn_program(200, ordinal=129)
        card.arm_torn_program(7, ordinal=200)
        for i in range(256):
            if i % 2 == 0:
                r = log.edit("甲", "shift", 3)
            else:
                r = log.edit("乙", "mirror", 0)
            if (i + 1) % 64 == 0 and i + 1 == 64:
                card.arm_torn_erase(BLOCK_SIZE // 2)
            if (i + 1) % 64 == 0:
                log.compact()
        # Every armed fault was consumed (programs fired at those ordinals).
        self.assertEqual(card._program_tears, {})
        self.assertEqual(card._erase_tears, {})
        self.assertEqual(r, (256, 10))
        self.assertLessEqual(self._nonzero(card), 2)
        card.close()
        _, log2 = self.reopen(cls=FaultCard)
        self.assertEqual(log2.read(), (256, 10))


class TestSerialHistory(DialLogTestBase):
    def test_recorded_history_replays_every_step(self):
        card, log = self.open_plain()
        angle = 10
        # Fewer than one block of pages is consumed, so no compaction runs
        # and every record remains on the card for replay.
        for i in range(50):
            if i % 2 == 0:
                d = (i % 7) - 3
                v, a = log.edit("甲", "shift", d)
                angle = (angle + d) % 360
            else:
                v, a = log.edit("乙", "mirror", 0)
                angle = (-angle) % 360
            self.assertEqual((v, a), (i + 1, angle))
        records = log.scan_records()
        versions = [r[0] for r in records]
        self.assertEqual(versions, list(range(1, 51)))

    def test_concurrent_load_remains_linearizable(self):
        card, log = self.open_plain()
        errors = []

        def worker(station):
            try:
                for i in range(50):
                    if i % 2:
                        log.edit(station, "mirror", 0)
                    else:
                        log.edit(station, "shift", (i % 5) - 2)
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(s,))
                   for s in ("甲", "乙")]
        for t in threads:
            t.start()
        for t in threads:
            t.join(10)
        self.assertEqual(errors, [])
        # Exactly 100 calibrations were committed under contention; the
        # recovered current version is 100 and its angle matches a replay.
        self.assertEqual(log.read()[0], 100)
        records = log.scan_records()
        calibrations = [r for r in records if r[2] != 0]  # drop snapshots
        snapshots = [r for r in records if r[2] == 0]
        # Calibration receipts never repeat a version and stay ordered.
        cal_versions = [r[0] for r in calibrations]
        self.assertEqual(cal_versions, sorted(cal_versions))
        self.assertEqual(len(set(cal_versions)), len(cal_versions))
        # Every snapshot points at a version that also exists as a receipt.
        cal_set = set(cal_versions)
        for snap in snapshots:
            self.assertIn(snap[0], cal_set)
        # Replay the surviving chain.  Begin from the angle of the earliest
        # surviving record (a snapshot if the head was compacted); each later
        # calibration's stored angle must equal the running angle after it.
        ordered = sorted(records, key=lambda r: r[0])
        angle = ordered[0][1]
        for version, rec_angle, station, op, d in calibrations:
            if version <= ordered[0][0]:
                angle = rec_angle  # snapshot already captured this state
                continue
            angle = (angle + d) % 360 if op == 1 else (-angle) % 360
            self.assertEqual(rec_angle, angle)
        self.assertEqual(angle, log.read()[1])


class TestHardStopSubprocess(DialLogTestBase):
    def test_sigkill_during_erase_then_reopen(self):
        card_path = os.path.join(self.tmp, "killed.card")
        ready = os.path.join(self.tmp, "ready")
        erased = os.path.join(self.tmp, "erased")
        repo_root = os.path.realpath(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        # -I omits both cwd and PYTHONPATH from sys.path, so pass the repo via
        # PYTHONPATH instead; isolation is provided by the dedicated tmp dir.
        env = dict(os.environ, PYTHONPATH=repo_root)
        proc = subprocess.Popen(
            [sys.executable, "-m", "diallog_demo.worker",
             card_path, "10", ready, erased],
            stdout=subprocess.PIPE,
            cwd=repo_root,
            env=env,
            text=True,
        )
        deadline = time.time() + 10
        while not os.path.exists(ready) and time.time() < deadline:
            time.sleep(0.02)
        # Wait for the half-erase prefix to be durable, then SIGKILL.
        deadline = time.time() + 10
        while not os.path.exists(erased) and time.time() < deadline:
            time.sleep(0.02)
        self.assertTrue(os.path.exists(erased))
        proc.kill()
        proc.wait(10)
        # The first half (four pages) of block 0 is zeroed, the rest intact.
        probe = FileCard(card_path)
        zero_pages = 0
        while (probe.read_page(0, zero_pages) == b"\x00" * PAGE_SIZE
               and zero_pages < probe.pages_per_block):
            zero_pages += 1
        self.assertEqual(zero_pages, 4)
        probe.close()
        card = FileCard(card_path)
        log = diallog.open(card)
        # The worker alternates 甲 shift +3 and 乙 mirror from 10 degrees.
        angle = 10
        for i in range(10):
            angle = (angle + 3) % 360 if i % 2 == 0 else (-angle) % 360
        self.assertEqual(log.read(), (10, angle))
        self.assertEqual(log.edit("甲", "shift", 3), (11, (angle + 3) % 360))


if __name__ == "__main__":
    unittest.main(verbosity=2)
