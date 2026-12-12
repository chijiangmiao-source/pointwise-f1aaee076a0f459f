"""Child-process worker: runs calibrations until killed during a half-erase.

Usage::

    python3 -I -m diallog_demo.worker <card_path> <edits> <ready_file>

It performs *edits* normal alternating calibrations first (so several blocks
become occupied), then calls ``compact()`` with a one-shot torn-erase fault
armed.  The fault writes only a prefix of zeroes into the first erased block
and raises, modeling SIGKILL while the erase is in transit.  Every signed
receipt is printed as one line ``RECEIPT <version> <angle>``; the line printed
right before the compact call is the last durable receipt, and ``READY`` is
emitted to a marker file when that point is reached.
"""

from __future__ import annotations

import os
import sys

import diallog
from diallog.card import FaultCard, BLOCK_SIZE


def main(argv):
    card_path = argv[1]
    edits = int(argv[2])
    ready_file = argv[3]
    erased_file = argv[4] if len(argv) > 4 else ready_file + ".erased"

    card = FaultCard(card_path)
    log = diallog.open(card)
    ops = (("甲", "shift", 3), ("乙", "mirror", 0))

    for i in range(edits):
        station, op, d = ops[i % 2]
        version, angle = log.edit(station, op, d)
        print("RECEIPT %d %d" % (version, angle), flush=True)

    # Hard stop during the first erase of compaction.  The fatal card writes
    # only a half-block prefix of zeroes, then blocks with the erase still in
    # flight; the parent process sends SIGKILL at that point (a real hard
    # stop).  The snapshot program -- and therefore every receipt printed
    # above -- is already durable before the erase begins.
    import time as _time

    class FatalCard(FaultCard):
        def erase(self, b):
            if self._pending_erase_tear is not None:
                prefix = self._pending_erase_tear
                self._pending_erase_tear = None
                self._f.seek(b * BLOCK_SIZE)
                self._f.write(b"\x00" * prefix)
                self._f.flush()
                os.fsync(self._f.fileno())
                # Tell the parent the half-erase prefix is now durable.
                with open(erased_file, "w") as mf:
                    mf.write("ERASED\n")
                    mf.flush()
                    os.fsync(mf.fileno())
                # Erase is now in flight with only its prefix changed; hold
                # until the parent's SIGKILL arrives.
                while True:
                    _time.sleep(3600)
            return super().erase(b)

    fatal = FatalCard(card_path)
    fatal_log = diallog.open(fatal)
    fatal.arm_torn_erase(BLOCK_SIZE // 2)
    with open(ready_file, "w") as f:
        f.write("READY\n")
        f.flush()
        os.fsync(f.fileno())
    # Blocks inside the half-erase until the parent hard-stops this process.
    fatal_log.compact()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
