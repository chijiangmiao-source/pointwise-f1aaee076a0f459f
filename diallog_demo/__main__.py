"""python3 -m diallog_demo — full demonstration on file cards.

Three scenarios, each on its own card directory:

1. Half-page torn program: the torn calibration is not committed, the other
   station completes a calibration and reads back while the first station is
   still blocked, and invalid arguments leave version, angle and card bytes
   untouched.  The two receipt-orderings from the task statement are shown.
2. Half-block torn erase: a child process signs receipts, is killed during a
   compaction erase (only a block prefix is zeroed), and reopening the same
   card directory continues every receipt and the previously read version.
3. The 256-calibration workload with ``compact()`` every 64 receipts: the
   final receipt is (256, 10), everything fits in the 32 KiB card, and the
   measured number of nonzero blocks after compaction is reported (a fault
   variant with torn writes/erases is run as well).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import threading
import time

import diallog
from diallog.card import FileCard, FaultCard, BLOCKS, BLOCK_SIZE, PAGE_SIZE
from diallog.core import _parse_record


# --------------------------------------------------------------------- helpers
def _file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            h.update(chunk)
    return h.digest()


def _nonzero_blocks(card):
    count = 0
    nonzero = []
    for b in range(card.blocks):
        dirty = False
        for p in range(card.pages_per_block):
            if card.read_page(b, p) != b"\x00" * PAGE_SIZE:
                dirty = True
                break
        if dirty:
            count += 1
            nonzero.append(b)
    return count, nonzero


class GatedCard:
    """Card wrapper that stalls one chosen program until an external gate opens.

    While the gate is shut the wrapped card has already accepted only a page
    prefix (simulated by the armed fault), i.e. the write is stalled in
    flight and can never become a complete page.  ``stalled()`` reports that
    state so the log may let the other station overtake.
    """

    page_size = PAGE_SIZE
    pages_per_block = 8
    blocks = BLOCKS

    def __init__(self, inner):
        self._inner = inner
        self.gate = threading.Event()
        self.entered = threading.Event()
        self.block_desc = None
        # Armed: the next program will be held; held: one is blocked now.
        self._held = False
        self._hold_armed = False
        # If set, the held program tears after this many bytes on release.
        self._tear_on_release = None

    def hold_next(self, tear_prefix=None):
        """The next program is held until :meth:`release`; it may tear."""
        self._hold_armed = True
        self._tear_on_release = tear_prefix

    def release(self):
        self.gate.set()

    def read_page(self, b, p):
        return self._inner.read_page(b, p)

    def program(self, b, p, data):
        if self._hold_armed:
            self.block_desc = (b, p)
            self._hold_armed = False
            self._held = True
            self.entered.set()
            # Hold the whole write; the page stays all zero while held.
            self.gate.wait()
            self._held = False
            tear = self._tear_on_release
            self._tear_on_release = None
            if tear is not None:
                # The held write is confirmed torn: only a prefix survives.
                return self._inner.write_torn_prefix(b, p, data, tear)
        # A non-held (overtaking) call runs straight through.
        return self._inner.program(b, p, data)

    def erase(self, b):
        return self._inner.erase(b)

    def stalled(self):
        # True while the next program is (or is about to be) held in flight.
        return self._hold_armed or self._held

    def __getattr__(self, name):
        return getattr(self._inner, name)


# -------------------------------------------------------------- scenario one
def scenario_torn_program(directory):
    print("=" * 72)
    print("场景 1：半页停写（同一进程内两台共用 diallog.open(card) 实例）")
    print("=" * 72)
    card_path = os.path.join(directory, "torn_program.card")
    card = FaultCard(card_path)
    log = diallog.open(card)
    print("全零卡起步读数（第 0 版 10°）：", log.read())

    # A page program stops after a 16-byte prefix (a hard stop in flight).
    # The library treats the torn page as uncommitted and retries the same
    # calibration, so the caller still gets the correct next receipt.
    card.arm_torn_program(16)
    receipt = log.edit("甲", "shift", 3)
    print("甲台微调 +3° 时首笔写页只落 16 字节前缀，库内自动换页重签，回执：",
          receipt)
    if receipt != (1, 13):
        raise AssertionError("self-healed edit should return (1, 13)")
    # Locate the torn prefix page on the medium: non-zero but unparseable.
    torn_loc = None
    for b in range(card.blocks):
        for p in range(card.pages_per_block):
            pg = card.read_page(b, p)
            if pg != b"\x00" * PAGE_SIZE and _parse_record(pg) is None:
                # Length of the surviving prefix = one past the last nonzero
                # byte (the torn write can leave interior zero bytes).
                last = max(i for i, x in enumerate(pg) if x != 0)
                torn_loc = (b, p, last + 1)
    if torn_loc is None:
        raise AssertionError("expected a torn prefix page on the card")
    b, p, length = torn_loc
    print("卡上实测：页(%d,%d) 仅前 %d 字节为改动前缀，其后保持全零；"
          "读数：%s" % (b, p, length, log.read()))

    # While station 甲 is blocked inside its page write, station 乙 finishes a
    # whole calibration and reads back before 甲 is released.  This uses a
    # fresh all-zero card, matching the task's version-0/10-degree opening.
    gate_card = FaultCard(os.path.join(directory, "stall_overtake.card"))
    gated = GatedCard(gate_card)
    log2 = diallog.open(gated)
    errors = []
    # The held write is physically doomed to tear at a 16-byte prefix.
    gated.hold_next(tear_prefix=16)

    def jia_worker():
        # The library absorbs the torn write and retries the calibration
        # against the newer state once the gate releases; the worker only
        # sees the final receipt.
        receipt = log2.edit("甲", "shift", 3)
        errors.append("receipt:%d,%d" % receipt)

    t = threading.Thread(target=jia_worker)
    t.start()
    if not gated.entered.wait(5):
        raise AssertionError("station 甲 never reached the blocked page write")
    print("\n甲台写页已卡在中途（尚未放行），此时乙台发起反向校准：")
    yi_receipt = log2.edit("乙", "mirror", 0)
    yi_read = log2.read()
    print("  乙台回执：", yi_receipt, " 乙台随即读数：", yi_read)
    if yi_receipt != (1, 350) or yi_read != (1, 350):
        raise AssertionError("station 乙 should have signed version 1, 350")

    # Release 甲: the held in-flight write resumes and tears as armed; the
    # library then re-signs this calibration against the newer state.
    gated.release()
    t.join(5)
    if t.is_alive():
        raise AssertionError("station 甲 thread did not finish")
    print("放行后甲台在途写确认只落前缀，库内自动重签；甲台最终回执：")
    for item in errors:
        print("  甲台：", item)
    if "receipt:2,353" not in errors:
        raise AssertionError("station 甲 should end with receipt (2, 353): %r"
                             % errors)
    print("=> 对应题述：乙签第 1 版 350°，甲续签第 2 版 353°；读数：",
          log2.read())

    # The other ordering from the statement: 甲 finishes first.
    card2 = FaultCard(os.path.join(directory, "ordering.card"))
    log3 = diallog.open(card2)
    r1 = log3.edit("甲", "shift", 3)
    r2 = log3.edit("乙", "mirror", 0)
    print("另一串行顺序（甲先签、乙后签）：", r1, r2)
    if r1 != (1, 13) or r2 != (2, 347):
        raise AssertionError("expected (1,13) then (2,347)")
    print("=> 对应题述：乙签第 2 版 347°，甲的回执是第 1 版 13°")

    # Invalid arguments change nothing, not even the card bytes.
    digest = _file_digest(card2.path)
    before = log3.read()
    bad_calls = [
        ("丙", "shift", 3),
        ("甲", "rotate", 1),
        ("甲", "shift", 1.5),
        ("乙", "mirror", 2),
        ("甲", "shift", "3"),
    ]
    for args in bad_calls:
        try:
            log3.edit(*args)
            raise AssertionError("ValueError expected for %r" % (args,))
        except ValueError as exc:
            print("非法参数 %r -> ValueError: %s" % (args, exc))
    if log3.read() != before:
        raise AssertionError("invalid call changed the in-memory state")
    if _file_digest(card2.path) != digest:
        raise AssertionError("invalid call changed card bytes")
    print("非法调用后读数仍为", log3.read(), "，卡上字节 SHA-256 保持不变")

    # Same station cannot have two calibrations in flight at once.  The gate
    # holds a healthy write (no tear armed): the second same-station call is
    # rejected immediately even though the first is still in flight.
    blocking = GatedCard(card2)
    log4 = diallog.open(blocking)
    blocking.hold_next()

    def hold():
        log4.edit("甲", "shift", 1)

    th = threading.Thread(target=hold)
    th.start()
    blocking.entered.wait(5)
    try:
        log4.edit("甲", "shift", 1)
        raise AssertionError("concurrent same-station edit should be rejected")
    except RuntimeError as exc:
        print("同台第二笔在途校准被拒绝：RuntimeError:", exc)
    blocking.release()
    th.join(5)
    card.close()
    gate_card.close()
    card2.close()
    print()


# -------------------------------------------------------------- scenario two
def scenario_half_erase(directory):
    print("=" * 72)
    print("场景 2：半块擦除期间强停子进程，重开同一卡目录继续检定")
    print("=" * 72)
    work = os.path.join(directory, "halferase")
    os.makedirs(work, exist_ok=True)
    card_path = os.path.join(work, "card.bin")
    if os.path.exists(card_path):
        os.remove(card_path)
    ready = os.path.join(work, "ready.marker")
    erased = os.path.join(work, "erased.marker")
    for marker in (ready, erased):
        if os.path.exists(marker):
            os.remove(marker)

    edits = 10  # fills pages across two blocks before the compact
    repo_root = os.path.realpath(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    # -I omits both cwd and PYTHONPATH, so pass the repo via PYTHONPATH; the
    # dedicated card directory provides the data isolation instead.
    env = dict(os.environ, PYTHONPATH=repo_root)
    proc = subprocess.Popen(
        [sys.executable, "-m", "diallog_demo.worker",
         card_path, str(edits), ready, erased],
        stdout=subprocess.PIPE,
        cwd=repo_root,
        env=env,
        text=True,
    )
    # Wait until the child has committed all edits and armed the half-erase.
    deadline = time.time() + 10
    while not os.path.exists(ready) and time.time() < deadline:
        time.sleep(0.02)
    if not os.path.exists(ready):
        proc.kill()
        raise AssertionError("child never armed the half-erase fault")
    # Then wait until the half-block erase prefix is actually on the card.
    deadline = time.time() + 10
    while not os.path.exists(erased) and time.time() < deadline:
        time.sleep(0.02)
    if not os.path.exists(erased):
        proc.kill()
        raise AssertionError("child never reached the half-erase")
    # Hard stop the child while the erase is still in flight.
    proc.kill()
    proc.wait(timeout=10)
    output = proc.stdout.read()
    receipts = [line for line in output.splitlines() if line.startswith("RECEIPT")]
    print("子进程被强停前已签收 %d 笔回执（全部已持久化）：" % len(receipts))
    for line in receipts:
        print(" ", line)
    if len(receipts) != edits:
        raise AssertionError("child did not sign all expected receipts")
    last_version, last_angle = (int(x) for x in receipts[-1].split()[1:])

    # Physical evidence of the half-block erase on the card: exactly the
    # first half (four pages) of block 0 is zero, the rest keeps old bytes.
    probe = FileCard(card_path)
    zero_pages = 0
    while (zero_pages < probe.pages_per_block
           and probe.read_page(0, zero_pages) == b"\x00" * PAGE_SIZE):
        zero_pages += 1
    print("重开前实测：块 0 前 %d 页（%d 字节）被擦成零，第 %d 页起保持原样"
          % (zero_pages, zero_pages * PAGE_SIZE, zero_pages))
    if zero_pages == 0 or zero_pages >= probe.pages_per_block:
        raise AssertionError("expected a strict half-block erase prefix")
    probe.close()

    # Reopen the same card directory: all receipts survive, in-flight compact
    # is simply absent and the next receipt continues the recovered version.
    card = FileCard(card_path)
    log = diallog.open(card)
    readback = log.read()
    print("重开原目录后的读数：", readback)
    if readback != (last_version, last_angle):
        raise AssertionError("reopen lost issued receipts: %r vs %r"
                             % (readback, (last_version, last_angle)))
    next_receipt = log.edit("甲", "shift", 3)
    print("重开后甲台续签回执：", next_receipt)
    if next_receipt != (last_version + 1, (last_angle + 3) % 360):
        raise AssertionError("reopened receipt does not continue the history")
    snap_version, _ = log.compact()
    n_blocks, nonzero = _nonzero_blocks(card)
    print("整理后实测含非零字节的块数：%d（块号 %s），快照版号 %d"
          % (n_blocks, nonzero, snap_version))
    if n_blocks > 2:
        raise AssertionError("compact left more than two nonzero blocks")
    card.close()
    os.remove(ready)
    print()


# ------------------------------------------------------------ scenario three
def _run_workload(card, label, fault_program_at=(), torn_erase_compacts=()):
    log = diallog.open(card)
    compact_no = 0
    compact_counts = []
    for i in range(256):
        if i in fault_program_at:
            # The next page program tears (record page or snapshot alike);
            # the library heals it internally without surfacing an error.
            card.arm_torn_program(1 + (i * 37) % 400)
        if i % 2 == 0:
            receipt = log.edit("甲", "shift", 3)
        else:
            receipt = log.edit("乙", "mirror", 0)
        if (i + 1) % 64 == 0:
            compact_no += 1
            if compact_no in torn_erase_compacts:
                card.arm_torn_erase(BLOCK_SIZE // (compact_no + 1))
            log.compact()  # a torn erase is re-erased inside compact()
            n, _ = _nonzero_blocks(card)
            compact_counts.append(n)
    final = log.read()
    n_blocks, nonzero = _nonzero_blocks(card)
    print("[%s] 末笔回执：%s；整理后实测非空块数：%d（块号 %s）；"
          "底层实测强停前缀：写 %d 次、擦 %d 次"
          % (label, final, n_blocks, nonzero,
             card.program_tears, card.erase_tears))
    print("[%s] 每次 compact() 返回时的非空块数序列：%s"
          % (label, compact_counts))
    if final != (256, 10):
        raise AssertionError("%s: final receipt must be (256, 10), got %r"
                             % (label, final))
    if n_blocks > 2 or max(compact_counts) > 2:
        raise AssertionError("%s: compact must leave at most two nonzero blocks"
                             % label)
    size = os.path.getsize(card.path)
    if size != 32 * 1024:
        raise AssertionError("%s: card grew beyond 32 KiB" % label)
    return n_blocks, card.total_tears


def scenario_workload(directory):
    print("=" * 72)
    print("场景 3：256 笔交替校准，每 64 笔 compact()，全程限于 32 KiB 卡内")
    print("=" * 72)
    normal_card = FaultCard(os.path.join(directory, "workload_plain.card"))
    n_plain, torn_plain = _run_workload(normal_card, "无故障")
    normal_card.close()
    if torn_plain != 0:
        raise AssertionError("plain run must not see faults")

    # Fault variant: three torn programs and two torn erases (the latter
    # during manual compaction) are injected at the card layer.  The library
    # heals every interruption internally, so no OSError reaches the caller
    # and the serial history still ends at (256, 10).
    fault_card = FaultCard(os.path.join(directory, "workload_fault.card"))
    n_fault, torn_fault = _run_workload(
        fault_card,
        "含强停",
        fault_program_at=(32, 129, 200),
        torn_erase_compacts=(1, 3),
    )
    fault_card.close()
    if torn_fault != 5:
        raise AssertionError("fault run should perform exactly five torn ops, "
                             "got %d" % torn_fault)
    if n_plain != 1 or n_fault != 1:
        raise AssertionError("both runs should finish with one snapshot block")
    print()


def main(argv=None):
    argv = sys.argv if argv is None else argv
    directory = argv[1] if len(argv) > 1 else os.path.join(
        os.getcwd(), "diallog_demo_data")
    if os.path.exists(directory):
        shutil.rmtree(directory)
    os.makedirs(directory)
    print("演示数据目录：", directory)
    print()
    scenario_torn_program(directory)
    scenario_half_erase(directory)
    scenario_workload(directory)
    print("全部演示场景通过。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
