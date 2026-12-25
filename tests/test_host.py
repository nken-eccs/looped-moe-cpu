"""Backend selection must fail before compilation on incompatible CPUs."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import MagicMock, patch

from looped_moe_cpu import __main__ as runner


class Selection(unittest.TestCase):
    def test_x86(self):
        avx = runner.X86
        self.assertEqual(runner.select_backend("x86_64", avx, "auto"), "avx2")
        self.assertEqual(runner.select_backend("x86_64", avx | {"avx_vnni"}, "auto"), "avx2-vnni")
        flags = runner.BACKENDS["avx512"]
        self.assertEqual(runner.select_backend("x86_64", flags, "auto"), "avx512")
        self.assertEqual(runner.select_backend("x86_64", flags, "avx2"), "avx2")
        self.assertEqual(
            runner.select_backend("x86_64", flags - {"avx512_vbmi2"}, "auto"),
            "avx512vl",
        )
        self.assertEqual(runner.select_backend("x86_64", flags - {"avx512_vnni"}, "auto"), "avx2")
        for missing in avx:
            with self.assertRaises(SystemExit):
                runner.select_backend("x86_64", flags - {missing}, "auto")
        for choice in ("neon", "avx2-vnni", "avx512"):
            with self.assertRaises(SystemExit):
                runner.select_backend("x86_64", avx, choice)

    @patch.object(runner.os, "sched_getaffinity", return_value=set(range(12)), create=True)
    @patch.object(runner.os, "sysconf", side_effect=[4096, 8 << 20])
    @patch.object(runner.Path, "read_text")
    def test_container_limits(self, read, *_):
        read.side_effect = [str(cpu // 2) for cpu in range(12)] + [
            "400000 100000",
            str(8 << 30),
        ]
        self.assertEqual(runner.linux_defaults(), (4, 0))

    def test_arm(self):
        flags = {"asimd", "asimddp"}
        self.assertEqual(runner.select_backend("aarch64", flags, "auto"), "neon")
        with self.assertRaises(SystemExit):
            runner.select_backend("aarch64", flags - {"asimddp"}, "auto")
        with self.assertRaises(SystemExit):
            runner.select_backend("arm64", flags, "avx2")

    @patch.object(runner.sys, "platform", "darwin")
    @patch.object(runner.platform, "machine", return_value="arm64")
    @patch.object(runner.platform, "mac_ver", return_value=("15.0", None, None))
    @patch.object(runner, "available_mac_bytes", return_value=64 << 30)
    def test_apple(self, *_):
        for gib, slots in [(8, 0), (16, 20), (24, 52), (32, 88), (48, 128)]:
            info = {"hw.memsize": str(gib << 30), "hw.perflevel0.physicalcpu": "6"}
            with patch.object(runner, "sysctl", side_effect=info.get):
                backend, _, threads, budget = runner.check_host("auto")
            self.assertEqual((backend, threads, budget), ("neon", 6, slots))

    @patch.object(runner.subprocess, "check_output")
    def test_mac_memory(self, output):
        output.return_value = (
            "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
            "Pages free: 1000.\nPages inactive: 2000.\nPages speculative: 400.\n"
        )
        self.assertEqual(runner.available_mac_bytes(), 3400 * 16384)
        self.assertEqual(runner.mac_slots(32, 7 << 30), 0)
        self.assertEqual(runner.mac_slots(24, 10 << 30), 11)
        self.assertEqual(runner.mac_slots(16, 15 << 30), 20)
        output.return_value = "unknown"
        self.assertIsNone(runner.available_mac_bytes())
        self.assertEqual(runner.mac_slots(16, None), 16)
        self.assertEqual(runner.mac_slots(32, None), 35)

    @patch.object(runner.sys, "platform", "darwin")
    @patch.object(runner.platform, "machine", return_value="x86_64")
    def test_rosetta(self, *_):
        with self.assertRaisesRegex(SystemExit, "Rosetta"):
            runner.check_host("auto")


class Benchmark(unittest.TestCase):
    def test_warmup_and_rates(self):
        from looped_moe_cpu.benchmark import run

        chat = MagicMock(count=24, first=0.51, rate=4.25)
        chat.lib.n2_sme_status.return_value = 2
        stream = StringIO()
        with redirect_stdout(stream):
            run(chat, "neon")
        self.assertEqual(chat.stream.call_count, 6)
        self.assertIn("NEON and SME", stream.getvalue())
        self.assertIn("Median generation 4.25 tok/s", stream.getvalue())


if __name__ == "__main__":
    unittest.main()
