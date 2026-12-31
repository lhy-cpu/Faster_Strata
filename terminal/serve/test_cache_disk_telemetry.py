"""Cache-disk readings come from the mounted partition's Linux block counters."""
import os
import stat
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, mock_open, patch

from serve.telemetry import Telemetry, _CacheDisk


@unittest.skipUnless(hasattr(os, "makedev"), "requires Unix device numbers")
class CacheDiskStats(unittest.TestCase):
    mount = "/mnt/test-cache"
    uuid = "fixture-uuid"
    device = f"/dev/disk/by-uuid/{uuid}"

    def setUp(self):
        self.disk = _CacheDisk(self.mount, self.uuid)
        self.dev_id = os.makedev(8, 2)
        self.mounted = True
        self.mount_dev = self.dev_id
        self.mount_check = patch("serve.telemetry.os.path.ismount", side_effect=lambda _: self.mounted)
        self.stat = patch("serve.telemetry.os.stat", side_effect=self.fake_stat)
        self.addCleanup(self.mount_check.stop)
        self.addCleanup(self.stat.stop)
        self.mount_check.start()
        self.stat.start()

    def fake_stat(self, path):
        if path == self.device:
            return SimpleNamespace(st_mode=stat.S_IFBLK, st_rdev=self.dev_id)
        if path == self.mount:
            return SimpleNamespace(st_dev=self.mount_dev)
        raise OSError(path)

    def read(self, read, write, at):
        with patch("serve.telemetry.open", mock_open(read_data=f"91 3 {read} 7 55 4 {write} 8\n")) as file:
            with patch("serve.telemetry.time.monotonic", return_value=at):
                result = self.disk.sample()
        if result["cache_disk_mounted"]:
            file.assert_called_once_with("/sys/dev/block/8:2/stat")
        else:
            file.assert_not_called()
        return result

    def test_partition_bytes_and_rates(self):
        first = self.read(100, 200, at=10)
        self.assertEqual(first["cache_disk_read_bytes"], 0)
        self.assertEqual(first["cache_disk_write_bytes"], 0)
        self.assertIsNone(first["cache_disk_read_mb"])
        active = self.read(100 + 4096, 200 + 8192, at=12)
        self.assertEqual((active["cache_disk_read_bytes"], active["cache_disk_write_bytes"]), (4096 * 512, 8192 * 512))
        self.assertEqual((active["cache_disk_read_mb"], active["cache_disk_write_mb"]), (1.048576, 2.097152))
        idle = self.read(100 + 4096, 200 + 8192, at=13)
        self.assertEqual((idle["cache_disk_read_mb"], idle["cache_disk_write_mb"]), (0.0, 0.0))

    def test_absent_or_wrong_mount_drops_rate_baseline(self):
        self.read(100, 200, at=10)
        self.mounted = False
        self.assertEqual(self.read(100, 200, at=11), {"cache_disk_mounted": False})
        self.mounted = True
        self.mount_dev = os.makedev(259, 4)
        self.assertEqual(self.read(500, 600, at=12), {"cache_disk_mounted": False})
        self.mount_dev = self.dev_id
        self.assertIsNone(self.read(500, 600, at=13)["cache_disk_read_mb"])

    def test_counter_reset_and_unavailable_statistics(self):
        self.read(900, 1000, at=10)
        self.read(902, 1004, at=11)
        restarted = self.read(1, 2, at=12)
        self.assertIsNone(restarted["cache_disk_read_mb"])
        self.assertEqual(restarted["cache_disk_write_bytes"], 4 * 512)
        with patch("serve.telemetry.open", side_effect=OSError):
            self.assertEqual(self.disk.sample(), {"cache_disk_mounted": True})
        recovered = self.read(100, 200, at=14)
        self.assertIsNone(recovered["cache_disk_write_mb"])
        self.assertEqual(recovered["cache_disk_write_bytes"], (4 + 198) * 512)

    def test_new_sampler_starts_at_zero(self):
        self.read(100, 200, at=10)
        self.read(900, 2000, at=11)
        self.disk = _CacheDisk(self.mount, self.uuid)
        snapshot = self.read(900, 2000, at=12)
        self.assertEqual((snapshot["cache_disk_read_bytes"], snapshot["cache_disk_write_bytes"]), (0, 0))

    def test_log_preserves_device_and_run_counters(self):
        self.read(100, 200, at=10)
        self.read(110, 205, at=11)
        self.disk.log_path = "/tmp/engine.log"
        with patch("serve.telemetry.open", mock_open()) as log:
            self.disk.log_counters("last sampled")
        log.assert_called_once_with("/tmp/engine.log", "a", encoding="utf-8")
        log().write.assert_called_once_with(
            f"[strata] cache disk {self.mount} last sampled counters "
            "device_read=56320 B device_write=104960 B run_read=5120 B run_write=2560 B\n")

    def test_system_disk_rate_excludes_partition_bytes(self):
        tel = Telemetry.__new__(Telemetry)
        tel._disk_prev = None
        tel.ps = SimpleNamespace(disk_io_counters=Mock(side_effect=[
            SimpleNamespace(read_bytes=10_000_000, write_bytes=20_000_000),
            SimpleNamespace(read_bytes=14_000_000, write_bytes=23_000_000),
            SimpleNamespace(read_bytes=15_000_000, write_bytes=24_000_000),
            SimpleNamespace(read_bytes=16_000_000, write_bytes=25_000_000),
        ]))
        self.assertEqual(tel._disk(10, self.read(100, 200, at=10)), (None, None))
        rate = tel._disk(12, self.read(100 + 4096, 200 + 4096, at=12))
        self.assertAlmostEqual(rate[0], 0.951424)
        self.assertAlmostEqual(rate[1], 0.451424)
        self.mounted = False
        self.assertEqual(tel._disk(13, self.read(0, 0, at=13)), (None, None))
        self.assertEqual(tel._disk(14, self.read(0, 0, at=14)), (1.0, 1.0))
