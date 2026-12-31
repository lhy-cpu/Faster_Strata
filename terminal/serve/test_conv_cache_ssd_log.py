"""Native Strata cache reporting from the engine's stderr formats."""
import tempfile
import unittest
from pathlib import Path

from serve.server import ConvCacheLog
from serve.server_parts.engines import conversation_cache_view


PREFIX = "strata serve: conversation cache: "
PERSISTENT = (PREFIX + "SSD tier in /mnt/optane/strata conversation spill/model-44, up to 32768 MiB, "
              "1 folder of other models or ended engines removed, kept across restarts: "
              "2 conversations adopted from the last run, 721 MiB\n")
EPHEMERAL = PREFIX + "SSD tier in /mnt/optane/strata spill/run-44, up to 8192 MiB\n"
WRITE = (PREFIX + "spilled 13784 tokens to the SSD tier (background checkpoint) in 48.1 ms; "
         "on SSD 2, 728 MiB\n")
READ = (PREFIX + "read 13784 tokens back from the SSD tier in 32.7 ms "
        "(this prompt starts with 13700 of them); on SSD 2, 728 MiB\n")
PARK = PREFIX + "parked 6000 tokens in 10.0 ms; parked=1 bytes=73400320 evictions=0\n"
RESTORE = PREFIX + "restored 13700 tokens (checkpoint) in 5.0 ms; parked=1 bytes=73400320\n"
CLEAR = ("strata serve: after non-finite logits (#879): the restored session replaces the live one; "
         "dropped 3 parked conversations\n")
OFF = PREFIX + "no SSD tier: the disk is full\n"
DISABLED = PREFIX + "no SSD tier from now on: the model cannot be fingerprinted (file disappeared)\n"


class NativeConversationCache(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "engine.log"
        self.path.touch()
        self.log = ConvCacheLog()

    def append(self, *lines):
        with self.path.open("a", encoding="utf-8") as f:
            f.writelines(lines)

    def poll(self, start=0):
        return self.log.poll(self.path, start)

    def test_adopted_files_enable_the_card_with_no_ram_budget(self):
        self.append(PERSISTENT)
        view = conversation_cache_view({"conversation_cache_mib": 0}, [], {}, self.poll())
        self.assertTrue(view["enabled"])
        self.assertFalse(view["ram_enabled"])
        self.assertEqual(view["budget_mib"], 0)
        self.assertTrue(view["disk_persistent"])
        self.assertEqual((view["disk_files"], view["disk_mib"], view["disk_cap_mib"], view["disk_writes"],
                          view["disk_reads"], view["parked"]), (2, 721, 32768, 0, 0, 0))

    def test_io_uses_reported_occupancy_and_keeps_apply_counters_separate(self):
        self.append(EPHEMERAL, PARK, WRITE, READ.replace("on SSD 2, 728 MiB", "on SSD 1, 369 MiB"))
        before = self.poll()
        self.assertFalse(before["disk_persistent"])
        self.assertEqual((before["disk_files"], before["disk_mib"], before["disk_writes"], before["disk_reads"],
                          before["parked"], before["parks"], before["restores"]), (1, 369, 1, 1, 1, 1, 0))
        self.append(RESTORE, RESTORE.replace("13700", "1000"))
        after = self.poll()
        self.assertEqual((after["disk_reads"], after["restores"], after["last_event"], after["last_tokens"]),
                         (1, 2, "restored", 1000))

    def test_failed_reads_writes_and_writer_ram_do_not_count_as_disk_io(self):
        self.append(PERSISTENT, WRITE, READ)
        before = self.poll()
        self.append(PREFIX + "could not read 13784 tokens back from the SSD tier (bad magic); the prompt is read again\n",
                    PREFIX + "could not spill 13784 tokens to the SSD tier (background checkpoint): disk is full\n",
                    PREFIX + "took 13784 tokens back from the SSD writer, still in RAM, in 0.1 ms "
                             "(this prompt starts with 13700 of them)\n")
        self.assertEqual(self.poll(), before)

    def test_completed_clear_resets_occupancy_and_runtime_disable_turns_off_disk(self):
        self.append(PERSISTENT, PARK, WRITE, READ, CLEAR)
        state = self.poll()
        self.assertTrue(state["disk_on"])
        self.assertEqual((state["parked"], state["bytes"], state["disk_files"], state["disk_mib"],
                          state["disk_writes"], state["disk_reads"], state["disk_cap_mib"]), (0, 0, 0, 0, 1, 1, 32768))
        self.append(DISABLED)
        state = self.poll()
        self.assertFalse(conversation_cache_view({}, [], {}, state)["enabled"])
        self.assertEqual((state["disk_writes"], state["disk_reads"], state["disk_cap_mib"]), (1, 1, 0))

    def test_late_first_poll_reads_startup_and_runtime_tail_in_the_current_run(self):
        self.log.READ_MAX = 512
        self.append(OFF, "old engine detail\n" * 100)
        start = self.path.stat().st_size
        self.append(PERSISTENT, "unrelated diagnostic detail\n" * 100, WRITE)
        state = self.poll(start)
        self.assertEqual((state["disk_on"], state["disk_persistent"], state["disk_cap_mib"], state["disk_mib"],
                          state["disk_writes"]), (True, True, 32768, 728, 1))
        self.assertEqual(self.poll(start), state)

    def test_io_can_identify_tier_when_startup_is_unavailable(self):
        self.append(WRITE.rstrip("\n"))
        self.assertFalse(self.poll()["disk_on"])
        self.append("\n")
        state = self.poll()
        self.assertTrue(state["disk_on"])
        self.assertIsNone(state["disk_persistent"])
        self.assertEqual((state["disk_files"], state["disk_cap_mib"], state["disk_writes"]), (2, 0, 1))

    def test_another_engine_start_and_log_truncation_reset_the_previous_tier(self):
        self.append(PERSISTENT, WRITE, READ)
        self.assertTrue(self.poll()["disk_on"])
        start = self.path.stat().st_size
        self.append(OFF)
        state = self.poll(start)
        self.assertEqual((state["disk_on"], state["disk_reads"], state["disk_writes"]), (False, 0, 0))
        self.append(EPHEMERAL)
        self.assertTrue(self.poll(start)["disk_on"])
        self.path.write_text(OFF, encoding="utf-8")
        self.assertFalse(self.poll(start)["disk_on"])


if __name__ == "__main__":
    unittest.main()
