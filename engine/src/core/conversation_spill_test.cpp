// The conversation cache's SSD tier: its folder per engine process and its budget (conversation_spill.hpp).  No GPU, no model.
#include "strata/core/conversation_spill.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

using namespace strata::core;
namespace fs = std::filesystem;

namespace {
int checks = 0, failures = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) { ++failures; std::fprintf(stderr, "FAIL: %s\n", what); }
}
constexpr uint64_t GiB = uint64_t(1) << 30;
void touch(const fs::path& p) { std::ofstream(p) << "x"; }
}  // namespace

int main() {
    // the budget: min(32 GiB, 25% of the free space), never into the floor
    check(spill_default_budget(400 * GiB, 4 * GiB) == 32 * GiB, "400 GiB free: 32 GiB");
    check(spill_default_budget(40 * GiB, 4 * GiB) == 10 * GiB, "40 GiB free: a quarter, 10 GiB");
    check(spill_default_budget(5 * GiB, 4 * GiB) == 1 * GiB, "5 GiB free, floor 4: the 1 GiB above the floor");
    check(spill_default_budget(4 * GiB, 4 * GiB) == 0 && spill_default_budget(3 * GiB, 4 * GiB) == 0, "at or under the floor: none");
    SpillBudget b{10 * GiB, 0, 0};
    check(b.reserve(6 * GiB) && !b.reserve(5 * GiB) && b.reserve(4 * GiB), "reservations count until the writes end");
    b.finish(6 * GiB, 5 * GiB);
    check(b.used == 5 * GiB && b.reserved == 4 * GiB && !b.over(), "a write ends: its reservation goes, its bytes stay");
    b.finish(4 * GiB, 0);
    check(b.used == 5 * GiB && b.reserved == 0, "a failed write leaves nothing");
    check(!b.reserve(6 * GiB) && b.reserve(5 * GiB), "the cap includes what is written");
    b.finish(5 * GiB, 6 * GiB);
    check(b.over(), "a file larger than its reservation shows as over the cap");
    b.drop(6 * GiB);
    check(!b.over() && b.used == 5 * GiB, "a dropped entry gives its bytes back");
    check(!SpillBudget{0, 0, 0}.reserve(1), "no budget: nothing");

    // the names a clean may touch
    check(spill_detail::is_namespace_name("123-0123456789abcdef"), "pid-16 hex");
    for (const char* n : {"123-0123456789ABCDEF", "123-0123456789abcde", "-0123456789abcdef", "12a-0123456789abcdef",
                          "notes", "123-0123456789abcdef0", "123_0123456789abcdef"})
        check(!spill_detail::is_namespace_name(n), n);

    // the folders: two live engines on one root keep each other's folder; a dead one's goes; nothing else is touched
    std::error_code ec;
    const fs::path root = fs::temp_directory_path() / ("strata-spill-test-" + std::to_string(std::random_device{}()));
    {   // --conversation-spill-persist: a stable folder per model fingerprint; entries survive a restart, LRU at the cap, a grown conversation replaces its prefix
        auto img = [](std::vector<int32_t> ids, uint8_t fill) {
            SavedConversation s;
            s.live.ids = ids;
            s.live.gdn.assign(1 << 20, fill);
            s.cvec = true;
            return s;
        };
        const fs::path proot = fs::temp_directory_path() / ("strata-spill-persist-" + std::to_string(std::random_device{}()));
        fs::remove_all(proot, ec);
        const SessionFileIdentity A{0xa1, 5}, B{0xb2, 5}, A2{0xa1, 6};
        const uint64_t cap = uint64_t(5) << 20;   // three entries (about 1 MiB each, 2 MiB reserved per write)
        std::string e;
        size_t cleaned = 0, adopted = 99;
        {   // run 0: another model leaves an entry
            ConversationSpill s;
            check(s.open(proot, cap, e, &cleaned, &B, &adopted) && s.persistent() && adopted == 0, "persist: a first run on a new root");
            check(s.put(img({90, 91}, 1), B, e) && s.size() == 1, "persist: model B's entry");
        }
        check(fs::exists(proot / spill_detail::persist_name(B.model)), "persist: the stable folder outlives the run");
        {   // run 1: model A
            ConversationSpill s;
            check(s.open(proot, cap, e, &cleaned, &A, &adopted) && s.persistent() && adopted == 0 && cleaned == 1, "persist: model A's start removes B's folder");
            check(!fs::exists(proot / spill_detail::persist_name(B.model)) && s.dir().filename() == spill_detail::persist_name(A.model), "persist: B's folder gone, A's is fp-<hex>");
            check(s.put(img({1, 2, 3, 4}, 7), A, e) && s.put(img({10, 11}, 8), A, e) && s.put(img({20, 21}, 9), A, e) && s.size() == 3, "persist: three entries written");
            ConversationSpill other;   // a second live engine of the same model: falls back to its own per-process folder
            check(other.open(proot, cap, e, nullptr, &A, &adopted) && !other.persistent() && adopted == 0 && other.dir() != s.dir(), "persist: a second engine of the model gets its own folder");
            other.close();
        }
        {   // run 2: a restart, same fingerprint
            ConversationSpill s;
            check(s.open(proot, cap, e, &cleaned, &A, &adopted) && adopted == 3 && s.size() == 3 && s.bytes() > 0, "restart: the three entries are adopted");
            auto m = s.best(std::vector<int32_t>{1, 2, 3, 4, 9}, {}, true);
            check(m.tokens == 4 && m.live, "restart: found by token prefix");
            const std::vector<int32_t> exact{1, 2, 3, 4};
            check(s.best(exact, {}, true).tokens == 0, "restore still needs a final token to verify");
#ifdef STRATA_WITH_LOOP
            check(s.best(exact, {}, true, 0, true).tokens == 4, "idle checkpoint counts the exact durable prefix");
#else
            check(s.best(exact, {}, true, true).tokens == 4, "idle checkpoint counts the exact durable prefix");
#endif
            SavedConversation back;
            SessionReadLimits limited;
            limited.admit = [](uint64_t, std::string& why) { why = "transient RAM floor"; return false; };
            check(!s.take_serial(m.serial, A, limited, back, e) && s.find(m.serial),
                  "a temporary RAM refusal leaves a persistent snapshot on disk");
            check(!s.put(img({81, 82}, 1), A, e, nullptr, UINT64_MAX / 2) && s.size() == 3,
                  "a new checkpoint honors the filesystem free-space floor");
            check(s.take_serial(m.serial, A, {}, back, e) && back.live.ids == std::vector<int32_t>({1, 2, 3, 4}) &&
                  back.live.gdn == std::vector<uint8_t>(1 << 20, 7), "restart: read back byte for byte");
            check(s.size() == 3 && s.find(m.serial), "a read leaves the entry in place");
            // least recently USED goes at the cap: {10,11} was written after {1,2,3,4} but the read made {1,2,3,4} the freshest
            check(s.put(img({30, 31}, 4), A, e) && s.size() == 3, "LRU: a fourth at the cap");
            check(s.best(std::vector<int32_t>{10, 11, 0}, {}, true).tokens == 0, "LRU: the least recently used ({10,11}) went");
            check(s.best(std::vector<int32_t>{1, 2, 3, 4, 0}, {}, true).tokens == 4 && s.best(std::vector<int32_t>{20, 21, 0}, {}, true).tokens == 2 &&
                  s.best(std::vector<int32_t>{30, 31, 0}, {}, true).tokens == 2, "LRU: the read one and the others stay");
            // supersede: the same conversation grown replaces its prefix; an entry that is no prefix is never removed for it
            const auto old = s.best(std::vector<int32_t>{1, 2, 3, 4, 0}, {}, true);
            const fs::path oldf = s.find(old.serial)->file;
            check(s.put(img({1, 2, 3, 4, 5, 6}, 6), A, e) && s.size() == 3 && !fs::exists(oldf) && !s.find(old.serial), "supersede: P+Q replaces P");
            check(s.best(std::vector<int32_t>{20, 21, 0}, {}, true).tokens == 2 && s.best(std::vector<int32_t>{30, 31, 0}, {}, true).tokens == 2,
                  "supersede: entries that are no prefix stay");
            check(s.best(std::vector<int32_t>{1, 2, 3, 4, 5, 6, 0}, {}, true).tokens == 6, "supersede: the grown one serves the resume");
        }
        {   // a snapshot parked in RAM that extends a spilled one deletes it (file, index file, entry) at once; a restart finds the newest
            ConversationSpill s;
            std::string e2;
            size_t ad = 0;
            check(s.open(proot, cap, e2, nullptr, &A, &ad), "drop: open");
            while (s.size() > 0) s.drop(0);
            check(s.put(img({1, 2, 3}, 1), A, e2) && s.put(img({50, 51}, 2), A, e2) && s.size() == 2, "drop: two spilled");
            const auto old = s.best(std::vector<int32_t>{1, 2, 3, 0}, {}, true);
            const fs::path oldf = s.find(old.serial)->file;
            const fs::path oldm = fs::path(oldf).replace_extension(".meta");
            check(fs::exists(oldf) && fs::exists(oldm), "drop: the files are there");
            check(s.drop_superseded({1, 2}, {}, true).empty() && s.drop_superseded({1, 2, 3, 4}, {}, false).empty() && s.size() == 2,
                  "drop: a shorter or a differently steered image supersedes nothing");
            const auto gone = s.drop_superseded({1, 2, 3, 4, 5}, {}, true);
            check(gone == std::vector<size_t>({3}) && s.size() == 1 && !fs::exists(oldf) && !fs::exists(oldm) && !s.find(old.serial),
                  "drop: the superseded spill is deleted with its index file and entry");
            check(s.put(img({1, 2, 3, 4, 5, 6}, 3), A, e2) && s.size() == 2, "drop: the newest is spilled later");
        }
        {   // restart adoption: only the newest snapshot of the conversation is found
            ConversationSpill s;
            size_t ad = 0;
            check(s.open(proot, cap, e, nullptr, &A, &ad) && ad == 2 && s.size() == 2, "adopt: two entries after the drop");
            bool short_one = false;
            for (size_t k = 0; k < s.size(); ++k) if (s.entry(k).live.ids.size() == 3) short_one = true;
            check(s.best(std::vector<int32_t>{1, 2, 3, 4, 5, 6, 7}, {}, true).tokens == 6 && !short_one, "adopt: the newest serves the conversation");
        }
        {   // #6833: two agents on one engine for a long time: the folder never passes the cap, and an appending conversation keeps one entry
            ConversationSpill s;
            std::string e3;
            size_t ad = 0;
            check(s.open(proot, cap, e3, nullptr, &A, &ad), "churn: open");
            while (s.size() > 0) s.drop(0);
            auto files_on_disk = [&]() {
                size_t n = 0;
                std::error_code fec;
                for (const auto& f : fs::directory_iterator(s.dir(), fec))
                    if (f.is_regular_file() && f.path().filename() != ".lock") ++n;
                return n;
            };
            bool within_cap = true, files_bounded = true;
            uint64_t peak = 0;
            size_t most_files = 0;
            std::vector<int32_t> x = {1, 2, 3}, y = {500, 501, 502};
            for (int turn = 0; turn < 40; ++turn) {   // agent X and agent Y, each appending a turn, parked one whole snapshot per turn
                x.push_back(10 + turn);
                (void) s.drop_superseded(x, {}, true);
                SavedConversation sx = img(x, 1);
                within_cap = within_cap && s.put(std::move(sx), A, e3);
                y.push_back(600 + turn);
                (void) s.drop_superseded(y, {}, true);
                SavedConversation sy = img(y, 2);
                within_cap = within_cap && s.put(std::move(sy), A, e3);
                peak = std::max<uint64_t>(peak, s.bytes());
                most_files = std::max(most_files, files_on_disk());
                files_bounded = files_bounded && s.bytes() <= cap;
            }
            check(within_cap && files_bounded && peak <= cap, "churn: 80 parked snapshots of two appending agents never pass the cap");
            check(s.size() == 2 && files_on_disk() == 4, "churn: one entry (file and index file) per conversation is left");
            check(most_files <= 6, "churn: the folder never holds more than the cap's three entries");
            std::vector<int32_t> px = x, py = y;   // (the next turn's prompt: the parked tokens and one more)
            px.push_back(-1);
            py.push_back(-1);
            check(s.best(px, {}, true).tokens == (int64_t) x.size() && s.best(py, {}, true).tokens == (int64_t) y.size(),
                  "churn: each agent's resume finds its newest snapshot");
            // many unrelated conversations (the evictions of a busy engine): the oldest-used go at the cap, their files with them
            for (int c = 0; c < 40; ++c) {
                SavedConversation sc = img({7000 + c, 7001 + c, 7002 + c}, 3);
                check(s.put(std::move(sc), A, e3), "churn: an unrelated conversation spills");
                peak = std::max<uint64_t>(peak, s.bytes());
                most_files = std::max(most_files, files_on_disk());
            }
            check(peak <= cap && s.size() <= 3 && files_on_disk() <= 6, "churn: forty unrelated conversations: the LRU tier stays under the cap");
        }
        {   // the same model, other settings: the files are not this run's
            ConversationSpill s;
            check(s.open(proot, cap, e, nullptr, &A2, &adopted) && adopted == 0 && s.size() == 0, "restart: another config fingerprint adopts nothing");
        }
        {   // restart: another model fingerprint
            ConversationSpill s;
            check(s.open(proot, cap, e, &cleaned, &B, &adopted) && adopted == 0 && s.size() == 0 && cleaned == 1, "restart: another model fingerprint deletes the entries");
            check(!fs::exists(proot / spill_detail::persist_name(A.model)), "restart: the old folder is gone");
        }
        {   // a damaged index file: that entry is dropped, the others are adopted
            ConversationSpill s;
            check(s.open(proot, cap, e, nullptr, &A, &adopted) && s.put(img({1, 2}, 1), A, e) && s.put(img({3, 4}, 1), A, e), "damage: two entries");
            const fs::path f0 = s.entry(0).file;
            s.close();
            fs::resize_file(fs::path(f0).replace_extension(".meta"), 9, ec);
            ConversationSpill t;
            check(t.open(proot, cap, e, nullptr, &A, &adopted) && adopted == 1 && !fs::exists(f0), "damage: a cut index file drops its entry");
        }
        fs::remove_all(proot, ec);
    }
    fs::remove_all(root, ec);
    {
        SpillNamespace a, b2;
        std::string err;
        check(a.open(root, err) && a.is_open() && fs::is_directory(a.dir()), "the first engine's folder");
        touch(a.file_for(7));
        const fs::path dead = root / "4242-0123456789abcdef";
        fs::create_directories(dead);
        touch(dead / "conv-1.session");                               // a crashed engine's file, no lock file left
        const fs::path dead2 = root / "4243-fedcba9876543210";
        fs::create_directories(dead2);
        touch(dead2 / ".lock");                                       // a crashed engine's lock file, nobody holds it
        fs::create_directories(root / "keepme");
        touch(root / "keepme" / "conv-1.session");
        touch(root / "notes.txt");
        size_t cleaned = 99;
        check(b2.open(root, err, &cleaned), "a second engine on the same root");
        check(cleaned == 2 && !fs::exists(dead) && !fs::exists(dead2), "the two dead folders went");
        check(fs::exists(a.file_for(7)), "the first engine's live folder and file stay");
        check(fs::exists(root / "keepme" / "conv-1.session") && fs::exists(root / "notes.txt"), "nothing else under the root is touched");
        check(a.dir() != b2.dir() && a.file_for(7) != b2.file_for(7), "each engine writes its own files");
#if !defined(_WIN32)
        const fs::path outside = fs::temp_directory_path() / ("strata-spill-outside-" + std::to_string(std::random_device{}()));
        fs::create_directories(outside);
        touch(outside / "keep.txt");
        fs::create_directory_symlink(outside, root / "4244-0123456789abcdef", ec);
        check(!ec && SpillNamespace::clean_dead(root) == 0 && fs::exists(outside / "keep.txt"), "a link named like a folder is never followed");
        fs::remove(root / "4244-0123456789abcdef", ec);
        fs::remove_all(outside, ec);
#endif
        const fs::path adir = a.dir();
        a.close();
        check(!fs::exists(adir) && fs::exists(b2.dir()), "an orderly end removes its own folder only");
    }
    check(fs::exists(root) && !fs::exists(root / "4242-0123456789abcdef"), "both engines ended");
    std::string err;
    check(!SpillNamespace().open(root / "notes.txt" / "sub", err) && !err.empty(), "a root that cannot be a folder is refused with a reason");

    // the entries: written as session files, the oldest go first, matched like the RAM cache, read back exactly
    {
        auto img = [](std::vector<int32_t> ids, uint8_t fill, std::vector<int32_t> ckpt = {}) {
            SavedConversation s;
            s.live.ids = ids;
            s.live.gdn.assign(1 << 20, fill);                  // 1 MiB of running state
            s.cvec = true;
            if (!ckpt.empty()) { ConversationCheckpoint c; c.ids = ckpt; c.gdn.assign(4096, (uint8_t) (fill + 1)); s.checkpoints.push_back(c); }
            return s;
        };
        const SessionFileIdentity id{11, 22};
        ConversationSpill sp;
        // room for two entries of ~2 MiB each (1 MiB payload + the 1 MiB margin per write)
        check(sp.open(root, (uint64_t(7) << 19), err) && sp.enabled(), "the tier opens");
        check(sp.put(img({1, 2, 3, 4}, 7, {1, 2}), id, err) && sp.put(img({5, 6, 7}, 9), id, err) && sp.size() == 2, "two entries written");
        const fs::path first = sp.entry(0).file;
        check(fs::exists(first) && fs::exists(sp.entry(1).file), "their files exist");
        check(sp.bytes() == sp.entry(0).bytes + sp.entry(1).bytes && sp.budget().reserved == 0, "the budget counts what is written");
        check(sp.put(img({8, 9}, 3), id, err) && sp.size() == 2 && !fs::exists(first), "a third pushes out the oldest, its file deleted");
        auto m = sp.best(std::vector<int32_t>{5, 6, 7, 1}, {}, true);
        check(m.tokens == 3 && m.live && sp.entry(m.index).live.ids == std::vector<int32_t>({5, 6, 7}), "a prompt finds the entry it continues");
        check(sp.best(std::vector<int32_t>{1, 2, 3, 4}, {}, true).tokens == 0, "a dropped entry is not found");
        check(sp.best(std::vector<int32_t>{5, 6, 7, 1}, {}, false).tokens == 0, "other steering: not found");
        SavedConversation back;
        const fs::path taken = sp.entry(m.index).file;
        check(sp.take(m.index, id, {}, back, err) && back.live.ids == std::vector<int32_t>({5, 6, 7}) &&
              back.live.gdn == std::vector<uint8_t>(1 << 20, 9), "taken back byte for byte");
        check(sp.size() == 1 && !fs::exists(taken) && sp.bytes() == sp.entry(0).bytes, "a taken entry leaves the tier");
        // a checkpoint match
        check(sp.put(img({20, 21, 22, 23}, 5, {20, 21}), id, err), "an entry with a checkpoint");
        auto mc = sp.best(std::vector<int32_t>{20, 21, 99}, {}, true);
        check(mc.tokens == 2 && !mc.live, "a prompt that shares only the checkpoint finds it");
        // another model's identity: refused, the entry goes, out unchanged
        SavedConversation keep = img({1}, 1);
        check(!sp.take(mc.index, SessionFileIdentity{11, 23}, {}, keep, err) && keep.live.ids == std::vector<int32_t>({1}), "another identity: refused");
        check(sp.size() == 1, "the refused entry is gone");
        // a cut file: refused by the bounded read
        {
            const fs::path f = sp.entry(0).file;
            fs::resize_file(f, fs::file_size(f) / 2, ec);
            SavedConversation x;
            check(!ec && !sp.take(0, id, {}, x, err) && sp.size() == 0 && !fs::exists(f), "a cut file is refused and removed");
        }
        // larger than the whole tier: refused, nothing written
        ConversationSpill small;
        std::string e2;
        check(small.open(root, 1 << 20, e2) && !small.put(img({1, 2}, 4), id, e2) && !e2.empty(), "an image larger than the tier is refused");
        size_t files = 0;
        for (auto& x : fs::directory_iterator(small.dir())) if (x.path().filename() != ".lock") ++files;
        check(files == 0, "nothing of a refused put is left on the disk");
        small.close();
        // #879: clear() drops every entry and its file, the tier stays open
        check(sp.put(img({30, 31}, 2), id, err) && sp.put(img({40, 41}, 2), id, err) && sp.size() == 2, "two more entries");
        const fs::path c0 = sp.entry(0).file, c1 = sp.entry(1).file;
        check(sp.clear() == 2 && sp.size() == 0 && sp.bytes() == 0 && !fs::exists(c0) && !fs::exists(c1), "clear() drops them and their files");
        check(sp.enabled() && fs::is_directory(sp.dir()) && sp.put(img({50}, 1), id, err) && sp.size() == 1, "the tier stays open after clear()");
        sp.close();
    }
    {   // Stream a prefix and its replacement with room for exactly one full snapshot.
        const SessionFileIdentity id{51, 61};
        const fs::path stream_root = root / "stream";
        SavedConversation meta;
        meta.live.ids = {1, 2, 3};
        meta.cvec = true;
        ConversationCheckpoint checkpoint;
        checkpoint.ids = {1, 2};
        meta.checkpoints.push_back(std::move(checkpoint));
        std::vector<SessionKvSource> sources(1);
        const size_t part_bytes = 1 << 20;
        sources[0].sizes[0] = part_bytes;
        sources[0].sizes[1] = part_bytes;
        size_t bytes_read = 0;
        auto source_read = [&](size_t part, size_t offset, void* dst, size_t n) {
            if (part > 1 || offset > part_bytes || n > part_bytes - offset) return false;
            std::memset(dst, part == 0 ? 0x4a : 0xb5, n);
            bytes_read += n;
            return true;
        };
        sources[0].read = source_read;
        size_t first_bytes = 0, grown_bytes = 0;
        check(session_file_size(meta, sources, first_bytes, err), "stream: size the initial prefix");
        meta.live.ids.push_back(4);
        check(session_file_size(meta, sources, grown_bytes, err) && grown_bytes > first_bytes && bytes_read == 0,
              "stream: size the grown snapshot without reading K/V");
        meta.live.ids.pop_back();
        uint64_t old_serial = 0, new_serial = 0;
        {
            ConversationSpill sp;
            check(sp.open(stream_root, grown_bytes, err, nullptr, &id), "stream: open a tier sized for one snapshot");
            check(sp.put(meta, sources, id, err, &old_serial) && meta.kv.empty() && bytes_read == 2 * part_bytes,
                  "stream: write K/V directly from its source");
            const auto old = sp.find(old_serial);
            if (old) {
                const fs::path old_index = fs::path(old->file).replace_extension(".meta");
                const auto prefix_intact = [&] {
                    return sp.find(old_serial) && fs::exists(old->file) && fs::exists(old_index);
                };
                meta.live.ids.push_back(4);
                size_t calls = 0;
                const size_t first_read = bytes_read;
                sources[0].read = [&](size_t, size_t, void*, size_t) {
                    ++calls;
                    check(prefix_intact(), "stream: the old prefix stays readable during replacement");
                    return false;
                };
                check(!sp.put(meta, sources, id, err, nullptr, UINT64_MAX / 2) && calls == 0 && prefix_intact(),
                      "stream: preflight honors the free-space floor");
                check(!sp.put(meta, sources, id, err) && calls == 1 && prefix_intact() &&
                      sp.budget().reserved == 0 && sp.bytes() == first_bytes,
                      "stream: a failed source returns its reservation and preserves the prefix");
                sources[0].read = [](size_t, size_t, void*, size_t) -> bool { throw std::runtime_error("test source"); };
                check(!sp.put(meta, sources, id, err) && err.find("test source") != std::string::npos &&
                      prefix_intact() && sp.budget().reserved == 0,
                      "stream: a throwing source returns its reservation and preserves the prefix");

                const fs::path blocked_index = sp.dir() / ("conv-" + std::to_string(old_serial + 3) + ".meta");
                fs::create_directory(blocked_index);
                sources[0].read = source_read;
                check(!sp.put(meta, sources, id, err) && err.find("index") != std::string::npos &&
                      prefix_intact() && sp.budget().reserved == 0,
                      "stream: an index publish failure preserves the prefix");
                fs::remove(blocked_index, ec);
                check(std::distance(fs::directory_iterator(sp.dir()), fs::directory_iterator()) == 3,
                      "stream: failures leave only the original file, index and lock");
                check(sp.put(meta, sources, id, err, &new_serial) && new_serial != old_serial &&
                      !prefix_intact() && sp.size() == 1 && sp.bytes() == grown_bytes &&
                      bytes_read - first_read == 4 * part_bytes && !sp.budget().over(),
                      "stream: the new snapshot replaces the old prefix and fits its exact cap");
            }
        }
        ConversationSpill reopened;
        size_t adopted = 0;
        check(reopened.open(stream_root, grown_bytes, err, nullptr, &id, &adopted) && adopted == 1 &&
              reopened.best(std::vector<int32_t>{1, 2, 3, 4, 5}, {}, true).serial == new_serial,
              "stream: a restart adopts the new matching index");
        SavedConversation back;
        SessionReadLimits limits;
        limits.file_backed_kv = true;
        const auto part_matches = [&](const ConversationBuffer& part, uint8_t value) {
            return part.file_backed() && part.size() == part_bytes &&
                   part.visit(0, part.size(), [value](const uint8_t* data, size_t n, size_t) {
                       return std::all_of(data, data + n, [value](uint8_t byte) { return byte == value; });
                   });
        };
        check(reopened.take_serial(new_serial, id, limits, back, err) && back.live.ids == meta.live.ids &&
              back.checkpoints.size() == 1 && back.checkpoints[0].ids == std::vector<int32_t>({1, 2}) &&
              back.kv.size() == 1 && part_matches(back.kv[0].k, 0x4a) && part_matches(back.kv[0].v, 0xb5),
              "stream: the bounded file reader restores bytes from the streamed snapshot");
    }

#if defined(__linux__)
    {   // An incremental writer preserves an older manifest until its replacement is durable.
        const auto proot = root / "incremental";
        const SessionFileIdentity id{0xaf, 3};
        std::string err;
        SavedConversation image;
        image.live.ids = {1, 2};
        image.live.gdn.assign(128, 6);
        std::vector<SessionKvSource> sources(1);
        auto& source = sources.front();
        source.cells = 8;
        source.heads = 1;
        source.head_dim = 64;
        source.sizes[1] = 8192;
        source.stable_sizes[1] = 4096;
        size_t read_bytes = 0, lowest_read = SIZE_MAX;
        int version = 1;
        source.read = [&](size_t p, size_t at, void* out, size_t n) {
            if (p != 1) return false;
            read_bytes += n;
            lowest_read = std::min(lowest_read, at);
            auto* data = static_cast<uint8_t*>(out);
            for (size_t k = 0; k < n; ++k) data[k] = (at + k < 4096 ? 7 : version * 11);
            return true;
        };
        SessionReadLimits limits;
        limits.file_backed_kv = true;
        auto data_match = [&](ConversationSpill& spill, uint64_t serial, const std::vector<int32_t>& ids, uint8_t tail) {
            SavedConversation got;
            std::vector<uint8_t> data(8192);
            return spill.take_serial(serial, id, limits, got, err) && got.live.ids == ids &&
                   got.kv.size() == 1 && got.kv[0].v.read(data.data(), 0, data.size()) &&
                   std::all_of(data.begin(), data.begin() + 4096, [](uint8_t v) { return v == 7; }) &&
                   std::all_of(data.begin() + 4096, data.end(), [&](uint8_t v) { return v == tail; });
        };
        uint64_t first = 0, latest = 0, legacy = 0;
        fs::path kv;
        {
            ConversationSpill spill;
            check(spill.open(proot, 1 << 20, err, nullptr, &id), "incremental: open");
            SavedConversation old;
            old.live.ids = {99};
            check(spill.put(old, std::vector<SessionKvSource>{}, id, err, &legacy), "incremental: ordinary v1 coexists");
            check(spill.put_stream(image, sources, id, 10, err, &first) && read_bytes == 8192 &&
                  data_match(spill, first, {1, 2}, 11), "incremental: first write stores stable range and mutable tail");
            if (first) {
                kv = spill.dir() / ("conv-" + std::to_string(first) + ".kv");
                const auto blocked = spill.dir() / ("conv-" + std::to_string(first + 1) + ".meta");
                fs::create_directory(blocked, ec);
                image.live.ids.push_back(3);
                source.stable_sizes[1] = 6144;
                version = 2;
                read_bytes = 0;
                lowest_read = SIZE_MAX;
                check(!spill.put_stream(image, sources, id, 10, err) && err.find("index") != std::string::npos &&
                      spill.budget().reserved == 0 && read_bytes == 4096 && lowest_read == 4096 &&
                      data_match(spill, first, {1, 2}, 11), "incremental: failed index preserves old ranges");
                fs::remove(blocked, ec);
                read_bytes = 0;
                lowest_read = SIZE_MAX;
                check(spill.put_stream(image, sources, id, 10, err, &latest) && read_bytes == 4096 && lowest_read == 4096 &&
                      fs::exists(kv) && !spill.find(first) && data_match(spill, latest, {1, 2, 3}, 22),
                      "incremental: retry appends the new stable bytes and writes the current tail");
                touch(spill.dir() / "conv-999.kv");
            }
        }
        {
            ConversationSpill spill;
            size_t adopted = 0;
            check(spill.open(proot, 1 << 20, err, nullptr, &id, &adopted) && adopted == 2 &&
                  !fs::exists(spill.dir() / "conv-999.kv") && data_match(spill, latest, {1, 2, 3}, 22),
                  "incremental: restart restores the published ranges and removes orphan sidecars");
            SavedConversation old;
            check(spill.take_serial(legacy, id, {}, old, err) && old.live.ids == std::vector<int32_t>{99},
                  "incremental: restart reads the old v1 format");
            read_bytes = 0;
            lowest_read = SIZE_MAX;
            version = 3;
            source.stable_sizes[1] = 4096;
            image.live.ids.push_back(4);
            uint64_t next = 0;
            check(spill.put_stream(image, sources, id, 10, err, &next) && read_bytes == 8192 && lowest_read == 0 &&
                  !fs::exists(kv) && data_match(spill, next, {1, 2, 3, 4}, 33),
                  "incremental: restart always starts a fresh sidecar, even for the same generation");
            const auto next_kv = spill.dir() / ("conv-" + std::to_string(next) + ".kv");
            check(spill.clear() == 2 && spill.bytes() == 0 && !fs::exists(next_kv), "incremental: clear drops sidecar and quota");
        }
    }
    {
        const auto proot = root / "fork";
        const SessionFileIdentity id{0xb0, 3};
        ConversationSpill spill;
        SavedConversation image;
        image.live.gdn.assign(128, 6);
        image.live.ids = {1, 2};
        std::string err;
        uint64_t origin = 0, other_thread = 0, revised = 0;
        std::vector<uint64_t> tips;
        std::vector<SessionKvSource> sources(1);
        auto& source = sources.front();
        source.cells = 8;
        source.heads = 1;
        source.head_dim = 64;
        size_t lowest = SIZE_MAX, read = 0;
        uint8_t branch = 20;
        bool fail_tail = false;
        source.read = [&](size_t part, size_t at, void* dst, size_t n) {
            lowest = std::min(lowest, at);
            read += n;
            if (fail_tail && at >= 8192) return false;
            auto* data = static_cast<uint8_t*>(dst);
            for (size_t i = 0; i < n; ++i)
                data[i] = (at + i < 4096 ? 7 : branch) + (uint8_t) part;
            return true;
        };
        auto data_matches = [&](uint64_t serial, uint8_t expected, const std::vector<int32_t>& tokens) {
            SavedConversation got;
            SessionReadLimits limits;
            limits.file_backed_kv = true;
            if (!spill.take_serial(serial, id, limits, got, err) || got.live.ids != tokens || got.kv.size() != 1)
                return false;
            std::vector<uint8_t> data(12288);
            for (size_t part = 0; part < 2; ++part) {
                const auto& bytes = part ? got.kv[0].v : got.kv[0].k;
                if (!bytes.read(data.data(), 0, data.size()) ||
                    !std::all_of(data.begin(), data.begin() + 4096, [&](uint8_t v) { return v == 7 + part; }) ||
                    !std::all_of(data.begin() + 4096, data.end(), [&](uint8_t v) { return v == expected + part; }))
                    return false;
            }
            return true;
        };
        auto count = [&](const std::string& ext) {
            size_t n = 0;
            for (const auto& p : fs::directory_iterator(spill.dir())) n += p.path().extension() == ext;
            return n;
        };
        auto charged = [&] {
            uint64_t total = 0;
            for (const auto& p : fs::directory_iterator(spill.dir())) {
                if (p.path().extension() == ".session") total += p.file_size();
                if (p.path().extension() == ".kv") {
                    struct stat st;
                    if (::lstat(p.path().c_str(), &st) == 0) total += (uint64_t) st.st_blocks * 512;
                }
            }
            return total;
        };
        check(spill.open(proot, 1 << 22, err, nullptr, &id), "fork: open");
        source.sizes = {12288, 12288};
        source.stable_sizes = {8192, 8192};
        check(spill.put_stream(image, sources, id, 1, err, &origin, 0, {0, false, true}, true) &&
              data_matches(origin, 20, {1, 2}), "fork: first durable tip restores K and V");
        const auto common = spill.dir() / ("conv-" + std::to_string(origin) + ".kv");
        const auto origin_file = spill.dir() / ("conv-" + std::to_string(origin) + ".session");
        auto origin_index = fs::path(origin_file).replace_extension(".meta");
        fs::copy_file(origin_file, root / "fork-original.session", ec);
        fs::copy_file(origin_index, root / "fork-original.meta", ec);

        for (int i = 0; i < 6; ++i) {
            const SpillForkParent parent{origin, i != 0, true};
            const uint64_t generation = 2 + i;
            branch = (uint8_t) (30 + i);
            image.live.ids = {1, 100 + i};
            source.shared_sizes = {4096, 4096};
            source.sizes = source.stable_sizes = {6144, 6144};
            lowest = SIZE_MAX;
            read = 0;
            const auto sessions = count(".session"), manifests = count(".meta"), backings = count(".kv");
            check(spill.record_kv(sources, id, generation, err, 0, parent) && lowest == 4096 && read == 4096 &&
                  count(".session") == sessions && count(".meta") == manifests &&
                  count(".kv") == backings + 1 && spill.bytes() == charged(),
                  "fork: staging clips the parent's prefix and writes only sealed suffix");
            source.sizes = source.stable_sizes = {8192, 8192};
            lowest = SIZE_MAX;
            read = 0;
            check(spill.record_kv(sources, id, generation, err, 0, parent) && lowest == 6144 && read == 4096 &&
                  count(".kv") == backings + 1 && count(".meta") == manifests,
                  "fork: staging appends to one backing per stream");
            source.sizes = {12288, 12288};
            if (i == 1) {
                fail_tail = true;
                check(!spill.put_stream(image, sources, id, generation, err, nullptr, 0, parent, true) &&
                      spill.find(origin) && count(".session") == sessions && count(".meta") == manifests &&
                      spill.budget().reserved == 0 && spill.bytes() == charged(),
                      "fork: failed final keeps prior tips and the sealed stage available for retry");
                fail_tail = false;
            }
            uint64_t serial = 0;
            lowest = SIZE_MAX;
            read = 0;
            check(spill.put_stream(image, sources, id, generation, err, &serial, 0, parent, true) &&
                  lowest == 8192 && read == 8192 && spill.bytes() == charged() &&
                  data_matches(serial, branch, image.live.ids),
                  "fork: final publishes staged K/V and writes the mutable tail");
            if (i == 0) other_thread = serial;
            else tips.push_back(serial);
            if (i < 5) check(spill.find(origin).has_value(), "fork: origin kept until the fifth sibling is durable");
        }
        check(!spill.find(origin) && spill.find(other_thread) && spill.size() == 6 && fs::exists(common),
              "fork: family limit keeps five durable tips and preserves backing for a separate family");

        // Replace the fifth sibling with its exact continuation, keeping the other four tips.
        source.shared_sizes = {8192, 8192};
        image.live.ids.push_back(200);
        check(spill.put_stream(image, sources, id, 20, err, &revised, 0, {tips.back(), true, true}, true) &&
              !spill.find(tips.back()) && spill.size() == 6 && fs::exists(common),
              "fork: exact continuation replaces its previous durable revision");
        touch(spill.dir() / "conv-999.kv");
        spill.close();
        // Recover the crash window after publishing a final tip but before unlinking its victim.
        fs::copy_file(root / "fork-original.session", origin_file, ec);
        fs::copy_file(root / "fork-original.meta", origin_index, ec);
        size_t adopted = 0;
        check(spill.open(proot, 1 << 22, err, nullptr, &id, &adopted) && adopted == 6 &&
              !fs::exists(spill.dir() / "conv-999.kv") && !spill.find(origin) && spill.bytes() == charged() &&
              data_matches(other_thread, 30, {1, 100}) && data_matches(revised, 35, {1, 105, 200}),
              "fork: restart adopts ordered extents, preserves family tips and removes orphan backings");
        const SpillForkParent staged_parent{revised, true, true};
        source.sizes = source.stable_sizes;
        read = 0;
        check(spill.record_kv(sources, id, 21, err, 0, staged_parent) && read == 0 && spill.drop_serial(revised),
              "fork: a pure-reference stage pins its parent's backing after index removal");
        uint64_t pinned = 0;
        source.sizes = {12288, 12288};
        image.live.ids.push_back(201);
        check(spill.put_stream(image, sources, id, 21, err, &pinned, 0, staged_parent, true) &&
              data_matches(pinned, 35, {1, 105, 200, 201}) && spill.bytes() == charged(),
              "fork: staged prefix publishes after its parent index is gone");
        check(spill.clear() == 6 && !fs::exists(common) && count(".kv") == 0 && spill.bytes() == 0,
              "fork: releasing the last references reclaims all backing files");
    }
#endif

    {   // the cost rule, with l620's measured speeds (a 236 MB image written in 120 ms, read back in 220 ms; 5 prompt tokens per ms)
        SpillCost c;
        check(c.reread_tokens_per_ms == 2.0 && c.round_trip_ms(2000000) == 4.0, "the defaults: 2 tokens per ms, 1 GB/s each way");
        for (int i = 0; i < 40; ++i) {
            c.saw_prompt(8000, 1600.0);
            c.saw_write(236000000, 120.0);
            c.saw_read(236000000, 220.0);
        }
        check(c.reread_tokens_per_ms > 4.99 && c.reread_tokens_per_ms < 5.01, "the prompt speed converges to the measured one");
        check(c.round_trip_ms(236000000) > 339.0 && c.round_trip_ms(236000000) < 341.0, "the round trip converges to 120 + 220 ms");
        check(!c.worth(51, 236000000), "a 51-token conversation is not worth the disk (re-read about 10 ms of tokens)");
        check(!c.worth(2000, 264000000), "a 2K one is not either here (400 ms against about 1.25 x 380 ms)");
        check(c.worth(8000, 350000000), "an 8K one is (1600 ms against about 1.25 x 504 ms)");
        const SpillCost before = c;
        c.saw_prompt(100, 1.0);       // fewer than kMinTokens: a request's fixed costs, not the prompt speed
        c.saw_prompt(4000, 0.0);      // no time: ignored
        c.saw_write(0, 5.0);          // nothing written: ignored
        c.saw_read(1000, -1.0);       // a clock that went back: ignored
        check(c.reread_tokens_per_ms == before.reread_tokens_per_ms && c.write_bytes_per_ms == before.write_bytes_per_ms &&
              c.read_bytes_per_ms == before.read_bytes_per_ms, "samples that say nothing about the speeds are ignored");
        SpillCost slow;   // a card that reads prompts at 1 token per ms: the same 2K conversation is worth spilling
        for (int i = 0; i < 40; ++i) { slow.saw_prompt(2000, 2000.0); slow.saw_write(264000000, 130.0); slow.saw_read(264000000, 250.0); }
        check(slow.worth(2000, 264000000), "on a slower card a 2K conversation is worth the disk");
        check(!c.worth(0, 1) && !slow.worth(0, 1), "an empty conversation never is");
    }
    {   // 2c: the background writer
        using namespace std::chrono_literals;
        struct Gate {   // holds the writer inside a write until opened
            std::mutex mu; std::condition_variable cv; bool open = false; int entered = 0;
            void enter() { std::unique_lock<std::mutex> lk(mu); ++entered; cv.notify_all(); cv.wait(lk, [&] { return open; }); }
            void release() { { std::lock_guard<std::mutex> lk(mu); open = true; } cv.notify_all(); }
            void wait_entered(int n) { std::unique_lock<std::mutex> lk(mu); cv.wait_for(lk, 5s, [&] { return entered >= n; }); }
        };
        Gate gate;
        std::vector<int> order;
        std::mutex order_mu;
        {
            BackgroundWriter<int> w([&](const int& v) -> uint64_t {
                gate.enter();
                std::lock_guard<std::mutex> lk(order_mu);
                order.push_back(v);
                return v == 3 ? 0 : (uint64_t) v * 10;   // item 3: a failed write
            });
            w.push(1);
            gate.wait_entered(1);
            w.push(2);   // one waits behind the one in flight
            std::atomic<bool> third_in{false};
            std::thread t([&] { w.push(3); third_in = true; });
            std::this_thread::sleep_for(150ms);
            check(!third_in.load(), "a third push waits while one is in flight and one is queued");
            int held = 0;
            w.for_each_held([&](const int&) { ++held; });
            check(held == 2 && !w.idle(), "the queued one and the one in flight are held");
            gate.release();
            t.join();
            w.wait_idle();
            check(third_in.load() && w.idle(), "the queue drains");
            auto done = w.take_done();
            check(done.size() == 3 && done[0].item == 1 && done[0].serial == 10 && done[1].item == 2 && done[1].serial == 20 &&
                  done[2].item == 3 && done[2].serial == 0, "written in order, each handed back with its serial (0: failed)");
            check(order == std::vector<int>({1, 2, 3}) && w.take_done().empty(), "handed back once");
        }
        Gate g2;
        std::vector<int> written;
        {
            BackgroundWriter<int> w([&](const int& v) -> uint64_t { g2.enter(); written.push_back(v); return 1; });
            w.push(7);
            g2.wait_entered(1);
            w.push(8);
            auto queued = w.take_queued();
            check(queued.size() == 1 && queued[0] == 8, "take_queued gives the queued one back unwritten");
            w.push(9);   // and the writer takes more after it
            g2.release();
        }   // the destructor: 7 finishes, 9 is not written (queued at the end)
        check(written == std::vector<int>({7}) || written == std::vector<int>({7, 9}),
              "the destructor finishes the write in flight and does not hang");
        // a SavedConversation through the real SSD tier, while the serve thread matches and takes by serial
        auto img = [](std::vector<int32_t> ids, uint8_t fill) {
            SavedConversation s;
            s.live.ids = ids;
            s.live.gdn.assign(1 << 18, fill);
            s.cvec = true;
            return s;
        };
        const SessionFileIdentity id{31, 41};
        ConversationSpill sp;
        std::string err;
        check(sp.open(root, uint64_t(64) << 20, err), "a tier for the writer");
        {
            BackgroundWriter<SavedConversation> w([&](const SavedConversation& s) -> uint64_t {
                uint64_t serial = 0;
                std::string e;
                return sp.put(s, id, e, &serial) ? serial : 0;
            });
            for (int k = 0; k < 6; ++k) w.push(img({k, k + 1, k + 2}, (uint8_t) k));
            for (int k = 0; k < 200; ++k) {   // the serve thread matching while the writer puts
                const auto m = sp.best(std::vector<int32_t>{2, 3, 4, 9}, {}, true);
                if (m.tokens > 0) (void) sp.find(m.serial);   // (may be gone or not yet listed: it must only not crash or race)
            }
            w.wait_idle();
            auto done = w.take_done();
            check(done.size() == 6 && sp.size() == 6, "six written, six listed");
            const auto m = sp.best(std::vector<int32_t>{2, 3, 4, 9}, {}, true);
            check(m.tokens == 3, "the entry a prompt continues is found");
            const auto e = sp.find(m.serial);
            check(e && e->live.ids == std::vector<int32_t>({2, 3, 4}), "found by its serial");
            SavedConversation back;
            check(sp.take_serial(m.serial, id, {}, back, err) && back.live.gdn == std::vector<uint8_t>(1 << 18, 2) &&
                  !sp.find(m.serial) && sp.size() == 5, "taken by its serial, byte for byte; it leaves the list");
            check(!sp.take_serial(m.serial, id, {}, back, err) && !sp.drop_serial(m.serial), "a gone serial: nothing");
            check(sp.drop_serial(done[0].serial) && sp.size() == 4, "dropped by its serial");
            // a written image still in RAM: the prefix it gives, by the RAM cache's rule
            const auto p = conversation_image_prefix(done[5].item, std::vector<int32_t>{5, 6, 7, 1}, {}, true);
            check(p.first == 3 && p.second, "a held image's live prefix");
            check(conversation_image_prefix(done[5].item, std::vector<int32_t>{5, 6, 7}, {}, false).first == 0, "other steering: none");
        }
        sp.close();
    }
    fs::remove_all(root, ec);
    std::printf("conversation_spill_test: %d checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
