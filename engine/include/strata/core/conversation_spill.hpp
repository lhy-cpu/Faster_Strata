#pragma once
// include/strata/core/conversation_spill.hpp - the SSD tier of the conversation cache (phase P2 of the admission design,
// RESULTS-ENG-1116.md): where a parked conversation is written when RAM refuses it, and how much may go there.
//
// Ownership: every engine process writes into a folder of its own, `<root>/<pid>-<16 hex nonce>`, and holds a lock on
// `<that folder>/.lock` for its whole life (POSIX flock on an open file; Windows: the file opened with no sharing).  At start a
// process removes the folders under `<root>` whose lock nobody holds - and nothing else: only folders named exactly that way,
// never a link, never a file of the root, never another process's live folder.  Two engines on one data folder therefore
// never delete or overwrite each other's files (#6034 wiped every .conv file of a shared folder at start), and a crashed
// engine's files go at the next start.  The files themselves are session files (conversation_file.hpp: a temporary name,
// then a rename; bounded reads), so an entry exists only once it is complete.
//
// Budget: min(32 GiB, 25% of the free space), never below the free-space floor. A streamed replacement can reuse
// the tier budget of a prefix it supersedes. The filesystem must still have room for the full new file.

#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_file.hpp"
#if defined(__linux__)
#include "strata/core/conversation_spill_kv.hpp"
#include <sys/stat.h>
#include <unordered_set>
#include <unordered_map>
#endif

#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <cstring>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <cstdio>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <io.h>
#include <process.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/resource.h>
#include <sys/syscall.h>
#endif
#endif

namespace strata::core {

/// The SSD tier's size: min(32 GiB, 25% of `free_bytes`), and never more than what keeps `floor_bytes` free.
inline uint64_t spill_default_budget(uint64_t free_bytes, uint64_t floor_bytes) {
    if (free_bytes <= floor_bytes) return 0;
    uint64_t b = free_bytes / 4;
    if (b > (uint64_t(32) << 30)) b = uint64_t(32) << 30;
    if (b > free_bytes - floor_bytes) b = free_bytes - floor_bytes;
    return b;
}

/// What the tier holds and has promised: `used` (written entries) + `reserved` (writes in flight) never pass `cap`.
struct SpillBudget {
    uint64_t cap = 0, used = 0, reserved = 0;
    bool reserve(uint64_t n) {
        if (n > cap || used + reserved > cap - n) return false;
        reserved += n;
        return true;
    }
    /// A write ended: its reservation goes; `written` bytes stay (0 when it failed).  A file larger than its reservation is
    /// the caller's to remove when used would pass the cap (fits_after).
    void finish(uint64_t reserved_n, uint64_t written) {
        reserved -= reserved_n < reserved ? reserved_n : reserved;
        used += written;
    }
    bool over() const { return used + reserved > cap; }
    void drop(uint64_t n) { used -= n < used ? n : used; }
};

namespace spill_detail {
inline bool is_namespace_name(const std::string& n) {
    const size_t dash = n.find('-');
    if (dash == std::string::npos || dash == 0 || n.size() != dash + 17) return false;
    for (size_t i = 0; i < dash; ++i) if (n[i] < '0' || n[i] > '9') return false;
    for (size_t i = dash + 1; i < n.size(); ++i)
        if (!((n[i] >= '0' && n[i] <= '9') || (n[i] >= 'a' && n[i] <= 'f'))) return false;
    return true;
}
/// `fp-<16 hex>`: the stable folder of one model fingerprint (--conversation-spill-persist)
inline std::string persist_name(uint64_t fingerprint) {
    char b[32];
    std::snprintf(b, sizeof b, "fp-%016llx", (unsigned long long) fingerprint);
    return b;
}
inline bool is_persist_name(const std::string& n) {
    if (n.size() != 19 || n.compare(0, 3, "fp-") != 0) return false;
    for (size_t i = 3; i < n.size(); ++i)
        if (!((n[i] >= '0' && n[i] <= '9') || (n[i] >= 'a' && n[i] <= 'f'))) return false;
    return true;
}
#if defined(_WIN32)
using LockHandle = HANDLE;
inline LockHandle no_lock() { return INVALID_HANDLE_VALUE; }
inline LockHandle try_lock(const std::filesystem::path& p) {
    return CreateFileW(p.wstring().c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
}
inline void unlock(LockHandle h) { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); }
inline unsigned long own_pid() { return (unsigned long) _getpid(); }
#else
using LockHandle = int;
inline LockHandle no_lock() { return -1; }
inline LockHandle try_lock(const std::filesystem::path& p) {
    const int fd = ::open(p.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return -1;
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0) { ::close(fd); return -1; }
    return fd;
}
inline void unlock(LockHandle fd) { if (fd >= 0) ::close(fd); }
inline unsigned long own_pid() { return (unsigned long) ::getpid(); }
#endif
/// The calling thread gives way (the SSD tier's background writer, P2 step 2c): on Linux nice +10 and the lowest best-effort I/O
/// level (not the idle class, which a steady stream of expert reads could starve - and a starved writer would hold the serve loop
/// at its next push); on Windows a below-normal thread priority; elsewhere nothing.  Best effort: a refusal changes nothing.
inline void lower_thread_priority() {
#if defined(_WIN32)
    (void) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#elif defined(__linux__)
    const long tid = ::syscall(SYS_gettid);
    (void) ::setpriority(PRIO_PROCESS, (id_t) tid, 10);
    constexpr int kWhoProcess = 1, kClassBestEffort = 2, kLowest = 7, kClassShift = 13;
    (void) ::syscall(SYS_ioprio_set, kWhoProcess, (int) tid, (kClassBestEffort << kClassShift) | kLowest);
#endif
}
}  // namespace spill_detail

/// Whether a conversation is worth writing to the SSD tier: reading it back (and writing it first) must cost less than reading its
/// prompt again.  A parked image has a fixed-size running state (about 236 MB on Qwen3.8-Flash-Next) whatever its length, so a short
/// conversation is cheaper to re-read than to round-trip through the disk, and a long one is not (l620, RTX PRO 5000: a 51-token
/// conversation re-read in about 220 ms against 120 ms written + 220 ms read back; an 8K one 1.6 s against about 0.5 s).  The speeds
/// are this engine's own, measured as it runs (moving averages; defaults until the first measurement: 2 tokens per ms - a mid-range
/// card's prompt speed - and 1 GB/s each way).  The prompt speed is learned only from passes of at least kMinTokens fresh tokens, so
/// a request's fixed costs do not make re-reading look slow.
struct SpillCost {
    static constexpr int64_t kMinTokens = 512;
    static constexpr double kAlpha = 0.3, kMargin = 1.25;
    double reread_tokens_per_ms = 2.0;
    double write_bytes_per_ms = 1.0e6, read_bytes_per_ms = 1.0e6;
    static void blend(double& avg, double sample) {
        if (sample > 0.0 && sample < 1e300) avg = avg * (1.0 - kAlpha) + sample * kAlpha;
    }
    void saw_prompt(int64_t tokens, double ms) { if (tokens >= kMinTokens && ms > 0.0) blend(reread_tokens_per_ms, (double) tokens / ms); }
    void saw_write(uint64_t bytes, double ms) { if (bytes > 0 && ms > 0.0) blend(write_bytes_per_ms, (double) bytes / ms); }
    void saw_read(uint64_t bytes, double ms) { if (bytes > 0 && ms > 0.0) blend(read_bytes_per_ms, (double) bytes / ms); }
    double reread_ms(int64_t tokens) const { return tokens > 0 ? (double) tokens / reread_tokens_per_ms : 0.0; }
    double round_trip_ms(uint64_t bytes) const { return (double) bytes / write_bytes_per_ms + (double) bytes / read_bytes_per_ms; }
    bool worth(int64_t tokens, uint64_t bytes) const { return reread_ms(tokens) > kMargin * round_trip_ms(bytes); }
};

/// This process's spill folder.  open() makes `<root>`, cleans the dead folders and takes its own; the destructor gives the
/// lock back and removes its own folder (an orderly end; after a crash the next start's clean_dead does it).
class SpillNamespace {
public:
    SpillNamespace() = default;
    SpillNamespace(const SpillNamespace&) = delete;
    SpillNamespace& operator=(const SpillNamespace&) = delete;
    ~SpillNamespace() { close(); }

    /// `persist_fp`: the model fingerprint whose stable folder `<root>/fp-<hex>` is taken instead of a per-process one (it and its
    /// files outlive the process).  The folders of other fingerprints nobody holds are removed; when the stable folder is held by a
    /// live engine, this one falls back to its own per-process folder (persistent() false).
    bool open(const std::filesystem::path& root, std::string& error, size_t* cleaned = nullptr,
              const uint64_t* persist_fp = nullptr) {
        close();
        std::error_code ec;
        std::filesystem::create_directories(root, ec);
        if (ec || !std::filesystem::is_directory(root, ec) || std::filesystem::is_symlink(root, ec)) {
            error = "spill folder " + root.string() + " cannot be used" + (ec ? ": " + ec.message() : std::string());
            return false;
        }
        const std::string keep = persist_fp ? spill_detail::persist_name(*persist_fp) : std::string();
        const size_t n = clean_dead(root, persist_fp != nullptr, keep);
        if (cleaned) *cleaned = n;
        if (persist_fp) {
            const std::filesystem::path pdir = root / keep;
            std::error_code e3;
            if (!std::filesystem::is_symlink(pdir, e3) && (std::filesystem::is_directory(pdir, e3) || std::filesystem::create_directory(pdir, e3))) {
                const spill_detail::LockHandle h = spill_detail::try_lock(pdir / ".lock");
                if (h != spill_detail::no_lock()) {
                    lock_ = h;
                    root_ = root;
                    dir_ = pdir;
                    persistent_ = true;
                    return true;
                }
            }
        }
        std::random_device rd;
        char name[64];
        std::snprintf(name, sizeof name, "%lu-%08x%08x", spill_detail::own_pid(), (unsigned) rd(), (unsigned) rd());
        const std::filesystem::path dir = root / name;
        if (!std::filesystem::create_directory(dir, ec) || ec) {
            error = "spill folder " + dir.string() + " cannot be made" + (ec ? ": " + ec.message() : std::string());
            return false;
        }
        lock_ = spill_detail::try_lock(dir / ".lock");
        if (lock_ == spill_detail::no_lock()) {
            std::filesystem::remove_all(dir, ec);
            error = "spill folder " + dir.string() + ": its lock cannot be taken";
            return false;
        }
        root_ = root;
        dir_ = dir;
        return true;
    }
    void close() {
        if (dir_.empty()) return;
        spill_detail::unlock(lock_);
        lock_ = spill_detail::no_lock();
        if (!persistent_) {
            std::error_code ec;
            std::filesystem::remove_all(dir_, ec);
        }
        persistent_ = false;
        dir_.clear();
    }
    bool persistent() const { return persistent_; }
    bool is_open() const { return !dir_.empty(); }
    const std::filesystem::path& dir() const { return dir_; }
    /// the file of parked conversation `serial` (a session file; written to a temporary name first by session_file_write)
    std::filesystem::path file_for(uint64_t serial) const {
        return dir_ / ("conv-" + std::to_string(serial) + ".session");
    }

    /// Removes the folders under `root` that are named like a namespace, are real folders (not links) and whose lock can be
    /// taken - no process holds them.  Returns how many went.  Everything else under `root` is left alone.
    /// With `persist`, the unheld `fp-<hex>` folders other than `keep` go too (another model's spilled conversations).
    static size_t clean_dead(const std::filesystem::path& root, bool persist = false, const std::string& keep = {}) {
        size_t n = 0;
        std::error_code ec;
        for (std::filesystem::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
            const std::filesystem::path p = it->path();
            std::error_code e2;
            if (it->is_symlink(e2) || !it->is_directory(e2) || !(spill_detail::is_namespace_name(p.filename().string()) ||
                (persist && spill_detail::is_persist_name(p.filename().string()) && p.filename().string() != keep))) continue;
            const spill_detail::LockHandle h = spill_detail::try_lock(p / ".lock");
            if (h == spill_detail::no_lock()) continue;   // a live engine holds it (or it cannot be checked): kept
            spill_detail::unlock(h);
            std::filesystem::remove_all(p, e2);
            if (!e2) ++n;
        }
        return n;
    }

private:
    std::filesystem::path root_, dir_;
    spill_detail::LockHandle lock_ = spill_detail::no_lock();
    bool persistent_ = false;
};

struct SpillForkParent {
    uint64_t serial = 0;           // Snapshot whose K/V actually supplied the restored prefix.
    bool same_family = false;      // The request belongs to that snapshot's retention family.
    bool managed = false;
};

/// The SSD tier's entries: parked conversations written as session files into this process's namespace, oldest first.
/// What stays in RAM per entry is only what matching needs: the token ids and picture keys of its live state and of each
/// checkpoint (no running state, no K/V).  put() deletes the oldest entries when the budget needs the room, and never
/// leaves a partial file behind; take() reads an entry back under the caller's read limits and removes it either way (a
/// file that does not read back is not tried again).
/// Thread-safe (P2 step 2c: a background writer puts while the serve loop matches and takes): the entry list and the budget are
/// under one lock, a file is written and read outside it, and an entry is reached by its serial (an index can shift when the
/// writer drops the oldest).  An entry is listed only once its file is complete.
class ConversationSpill {
#if defined(__linux__)
    static constexpr uint64_t kKvStride = uint64_t(8) << 30;
    struct KvGroup {
        uint64_t serial = 0, bytes = 0;
        std::filesystem::path file;
        bool physical = false;
    };
#endif
public:
    struct Entry {
        uint64_t serial = 0;
        std::filesystem::path file;
        uint64_t bytes = 0;
#if defined(__linux__)
        std::shared_ptr<KvGroup> kv_group;
        SpillKvParts kv_parts;
        SpillKvExtents kv_extents;
        std::vector<std::shared_ptr<KvGroup>> kv_backings;
        uint64_t fork_family = 0;
        bool fork_final = false;
        uint64_t kv_generation = 0;
        uint64_t kv_stride = 0;
#endif
        bool cvec = false;
#ifdef STRATA_WITH_LOOP
        uint64_t loop_key = 0;
#endif
        uint64_t used = 0;                               // last use (written, matched-and-read): the least recently used goes first
        ConversationCheckpoint live;                     // ids and images only
        std::vector<ConversationCheckpoint> checkpoints;   // ids and images only
    };

    /// `persist`: the tier lives in the stable folder of persist->model and keeps its entries across restarts: those of the files
    /// whose identity is `*persist` (model and config) are adopted (`*adopted` counts them, oldest use first), any other file of
    /// that folder is deleted.  The folders of other fingerprints go.  Reads leave the entries in place; a per-process folder
    /// (persist null, or the stable one held by another engine) behaves as before.
    bool open(const std::filesystem::path& root, uint64_t cap, std::string& error, size_t* cleaned = nullptr,
              const SessionFileIdentity* persist = nullptr, size_t* adopted = nullptr) {
        std::lock_guard<std::mutex> writer(write_mu_);
        std::lock_guard<std::mutex> lk(mu_);
#if defined(__linux__)
        kv_writer_.reset();
        discard_stage_locked();
        fork_write_ = {};
#endif
        entries_.clear();
        budget_ = SpillBudget{cap, 0, 0};
        tick_ = 0;
        next_serial_ = 1;
        if (adopted) *adopted = 0;
        const bool ok = ns_.open(root, error, cleaned, persist ? &persist->model : nullptr);
        if (ok && ns_.persistent()) {
            const size_t n = adopt_locked(*persist);
            if (adopted) *adopted = n;
        }
        return ok;
    }
    bool persistent() const { std::lock_guard<std::mutex> lk(mu_); return ns_.persistent(); }
    bool enabled() const { std::lock_guard<std::mutex> lk(mu_); return enabled_locked(); }
    size_t size() const { std::lock_guard<std::mutex> lk(mu_); return entries_.size(); }
    uint64_t bytes() const { std::lock_guard<std::mutex> lk(mu_); return budget_.used; }
    SpillBudget budget() const { std::lock_guard<std::mutex> lk(mu_); return budget_; }
    Entry entry(size_t i) const { std::lock_guard<std::mutex> lk(mu_); return entries_.at(i); }
    /// the entry `serial` (a copy), if it is still listed
    std::optional<Entry> find(uint64_t serial) const {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t i = index_locked(serial);
        return i == SIZE_MAX ? std::nullopt : std::optional<Entry>(entries_[i]);
    }
    std::filesystem::path dir() const { std::lock_guard<std::mutex> lk(mu_); return ns_.dir(); }

    /// Writes `image` as an entry (its serial in `*serial_out`).  False (with `error`) when the tier is off, the image is larger
    /// than the whole tier, or the write failed; nothing of this call is then left on the disk.  The file is written outside the
    /// lock, under a budget reserved for it.
    bool put(const SavedConversation& image, const SessionFileIdentity& id, std::string& error, uint64_t* serial_out = nullptr,
             uint64_t min_free_bytes = 0) {
        const uint64_t need = (uint64_t) image.bytes() + (uint64_t(1) << 20);   // the payload and the file's own tables
        return put_impl(image, nullptr, id, need, error, serial_out, min_free_bytes);
    }

    /// Streams K/V from its sources. The exact session size counts against the tier. A superseded prefix stays
    /// readable until this entry is published, even if the two files would together exceed the tier's cap.
    bool put(const SavedConversation& meta, const std::vector<SessionKvSource>& sources, const SessionFileIdentity& id,
             std::string& error, uint64_t* serial_out = nullptr, uint64_t min_free_bytes = 0) {
        size_t need = 0;
        if (!session_file_size(meta, sources, need, error)) return false;
        return put_impl(meta, &sources, id, need, error, serial_out, min_free_bytes);
    }

    /// On Linux, a nonzero generation denotes one uninterrupted set of active K/V pools.
    /// Its stable ranges can only grow until inference drains the writer and advances the generation.
    bool put_stream(const SavedConversation& meta, const std::vector<SessionKvSource>& sources,
                    const SessionFileIdentity& id, uint64_t generation, std::string& error,
                    uint64_t* serial_out = nullptr, uint64_t min_free_bytes = 0,
                    SpillForkParent parent = {}, bool final = false) {
#if defined(__linux__)
        if ((parent.managed || parent.serial || final) && persistent())
            return put_fork(&meta, sources, id, generation, error, serial_out, min_free_bytes, parent, final);
        if (generation != 0 && persistent()) {
            uint64_t stable = 0;
            size_t need = 0;
            if (!session_file_size(meta, sources, need, error)) return false;
            for (const auto& source : sources) {
                for (size_t p = 0; p < source.sizes.size(); ++p) {
                    const size_t n = source.stable_sizes[p];
                    if (n > source.sizes[p]) { error = "invalid stable K/V range"; return false; }
                    if (n > kKvStride) return put(meta, sources, id, error, serial_out, min_free_bytes);
                    stable += n;   // bounded by the validated session size
                }
            }
            if (stable != 0)
                return put_incremental(meta, sources, id, generation, need, stable, error, serial_out, min_free_bytes);
        }
#else
        (void) generation;
        (void) parent;
        (void) final;
#endif
        return put(meta, sources, id, error, serial_out, min_free_bytes);
    }

    /// Records sealed K/V without writing running state or publishing a manifest.
    bool record_kv(const std::vector<SessionKvSource>& sources, const SessionFileIdentity& id, uint64_t generation,
                   std::string& error, uint64_t min_free_bytes = 0, SpillForkParent parent = {}) {
#if defined(__linux__)
        if (persistent()) return put_fork(nullptr, sources, id, generation, error, nullptr, min_free_bytes, parent, false);
#else
        (void) sources;
        (void) id;
        (void) generation;
        (void) error;
        (void) min_free_bytes;
        (void) parent;
#endif
        return true;
    }
    void discard_recorded_kv() {
#if defined(__linux__)
        std::lock_guard<std::mutex> writer(write_mu_);
        std::lock_guard<std::mutex> lk(mu_);
        discard_stage_locked();
        fork_write_ = {};
#endif
    }

    /// The entry and the prefix it gives `prompt`, by the RAM cache's rule (ConversationCache::best): its live state or a
    /// checkpoint, same pictures, same steering; ties prefer the newest.  Reach it by `serial` (find / take_serial).
    template <class Token>
#ifdef STRATA_WITH_LOOP
    ConversationCache::Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images,
                                  bool cvec, uint64_t loop_key = 0, bool include_full = false) const {
#else
    ConversationCache::Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images,
                                  bool cvec, bool include_full = false) const {
#endif
        std::lock_guard<std::mutex> lk(mu_);
        ConversationCache::Match m;
        for (size_t i = entries_.size(); i-- > 0;) {
            const Entry& e = entries_[i];
#ifdef STRATA_WITH_LOOP
            if (e.cvec != cvec || e.loop_key != loop_key) continue;
#else
            if (e.cvec != cvec) continue;
#endif
            auto consider = [&](const ConversationCheckpoint& c, bool live) {
                const int64_t n = conversation_prefix(c, prompt, images, include_full);
                if (n > m.tokens) m = {i, n, live, e.serial};
            };
            consider(e.live, true);
            for (const auto& c : e.checkpoints) consider(c, false);
        }
        return m;
    }

    /// Reads entry `serial` back into `out` (bounded by `limits`, the identity checked) and removes the entry.  False: `out` is
    /// unchanged and the entry is gone (or was not there).  The file is read outside the lock: the entry leaves the list first.
    bool take_serial(uint64_t serial, const SessionFileIdentity& id, const SessionReadLimits& limits, SavedConversation& out,
                     std::string& error) {
#if defined(__linux__)
        std::unique_lock<std::mutex> writer(write_mu_, std::defer_lock);
        Entry split;
#endif
        std::filesystem::path f;
        bool keep;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i == SIZE_MAX) { error = "no such SSD entry"; return false; }
            f = entries_[i].file;
            keep = ns_.persistent();
#if defined(__linux__)
            if (entries_[i].kv_group || entries_[i].fork_family) split = entries_[i];
            else
#endif
            if (keep) {   // kept: a restart finds it again; the next spill that extends it replaces it
                entries_[i].used = ++tick_;
                std::error_code ec;
                std::filesystem::last_write_time(meta_path(f), std::filesystem::file_time_type::clock::now(), ec);
            } else {
                budget_.drop(entries_[i].bytes);
                entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            }
        }
#if defined(__linux__)
        if (split.kv_group || split.fork_family) {
            writer.lock();
            {
                std::lock_guard<std::mutex> lk(mu_);
                const size_t i = index_locked(serial);
                if (i == SIZE_MAX || entries_[i].file != f || entries_[i].kv_group != split.kv_group) {
                    error = "no such SSD entry";
                    return false;
                }
            }
            SessionStatus status;
            const bool ok = read_incremental(split, id, limits, out, error, status);
            if (!keep || ok || status.error == SessionError::invalid) {
                std::lock_guard<std::mutex> lk(mu_);
                const size_t i = index_locked(serial);
                if (!keep || !ok) drop_locked(i);
                else {
                    entries_[i].used = ++tick_;
                    std::error_code ec;
                    std::filesystem::last_write_time(meta_path(f), std::filesystem::file_time_type::clock::now(), ec);
                }
            }
            return ok;
        }
#endif
        SavedConversation image;
        size_t read = 0;
        SessionStatus status;
        const bool ok = session_file_read(f.string(), id, image, read, error, limits, &status);
        if (!keep) {
            std::error_code ec;
            std::filesystem::remove(f, ec);
        } else if (!ok && status.error == SessionError::invalid) {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i != SIZE_MAX && entries_[i].file == f
#if defined(__linux__)
                && !entries_[i].kv_group && !entries_[i].fork_family
#endif
            ) drop_locked(i);   // a rejected snapshot is unusable; transient errors can be retried
        }
        if (ok) out = std::move(image);
        return ok;
    }
    bool take(size_t i, const SessionFileIdentity& id, const SessionReadLimits& limits, SavedConversation& out, std::string& error) {
        uint64_t serial = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (i >= entries_.size()) { error = "no such SSD entry"; return false; }
            serial = entries_[i].serial;
        }
        return take_serial(serial, id, limits, out, error);
    }

    void drop(size_t i) {
#if defined(__linux__)
        std::lock_guard<std::mutex> writer(write_mu_);
#endif
        std::lock_guard<std::mutex> lk(mu_);
        drop_locked(i);
    }
    /// Drops entry `serial` and its file; false when it was not listed.
    bool drop_serial(uint64_t serial) {
#if defined(__linux__)
        std::lock_guard<std::mutex> writer(write_mu_);
#endif
        std::lock_guard<std::mutex> lk(mu_);
        const size_t i = index_locked(serial);
        if (i == SIZE_MAX) return false;
        drop_locked(i);
        return true;
    }
    /// A snapshot of the same conversation is being parked, grown past these tokens: deletes the entries (file and index file)
    /// whose live tokens are a prefix of `image_live` (same steering and pictures) - they would never be read again.  Returns the
    /// token counts of the deleted entries.
#ifdef STRATA_WITH_LOOP
    std::vector<size_t> drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs,
                                        bool cvec, uint64_t loop_key = 0) {
#else
    std::vector<size_t> drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, bool cvec) {
#endif
        SavedConversation image_live;   // (tokens and pictures only)
        image_live.live.ids = ids;
        image_live.live.imgs = imgs;
        image_live.cvec = cvec;
#ifdef STRATA_WITH_LOOP
        image_live.loop_key = loop_key;
#endif
#if defined(__linux__)
        std::lock_guard<std::mutex> writer(write_mu_);
#endif
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<size_t> out;
        for (size_t i = entries_.size(); i-- > 0;)
            if (legacy_superseded_by(entries_[i], image_live)) { out.push_back(entries_[i].live.ids.size()); drop_locked(i); }
        return out;
    }
    /// Drops every entry and keeps the tier open (#879: after non-finite logits no parked conversation is kept).  Returns how many.
    size_t clear() {
#if defined(__linux__)
        std::lock_guard<std::mutex> writer(write_mu_);
#endif
        std::lock_guard<std::mutex> lk(mu_);
#if defined(__linux__)
        kv_writer_.reset();
        discard_stage_locked();
        fork_write_ = {};
#endif
        const size_t n = entries_.size();
        while (!entries_.empty()) drop_locked(entries_.size() - 1);
        return n;
    }
    void close() {
        std::lock_guard<std::mutex> writer(write_mu_);
        std::lock_guard<std::mutex> lk(mu_);
#if defined(__linux__)
        kv_writer_.reset();
        discard_stage_locked();
        fork_write_ = {};
#endif
        if (!ns_.persistent()) while (!entries_.empty()) drop_locked(entries_.size() - 1);   // (a stable folder keeps its entries)
        entries_.clear();
        ns_.close();
    }

private:
#if defined(__linux__)
    static std::filesystem::path kv_path(const std::filesystem::path& dir, uint64_t serial) {
        return spill_kv_path(dir, serial);
    }
    static uint64_t tail_bytes(const Entry& e) {
        return e.bytes - (e.fork_family ? spill_kv_bytes(e.kv_extents) : spill_kv_bytes(e.kv_parts));
    }
    static bool uses_backing(const Entry& e, const std::shared_ptr<KvGroup>& group) {
        return e.kv_group == group ||
            std::find(e.kv_backings.begin(), e.kv_backings.end(), group) != e.kv_backings.end();
    }
    static uint64_t fork_family_of(const Entry& e) { return e.fork_family ? e.fork_family : e.serial; }
    static uint64_t part_bytes(const Entry& e, size_t l, size_t p) {
        if (!e.fork_family) return e.kv_parts[l][p].bytes;
        const auto& extents = e.kv_extents[l][p];
        return extents.empty() ? 0 : extents.back().end;
    }

    static bool read_incremental(const Entry& e, const SessionFileIdentity& id, const SessionReadLimits& limits,
                                 SavedConversation& out, std::string& error, SessionStatus& status) {
        auto invalid = [&] {
            error = "invalid incremental K/V ranges";
            status.error = SessionError::invalid;
            return false;
        };
        const size_t layers = e.fork_family ? e.kv_extents.size() : e.kv_parts.size();
        if (e.bytes > session_read_max_file_bytes(limits) || layers > limits.max_kv_layers)
            return invalid();
        SavedConversation image;
        size_t read = 0;
        if (!session_file_read(e.file.string(), id, image, read, error, limits, &status)) return false;
        if (read != tail_bytes(e) || image.kv.size() != layers) return invalid();
        for (size_t layer = 0; layer < limits.max_kv_bytes.size() && layer < image.kv.size(); ++layer) {
            const auto& kv = image.kv[layer];
            const auto& max = limits.max_kv_bytes[layer];
            const std::array<size_t, 5> tails{kv.k.size(), kv.v.size(), kv.k_scale.size(), kv.v_scale.size(), kv.pooled.size()};
            for (size_t p = 0; p < tails.size(); ++p) {
                const uint64_t prefix = part_bytes(e, layer, p);
                if (prefix > max[p] || tails[p] > max[p] - prefix) return invalid();
            }
        }
        if (e.fork_family) {
            if (layers && !spill_kv_restore(e.file.parent_path(), e.kv_stride, e.kv_extents, image, error, &status.error))
                return false;
        } else if (!spill_kv_restore(e.kv_group->file, e.kv_stride, e.kv_parts, image, error, &status.error)) return false;
        out = std::move(image);
        return true;
    }

    template <class Image>
    static bool fork_replaces(const Entry& old, const Entry& next, const Image& image) {
        return fork_family_of(old) == next.fork_family &&
               (next.fork_final || (old.fork_family && !old.fork_final)) && superseded_by(old, image);
    }

    static SpillKvExtents entry_extents(const Entry& e) {
        if (e.fork_family) return e.kv_extents;
        SpillKvExtents extents(e.kv_parts.size());
        for (size_t l = 0; l < e.kv_parts.size(); ++l)
            for (size_t p = 0; p < e.kv_parts[l].size(); ++p) {
                const auto& part = e.kv_parts[l][p];
                if (part.bytes) extents[l][p].push_back({e.kv_group->serial, part.bytes, part.hash});
            }
        return extents;
    }

    static uint64_t backing_bytes(const struct stat& st) {
        return st.st_blocks > 0 ? (uint64_t) st.st_blocks * 512 : 0;
    }
    static bool backing_stat(const std::filesystem::path& file, struct stat& st) {
        return ::lstat(file.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_nlink == 1 && st.st_size >= 0;
    }

    struct ForkWrite {
        uint64_t generation = 0, parent = 0, family = 0, latest = 0;
        bool same_family = false;
        SessionFileIdentity id{};
    };

    // A provisional write may replace an older provisional in this family. Only a successful final
    // publication may retire a durable tip, whether as a revision, by the family limit, or by quota.
    bool plan_fork_locked(const Entry& e, const SavedConversation& image, uint64_t charge, uint64_t reserve,
                          std::vector<bool>& retire, uint64_t& credit) const {
        retire.assign(entries_.size(), false);
        std::vector<size_t> tips;
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& old = entries_[i];
            retire[i] = fork_replaces(old, e, image);
            if (!retire[i] && e.fork_final && (old.fork_final || !old.fork_family) && fork_family_of(old) == e.fork_family)
                tips.push_back(i);
        }
        std::sort(tips.begin(), tips.end(), [&](size_t a, size_t b) { return entries_[a].serial > entries_[b].serial; });
        for (size_t i = kForkTips - 1; i < tips.size(); ++i) retire[tips[i]] = true;

        while (true) {
            credit = 0;
            std::unordered_set<uint64_t> counted;
            for (size_t i = 0; i < entries_.size(); ++i) {
                if (!retire[i]) continue;
                const auto& old = entries_[i];
                credit += tail_bytes(old);
                auto count_backing = [&](const std::shared_ptr<KvGroup>& group) {
                    if (!group || uses_backing(e, group) || !counted.insert(group->serial).second) return;
                    for (size_t j = 0; j < entries_.size(); ++j)
                        if (!retire[j] && uses_backing(entries_[j], group)) return;
                    credit += group->bytes;
                };
                count_backing(old.kv_group);
                for (const auto& group : old.kv_backings) count_backing(group);
            }
            if (charge <= budget_.cap &&
                budget_.used - credit + (budget_.reserved - reserve) <= budget_.cap - charge)
                return true;
            if (!e.fork_final) return false;
            size_t victim = SIZE_MAX;
            for (size_t i = 0; i < entries_.size(); ++i)
                if (!retire[i] && (victim == SIZE_MAX || entries_[i].used < entries_[victim].used))
                    victim = i;
            if (victim == SIZE_MAX) return false;
            retire[victim] = true;
        }
    }

    bool put_fork(const SavedConversation* image, const std::vector<SessionKvSource>& sources,
                  const SessionFileIdentity& id, uint64_t generation, std::string& error, uint64_t* serial_out,
                  uint64_t min_free_bytes, SpillForkParent parent, bool final) {
        std::lock_guard<std::mutex> writer(write_mu_);
        Entry e;
        std::unique_ptr<SpillKvWriter> fresh;
        SpillKvWriter* kv = nullptr;
        std::shared_ptr<KvGroup> owned;
        std::filesystem::path backing;
        bool reused = false, appended = false;
        uint64_t reserved = 0;
        bool has_reservation = false;
        try {
            size_t need = 0;
            if (image) {
                if (!session_file_size(*image, sources, need, error)) return false;
                e.cvec = image->cvec;
#ifdef STRATA_WITH_LOOP
                e.loop_key = image->loop_key;
#endif
                e.live = stub(image->live);
                for (const auto& c : image->checkpoints) e.checkpoints.push_back(stub(c));
            }
            e.kv_stride = kKvStride;
            e.kv_generation = generation;
            e.fork_final = final;
            Entry basis;
            bool continuous = false, staged = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!enabled_locked() || !ns_.persistent()) { error = "the persistent SSD tier is off"; return false; }
                const size_t old = index_locked(parent.serial);
                const size_t latest = index_locked(fork_write_.latest);
                continuous = generation && generation == fork_write_.generation &&
                             id.model == fork_write_.id.model && id.config == fork_write_.id.config &&
                             parent.serial == fork_write_.parent && parent.same_family == fork_write_.same_family &&
                             (!image || latest == SIZE_MAX || superseded_by(entries_[latest], *image));
                if (!continuous) discard_stage_locked();
                e.serial = next_serial_++;
                e.file = ns_.file_for(e.serial);
                e.fork_family = continuous ? fork_write_.family :
                    parent.same_family && old != SIZE_MAX ? fork_family_of(entries_[old]) : e.serial;
                staged = continuous && fork_stage_.serial;
                if (staged) basis = fork_stage_;
                else if (continuous && latest != SIZE_MAX) basis = entries_[latest];
                else if (old != SIZE_MAX) basis = entries_[old];
            }

            auto current = sources;
            bool split = false, fits = true;
            uint64_t stable = 0;
            for (auto& source : current) {
                for (size_t p = 0; p < source.sizes.size(); ++p) {
                    if (source.stable_sizes[p] > source.sizes[p] || source.stable_sizes[p] > UINT64_MAX - stable) {
                        error = "invalid stable K/V range";
                        return false;
                    }
                    stable += source.stable_sizes[p];
                    split |= source.stable_sizes[p] != 0;
                    fits &= source.stable_sizes[p] <= kKvStride;
                }
            }
            split = split && fits && spill_kv_detail::layout_fits(kKvStride, current.size());
            if (!image && !split) return true;
            SpillKvExtents inherited(current.size());
            if (split && (basis.fork_family || basis.kv_group)) {
                const auto base = entry_extents(basis);
                if (base.size() == current.size()) {
                    if (staged || (continuous && basis.serial == fork_write_.latest)) {
                        for (size_t l = 0; l < current.size(); ++l)
                            for (size_t p = 0; p < current[l].sizes.size(); ++p)
                                current[l].shared_sizes[p] =
                                    std::min<uint64_t>(current[l].stable_sizes[p], part_bytes(basis, l, p));
                    }
                    if (!spill_kv_inherit(e.file.parent_path(), kKvStride, base, current, inherited, error)) return false;
                    std::unordered_set<uint64_t> seen;
                    for (const auto& layer : inherited)
                        for (const auto& part : layer)
                            for (const auto& extent : part) seen.insert(extent.file);
                    if (basis.kv_group && seen.count(basis.kv_group->serial)) e.kv_backings.push_back(basis.kv_group);
                    for (const auto& backing : basis.kv_backings)
                        if (seen.count(backing->serial)) e.kv_backings.push_back(backing);
                }
            }

            std::vector<bool> retire;
            uint64_t credit = 0;
            const uint64_t estimate = (image ? need : stable) - spill_kv_bytes(inherited);
            {
                std::lock_guard<std::mutex> lk(mu_);
                for (const auto& group : e.kv_backings) {
                    if (group->physical) continue;
                    struct stat st;
                    if (!backing_stat(group->file, st)) { error = "cannot account for the K/V backing"; return false; }
                    if (kv_writer_serial_ == group->serial) kv_writer_.reset();
                    budget_.drop(group->bytes);
                    group->bytes = backing_bytes(st);
                    group->physical = true;
                    budget_.used += group->bytes;
                }
                if (min_free_bytes) {
                    std::error_code ec;
                    const auto space = std::filesystem::space(ns_.dir(), ec);
                    if (ec || space.available < min_free_bytes || estimate > space.available - min_free_bytes) {
                        error = "not enough free space for a new checkpoint";
                        return false;
                    }
                }
                if (image && !plan_fork_locked(e, *image, estimate, 0, retire, credit)) {
                    error = "no room in the SSD tier";
                    return false;
                }
                reserved = estimate - std::min(estimate, credit);
                if (!budget_.reserve(reserved)) { error = "no room in the SSD tier"; return false; }
                has_reservation = true;
            }
            std::vector<SessionKvSource> tails;
            bool ok = true;
            if (split) {
                reused = fork_writer_ && staged &&
                         basis.kv_extents.size() == current.size() &&
                         spill_kv_bytes(inherited) == spill_kv_bytes(basis.kv_extents);
                const uint64_t backing_serial = reused ? fork_writer_serial_ : e.serial;
                backing = kv_path(e.file.parent_path(), backing_serial);
                if (reused) {
                    kv = fork_writer_.get();
                    owned = fork_backing_;
                } else {
                    fresh = std::make_unique<SpillKvWriter>(backing, kKvStride, inherited, backing_serial);
                    kv = fresh.get();
                }
                ok = appended = kv->append(current, tails, e.kv_extents, error);
            } else {
                e.kv_extents.resize(current.size());
                tails = std::move(current);
            }
            SessionWriteOptions options;
            options.min_free_bytes = min_free_bytes;
            size_t written = 0;
            if (ok && (!image || session_file_write(e.file.string(), *image, tails, id, written, error, options))) {
                uint64_t charge = written, prior_bytes = owned ? owned->bytes : 0, owned_bytes = 0;
                if (kv && kv->owns_file()) {
                    struct stat st;
                    if (!backing_stat(backing, st)) throw std::runtime_error("cannot account for the K/V backing");
                    owned_bytes = backing_bytes(st);
                    if (!owned) {
                        const uint64_t serial = reused ? fork_writer_serial_ : e.serial;
                        owned = std::make_shared<KvGroup>(KvGroup{serial, 0, backing, true});
                        e.kv_backings.push_back(owned);
                    }
                    if (owned_bytes > prior_bytes) charge += owned_bytes - prior_bytes;
                }
                e.bytes = written + spill_kv_bytes(e.kv_extents);
                if (image && e.bytes != need) error = "fork K/V changed the session size";
                else {
                    std::lock_guard<std::mutex> lk(mu_);
                    const bool fits_budget = image ? plan_fork_locked(e, *image, charge, reserved, retire, credit) :
                        charge <= budget_.cap && budget_.used + (budget_.reserved - reserved) <= budget_.cap - charge;
                    if (!fits_budget) {
                        error = "no room in the SSD tier for the allocated K/V";
                    } else {
                        if (image && entries_.size() == entries_.capacity())
                            entries_.reserve(entries_.size() + std::max<size_t>(entries_.size(), 1));
                        if (image && !meta_write(e.file, e, id, true)) error = "the entry's index file could not be written";
                        else {
                            const uint64_t serial = e.serial;
                            const uint64_t latest = image ? serial : continuous ? fork_write_.latest : 0;
                            fork_write_ = {generation, parent.serial, e.fork_family, latest, parent.same_family, id};
                            if (owned) owned->bytes = owned_bytes;
                            if (prior_bytes > owned_bytes) budget_.drop(prior_bytes - owned_bytes);
                            budget_.finish(reserved, charge);
                            if (image) {
                                e.used = ++tick_;
                                entries_.push_back(std::move(e));
                                discard_stage_locked();
                                for (size_t i = retire.size(); i-- > 0;)
                                    if (retire[i]) drop_locked(i);
                            } else {
                                auto old = std::move(fork_stage_.kv_backings);
                                if (!reused) {
                                    fork_writer_ = std::move(fresh);
                                    fork_writer_serial_ = serial;
                                }
                                fork_backing_ = owned;
                                fork_stage_ = std::move(e);
                                for (const auto& group : old) drop_backing_locked(group);
                            }
                            if (serial_out) *serial_out = serial;
                            return true;
                        }
                    }
                }
            }
        } catch (const std::exception& ex) {
            error = std::string("SSD checkpoint write failed: ") + ex.what();
        } catch (...) {
            error = "SSD checkpoint write failed";
        }
        if (has_reservation) {
            if (kv && kv->owns_file()) {
                if (reused && fork_backing_) {
                    if (appended) kv->rollback();
                    struct stat st;
                    if (backing_stat(backing, st)) {
                        std::lock_guard<std::mutex> lk(mu_);
                        budget_.drop(fork_backing_->bytes);
                        fork_backing_->bytes = backing_bytes(st);
                        budget_.used += fork_backing_->bytes;
                    }
                } else {
                    if (reused) fork_writer_.reset();
                    else fresh.reset();
                    std::error_code ec;
                    std::filesystem::remove(backing, ec);
                }
            }
            if (image) cancel_write(reserved, e.file);
            else {
                std::lock_guard<std::mutex> lk(mu_);
                budget_.finish(reserved, 0);
            }
        }
        return false;
    }

    static constexpr size_t kForkTips = 5;
    ForkWrite fork_write_;
    Entry fork_stage_;
    std::unique_ptr<SpillKvWriter> fork_writer_;
    std::shared_ptr<KvGroup> fork_backing_;
    uint64_t fork_writer_serial_ = 0;

    void drop_backing_locked(const std::shared_ptr<KvGroup>& group) {
        if (!group || uses_backing(fork_stage_, group) ||
            std::any_of(entries_.begin(), entries_.end(), [&](const Entry& e) { return uses_backing(e, group); })) return;
        if (kv_writer_serial_ == group->serial) kv_writer_.reset();
        std::error_code ec;
        std::filesystem::remove(group->file, ec);
        budget_.drop(group->bytes);
    }

    void discard_stage_locked() {
        auto old = std::move(fork_stage_.kv_backings);
        fork_stage_ = {};
        fork_writer_.reset();
        fork_backing_.reset();
        for (const auto& group : old) drop_backing_locked(group);
    }

    uint64_t replacement_credit_locked(const SavedConversation& image) const {
        uint64_t credit = 0;
        std::unordered_set<uint64_t> counted;
        for (const auto& e : entries_) {
            if (!legacy_superseded_by(e, image)) continue;
            credit += tail_bytes(e);
            if (e.kv_group && !uses_backing(fork_stage_, e.kv_group) && counted.insert(e.kv_group->serial).second &&
                std::none_of(entries_.begin(), entries_.end(), [&](const Entry& other) {
                    return uses_backing(other, e.kv_group) && !legacy_superseded_by(other, image);
                }))
                credit += e.kv_group->bytes;
        }
        return credit;
    }

    bool put_incremental(const SavedConversation& image, const std::vector<SessionKvSource>& sources,
                         const SessionFileIdentity& id, uint64_t generation, uint64_t need, uint64_t stable,
                         std::string& error, uint64_t* serial_out, uint64_t min_free_bytes) {
        std::lock_guard<std::mutex> writer(write_mu_);
        Entry e;
        bool continued = false, appended = false, has_reservation = false;
        uint64_t reserved = 0, previously_written = 0, prior_charge = 0;
        try {
            e.cvec = image.cvec;
#ifdef STRATA_WITH_LOOP
            e.loop_key = image.loop_key;
#endif
            e.live = stub(image.live);
            e.checkpoints.reserve(image.checkpoints.size());
            for (const auto& c : image.checkpoints) e.checkpoints.push_back(stub(c));
            e.kv_generation = generation;
            e.kv_stride = kKvStride;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!enabled_locked() || !ns_.persistent()) { error = "the persistent SSD tier is off"; return false; }
                if (need > budget_.cap) { error = "larger than the whole SSD tier"; return false; }
                if (kv_writer_ && kv_writer_->unreclaimed_bytes() == 0 &&
                    id.model == kv_writer_id_.model && id.config == kv_writer_id_.config) {
                    for (const auto& old : entries_) {
                        if (!old.kv_group || old.kv_group->serial != kv_writer_serial_ ||
                            old.kv_generation != generation || !legacy_superseded_by(old, image) ||
                            old.kv_parts.size() != sources.size()) continue;
                        bool extends = true;
                        for (size_t l = 0; l < sources.size(); ++l)
                            for (size_t p = 0; p < sources[l].stable_sizes.size(); ++p)
                                extends = extends && old.kv_parts[l][p].bytes <= sources[l].stable_sizes[p];
                        if (!extends) continue;
                        e.kv_group = old.kv_group;
                        previously_written = spill_kv_bytes(old.kv_parts);
                        prior_charge = e.kv_group->bytes;
                        continued = true;
                        break;
                    }
                }
                const uint64_t credit = replacement_credit_locked(image);
                reserved = need - std::min(need, credit);
                if (min_free_bytes != 0) {
                    std::error_code ec;
                    const auto room = std::filesystem::space(ns_.dir(), ec);
                    if (ec || room.available < min_free_bytes || need - previously_written > room.available - min_free_bytes) {
                        error = "not enough free space for a new checkpoint";
                        return false;
                    }
                }
                e.serial = next_serial_++;
                e.file = ns_.file_for(e.serial);
                while (!budget_.reserve(reserved)) {
                    size_t victim = SIZE_MAX;
                    for (size_t i = 0; i < entries_.size(); ++i)
                        if (!legacy_superseded_by(entries_[i], image) && (victim == SIZE_MAX || entries_[i].used < entries_[victim].used))
                            victim = i;
                    if (victim == SIZE_MAX) { error = "no room in the SSD tier"; return false; }
                    drop_locked(victim);
                }
                has_reservation = true;
                if (entries_.size() == entries_.capacity())
                    entries_.reserve(entries_.size() + std::max<size_t>(entries_.size(), 1));
            }
            if (!continued) {
                e.kv_group = std::make_shared<KvGroup>(KvGroup{e.serial, 0, kv_path(e.file.parent_path(), e.serial)});
                kv_writer_ = std::make_unique<SpillKvWriter>(e.kv_group->file, kKvStride);
                kv_writer_serial_ = e.serial;
                kv_writer_id_ = id;
            }
            std::vector<SessionKvSource> tails;
            appended = kv_writer_->append(sources, tails, e.kv_parts, error);
            if (appended) {
                SessionWriteOptions options;
                options.min_free_bytes = min_free_bytes;
                size_t written = 0;
                if (session_file_write(e.file.string(), image, tails, id, written, error, options)) {
                    e.bytes = stable + written;
                    if (e.bytes != need || spill_kv_bytes(e.kv_parts) != stable)
                        error = "incremental K/V changed the session size";
                    else if (meta_write(e.file, e, id, true)) {
                        const uint64_t charge = stable + kv_writer_->unreclaimed_bytes();
                        std::lock_guard<std::mutex> lk(mu_);
                        const uint64_t serial = e.serial;
                        e.kv_group->bytes = charge;
                        e.used = ++tick_;
                        entries_.push_back(std::move(e));
                        for (size_t i = entries_.size() - 1; i-- > 0;)
                            if (legacy_superseded_by(entries_[i], image)) drop_locked(i);
                        if (prior_charge > charge) budget_.drop(prior_charge - charge);
                        budget_.finish(reserved, written + (charge > prior_charge ? charge - prior_charge : 0));
                        if (serial_out) *serial_out = serial;
                        return true;
                    } else error = "the entry's index file could not be written";
                }
            }
        } catch (const std::exception& ex) {
            error = std::string("SSD checkpoint write failed: ") + ex.what();
        } catch (...) {
            error = "SSD checkpoint write failed";
        }
        if (has_reservation) {
            if (continued && kv_writer_) {
                if (appended) kv_writer_->rollback();
                const uint64_t charge = previously_written + kv_writer_->unreclaimed_bytes();
                std::lock_guard<std::mutex> lk(mu_);
                e.kv_group->bytes = charge;
                if (charge < prior_charge) budget_.drop(prior_charge - charge);
                else budget_.used += charge - prior_charge;
            } else if (e.kv_group && kv_writer_serial_ == e.serial) {
                const bool created = kv_writer_ && kv_writer_->owns_file();
                kv_writer_.reset();
                if (created) {
                    std::error_code ec;
                    std::filesystem::remove(e.kv_group->file, ec);
                }
            }
            cancel_write(reserved, e.file);
        }
        return false;
    }

    std::unique_ptr<SpillKvWriter> kv_writer_;
    uint64_t kv_writer_serial_ = 0;
    SessionFileIdentity kv_writer_id_{};
#endif

    bool put_impl(const SavedConversation& image, const std::vector<SessionKvSource>* sources,
                  const SessionFileIdentity& id, uint64_t need, std::string& error, uint64_t* serial_out,
                  uint64_t min_free_bytes) {
        // Replacement reservations count only the bytes beyond their already accounted prefix. Serialize writers
        // so two writes cannot claim the same prefix's bytes; the index remains available to readers.
        std::lock_guard<std::mutex> writer(write_mu_);
        Entry e;
        uint64_t reserved = 0;
        bool has_reservation = false;
        try {
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!enabled_locked()) { error = "the SSD tier is off"; return false; }
                if (need > budget_.cap) { error = "larger than the whole SSD tier"; return false; }
                if (min_free_bytes > 0) {
                    std::error_code ec;
                    const auto room = std::filesystem::space(ns_.dir(), ec);
                    if (ec || room.available < min_free_bytes || need > room.available - min_free_bytes) {
                        error = "not enough free space for a new checkpoint";
                        return false;
                    }
                }
                e.serial = next_serial_++;
                e.file = ns_.file_for(e.serial);
                e.cvec = image.cvec;
#ifdef STRATA_WITH_LOOP
                e.loop_key = image.loop_key;
#endif
                e.live = stub(image.live);
                e.checkpoints.reserve(image.checkpoints.size());
                for (const auto& c : image.checkpoints) e.checkpoints.push_back(stub(c));

                reserved = need;
                if (sources) {
#if defined(__linux__)
                    reserved -= std::min(reserved, replacement_credit_locked(image));
#else
                    for (const auto& old : entries_)
                        if (legacy_superseded_by(old, image)) reserved -= std::min(reserved, old.bytes);
#endif
                }
                while (!budget_.reserve(reserved)) {
                    size_t victim = SIZE_MAX;
                    for (size_t i = 0; i < entries_.size(); ++i) {
                        if (legacy_superseded_by(entries_[i], image)) {
                            if (sources) continue;   // kept until the replacement is published
                            victim = i;
                            break;
                        }
                        if (victim == SIZE_MAX || entries_[i].used < entries_[victim].used) victim = i;
                    }
                    if (victim == SIZE_MAX) { error = "no room in the SSD tier"; return false; }
                    drop_locked(victim);
                }
                has_reservation = true;
            }

            SessionWriteOptions options;
            options.min_free_bytes = min_free_bytes;
            size_t written = 0;
            const std::string path = e.file.string();
            const bool ok = sources ? session_file_write(path, image, *sources, id, written, error, options)
                                    : session_file_write(path, image, id, written, error, options);
            if (ok) {
                std::lock_guard<std::mutex> lk(mu_);
                e.bytes = written;
                if (entries_.size() == entries_.capacity())
                    entries_.reserve(entries_.size() + std::max<size_t>(entries_.size(), 1));
                if (!ns_.persistent() || meta_write(e.file, e, id, sources != nullptr)) {
                    const uint64_t serial = e.serial;
                    e.used = ++tick_;
                    entries_.push_back(std::move(e));
                    // Publish the new entry before retiring every prefix it serves.
                    for (size_t i = entries_.size() - 1; i-- > 0;)
                        if (legacy_superseded_by(entries_[i], image)) drop_locked(i);
                    budget_.finish(reserved, written);
                    while (budget_.over() && entries_.size() > 1) drop_locked(lru_locked());
                    if (serial_out) *serial_out = serial;
                    return true;
                }
                error = "the entry's index file could not be written";
            }
        } catch (const std::exception& ex) {
            if (has_reservation) cancel_write(reserved, e.file);
            error = std::string("SSD checkpoint write failed: ") + ex.what();
            return false;
        } catch (...) {
            if (has_reservation) cancel_write(reserved, e.file);
            error = "SSD checkpoint write failed";
            return false;
        }
        cancel_write(reserved, e.file);
        return false;
    }

    void cancel_write(uint64_t reserved, const std::filesystem::path& f) {
        std::error_code ec;
        std::filesystem::remove(f, ec);
        std::lock_guard<std::mutex> lk(mu_);
        budget_.finish(reserved, 0);
    }

    bool enabled_locked() const { return ns_.is_open() && budget_.cap > 0; }
    size_t index_locked(uint64_t serial) const {
        for (size_t i = 0; i < entries_.size(); ++i)
            if (entries_[i].serial == serial) return i;
        return SIZE_MAX;
    }
    static std::filesystem::path meta_path(std::filesystem::path f) { return f.replace_extension(".meta"); }
    size_t lru_locked() const {
        size_t b = 0;
        for (size_t i = 1; i < entries_.size(); ++i)
            if (entries_[i].used < entries_[b].used) b = i;
        return b;
    }
    /// `e` is a prefix (equal or shorter) of `image`'s live tokens, same steering and pictures: `image` serves every resume `e` could
    template <class Image>
    static bool superseded_by(const Entry& e, const Image& image) {
        const size_t n = e.live.ids.size();
#ifdef STRATA_WITH_LOOP
        if (n == 0 || e.cvec != image.cvec || e.loop_key != image.loop_key || n > image.live.ids.size() ||
#else
        if (n == 0 || e.cvec != image.cvec || n > image.live.ids.size() ||
#endif
            !std::equal(e.live.ids.begin(), e.live.ids.end(), image.live.ids.begin())) return false;
        for (const auto& k : e.live.imgs) {   // its pictures are the first ones of the image's
            bool found = false;
            for (const auto& m : image.live.imgs) if (m == k) { found = true; break; }
            if (!found) return false;
        }
        size_t within = 0;
        for (const auto& m : image.live.imgs) if (m.start < (int64_t) n) ++within;
        return within == e.live.imgs.size();
    }
    static bool legacy_superseded_by(const Entry& e, const SavedConversation& image) {
#if defined(__linux__)
        if (e.fork_family) return false;
#endif
        return superseded_by(e, image);
    }
    // The index file beside a persistent entry (`conv-N.meta`): what matching needs, so a restart adopts the entry without reading
    // its session file.  Written after the session file is complete, by a temporary name and a rename.
    template <class T> static void put_pod(std::string& b, const T& v) { b.append((const char*) &v, sizeof v); }
    static void put_ckpt(std::string& b, const ConversationCheckpoint& c) {
        put_pod(b, (uint64_t) c.ids.size());
        b.append((const char*) c.ids.data(), c.ids.size() * sizeof(int32_t));
        put_pod(b, (uint64_t) c.imgs.size());
        for (const auto& k : c.imgs) { put_pod(b, k.start); put_pod(b, k.hash); }
    }
    static bool meta_write(const std::filesystem::path& f, const Entry& e, const SessionFileIdentity& id, bool durable) {
#ifdef STRATA_WITH_LOOP
        std::string b = e.loop_key != 0 ? "SPM2" : "SPM1";
#else
        std::string b = "SPM1";
#endif
#if defined(__linux__)
        if (e.fork_family) b = "SPM4";
        else if (e.kv_group) b = "SPM3";
#endif
        put_pod(b, id.model); put_pod(b, id.config);
        put_pod(b, (uint8_t) e.cvec);
#ifdef STRATA_WITH_LOOP
        if (b.compare(0, 4, "SPM1") != 0) put_pod(b, e.loop_key);
#elif defined(__linux__)
        if (e.kv_group || e.fork_family) put_pod(b, uint64_t(0));
#endif
        put_pod(b, e.bytes);
        put_ckpt(b, e.live);
        put_pod(b, (uint64_t) e.checkpoints.size());
        for (const auto& c : e.checkpoints) put_ckpt(b, c);
#if defined(__linux__)
        if (e.fork_family) {
            put_pod(b, e.fork_family);
            put_pod(b, (uint8_t) e.fork_final);
            put_pod(b, e.kv_generation);
            put_pod(b, e.kv_stride);
            put_pod(b, (uint64_t) e.kv_extents.size());
            for (const auto& layer : e.kv_extents)
                for (const auto& part : layer) {
                    put_pod(b, (uint64_t) part.size());
                    for (const auto& extent : part) {
                        put_pod(b, extent.file);
                        put_pod(b, extent.end);
                        put_pod(b, extent.hash);
                    }
                }
        } else if (e.kv_group) {
            put_pod(b, e.kv_group->serial);
            put_pod(b, e.kv_generation);
            put_pod(b, e.kv_stride);
            put_pod(b, (uint64_t) e.kv_parts.size());
            for (const auto& layer : e.kv_parts)
                for (const auto& part : layer) { put_pod(b, part.bytes); put_pod(b, part.hash); }
        }
#endif
        const std::filesystem::path m = meta_path(f);
        std::filesystem::path t = m;
        t += ".tmp";
        {
            std::FILE* fp = std::fopen(t.string().c_str(), "wb");
            if (!fp) return false;
            bool ok = std::fwrite(b.data(), 1, b.size(), fp) == b.size();
            if (ok && durable) {
#ifdef _WIN32
                ok = std::fflush(fp) == 0 && _commit(_fileno(fp)) == 0;
#else
                ok = std::fflush(fp) == 0 && ::fsync(::fileno(fp)) == 0;
#endif
            }
            if (std::fclose(fp) != 0 || !ok) { std::error_code ec; std::filesystem::remove(t, ec); return false; }
        }
        std::error_code ec;
#ifdef _WIN32
        if (durable) {
            if (MoveFileExW(t.c_str(), m.c_str(), MOVEFILE_WRITE_THROUGH) != 0) return true;
            std::filesystem::remove(t, ec);
            return false;
        }
#endif
        std::filesystem::rename(t, m, ec);
        if (ec) { std::filesystem::remove(t, ec); return false; }
#ifndef _WIN32
        if (durable) {
            const int dir = ::open(m.parent_path().c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
            const bool ok = dir >= 0 && (::fsync(dir) == 0 || errno == EINVAL);
            if (dir >= 0) ::close(dir);
            if (!ok) { std::filesystem::remove(m, ec); return false; }
        }
#endif
        return true;
    }
    struct Rd {
        const std::string& b; size_t at = 0; bool bad = false;
        template <class T> T pod() { T v{}; if (bad || at + sizeof v > b.size()) { bad = true; return v; } std::memcpy(&v, b.data() + at, sizeof v); at += sizeof v; return v; }
    };
    static bool get_ckpt(Rd& r, ConversationCheckpoint& c, uint64_t file_bytes) {
        const uint64_t n = r.pod<uint64_t>();
        if (r.bad || n > file_bytes || n > (r.b.size() - r.at) / sizeof(int32_t)) return false;
        c.ids.resize((size_t) n);
        if (n) std::memcpy(c.ids.data(), r.b.data() + r.at, (size_t) n * sizeof(int32_t));
        r.at += (size_t) n * sizeof(int32_t);
        const uint64_t m = r.pod<uint64_t>();
        if (r.bad || m > (r.b.size() - r.at) / (sizeof(int64_t) + sizeof(uint64_t))) return false;
        for (uint64_t i = 0; i < m; ++i) { ConversationImageKey k; k.start = r.pod<int64_t>(); k.hash = r.pod<uint64_t>(); c.imgs.push_back(k); }
        return !r.bad;
    }
#if defined(__linux__)
    static bool get_fork_index(Rd& r, Entry& e, uint64_t tail) {
        e.fork_family = r.pod<uint64_t>();
        const uint8_t final = r.pod<uint8_t>();
        e.fork_final = final != 0;
        e.kv_generation = r.pod<uint64_t>();
        e.kv_stride = r.pod<uint64_t>();
        const uint64_t layers = r.pod<uint64_t>();
        if (r.bad || final > 1 || !e.fork_family || e.fork_family > e.serial || e.kv_stride != kKvStride ||
            layers > (r.b.size() - r.at) / (5 * sizeof(uint64_t)) ||
            !spill_kv_detail::layout_fits(kKvStride, layers)) return false;
        e.kv_extents.resize((size_t) layers);
        uint64_t stable = 0;
        std::unordered_map<uint64_t, uint64_t> sizes;
        for (size_t l = 0; l < e.kv_extents.size(); ++l) {
            for (size_t p = 0; p < e.kv_extents[l].size(); ++p) {
                const uint64_t count = r.pod<uint64_t>();
                if (r.bad || count > (r.b.size() - r.at) / (3 * sizeof(uint64_t))) return false;
                auto& part = e.kv_extents[l][p];
                uint64_t end = 0;
                for (uint64_t i = 0; i < count; ++i) {
                    SpillKvExtent extent{r.pod<uint64_t>(), r.pod<uint64_t>(), r.pod<uint64_t>()};
                    if (r.bad || !extent.file || extent.file > e.serial || extent.end <= end ||
                        extent.end > kKvStride || extent.end > e.bytes - tail - stable) return false;
                    auto [it, inserted] = sizes.try_emplace(extent.file, 0);
                    if (inserted) {
                        const auto file = kv_path(e.file.parent_path(), extent.file);
                        struct stat st;
                        if (!backing_stat(file, st)) return false;
                        it->second = (uint64_t) st.st_size;
                        e.kv_backings.push_back(
                            std::make_shared<KvGroup>(KvGroup{extent.file, backing_bytes(st), file, true}));
                    }
                    if (spill_kv_detail::base_offset(kKvStride, l, p) + extent.end > it->second) return false;
                    part.push_back(extent);
                    end = extent.end;
                }
                stable += end;
            }
        }
        return stable == e.bytes - tail;
    }

    static bool get_kv_index(Rd& r, Entry& e, uint64_t serial, uint64_t disk_tail_bytes) {
        const uint64_t group = r.pod<uint64_t>();
        e.kv_generation = r.pod<uint64_t>();
        e.kv_stride = r.pod<uint64_t>();
        const uint64_t layers = r.pod<uint64_t>();
        if (r.bad || !group || group > serial || !e.kv_generation || e.kv_stride != kKvStride ||
            !layers || layers > (r.b.size() - r.at) / (10 * sizeof(uint64_t))) return false;
        const auto file = kv_path(e.file.parent_path(), group);
        struct stat st;
        if (::lstat(file.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_nlink != 1 || st.st_size < 0)
            return false;
        e.kv_parts.resize((size_t) layers);
        uint64_t stable = 0, blocks = 0;
        const uint64_t block = st.st_blksize > 0 ? (uint64_t) st.st_blksize : 4096;
        for (size_t l = 0; l < e.kv_parts.size(); ++l) {
            for (size_t p = 0; p < e.kv_parts[l].size(); ++p) {
                auto& part = e.kv_parts[l][p];
                part.bytes = r.pod<uint64_t>();
                part.hash = r.pod<uint64_t>();
                if (part.bytes > kKvStride || part.bytes > e.bytes - disk_tail_bytes - stable) return false;
                const uint64_t base = (l * 5 + p) * kKvStride;
                if (part.bytes && base + part.bytes > (uint64_t) st.st_size) return false;
                stable += part.bytes;
                blocks += (part.bytes + block - 1) / block * block;
            }
        }
        if (r.bad || !stable || stable != e.bytes - disk_tail_bytes) return false;
        // A crash may leave unpublished data beyond the last durable index in this sparse file.
        const uint64_t allocated = st.st_blocks > 0 ? (uint64_t) st.st_blocks * 512 : 0;
        const uint64_t charged = stable + (allocated > blocks ? allocated - blocks : 0);
        e.kv_group = std::make_shared<KvGroup>(KvGroup{group, charged, file});
        return true;
    }
#endif
    /// Lists the entries a previous run left in the stable folder (mu_ held): a session file whose index file reads back, whose size
    /// is the one written and whose identity is `id` is adopted, oldest use (the index file's time) first; everything else in the
    /// folder - another identity, a half-written or orphaned file - is deleted.
    size_t adopt_locked(const SessionFileIdentity& id) {
        namespace fs = std::filesystem;
        struct Found { Entry e; fs::file_time_type t; };
        std::vector<Found> found;
        std::error_code ec;
        std::vector<fs::path> all;
        for (fs::directory_iterator it(ns_.dir(), ec), end; !ec && it != end; it.increment(ec)) all.push_back(it->path());
        auto serial_of = [](const fs::path& p, uint64_t& out) {
            const std::string n = p.stem().string();   // conv-<serial>
            if (n.size() < 6 || n.compare(0, 5, "conv-") != 0) return false;
            out = 0;
            for (size_t i = 5; i < n.size(); ++i) {
                if (n[i] < '0' || n[i] > '9') return false;
                const uint64_t digit = n[i] - '0';
                if (out > (UINT64_MAX - digit) / 10) return false;
                out = out * 10 + digit;
            }
            return out > 0 && out < UINT64_MAX && n == "conv-" + std::to_string(out);
        };
        std::vector<uint64_t> seen;
#if defined(__linux__)
        std::unordered_map<uint64_t, std::shared_ptr<KvGroup>> groups;
#endif
        for (const auto& p : all) {
            if (p.extension() != ".meta") continue;
            uint64_t serial = 0;
            std::error_code e2;
            const fs::path sess = fs::path(p).replace_extension(".session");
            bool good = serial_of(p, serial) && fs::is_regular_file(sess, e2) && fs::is_regular_file(p, e2);
            Found f;
            if (good) {
                std::string b;
                if (std::FILE* fp = std::fopen(p.string().c_str(), "rb")) {
                    char buf[65536];
                    size_t n;
                    while ((n = std::fread(buf, 1, sizeof buf, fp)) > 0) { b.append(buf, n); if (b.size() > (size_t(1) << 28)) break; }
                    std::fclose(fp);
                } else good = false;
                Rd r{b};
                const bool v1 = b.compare(0, 4, "SPM1") == 0;
                const bool v2 = b.compare(0, 4, "SPM2") == 0;
                const bool v3 = b.compare(0, 4, "SPM3") == 0;
                const bool v4 = b.compare(0, 4, "SPM4") == 0;
#ifdef STRATA_WITH_LOOP
                good = good && (v1 || v2 || v3 || v4);
#else
                good = good && (v1 || v3 || v4);
#endif
#if !defined(__linux__)
                good = good && !v3 && !v4;
#endif
                if (good) {
                    f.e.serial = serial;
                    f.e.file = sess;
                    r.at = 4;
                    const uint64_t model = r.pod<uint64_t>(), config = r.pod<uint64_t>();
                    f.e.cvec = r.pod<uint8_t>() != 0;
                    const uint64_t loop_key = v2 || v3 || v4 ? r.pod<uint64_t>() : 0;
#ifdef STRATA_WITH_LOOP
                    f.e.loop_key = loop_key;
#else
                    good = loop_key == 0;
#endif
                    f.e.bytes = r.pod<uint64_t>();
                    const uint64_t tail = fs::file_size(sess, e2);
                    good = good && !r.bad && model == id.model && config == id.config && !e2 && tail <= f.e.bytes &&
                           (v3 || v4 || tail == f.e.bytes) && get_ckpt(r, f.e.live, tail);
                    const uint64_t nc = good ? r.pod<uint64_t>() : 0;
                    for (uint64_t i = 0; good && i < nc; ++i) { ConversationCheckpoint c; good = get_ckpt(r, c, tail); if (good) f.e.checkpoints.push_back(std::move(c)); }
#if defined(__linux__)
                    if (good && v3) good = get_kv_index(r, f.e, serial, tail);
                    if (good && v4) good = get_fork_index(r, f.e, tail);
#endif
                    good = good && !r.bad && r.at == b.size();
                }
                if (good) { f.t = fs::last_write_time(p, e2); good = !e2; }
            }
            if (good) {
#if defined(__linux__)
                auto intern = [&](std::shared_ptr<KvGroup>& group) {
                    auto [it, inserted] = groups.try_emplace(group->serial, group);
                    if (!inserted) {
                        if (group->physical || !it->second->physical)
                            it->second->bytes = group->physical ? group->bytes : std::max(it->second->bytes, group->bytes);
                        it->second->physical |= group->physical;
                        group = it->second;
                    }
                };
                if (f.e.kv_group) intern(f.e.kv_group);
                for (auto& group : f.e.kv_backings) intern(group);
#endif
                seen.push_back(serial);
                found.push_back(std::move(f));
            } else { fs::remove(p, e2); fs::remove(sess, e2); }
        }
        for (const auto& p : all) {   // whatever is not an adopted entry's file (a .session without index, a leftover temporary)
            if (p.filename() == ".lock") continue;
            uint64_t serial = 0;
            bool listed = (p.extension() == ".meta" || p.extension() == ".session") && serial_of(p, serial) &&
                                std::find(seen.begin(), seen.end(), serial) != seen.end();
#if defined(__linux__)
            if (p.extension() == ".kv" && serial_of(p, serial)) listed = groups.count(serial) != 0;
#endif
            if (!listed) { std::error_code e2; fs::remove_all(p, e2); }
        }
#if defined(__linux__)
        for (const auto& group : groups) budget_.used += group.second->bytes;
#endif
        std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.t != b.t ? a.t < b.t : a.e.serial < b.e.serial; });
        for (auto& f : found) {
            f.e.used = ++tick_;
            if (f.e.serial >= next_serial_) next_serial_ = f.e.serial + 1;
#if defined(__linux__)
            budget_.used += tail_bytes(f.e);
#else
            budget_.used += f.e.bytes;
#endif
            entries_.push_back(std::move(f.e));
        }
#if defined(__linux__)
        reconcile_forks_locked();
#endif
        while (budget_.over() && entries_.size() > 1) drop_locked(lru_locked());   // (the cap is now smaller than what was kept)
#if defined(__linux__)
        if (budget_.over() && !entries_.empty() && (entries_.front().kv_group || entries_.front().fork_family))
            drop_locked(0);
#endif
        return entries_.size();
    }
#if defined(__linux__)
    // A crash after the manifest's fsync can leave both a published tip and the entries it retired.
    void reconcile_forks_locked() {
        std::vector<uint64_t> order;
        order.reserve(entries_.size());
        for (const auto& e : entries_) order.push_back(e.serial);
        std::sort(order.begin(), order.end(), std::greater<uint64_t>());
        std::unordered_map<uint64_t, size_t> tips;
        for (const auto serial : order) {
            const size_t i = index_locked(serial);
            if (i == SIZE_MAX) continue;
            const auto& current = entries_[i];
            if (!current.fork_family) {
                const auto family = tips.find(current.serial);
                if (family != tips.end() && family->second >= kForkTips) drop_locked(i);
                continue;
            }
            if (current.fork_final && ++tips[current.fork_family] > kForkTips) {
                drop_locked(i);
                continue;
            }
            // Iterate backwards so deleting a victim can only move the kept entry toward the front.
            size_t kept = i;
            for (size_t j = entries_.size(); j-- > 0;) {
                const auto& next = entries_[kept];
                const auto& old = entries_[j];
                if (old.serial >= serial || !fork_replaces(old, next, next)) continue;
                drop_locked(j);
                if (j < kept) --kept;
            }
        }
    }
#endif
    void drop_locked(size_t i) {
        std::error_code ec;
        const auto& f = entries_.at(i).file;
        try {
            std::filesystem::remove(meta_path(f), ec);
        } catch (const std::bad_alloc&) {
            // Removing the session still makes an orphaned index ineligible for adoption.
        }
        std::filesystem::remove(f, ec);
#if defined(__linux__)
        Entry e = std::move(entries_[i]);
        entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
        budget_.drop(tail_bytes(e));
        drop_backing_locked(e.kv_group);
        for (const auto& group : e.kv_backings) drop_backing_locked(group);
#else
        budget_.drop(entries_[i].bytes);
        entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
#endif
    }
    static ConversationCheckpoint stub(const ConversationCheckpoint& c) {
        ConversationCheckpoint s;
        s.ids = c.ids;
        s.imgs = c.imgs;
        return s;
    }
    std::mutex write_mu_;
    mutable std::mutex mu_;
    SpillNamespace ns_;
    SpillBudget budget_;
    std::vector<Entry> entries_;
    uint64_t next_serial_ = 1, tick_ = 0;
};

/// The best prefix a parked image gives `prompt`, by the RAM cache's rule (its live state or a checkpoint, same pictures, same
/// steering): for the images the background writer still holds in RAM.  {tokens, live}; tokens 0 = none.
template <class Token>
std::pair<int64_t, bool> conversation_image_prefix(const SavedConversation& s, const std::vector<Token>& prompt,
#ifdef STRATA_WITH_LOOP
                                                   const std::vector<ConversationImageKey>& images, bool cvec,
                                                   uint64_t loop_key = 0) {
#else
                                                   const std::vector<ConversationImageKey>& images, bool cvec) {
#endif
    std::pair<int64_t, bool> m{0, false};
#ifdef STRATA_WITH_LOOP
    if (s.cvec != cvec || s.loop_key != loop_key) return m;
#else
    if (s.cvec != cvec) return m;
#endif
    const int64_t l = conversation_prefix(s.live, prompt, images);
    if (l > m.first) m = {l, true};
    for (const auto& c : s.checkpoints) {
        const int64_t n = conversation_prefix(c, prompt, images);
        if (n > m.first) m = {n, false};
    }
    return m;
}

/// P2 step 2c: writes parked conversations to the SSD tier on its own thread, so a request's park does not wait for the disk.
/// At most one image is written at a time and one waits behind it (push() blocks past that): what the writer holds in RAM is at
/// most two images over the RAM tier's budget, and the physical-RAM gate sees it (it is still allocated).  A written image is not
/// freed on the writer thread: it is handed back (take_done) to be freed - or reused, it is still in RAM - on the caller's
/// thread, the one that owns the cache's allocators.  `write` runs on the writer thread and returns the SSD serial (0: failed).
template <class Item>
class BackgroundWriter {
public:
    struct Done {
        Item item;
        uint64_t serial = 0;   // its SSD entry; 0: the write failed (the image is all there is)
    };
    /// `on_start`: runs first on the writer thread (the serve loop lowers its priority there: spill_detail::lower_thread_priority)
    explicit BackgroundWriter(std::function<uint64_t(const Item&)> write, std::function<void()> on_start = {})
        : write_(std::move(write)), on_start_(std::move(on_start)), th_([this] { if (on_start_) on_start_(); run(); }) {}
    BackgroundWriter(const BackgroundWriter&) = delete;
    BackgroundWriter& operator=(const BackgroundWriter&) = delete;
    /// what is queued is not written (the namespace goes with the process); a write in flight finishes first
    ~BackgroundWriter() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            queue_.clear();
        }
        cv_.notify_all();
        th_.join();
    }
    void push(Item&& it) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return queue_.empty() || stop_; });
        if (stop_) return;
        queue_.push_back(std::move(it));
        cv_.notify_all();
    }
    void wait_idle() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return (queue_.empty() && !busy_) || stop_; });
    }
    bool idle() const { std::lock_guard<std::mutex> lk(mu_); return queue_.empty() && !busy_; }
    /// the written ones, to free or reuse on this thread
    std::vector<Done> take_done() {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<Done> out;
        out.swap(done_);
        return out;
    }
    /// the queued ones (not the one in flight) back, unwritten - #879 clears them with the cache
    std::vector<Item> take_queued() {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<Item> out;
        for (auto& q : queue_) out.push_back(std::move(q));
        queue_.clear();
        cv_.notify_all();
        return out;
    }
    /// f(const Item&) over every image not yet handed back - queued, in flight, written - under the lock (the writer only
    /// reads an image in flight, so reading it here as well is safe)
    template <class F>
    void for_each_held(F f) const {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& q : queue_) f(q);
        if (inflight_) f(*inflight_);
        for (const auto& d : done_) f(d.item);
    }

private:
    void run() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_) return;
            inflight_.emplace(std::move(queue_.front()));
            queue_.pop_front();
            busy_ = true;
            cv_.notify_all();   // (a push waiting for room)
            lk.unlock();
            uint64_t serial = 0;
            try { serial = write_(*inflight_); } catch (...) { serial = 0; }
            lk.lock();
            done_.push_back(Done{std::move(*inflight_), serial});
            inflight_.reset();
            busy_ = false;
            cv_.notify_all();
        }
    }
    std::function<uint64_t(const Item&)> write_;
    std::function<void()> on_start_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Item> queue_;
    std::optional<Item> inflight_;
    std::vector<Done> done_;
    bool busy_ = false, stop_ = false;
    std::thread th_;   // (last: it starts once the rest exists)
};

}  // namespace strata::core
