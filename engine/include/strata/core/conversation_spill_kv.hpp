#pragma once

// The SSD spill's private KV store. Each of the five parts per layer has its own fixed region
// in a sparse sidecar. A fork can reference the sealed prefix in older sidecars and append the
// rest in its own sidecar. The mutable tail stays in an ordinary session file.
#include "strata/core/conversation_file.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <type_traits>

#if !defined(_WIN32)
#include <fcntl.h>
#if defined(__linux__)
#include <linux/falloc.h>
#endif
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::core {

struct SpillKvPart { uint64_t bytes = 0, hash = 0; };
using SpillKvParts = std::vector<std::array<SpillKvPart, 5>>;

// An extent starts at the previous extent's end (zero for the first extent). Physical offsets
// use the same region base and logical offset in every sidecar. The hash covers this extent only.
struct SpillKvExtent { uint64_t file = 0, end = 0, hash = 0; };
using SpillKvExtents = std::vector<std::array<std::vector<SpillKvExtent>, 5>>;

inline uint64_t spill_kv_bytes(const SpillKvParts& parts) {
    uint64_t total = 0;
    for (const auto& layer : parts)
        for (const auto& part : layer)
            total += std::min(part.bytes, UINT64_MAX - total);
    return total;
}

inline uint64_t spill_kv_bytes(const SpillKvExtents& layers) {
    uint64_t total = 0;
    for (const auto& layer : layers)
        for (const auto& part : layer)
            if (!part.empty()) total += std::min(part.back().end, UINT64_MAX - total);
    return total;
}

inline std::filesystem::path spill_kv_path(const std::filesystem::path& directory, uint64_t file) {
    return directory / ("conv-" + std::to_string(file) + ".kv");
}

#if !defined(_WIN32)
namespace spill_kv_detail {

inline constexpr size_t block_bytes = 1 << 20;

inline bool layout_fits(uint64_t stride, size_t layers) {
    return stride && layers <= uint64_t(std::numeric_limits<off_t>::max()) / stride / 5;
}

inline uint64_t base_offset(uint64_t stride, size_t layer, size_t part) {
    return (uint64_t(layer) * 5 + part) * stride;
}

class File {
public:
    File() = default;
    ~File() { if (fd_ >= 0) ::close(fd_); }
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    int get() const { return fd_; }
    void open(const std::filesystem::path& path, int flags, mode_t mode = 0) {
        do { fd_ = ::open(path.c_str(), flags, mode); } while (fd_ < 0 && errno == EINTR);
    }

    bool read_at(uint64_t position, uint8_t* dst, size_t count) const {
        size_t done = 0;
        while (done < count) {
            const ssize_t n = ::pread(fd_, dst + done, count - done, off_t(position + done));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            done += size_t(n);
        }
        return true;
    }

    bool write_at(uint64_t base, uint64_t offset, const uint8_t* src, size_t count, uint64_t& high_water) const {
        size_t done = 0;
        while (done < count) {
            const ssize_t n = ::pwrite(fd_, src + done, count - done, off_t(base + offset + done));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) {
                if (!n) errno = EIO;
                return false;
            }
            done += size_t(n);
            high_water = std::max(high_water, offset + done);
        }
        return true;
    }

    bool punch(uint64_t position, uint64_t count) const {
#if defined(__linux__)
        int result;
        do {
            result = ::fallocate(fd_, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, off_t(position), off_t(count));
        } while (result < 0 && errno == EINTR);
        return result == 0;
#else
        (void)position;
        (void)count;
        return false;
#endif
    }

    bool flush() const {
        int result;
        do { result = ::fsync(fd_); } while (result < 0 && errno == EINTR);
        return result == 0;
    }
private:
    int fd_ = -1;
};

struct ReadFile {
    std::shared_ptr<File> handle;
    uint64_t bytes = 0;
};

inline bool open_read(const std::filesystem::path& path, ReadFile& file, std::string& error, SessionError* kind) {
    auto handle = std::make_shared<File>();
    // O_NONBLOCK prevents a substituted FIFO from blocking before fstat rejects it.
    handle->open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    if (handle->get() < 0) {
        if (kind && errno != ENOENT && errno != ELOOP) *kind = SessionError::io;
        error = "cannot open spilled K/V file";
        return false;
    }
    struct stat stat{};
    if (::fstat(handle->get(), &stat)) {
        if (kind) *kind = SessionError::io;
        error = "cannot stat spilled K/V file";
        return false;
    }
    if (!S_ISREG(stat.st_mode) || stat.st_size < 0) {
        error = "invalid spilled K/V file";
        return false;
    }
    file = {std::move(handle), uint64_t(stat.st_size)};
    return true;
}

inline const ReadFile* cached_read(const std::filesystem::path& directory, uint64_t serial,
                                  std::map<uint64_t, ReadFile>& files, std::string& error, SessionError* kind) {
    if (const auto it = files.find(serial); it != files.end()) return &it->second;
    ReadFile file;
    if (!open_read(spill_kv_path(directory, serial), file, error, kind)) return nullptr;
    return &files.emplace(serial, std::move(file)).first->second;
}

inline bool verify_range(const ReadFile& file, uint64_t start, uint64_t count, uint64_t digest,
                         std::unique_ptr<uint8_t[]>& scratch, std::string& error, SessionError* kind,
                         uint64_t clip = 0, uint64_t* clipped = nullptr) {
    if (start > file.bytes || count > file.bytes - start) {
        error = "truncated or invalid spilled K/V prefix";
        return false;
    }
    if (!scratch) scratch.reset(new uint8_t[block_bytes]);
    SessionHasher hash, prefix;
    for (uint64_t at = 0; at < count;) {
        const size_t n = size_t(std::min<uint64_t>(block_bytes, count - at));
        if (!file.handle->read_at(start + at, scratch.get(), n)) {
            if (kind) *kind = SessionError::io;
            error = "cannot read spilled K/V prefix";
            return false;
        }
        hash.update(scratch.get(), n);
        if (at < clip) prefix.update(scratch.get(), size_t(std::min<uint64_t>(n, clip - at)));
        at += n;
        progress_beat();
    }
    if (hash.digest() != digest) {
        error = "spilled K/V checksum mismatch";
        return false;
    }
    if (clipped) *clipped = prefix.digest();
    return true;
}

class JoinedSource : public ConversationBuffer::ReadOnlySource {
public:
    struct Range { std::shared_ptr<const File> file; size_t end; };
    explicit JoinedSource(std::vector<Range>&& ranges) : ranges_(std::move(ranges)) {}
    size_t prefix() const { return ranges_.back().end; }
    void set_tail(ConversationBuffer&& tail) noexcept { tail_ = std::move(tail); }

    bool visit(uint64_t base, size_t offset, size_t count,
               const ConversationBuffer::ReadOnlyVisitor& fn) const override {
        if (offset < prefix() && count) {
            const size_t span = std::min(count, prefix() - offset);
            std::unique_ptr<uint8_t[]> scratch(new (std::nothrow) uint8_t[std::min(block_bytes, span)]);
            if (!scratch) return false;
            auto range = std::upper_bound(ranges_.begin(), ranges_.end(), offset,
                [](size_t at, const Range& r) { return at < r.end; });
            for (; count && range != ranges_.end(); ++range) {
                while (count && offset < range->end) {
                    const size_t n = std::min({block_bytes, count, range->end - offset});
                    if (!range->file->read_at(base + offset, scratch.get(), n)) return false;
                    progress_beat();
                    if (!fn(scratch.get(), n, offset)) return false;
                    offset += n;
                    count -= n;
                }
            }
        }
        return !count || tail_.visit(offset - prefix(), count, [&](const uint8_t* p, size_t n, size_t at) {
            return fn(p, n, prefix() + at);
        });
    }
private:
    std::vector<Range> ranges_;
    ConversationBuffer tail_;
};

inline std::array<ConversationBuffer*, 5> buffers(ConversationKv& kv) {
    return {&kv.k, &kv.v, &kv.k_scale, &kv.v_scale, &kv.pooled};
}

}  // namespace spill_kv_detail

inline bool spill_kv_inherit(const std::filesystem::path& directory, uint64_t stride,
                             const SpillKvExtents& parent, const std::vector<SessionKvSource>& sources,
                             SpillKvExtents& inherited, std::string& error) {
    using namespace spill_kv_detail;
    error.clear();
    if (parent.empty() || parent.size() != sources.size() || !layout_fits(stride, parent.size())) {
        error = "invalid inherited K/V layout";
        return false;
    }
    try {
        SpillKvExtents pending(parent.size());
        std::map<uint64_t, ReadFile> files;
        std::unique_ptr<uint8_t[]> scratch;
        for (size_t i = 0; i < parent.size(); ++i)
            for (size_t p = 0; p < parent[i].size(); ++p) {
                const auto& source = sources[i];
                const uint64_t limit = source.shared_sizes[p];
                if (limit > source.stable_sizes[p] || limit > source.sizes[p] || limit > stride) {
                    error = "invalid shared K/V prefix";
                    return false;
                }
                uint64_t begin = 0;
                for (const auto& extent : parent[i][p]) {
                    if (begin >= limit) break;
                    if (!extent.file || extent.end <= begin || extent.end > stride) {
                        error = "invalid inherited K/V extent";
                        return false;
                    }
                    if (extent.end > limit) {
                        auto file = cached_read(directory, extent.file, files, error, nullptr);
                        if (!file) return false;
                        uint64_t digest;
                        if (!verify_range(*file, base_offset(stride, i, p) + begin, extent.end - begin,
                                          extent.hash, scratch, error, nullptr, limit - begin, &digest)) return false;
                        pending[i][p].push_back({extent.file, limit, digest});
                        break;
                    }
                    pending[i][p].push_back(extent);
                    begin = extent.end;
                }
            }
        inherited = std::move(pending);
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

// One serialized writer per lineage. The path must be unique and its namespace owns unlinking it.
// The caller makes the directory entry durable when publishing the manifest that references it.
class SpillKvWriter {
public:
    SpillKvWriter(const std::filesystem::path& path, uint64_t stride) : path_(path), stride_(stride) {}
    SpillKvWriter(const std::filesystem::path& path, uint64_t stride, const SpillKvExtents& inherited, uint64_t file_serial)
        : path_(path), stride_(stride), inherited_(inherited), file_serial_(file_serial) {}
    bool owns_file() const noexcept { return file_ != nullptr; }

    bool append(const std::vector<SessionKvSource>& sources, std::vector<SessionKvSource>& tails,
                SpillKvParts& parts, std::string& error) {
        return append_checked(sources, tails, parts, error);
    }

    bool append(const std::vector<SessionKvSource>& sources, std::vector<SessionKvSource>& tails,
                SpillKvExtents& extents, std::string& error) {
        return append_checked(sources, tails, extents, error);
    }

    // Only needed if the caller fails to publish the tail or manifest after a successful append.
    // Reverting never punches any range visible in a previously published snapshot.
    uint64_t rollback() {
        if (before_append_) {
            states_ = std::move(*before_append_);
            before_append_.reset();
            discard_after(states_);
        }
        return unreclaimed_bytes();
    }

    // Conservative logical count for the unpublished ranges a filesystem could not punch.
    uint64_t unreclaimed_bytes() const {
        uint64_t total = 0;
        for (size_t i = 0; i < high_water_.size(); ++i)
            for (size_t p = 0; p < high_water_[i].size(); ++p)
                if (const uint64_t end = written(states_, i, p); high_water_[i][p] > end)
                    total += std::min(high_water_[i][p] - end, UINT64_MAX - total);
        return total;
    }

private:
    template<class Manifest>
    bool append_checked(const std::vector<SessionKvSource>& sources, std::vector<SessionKvSource>& tails,
                        Manifest& manifest, std::string& error) {
        before_append_.reset();
        error.clear();
        try {
            if (append_impl(sources, tails, manifest, error)) return true;
        } catch (const std::exception& e) {
            discard_after(states_);
            error = e.what();
            return false;
        } catch (...) {
            discard_after(states_);
            error = "spilled K/V append failed";
            return false;
        }
        discard_after(states_);
        return false;
    }

    struct PartState {
        // Bytes owned by this writer after the inherited prefix.
        uint64_t bytes = 0;
        SessionHasher hash;
    };
    using States = std::vector<std::array<PartState, 5>>;

    uint64_t inherited_end(size_t i, size_t p) const {
        if (i >= inherited_.size() || inherited_[i][p].empty()) return 0;
        return inherited_[i][p].back().end;
    }

    uint64_t written(const States& states, size_t i, size_t p) const {
        return inherited_end(i, p) + (i < states.size() ? states[i][p].bytes : 0);
    }

    void discard_after(const States& states) {
        if (!file_) return;
        for (size_t i = 0; i < high_water_.size(); ++i)
            for (size_t p = 0; p < high_water_[i].size(); ++p) {
                auto& high = high_water_[i][p];
                const uint64_t keep = written(states, i, p);
                if (high > keep && file_->punch(spill_kv_detail::base_offset(stride_, i, p) + keep, high - keep))
                    high = keep;
            }
    }

    template<class Manifest>
    bool append_impl(const std::vector<SessionKvSource>& sources, std::vector<SessionKvSource>& tails,
                     Manifest& manifest, std::string& error) {
        using namespace spill_kv_detail;
        constexpr bool legacy = std::is_same_v<Manifest, SpillKvParts>;
        if (sources.empty() || !layout_fits(stride_, sources.size()) ||
            (!high_water_.empty() && high_water_.size() != sources.size()) ||
            (!inherited_.empty() && inherited_.size() != sources.size()) || legacy != (file_serial_ == 0)) {
            error = "invalid spilled K/V layout";
            return false;
        }
        if constexpr (!legacy) {
            if (path_.filename() != spill_kv_path({}, file_serial_)) {
                error = "invalid spilled K/V filename";
                return false;
            }
            for (const auto& layer : inherited_)
                for (const auto& part : layer) {
                    uint64_t begin = 0;
                    for (const auto& extent : part) {
                        if (!extent.file || extent.file == file_serial_ || extent.end <= begin || extent.end > stride_) {
                            error = "invalid inherited K/V extent";
                            return false;
                        }
                        begin = extent.end;
                    }
                }
        }

        bool growing = false;
        std::vector<SessionKvSource> pending_tails = sources;
        for (size_t i = 0; i < sources.size(); ++i) {
            const auto& source = sources[i];
            auto& tail = pending_tails[i];
            for (size_t p = 0; p < source.sizes.size(); ++p) {
                const size_t stable = source.stable_sizes[p];
                const uint64_t prior = written(states_, i, p);
                if (stable < prior || stable > stride_ || stable > source.sizes[p] ||
                    (!source.read && source.sizes[p])) {
                    error = "incompatible spilled K/V prefix";
                    return false;
                }
                growing |= stable > prior;
                tail.sizes[p] -= stable;
            }
            tail.read = [read = std::move(tail.read), starts = source.stable_sizes, sizes = tail.sizes]
                    (size_t part, size_t offset, void* dst, size_t count) {
                if (part >= sizes.size() || offset > sizes[part] || count > sizes[part] - offset) return false;
                return !count || read(part, starts[part] + offset, dst, count);
            };
            tail.stable_sizes = {};
            tail.shared_sizes = {};
        }

        States next = states_;
        next.resize(sources.size());
        Manifest pending_manifest;
        if constexpr (!legacy) pending_manifest = inherited_;
        pending_manifest.resize(sources.size());
        std::unique_ptr<uint8_t[]> scratch;
        if (growing) scratch.reset(new uint8_t[block_bytes]);

        high_water_.resize(sources.size());
        const bool created = !file_ && (legacy || growing);
        if (created) {
            // Allocate the wrapper before opening so no exception can leave an unowned descriptor.
            file_ = std::make_unique<File>();
            file_->open(path_, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
            if (file_->get() < 0) {
                const int reason = errno;
                file_.reset();
                error = std::string("cannot create spilled K/V file: ") + std::strerror(reason);
                return false;
            }
        }

        for (size_t i = 0; i < sources.size(); ++i)
            for (size_t p = 0; p < sources[i].sizes.size(); ++p) {
                const auto& source = sources[i];
                auto& state = next[i][p];
                const size_t end = source.stable_sizes[p];
                const uint64_t base = base_offset(stride_, i, p);
                size_t at = size_t(written(next, i, p));
                while (at < end) {
                    const size_t n = std::min(block_bytes, end - at);
                    if (!source.read(p, at, scratch.get(), n)) {
                        if (source.error) error = source.error();
                        if (error.empty()) error = "cannot read spilled K/V source";
                        return false;
                    }
                    if (!file_->write_at(base, at, scratch.get(), n, high_water_[i][p])) {
                        error = std::string("cannot append spilled K/V: ") + std::strerror(errno);
                        return false;
                    }
                    state.hash.update(scratch.get(), n);
                    state.bytes += n;
                    at += n;
                    progress_beat();
                }
                if constexpr (legacy) {
                    pending_manifest[i][p] = {state.bytes, state.bytes ? state.hash.digest() : 0};
                } else if (state.bytes) {
                    pending_manifest[i][p].push_back({file_serial_, at, state.hash.digest()});
                }
            }
        if ((growing || created) && !file_->flush()) {
            error = std::string("cannot flush spilled K/V: ") + std::strerror(errno);
            return false;
        }

        before_append_ = std::move(states_);
        states_ = std::move(next);
        tails = std::move(pending_tails);
        manifest = std::move(pending_manifest);
        return true;
    }

    std::filesystem::path path_;
    uint64_t stride_;
    SpillKvExtents inherited_;
    uint64_t file_serial_ = 0;
    std::unique_ptr<spill_kv_detail::File> file_;
    States states_;
    std::optional<States> before_append_;
    std::vector<std::array<uint64_t, 5>> high_water_;
};

namespace spill_kv_detail {

template<class Manifest>
bool restore(const std::filesystem::path& path, uint64_t stride, const Manifest& manifest,
             SavedConversation& image, std::string& error, SessionError* kind) {
    constexpr bool legacy = std::is_same_v<Manifest, SpillKvParts>;
    if (kind) *kind = SessionError::invalid;
    if (manifest.empty() || manifest.size() != image.kv.size() || !layout_fits(stride, manifest.size())) {
        error = "invalid spilled K/V directory";
        return false;
    }

    try {
        ReadFile legacy_file;
        if constexpr (legacy) {
            if (!open_read(path, legacy_file, error, kind)) return false;
        }
        std::map<uint64_t, ReadFile> files;
        std::vector<std::array<std::shared_ptr<JoinedSource>, 5>> merged(manifest.size());
        std::unique_ptr<uint8_t[]> scratch;
        for (size_t i = 0; i < manifest.size(); ++i) {
            const auto tails = buffers(image.kv[i]);
            for (size_t p = 0; p < tails.size(); ++p) {
                SpillKvExtent legacy_extent;
                std::span<const SpillKvExtent> extents;
                if constexpr (legacy) {
                    const auto& part = manifest[i][p];
                    if (!part.bytes) {
                        if (part.hash) {
                            error = "invalid empty spilled K/V prefix";
                            return false;
                        }
                        continue;
                    }
                    legacy_extent = {1, part.bytes, part.hash};
                    extents = {&legacy_extent, 1};
                } else {
                    extents = manifest[i][p];
                }
                if (extents.empty()) continue;
                if (extents.back().end > SIZE_MAX - tails[p]->size()) {
                    error = "invalid spilled K/V prefix size";
                    return false;
                }
                std::vector<JoinedSource::Range> ranges;
                ranges.reserve(extents.size());
                const uint64_t base = base_offset(stride, i, p);
                uint64_t begin = 0;
                for (const auto& extent : extents) {
                    if (!extent.file || extent.end <= begin || extent.end > stride) {
                        error = "truncated or invalid spilled K/V prefix";
                        return false;
                    }
                    const ReadFile* file = &legacy_file;
                    if constexpr (!legacy) file = cached_read(path, extent.file, files, error, kind);
                    if (!file || !verify_range(*file, base + begin, extent.end - begin, extent.hash,
                                               scratch, error, kind)) return false;
                    ranges.push_back({file->handle, size_t(extent.end)});
                    begin = extent.end;
                }
                merged[i][p] = std::make_shared<JoinedSource>(std::move(ranges));
            }
        }

        for (size_t i = 0; i < manifest.size(); ++i) {
            const auto tails = buffers(image.kv[i]);
            for (size_t p = 0; p < tails.size(); ++p) {
                auto& joined = merged[i][p];
                if (!joined) continue;
                const size_t bytes = joined->prefix() + tails[p]->size();
                joined->set_tail(std::move(*tails[p]));
                *tails[p] = ConversationBuffer::from_file(std::move(joined), base_offset(stride, i, p), bytes);
            }
        }
        if (kind) *kind = SessionError::none;
        return true;
    } catch (const std::bad_alloc&) {
        if (kind) *kind = SessionError::memory;
        error = "not enough RAM to open spilled K/V";
        return false;
    } catch (const std::exception& e) {
        if (kind) *kind = SessionError::io;
        error = e.what();
        return false;
    }
}

}  // namespace spill_kv_detail

inline bool spill_kv_restore(const std::filesystem::path& path, uint64_t stride, const SpillKvParts& parts,
                             SavedConversation& image, std::string& error, SessionError* kind = nullptr) {
    return spill_kv_detail::restore(path, stride, parts, image, error, kind);
}

inline bool spill_kv_restore(const std::filesystem::path& directory, uint64_t stride, const SpillKvExtents& extents,
                             SavedConversation& image, std::string& error, SessionError* kind = nullptr) {
    return spill_kv_detail::restore(directory, stride, extents, image, error, kind);
}

#else
class SpillKvWriter {
public:
    SpillKvWriter(const std::filesystem::path&, uint64_t) {}
    SpillKvWriter(const std::filesystem::path&, uint64_t, const SpillKvExtents&, uint64_t) {}
    bool owns_file() const noexcept { return false; }
    bool append(const std::vector<SessionKvSource>&, std::vector<SessionKvSource>&, SpillKvParts&, std::string& error) {
        error = "spilled K/V sidecars are unavailable";
        return false;
    }
    bool append(const std::vector<SessionKvSource>&, std::vector<SessionKvSource>&, SpillKvExtents&, std::string& error) {
        error = "spilled K/V sidecars are unavailable";
        return false;
    }
    uint64_t rollback() { return 0; }
    uint64_t unreclaimed_bytes() const { return 0; }
};

inline bool spill_kv_restore(const std::filesystem::path&, uint64_t, const SpillKvParts&, SavedConversation&,
                             std::string& error, SessionError* kind = nullptr) {
    if (kind) *kind = SessionError::invalid;
    error = "spilled K/V sidecars are unavailable";
    return false;
}

inline bool spill_kv_restore(const std::filesystem::path&, uint64_t, const SpillKvExtents&, SavedConversation&,
                             std::string& error, SessionError* kind = nullptr) {
    if (kind) *kind = SessionError::invalid;
    error = "spilled K/V sidecars are unavailable";
    return false;
}

inline bool spill_kv_inherit(const std::filesystem::path&, uint64_t, const SpillKvExtents&,
                             const std::vector<SessionKvSource>&, SpillKvExtents&, std::string& error) {
    error = "spilled K/V sidecars are unavailable";
    return false;
}
#endif

}  // namespace strata::core
