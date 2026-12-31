#pragma once

#include <condition_variable>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>

namespace strata::core {

// One write in flight and one replacement. A newer snapshot of the same live
// prefix subsumes the pending one. Work never holds the queue lock during I/O.
template <class Snapshot>
class ConversationRecorder {
public:
    explicit ConversationRecorder(std::function<void(Snapshot)> write)
        : thread_([this, write = std::move(write)] {
              std::unique_lock lock(mu_);
              for (;;) {
                  cv_.wait(lock, [&] { return pending_ || stopping_; });
                  if (!pending_) return;
                  auto snapshot = std::move(*pending_);
                  pending_.reset();
                  busy_ = true;
                  lock.unlock();
                  write(std::move(snapshot));
                  lock.lock();
                  busy_ = false;
                  cv_.notify_all();
              }
          }) {}

    ~ConversationRecorder() {
        {
            std::lock_guard lock(mu_);
            stopping_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }

    bool has_pending() const {
        std::lock_guard lock(mu_);
        return pending_.has_value();
    }

    bool active() const {
        std::lock_guard lock(mu_);
        return busy_ || pending_.has_value();
    }

    void submit(Snapshot snapshot) {
        std::optional<Snapshot> replaced;
        {
            std::lock_guard lock(mu_);
            replaced.swap(pending_);
            pending_.emplace(std::move(snapshot));
        }
        cv_.notify_all();
    }

    bool drain() {
        std::unique_lock lock(mu_);
        const bool waited = busy_ || pending_.has_value();
        cv_.wait(lock, [&] { return !busy_ && !pending_; });
        return waited;
    }

private:
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::optional<Snapshot> pending_;
    bool busy_ = false;
    bool stopping_ = false;
    std::thread thread_;
};

}  // namespace strata::core
