#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::program {

inline int64_t message_checkpoint_boundary(const std::vector<int64_t>& ids, int64_t resume,
        int64_t turn_at, int64_t turn_token, int64_t min_prefix = 8192, int64_t max_tail = 1024) {
    if (resume < 0 || turn_token < 0 || turn_at <= resume || turn_at >= int64_t(ids.size()) ||
        ids[std::size_t(turn_at)] != turn_token || min_prefix < 0 || max_tail <= 0) return -1;
    for (int64_t i = turn_at - 1; i > resume; --i) {
        if (turn_at - i > max_tail) return -1;
        if (ids[std::size_t(i)] == turn_token) return i >= min_prefix ? i : -1;
    }
    return -1;
}

// Leave a little room for the chat template to change the end of a long prompt.
// Do not stop inside a run of vision rows.
inline int64_t spill_prompt_fallback_boundary(const std::vector<int64_t>& ids, int64_t read_from,
                                              int64_t image_pad) {
    constexpr int64_t min_prefix = 8192;
    constexpr int64_t tail_tokens = 16;
    int64_t cut = int64_t(ids.size()) - 1 - tail_tokens;
    while (cut > read_from && cut >= min_prefix && ids[std::size_t(cut)] == image_pad) --cut;
    return cut >= min_prefix && cut > read_from ? cut : -1;
}

} // namespace strata::program
