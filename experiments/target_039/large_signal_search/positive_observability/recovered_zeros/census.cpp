#include <cstdint>
#include <unordered_map>

struct Event {
    int count = 0, slot = -1;
    bool already_present = false, duplicate = false;
};

extern "C" void match_candidates(int menus, const int* offset, const int* ids,
        const int8_t* category, const int* context, const int* prev_slots, const int* next_slots,
        const int16_t* lengths, const uint64_t* tokens, int16_t* event_slots) {
    for (int d = 0; d < menus; ++d) {
        const int* c = context + 8*d;
        if (c[6] != 1 || c[4] <= 0) continue;
        int a = prev_slots[d], b = next_slots[d], added = c[4], shared = c[5];
        const uint64_t* old = tokens + int64_t(a)*256;
        const uint64_t* next = tokens + int64_t(b)*256;
        std::unordered_map<int, Event> events;
        for (int j = 0; j < added; ++j) {
            auto& e = events[uint32_t(next[j])];
            ++e.count;
            e.slot = j;
        }
        auto acknowledge = [&](uint64_t token) {
            auto it = events.find(uint32_t(token));
            if (it != events.end()) it->second.already_present = true;
        };
        for (int j = 0; j < lengths[a]; ++j) acknowledge(old[j]);
        for (int j = added+shared; j < lengths[b]; ++j) acknowledge(next[j]);
        for (int k = offset[d]; k < offset[d+1]; ++k) {
            auto it = events.find(ids[k]);
            if (it == events.end()) continue;
            auto& e = it->second;
            if (e.count != 1 || e.already_present) continue;
            if (e.duplicate) {
                event_slots[e.slot] = -1;
            } else {
                int j = e.slot;
                if (int((next[j] >> 32) & 255) == int(category[k])) event_slots[k] = j;
                e.duplicate = true;
                e.slot = k;
            }
        }
    }
}
