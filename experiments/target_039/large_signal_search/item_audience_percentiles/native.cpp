#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

constexpr int keep = 24;
constexpr int channels = 5;

static uint32_t hash(uint32_t value) {
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    value *= 0x846ca68bu;
    return value ^ (value >> 16);
}

extern "C" void collect(int rows, const int* slots, const int* feed, const int* time,
                        const float* observed, int* counts, uint32_t* priorities,
                        int* timestamps, float* bank) {
    for (int row = 0; row < rows; row++) {
        const int item = slots[row];
        if (item < 0) continue;
        const int count = counts[item]++;
        const auto new_priority = hash(uint32_t(feed[row]) ^ hash(uint32_t(item)));
        uint32_t* previous = priorities + size_t(item) * keep;
        int slot = count;
        if (count >= keep) {
            slot = int(std::max_element(previous, previous + keep) - previous);
            if (new_priority >= previous[slot]) continue;
        }
        const auto index = size_t(item) * keep + slot;
        previous[slot] = new_priority;
        timestamps[index] = time[row];
        std::copy_n(observed + row * channels, channels, bank + index * channels);
    }
}

static double comparison(double current, double old) {
    return current == old ? .5 : double(current > old);
}

extern "C" void derive(int rows, const int* slots, const int* now, const float* query,
                       const int* counts, const int* timestamps, const float* bank,
                       float* output) {
    for (int row = 0; row < rows; row++) {
        float* out = output + size_t(row) * 14;
        std::fill(out, out + 14, std::numeric_limits<float>::quiet_NaN());
        const int item = slots[row];
        if (item < 0 || counts[item] == 0) continue;
        const int count = std::min(counts[item], keep);
        const float* current = query + size_t(row) * channels;
        for (int channel = 0; channel < 3; channel++) {
            const int col = channel * 2;
            if (!std::isfinite(current[col])) continue;
            const int context = col == 2 ? 1 : 2;
            double sum = 0, sum_squares = 0, sum_weight = 0, weighted_sum = 0;
            double above = 0, weighted_above = 0;
            int valid = 0;
            for (int visitor = 0; visitor < count; visitor++) {
                const auto index = size_t(item) * keep + visitor;
                const float* donor = bank + index * channels;
                const double value = donor[col];
                if (!std::isfinite(value)) continue;
                const bool have_context = std::isfinite(current[context]) && std::isfinite(donor[context]);
                const double gap = have_context ? std::abs(double(current[context]) - donor[context]) : .2;
                const double days = (double(now[row]) - timestamps[index]) / 86400.;
                const double weight = std::exp(-std::log(2.) * days / 4. - gap / .15);
                const double cmp = comparison(current[col], value);
                sum_weight += weight;
                above += cmp;
                weighted_above += cmp * weight;
                weighted_sum += value * weight;
                sum += value;
                sum_squares += value * value;
                valid++;
            }
            if (!valid) continue;
            const double mean = sum / valid;
            const double sd = std::sqrt(std::max(0., sum_squares / valid - mean * mean));
            out[4 * channel] = float((above + .5) / (valid + 1) - .5);
            out[4 * channel + 1] = float(weighted_above / sum_weight - .5);
            out[4 * channel + 2] = float((current[col] - mean) / (sd + .09));
            out[4 * channel + 3] = float(current[col] - weighted_sum / sum_weight);
        }
        if (!std::isfinite(current[0]) || !std::isfinite(current[2])) continue;
        double above = 0, sum = 0;
        int valid = 0;
        const double difference = double(current[0]) - current[2];
        for (int visitor = 0; visitor < count; visitor++) {
            const float* donor = bank + (size_t(item) * keep + visitor) * channels;
            if (!std::isfinite(donor[0]) || !std::isfinite(donor[2])) continue;
            const double old = double(donor[0]) - donor[2];
            above += comparison(difference, old);
            sum += old;
            valid++;
        }
        if (valid) {
            out[12] = float((above + .5) / (valid + 1) - .5);
            out[13] = float(difference - sum / valid);
        }
    }
}
