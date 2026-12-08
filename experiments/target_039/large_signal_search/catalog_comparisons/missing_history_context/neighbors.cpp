#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>

static int depth_band(int position) {
    return (position >= 16) + (position >= 64);
}

// A repeated anchor may be used at its next occurrence if the first has no eligible neighbor.
extern "C" int64_t collect(
    int num_feeds, int vocab_size, const int* lookup, const int* offsets,
    const int* feed, const int* uid, const int* timestamp, const int* item,
    const int8_t* category, const int8_t* type, const int8_t* source,
    const int* item_index, const char* output) {
    FILE* file = std::fopen(output, "wb");
    if (!file) return -1;
    int64_t count = 0;
    for (int row = 0; row < num_feeds; ++row) {
        const int begin = offsets[row], end = offsets[row+1];
        std::vector<int> completed;
        for (int p = begin; p < end; ++p) {
            if (item[p] <= 0 || item[p] >= vocab_size || lookup[item[p]] < 0
                || std::find(completed.begin(),completed.end(),item[p]) != completed.end())
                continue;
            std::array<int,16> record{};
            record[0] = lookup[item[p]];
            record[1] = uid[row];
            record[2] = timestamp[row];
            record[3] = feed[row];
            record[4] = category[p];
            record[5] = 256*int(type[p]) + int(source[p]);
            record[6] = p-begin;
            std::array<int,4> seen{};
            int used = 0;
            for (int gap=1; gap<=16 && used<4; ++gap) {
                for (int direction : {-1,1}) {
                    const int q = p+direction*gap;
                    if (q<begin || q>=end || used>=4 || item_index[q]<0 || item[q]==item[p]
                        || category[q]!=category[p] || type[q]!=type[p] || source[q]!=source[p]
                        || depth_band(q-begin)!=depth_band(p-begin))
                        continue;
                    if (std::find(seen.begin(),seen.begin()+used,item[q])!=seen.begin()+used)
                        continue;
                    seen[used] = item[q];
                    record[8+used] = item_index[q];
                    record[12+used] = gap;
                    ++used;
                }
            }
            if (!used) continue;
            completed.push_back(item[p]);
            record[7] = used;
            if (std::fwrite(record.data(),sizeof(int),record.size(),file) != record.size()) {
                std::fclose(file);
                return -2;
            }
            ++count;
        }
    }
    std::fclose(file);
    return count;
}
