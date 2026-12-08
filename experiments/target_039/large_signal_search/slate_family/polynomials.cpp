// Conditional set likelihood with separate within-category and within-SID pair factors.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

constexpr int Limit = 8;
using Poly = std::array<double, Limit + 1>;

Poly unit() {
    Poly p{};
    p[0] = 1.;
    return p;
}

void append(Poly& p, double w, int k) {
    for (int j = k; j > 0; --j) p[j] += w * p[j - 1];
}

Poly convolve(const Poly& a, const Poly& b, int k) {
    Poly out{};
    for (int i = 0; i <= k; ++i)
        for (int j = 0; j <= k - i; ++j)
            out[i + j] += a[i] * b[j];
    return out;
}

Poly pair_factors(double theta, int k) {
    Poly out{};
    for (int j = 0; j <= k; ++j) out[j] = std::exp(theta * j * (j - 1) / 2.);
    return out;
}

struct Topic {
    int first, last;
    Poly poly;
};

struct Category {
    std::vector<Topic> topics;
    Poly poly;
};

std::vector<Category> make(const double* w, const int32_t* category, const int32_t* topic,
                           int n, int k, const Poly& a, const Poly& b) {
    std::vector<Category> entries;
    for (int lo = 0; lo < n;) {
        int stop = lo + 1;
        while (stop < n && category[stop] == category[lo]) ++stop;
        Category entry;
        entry.poly = unit();
        for (int left = lo; left < stop;) {
            int right = left + 1;
            while (right < stop && topic[right] == topic[left]) ++right;
            Poly p = unit();
            for (int x = left; x < right; ++x) append(p, w[x], std::min(k, x - left + 1));
            for (int j = 2; j <= k; ++j) p[j] *= b[j];
            entry.topics.push_back({left, right, p});
            entry.poly = convolve(entry.poly, p, k);
            left = right;
        }
        for (int j = 2; j <= k; ++j) entry.poly[j] *= a[j];
        entries.push_back(std::move(entry));
        lo = stop;
    }
    return entries;
}

std::vector<double> weights(const double* score, int n, double temperature) {
    const double high = *std::max_element(score, score + n);
    std::vector<double> w(n);
    for (int j = 0; j < n; ++j) w[j] = std::exp(temperature * (score[j] - high));
    return w;
}

extern "C" void losses(int count, const int32_t* offsets, const double* scores,
                       const int32_t* cat, const int32_t* topic, const int32_t* target,
                       double tau_single, double tau_multi, double theta_cat,
                       double theta_topic, double* out) {
    const auto a = pair_factors(theta_cat, Limit);
    const auto b = pair_factors(theta_topic, Limit);
    #pragma omp parallel for schedule(static)
    for (int q = 0; q < count; ++q) {
        const int start = offsets[q], stop = offsets[q + 1];
        const int n = stop - start;
        int k = 0;
        for (int j = start; j < stop; ++j) k += target[j];
        if (k > Limit) { out[q] = -1.; continue; }
        const auto w = weights(scores + start, n, k == 1 ? tau_single : tau_multi);
        const auto cats = make(w.data(), cat + start, topic + start, n, k, a, b);
        auto joint = unit();
        int cat_pairs = 0, topic_pairs = 0;
        double log_weight = 0.;
        for (const auto& g : cats) {
            joint = convolve(joint, g.poly, k);
            int nk = 0;
            for (const auto& t : g.topics) {
                int nt = 0;
                for (int j = t.first; j < t.last; ++j) {
                    if (target[start + j]) { ++nt; log_weight += std::log(w[j]); }
                }
                nk += nt;
                topic_pairs += nt * (nt - 1) / 2;
            }
            cat_pairs += nk * (nk - 1) / 2;
        }
        out[q] = (std::log(joint[k]) - log_weight - theta_cat * cat_pairs -
                  theta_topic * topic_pairs) / k;
    }
}

template <typename Group>
std::vector<Poly> prefixes(const std::vector<Group>& part, int k, bool reverse) {
    std::vector<Poly> out(part.size() + 1);
    out[0] = unit();
    for (std::size_t t = 0; t < part.size(); ++t) {
        const auto j = reverse ? part.size() - t - 1 : t;
        out[t + 1] = convolve(out[t], part[j].poly, k);
    }
    return out;
}

extern "C" void predict(int count, const int32_t* offsets, const double* scores,
                        const int32_t* cat, const int32_t* topic, const double* mass,
                        double tau_single, double tau_multi, double theta_cat,
                        double theta_topic, double* result) {
    const auto a = pair_factors(theta_cat, Limit);
    const auto b = pair_factors(theta_topic, Limit);
    #pragma omp parallel for schedule(static)
    for (int q = 0; q < count; ++q) {
        const int start = offsets[q], stop = offsets[q + 1];
        const int n = stop - start;
        const int k = std::min(n, Limit);
        const auto w = weights(scores + start, n, tau_multi);
        const auto w1 = weights(scores + start, n, tau_single);
        double z1 = 0., zm = 0.;
        for (int j = 0; j < n; ++j) { z1 += w1[j]; zm += w[j]; }
        const auto* prob = mass + q * (Limit + 1);
        const auto cats = make(w.data(), cat + start, topic + start, n, k, a, b);
        const auto hi = prefixes(cats, k, false);
        const auto lo = prefixes(cats, k, true);
        for (std::size_t j = 0; j < cats.size(); ++j) {
            const auto others = convolve(hi[j], lo[cats.size() - j - 1], k);
            const auto& topics = cats[j].topics;
            const auto left = prefixes(topics, k, false);
            const auto right = prefixes(topics, k, true);
            for (std::size_t h = 0; h < topics.size(); ++h) {
                const auto local = convolve(left[h], right[topics.size() - h - 1], k);
                const auto [first, last, unused] = topics[h];
                const int nlocal = last - first;
                std::vector<Poly> before(nlocal + 1), after(nlocal + 1);
                before[0] = after[0] = unit();
                for (int l = 0; l < nlocal; ++l) {
                    before[l + 1] = before[l];
                    after[l + 1] = after[l];
                    append(before[l + 1], w[first + l], std::min(k, l + 1));
                    append(after[l + 1], w[last - l - 1], std::min(k, l + 1));
                }
                for (int l = 0; l < nlocal; ++l) {
                    const int i = first + l;
                    const auto excluded = convolve(before[l], after[nlocal - l - 1], k - 1);
                    Poly joint{};
                    for (int t = 1; t <= k; ++t) joint[t] = w[i] * excluded[t - 1] * b[t];
                    joint = convolve(joint, local, k);
                    for (int t = 2; t <= k; ++t) joint[t] *= a[t];
                    joint = convolve(joint, others, k);
                    double val = prob[0] * w1[i] / z1 + prob[Limit] * w[i] / zm;
                    for (int t = 2; t <= k; ++t) {
                        if (prob[t - 1] > 0.) val += prob[t - 1] * joint[t] / hi.back()[t];
                    }
                    result[start + i] = val;
                }
            }
        }
    }
}
