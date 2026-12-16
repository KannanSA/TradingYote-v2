#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <random>
#include <string_view>

namespace ty {
// Marsaglia polar sampling with explicit draw order across libc++ and libstdc++.
struct Normal {
    double spare{};
    bool hasSpare{};
    double operator()(std::mt19937_64 &rng) {
        if (hasSpare) {
            hasSpare = false;
            return spare;
        }
        auto draw = [&] { return std::ldexp(double(rng()), -63) - 1.0; };
        for (;;) {
            const double x = draw();
            const double y = draw();
            const double r = x * x + y * y;
            if (r > 0 && r < 1) {
                const double scale = std::sqrt((-2.0 / r) * std::log(r));
                hasSpare = true;
                spare = scale * y;
                return scale * x;
            }
        }
    }
};
using Time = int64_t;
inline Time now() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}
inline Time nanos() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
constexpr std::array<const char *, 2> symbols{"BTCUSDT", "ETHUSDT"};
constexpr std::array<double, 2> lots{0.001, 0.03};

template <class T, size_t N> class Spsc {
    static_assert((N & (N - 1)) == 0 && std::atomic<size_t>::is_always_lock_free);
    alignas(64) std::atomic<size_t> head{0};
    alignas(64) std::atomic<size_t> tail{0};
    alignas(64) std::array<T, N> slots{};

  public:
    bool push(const T &v) {
        auto h = head.load(std::memory_order_relaxed);
        if (h - tail.load(std::memory_order_acquire) == N)
            return false;
        slots[h & (N - 1)] = v;
        head.store(h + 1, std::memory_order_release);
        return true;
    }
    bool pop(T &v) {
        auto t = tail.load(std::memory_order_relaxed);
        if (t == head.load(std::memory_order_acquire))
            return false;
        v = slots[t & (N - 1)];
        tail.store(t + 1, std::memory_order_release);
        return true;
    }
};
struct Level {
    double px{}, qty{};
};
using Depth = std::array<Level, 10>;
struct alignas(64) Tick {
    Time us{};
    int sym{};
    uint64_t seq{};
    double trade{}, flow{}; // positive for buyer-initiated volume
    Depth bids{}, asks{};
    double mid() const { return (asks[0].px + bids[0].px) * .5; }
    bool valid() const {
        if (us <= 0 || sym < 0 || sym > 1 || seq == 0 || !std::isfinite(flow) || std::abs(flow) > 1e6 ||
            !std::isfinite(trade) || trade < 0 || trade > 1e8 || (flow != 0 && trade == 0) ||
            asks[0].px <= bids[0].px)
            return false;
        for (size_t i = 0; i < 10; i++) {
            for (auto l : {asks[i], bids[i]})
                if (!(l.px > 0 && l.px < 1e8 && l.qty > 0 && l.qty < 1e8))
                    return false;
            if (i && (asks[i].px <= asks[i - 1].px || bids[i].px >= bids[i - 1].px))
                return false;
        }
        return true;
    }
};
template <bool Bid> struct Side {
    std::array<Level, 8192> data{};
    size_t count{};
    bool set(Level l) {
        if (!(l.px > 0 && l.qty >= 0 && std::isfinite(l.px) && std::isfinite(l.qty)))
            return false;
        auto end = data.begin() + count;
        auto pos = std::lower_bound(data.begin(), end, l.px,
                                    [](Level a, double p) { return Bid ? a.px > p : a.px < p; });
        if (pos != end && pos->px == l.px) {
            if (l.qty == 0) {
                std::move(pos + 1, end, pos);
                --count;
            } else
                *pos = l;
        } else if (l.qty) {
            if (count == data.size())
                return false;
            std::move_backward(pos, end, end + 1);
            *pos = l;
            ++count;
        }
        return true;
    }
    double best() const { return count ? data[0].px : 0; }
};
enum class Update { Applied, Stale, Gap };
struct Book {
    Side<true> bids;
    Side<false> asks;
    uint64_t seq{};
    void reset(uint64_t id) {
        bids.count = asks.count = 0;
        seq = id;
    }
    template <class B, class A> Update diff(uint64_t first, uint64_t last, const B &b, const A &a) {
        if (seq && last <= seq)
            return Update::Stale;
        if (!seq || first > seq + 1 || first > last) {
            seq = 0;
            return Update::Gap;
        }
        for (auto l : b)
            if (!bids.set(l))
                seq = 0;
        for (auto l : a)
            if (!asks.set(l))
                seq = 0;
        if (!seq || !bids.count || !asks.count || bids.best() >= asks.best()) {
            seq = 0;
            return Update::Gap;
        }
        seq = last;
        return Update::Applied;
    }
    bool copy(Tick &t) const {
        if (!seq || bids.count < 10 || asks.count < 10)
            return false;
        std::copy_n(bids.data.begin(), 10, t.bids.begin());
        std::copy_n(asks.data.begin(), 10, t.asks.begin());
        t.seq = seq;
        return true;
    }
};
using Input = std::array<float, 8>;
struct Features {
    double previous{}, vol{}, signedFlow{}, volume{}, bucket{}, net{}, vpin{};
    std::array<double, 20> history{};
    size_t n{};
    Input operator()(const Tick &t) {
        double b = 0, a = 0;
        Input x{};
        for (size_t i = 0; i < 10; i++) {
            b += t.bids[i].qty;
            a += t.asks[i].qty;
            if (i == 0 || i == 4 || i == 9)
                x[i == 0 ? 0 : i == 4 ? 1 : 2] = float((b - a) / (b + a));
        }
        const double mid = t.mid(), spread = t.asks[0].px - t.bids[0].px;
        const double micro = (t.bids[0].qty * t.asks[0].px + t.asks[0].qty * t.bids[0].px) /
                             (t.bids[0].qty + t.asks[0].qty);
        double ret = previous ? 1e4 * std::log(mid / previous) : 0;
        previous = mid;
        vol = .94 * vol + .06 * ret * ret;
        signedFlow = .9 * signedFlow + t.flow;
        volume = .9 * volume + std::abs(t.flow);
        double left = std::abs(t.flow), size = t.sym ? 10. : .5;
        while (left > 0) {
            double take = std::min(size - bucket, left);
            net += std::copysign(take, t.flow);
            bucket += take;
            left -= take;
            if (bucket >= size - 1e-12) {
                vpin -= history[n % 20];
                history[n % 20] = std::abs(net) / size;
                vpin += history[n++ % 20];
                bucket = net = 0;
            }
        }
        x[3] = float(1e4 * (micro - mid) / mid);
        x[4] = float(1e4 * spread / mid);
        x[5] = float(std::sqrt(vol));
        x[6] = float(signedFlow / (volume + 1e-12));
        x[7] = float(vpin / std::max<size_t>(1, std::min<size_t>(n, 20)));
        return x;
    }
};
} // namespace ty
