#pragma once
#include "market.hpp"
#include <random>

namespace ty {
struct Histogram {
    std::array<uint64_t, 4097> bins{};
    uint64_t n{};
    void add(Time ns) {
        ++bins[std::clamp<Time>((ns + 99) / 100, 0, 4096)];
        ++n;
    }
    double percentile(double p) const {
        if (!n)
            return 0;
        uint64_t rank = std::ceil(p * n);
        for (size_t i = 0; i < bins.size(); i++) {
            if (rank <= bins[i])
                return double(i) / 10;
            rank -= bins[i];
        }
        return 0;
    }
};
struct Bucket {
    double remaining = 10;
    Time last{};
    bool take(Time t) {
        if (t < last)
            return false;
        remaining = std::min(10., remaining + (t - last) * 5e-6);
        last = t;
        if (remaining < 1)
            return false;
        --remaining;
        return true;
    }
};
enum class State { Pending, Open, PartiallyFilled, Filled, Canceled, Rejected };
struct alignas(64) Order {
    uint64_t id{};
    int sym{};
    double qty{}, limit{}, filled{}, ahead{};
    Time sent{}, arrival{};
    bool passive{}, exit{}, canceling{};
    State state = State::Canceled;
    bool active() const {
        return state == State::Open || state == State::Pending || state == State::PartiallyFilled;
    }
    double left() const { return std::abs(qty) - filled; }
};
struct Report {
    uint64_t id{};
    int sym{};
    State state{};
    double amount{}, px{}, fee{};
    Time us{};
};
struct Fill {
    uint64_t id{};
    Time us{};
    int sym{};
    double qty{}, px{}, fee{};
};
struct Account {
    double position{}, basis{}, realized{}, mark{}, startPnL{};
    Time opened{};
    double unrealized() const { return position * (mark - basis); }
    double total() const { return realized + unrealized(); }
    void fill(double q, double price, double fee, Time ts) {
        if (q > 0) {
            if (!position) {
                opened = ts;
                startPnL = realized;
            }
            basis = (position * basis + price * q) / (position + q);
        } else
            realized += (-q) * (price - basis);
        realized -= fee;
        position += q;
        if (std::abs(position) < 1e-10)
            position = basis = 0;
    }
};
struct Risk {
    std::atomic<bool> killed{false};
    Bucket rate, liquidationRate;
    Time day = -1, window = -1;
    double peak{}, drawdown{}, worst{};
    struct High {
        Time sec = -1;
        double pnl{};
    };
    std::array<High, 60> highs{};
    unsigned orders{}, trades{};
    void kill() { killed.store(true, std::memory_order_release); }
    void mark(Time ts, double equity) {
        if (!std::isfinite(equity)) {
            kill();
            return;
        }
        auto d = ts / 86400000000LL;
        if (day != d) {
            day = d;
            peak = equity;
        }
        peak = std::max(peak, equity);
        drawdown = peak - equity;
        worst = std::max(worst, drawdown);
        auto sec = ts / 1000000;
        auto &h = highs[sec % 60];
        if (h.sec != sec)
            h = {sec, equity};
        h.pnl = std::max(h.pnl, equity);
        if (drawdown >= 100)
            kill();
        for (auto p : highs)
            if (p.sec >= 0 && sec - p.sec < 60 && p.pnl - equity >= 30)
                kill();
        if (sec / 60 != window) {
            window = sec / 60;
            orders = trades = 0;
        }
    }
    bool allow(const Order &o, const Account &a, Time ts) {
        if (o.sym < 0 || o.sym > 1 || !std::isfinite(o.qty) || !std::isfinite(a.position) ||
            !(a.mark > 0 && o.limit > 0 && std::abs(o.limit / a.mark - 1) <= .005) || o.qty == 0)
            return false;
        double next = a.position + o.qty;
        if (next < -1e-10)
            return false;
        // Emergency IOC is sell-only, capped at the outstanding long inventory.
        if (o.exit)
            return killed.load() && o.qty < 0 && liquidationRate.take(ts);
        if (killed.load() || next > (o.sym ? .15 : .005) || next * std::max(a.mark, o.limit) > 500 ||
            std::abs(o.qty) * o.limit > 500 || orders >= 20 * (1 + trades) || !rate.take(ts))
            return false;
        ++orders;
        return true;
    }
};
struct Config {
    double network = 150, matching = 50, sigma = .3, maker = 1, taker = 3, slip = .2, queue = 1,
           threshold = .68, stopBps = 30., takeBps = 60.;
    bool passive = true, enabled = true, single = true;
    // Anti-churn & execution guards (legacy-equivalent defaults for unit/audit parity)
    Time closeCooldownUs = 0;       // Post-close entry cooldown (us); 0 = off
    Time stopCooldownUs = 0;        // Post-stop-loss entry cooldown (us); max with closeCooldownUs
    Time minHoldUs = 2000000;       // Min hold before signal-flip exit (us); <= 0 = off
    Time maxHoldUs = 300000000;     // Forced protective timeout exit (us); <= 0 = disabled
    Time orderTtlUs = 1500000;      // Resting order cancel TTL (us); <= 0 = disabled
    double exitThreshold = 0.;      // >0: explicit exit p<exitThreshold; 0: 1-threshold; <0: off
    double maxSpreadBps = 0.;       // Max top-of-book spread (bps) for new entries; <= 0 = off
    int confirmTicks = 1;           // Consecutive ticks required for non-protective signal
    bool makerOnly = false;         // When passive=true, suppress |score-0.5|>=0.37 taker upgrade
};
struct Strategy {
    double signal(float p, const Account &a, int sym, const Config &c) const {
        if (!c.enabled)
            return 0;
        if (a.position > 0) {
            const double exitLo = c.exitThreshold > 0 ? c.exitThreshold
                                : c.exitThreshold < 0 ? -1.
                                                      : 1. - c.threshold;
            return p < exitLo ? -a.position : 0;
        }
        return p > c.threshold ? lots[sym] : 0;
    }
};
class IExchangeAdapter {
  public:
    virtual ~IExchangeAdapter() = default;
    virtual void stream(std::atomic<bool> &stop) = 0;
    virtual bool send(const Order &) = 0;
    virtual bool receive(Report &) = 0;
};
struct Metrics {
    uint64_t fills{}, closed{}, wins{}, rejected{}, makerFills{}, stops{}, targets{};
    double profit{}, loss{}, fees{}, seconds{}, high{}, maxDD{};
    Histogram inference{}, decision{};
    std::array<Fill, 24> recent{};
};
} // namespace ty
