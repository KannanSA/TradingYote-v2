// Offline stress simulator for independently trained bar strategies. Prices are
// completed one-minute observations, sampled when flat to avoid processing idle ticks.
// One spot position at a time. No passive orders or assumed queue fills.
#include "execution.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
using namespace ty;
struct Prices {
    double open, high, low, close;
};
struct Summary {
    double equity, btc, eth, fees, slippage, trades, wins, gains, losses, dd, minutes, stops, targets,
        stale, halted, btcTrades, ethTrades;
};
struct RoundTrip {
    double symbol, start, end, qty, buy, sell, fees, net, reason;
};
static_assert(sizeof(Summary) == 17 * sizeof(double) && sizeof(RoundTrip) == 9 * sizeof(double));
extern "C" int simulate(const Prices *btc, const Prices *eth, const float *signal, int n, int freq,
                        int delay, int hold, int cooldown, double stop, double profit, double trail,
                        double fee, double slip, double capital, double fraction, Summary *days,
                        RoundTrip *log, int capacity) {
    if (n <= 0 || n % 1440 || freq < 1 || 1440 % freq || delay < 1 || delay >= freq || hold <= 0 ||
        fee < 0 || slip < 0)
        return -1;
    const Prices *px[]{btc, eth};
    Account a[2]{};
    Risk risk;
    Summary m{};
    double high = capital, top = 0, dailyPeak = capital, openFee = 0, qty = 0, entry = 0;
    int sym = -1, entered = -1, earliest = 0, due = n + 1, reason = 0, lastday = -1;
    m.equity = capital;
    auto update = [&]() {
        m.btc = a[0].total();
        m.eth = a[1].total();
        m.equity = capital + m.btc + m.eth;
        high = std::max(high, m.equity);
        m.dd = std::max(m.dd, 1 - m.equity / high);
        dailyPeak = std::max(dailyPeak, m.equity);
        if (dailyPeak - m.equity >= 100)
            risk.kill();
        m.halted = risk.killed ? 1 : 0;
    };
    for (int t = 0; t < n; ++t) {
        if (t % 1440 == 0) {
            dailyPeak = m.equity;
            lastday = t / 1440;
        }
        auto nowUs = Time(t + 1) * 60000000;
        const bool decision = (t >= delay && (t - delay) % freq == 0);
        const float *s = decision ? signal + 2 * ((t - delay) / freq) : nullptr;
        if (sym < 0 && !risk.killed && t >= earliest && t < n - 60 && decision) {
            const int best = s[1] > s[0] ? 1 : 0;
            if (s[best] > 0) {
                const double mid = px[best][t].open;
                double cost = mid * (1 + slip);
                // Collar the fill against the last known quote at decision time.
                double ref = t > delay ? px[best][t - delay - 1].close : px[best][0].open;
                if (!std::isfinite(mid) || !std::isfinite(ref) || cost > ref * 1.005) {
                    m.stale++;
                } else {
                    // Round size down to a fixed lot precision. Limit quote risk
                    // independently of the absolute asset price.
                    const double precision = best ? 1e4 : 1e5;
                    double q = std::floor(std::min(best ? .15 : .005,
                                                   std::min(300., m.equity * fraction) / (ref * 1.005)) *
                                          precision) /
                               precision;
                    Order o{};
                    o.qty = q;
                    o.limit = cost;
                    o.sym = best;
                    auto &ac = a[best];
                    ac.mark = mid;
                    risk.mark(nowUs, m.equity - capital);
                    if (cost * q >= 5 && q * cost * (1 + fee) <= m.equity && risk.allow(o, ac, nowUs)) {
                        sym = best;
                        entered = t;
                        qty = q;
                        entry = cost;
                        top = cost;
                        openFee = cost * q * fee;
                        ac.fill(q, cost, openFee, nowUs);
                        m.fees += openFee;
                        m.slippage += q * mid * slip;
                        ++risk.trades;
                    }
                }
            }
        }
        if (sym >= 0) {
            const auto &p = px[sym][t];
            auto &ac = a[sym];
            if (t >= n - 5) {
                due = t;
                reason = 5;
            } else if (risk.killed) {
                due = t;
                reason = 6;
            } else if (t - entered >= hold && due > t) {
                due = t;
                reason = 3;
            } else if (decision && s[sym] < 0 && entered < t && due > t) {
                due = t;
                reason = 4;
            }
            if (t >= due && std::isfinite(p.open)) {
                const double sell = p.open * (1 - slip);
                ac.mark = p.open;
                risk.mark(nowUs, ac.total() + a[1 - sym].total());
                Order o{};
                o.sym = sym;
                o.exit = risk.killed;
                o.qty = -qty;
                o.limit = sell;
                if (sell * qty > 500) {
                    risk.kill();
                    o.exit = true;
                    reason = 6;
                }
                if (!risk.allow(o, ac, nowUs))
                    return -2;
                const double exitFee = sell * qty * fee;
                ac.fill(-qty, sell, exitFee, nowUs);
                m.fees += exitFee;
                m.slippage += qty * p.open * slip;
                const double net = (sell - entry) * qty - openFee - exitFee;
                if (log) {
                    if (m.trades >= capacity)
                        return -3;
                    log[int(m.trades)] = {
                        double(sym), double(entered),   double(t), qty,           entry,
                        sell,        openFee + exitFee, net,       double(reason)};
                }
                ++risk.trades;
                m.trades++;
                (sym ? m.ethTrades : m.btcTrades)++;
                m.wins += net > 0;
                m.gains += std::max(net, 0.);
                m.losses += std::max(-net, 0.);
                m.stops += reason == 1;
                m.targets += reason == 2;
                earliest = t + cooldown;
                due = n + 1;
                reason = 0;
                sym = -1;
            } else {
                ++m.minutes;
                if (std::isfinite(p.close)) {
                    ac.mark = p.close;
                    if (due > n) {
                        // The old high-water mark is known before this candle.
                        // A trigger is observed only at its close. An exit fills
                        // after a delay, never at an assumed high or threshold.
                        if ((stop > 0 && p.low <= entry * (1 - stop)) ||
                            (trail > 0 && p.low <= top * (1 - trail))) {
                            due = t + 1 + delay;
                            reason = 1;
                        } else if (profit > 0 && p.high >= entry * (1 + profit)) {
                            due = t + 1 + delay;
                            reason = 2;
                        }
                    }
                    top = std::max(top, p.high);
                } else if (due > n) {
                    due = t + 1 + delay;
                    reason = 7;
                }
            }
            update();
        }
        if (t % 1440 == 1439)
            days[lastday] = m;
        if (sym < 0) {
            // Stop at midnight as well as each decision so every daily mark is written.
            int next = (t < delay) ? delay : t + freq - ((t - delay) % freq);
            int endDay = (t / 1440 + 1) * 1440 - 1;
            if (t < endDay)
                t = std::min(next, endDay) - 1;
        }
    }
    return sym < 0 ? int(m.trades) : -4;
}
