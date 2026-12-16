#pragma once
#include "analytics.hpp"
#include <bit>
#include <fstream>
namespace ty {
struct Bar {
    int64_t ms;
    double open, high, low, close, volume, buy;
    int64_t trades;
};
static_assert(sizeof(Bar) == 64 && std::endian::native == std::endian::little);
struct BarFeatures {
    double last{}, vol{}, signedFlow{}, volume{};
    struct Flow {
        double net{}, qty{};
    };
    std::array<Flow, 20> window{};
    size_t n{};
    Input update(const Bar &bar) {
        double r = last ? 1e4 * std::log(bar.close / last) : 0;
        last = bar.close;
        vol = .94 * vol + .06 * r * r;
        double net = 2 * bar.buy - bar.volume;
        signedFlow = .9 * signedFlow + net;
        volume = .9 * volume + bar.volume;
        window[n % 20] = {net, bar.volume};
        Input x{};
        double q = 0, d = 0, absFlow = 0;
        // Flow proxies replace missing depth. Microprice offset and spread
        // remain neutral. No queue or intrabar price path is reconstructed.
        for (size_t k = 0; k < 20; k++) {
            auto f = window[(n + 20 - k) % 20];
            d += f.net;
            q += f.qty;
            absFlow += std::abs(f.net);
            if (k == 0 || k == 4 || k == 9)
                x[k == 0 ? 0 : k == 4 ? 1 : 2] = float(d / (q + 1e-12));
        }
        ++n;
        x[5] = float(std::sqrt(vol));
        x[6] = float(signedFlow / (volume + 1e-12));
        x[7] = float(absFlow / (q + 1e-12));
        return x;
    }
};
inline Json replayMinutes(const std::string &file, int i, Models &model, Config config) {
    std::ifstream in(file, std::ios::binary);
    if (!in)
        throw std::runtime_error("missing minute file");
    config.passive = false;
    Core core(model, config);
    Analytics metrics;
    metrics.capital = 641.25;
    core.budget(metrics.capital);
    BarFeatures state;
    Time last = 0, first = 0, lastDay = -1;
    Json days = Json::array();
    Bar b{};
    uint64_t gaps = 0;
    while (in.read(reinterpret_cast<char *>(&b), sizeof(b))) {
        if (b.ms <= last ||
            !(b.low > 0 && b.open >= b.low && b.close >= b.low && b.open <= b.high &&
              b.close <= b.high && b.volume >= 0 && b.buy >= 0 && b.buy <= b.volume + 1e-7))
            throw std::runtime_error("malformed minute candle");
        Time day = b.ms / 86400000;
        if (day != lastDay && lastDay != -1)
            days.push_back({lastDay, core.pnl(), core.stats.fees, core.stats.closed});
        lastDay = day;
        if (!first)
            first = b.ms;
        bool gap = last && b.ms - last != 60000;
        if (gap) {
            state = BarFeatures{};
            ++gaps;
        }
        const bool traded = b.trades > 0;
        core.minuteOpen(i, b.ms * 1000, b.open, traded, gap);
        auto x = state.update(b);
        core.minuteClose(i, b.ms * 1000 + 59999999, b.close, x, traded && state.n >= 8);
        metrics.add(core.pnl());
        last = b.ms;
    }
    if (!in.eof() || in.gcount() != 0)
        throw std::runtime_error("truncated minute file");
    days.push_back({lastDay, core.pnl(), core.stats.fees, core.stats.closed});
    auto report = metrics.report(core);
    report["daily"] = days;
    report["first_ms"] = first;
    report["last_ms"] = last;
    report["symbol"] = symbols[i];
    report["irregular_steps"] = gaps;
    report["capital_usdt"] = metrics.capital;
    report["inventory"] = core.account[i].position;
    report["inferences"] = core.stats.inference.n;
    return report;
}
} // namespace ty
