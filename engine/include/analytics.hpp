#pragma once
#include "core.hpp"
#include <nlohmann/json.hpp>
namespace ty {
using Json = nlohmann::json;
inline Json summary(const Histogram &h, bool bins = false) {
    Json j = {{"p50", h.percentile(.5)},
              {"p95", h.percentile(.95)},
              {"p99", h.percentile(.99)},
              {"p999", h.percentile(.999)},
              {"count", h.n}};
    if (bins)
        for (size_t i = 0; i < h.bins.size(); i++)
            if (h.bins[i])
                j["bins_us"].push_back({i * .1, h.bins[i]});
    return j;
}
struct Analytics {
    double capital = 10000;
    double sum{}, sq{}, down{}, last{};
    size_t count{}, stride = 1;
    std::vector<double> curve;
    void add(double value) {
        double r = (value - last) / (capital + last);
        sum += r;
        sq += r * r;
        if (r < 0)
            down += r * r;
        last = value;
        if (count++ % stride == 0)
            curve.push_back(value);
        if (curve.size() == 1024) {
            for (size_t i = 0; i < 512; i++)
                curve[i] = curve[i * 2];
            curve.resize(512);
            stride *= 2;
        }
    }
    Json report(const Core &c) {
        if (!count)
            throw std::runtime_error("no ticks");
        auto &s = c.stats;
        double mean = sum / count, sd = std::sqrt(std::max(0., sq / count - mean * mean)),
               ds = std::sqrt(down / count);
        if (curve.back() != last)
            curve.push_back(last);
        return {{"ticks", count},
                {"vetoed_signals", c.vetoes},
                {"stops", s.stops},
                {"take_profits", s.targets},
                {"pnl", c.pnl()},
                {"realized", c.account[0].realized + c.account[1].realized},
                {"fees", s.fees},
                {"fills", s.fills},
                {"maker_fills", s.makerFills},
                {"round_trips", s.closed},
                {"killed", c.risk.killed.load()},
                {"sharpe", sd ? mean / sd : 0.},
                {"sortino", ds ? mean / ds : 0.},
                {"max_drawdown", s.maxDD},
                {"win_rate", s.closed ? double(s.wins) / s.closed : 0.},
                {"profit_factor", s.loss ? Json(s.profit / s.loss) : Json(nullptr)},
                {"avg_holding_s", s.closed ? s.seconds / s.closed : 0.},
                {"tick_to_trade_us", summary(s.decision, true)},
                {"inference_us", summary(s.inference, true)},
                {"curve", curve}};
    }
};
} // namespace ty
