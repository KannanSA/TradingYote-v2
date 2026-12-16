#pragma once
#include "market.hpp"
#include <cstdio>
#include <iomanip>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
namespace ty {
struct Synthetic {
    std::mt19937_64 rng;
    Normal normal{};
    double price[2]{94300., 3275.}, pressure[2]{};
    uint64_t seq[2]{};
    explicit Synthetic(uint64_t seed) : rng(seed) {}
    Tick next(int i, Time us) {
        auto &z = pressure[i];
        double tick = i ? .01 : .1;
        double old = price[i];
        double move = .00022 * z + .00028 * normal(rng);
        price[i] = std::max(100 * tick, std::round(old * (1 + move) / tick) * tick);
        z = std::clamp(.88 * z + .48 * normal(rng), -2., 2.);
        auto bias = .72 * std::tanh(z), unit = i ? 1.0 : .05;
        Tick t{us, i, ++seq[i]};
        double volume = unit * (.25 + std::abs(normal(rng)));
        t.flow = std::copysign(volume, z + normal(rng));
        t.trade = old + std::copysign(tick, t.flow);
        for (int k = 0; k < 10; ++k) {
            t.bids[k] = {price[i] - (k + 1) * tick, unit * (1 + bias) * (.4 + std::abs(normal(rng)))};
            t.asks[k] = {price[i] + (k + 1) * tick, unit * (1 - bias) * (.4 + std::abs(normal(rng)))};
        }
        return t;
    }
};
inline void header(std::ostream &out) {
    out << "ts_us,symbol,seq,trade_price,signed_qty";
    for (int k = 1; k <= 10; k++)
        out << ",bid" << k << ",bq" << k << ",ask" << k << ",aq" << k;
    out << '\n' << std::setprecision(15);
}
inline void write(std::ostream &out, const Tick &t) {
    out << t.us << ',' << symbols[t.sym] << ',' << t.seq << ',' << t.trade << ',' << t.flow;
    for (int i = 0; i < 10; i++)
        out << ',' << t.bids[i].px << ',' << t.bids[i].qty << ',' << t.asks[i].px << ','
            << t.asks[i].qty;
    out << '\n';
}
inline Tick parse(std::string row) {
    std::replace(row.begin(), row.end(), ',', ' ');
    std::istringstream in(row);
    Tick t;
    std::string name;
    in >> t.us >> name >> t.seq >> t.trade >> t.flow;
    t.sym = name == symbols[0] ? 0 : name == symbols[1] ? 1 : -1;
    for (int i = 0; i < 10; i++)
        in >> t.bids[i].px >> t.bids[i].qty >> t.asks[i].px >> t.asks[i].qty;
    if (!in || !t.valid() || in >> name)
        throw std::runtime_error("invalid tick row");
    return t;
}
} // namespace ty
