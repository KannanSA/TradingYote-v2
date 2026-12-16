#include "data.hpp"
#include "minutes.hpp"
#include "research.hpp"
#include <fstream>
#include <iostream>
#include <map>
using namespace ty;
int main(int argc, char **argv) try {
    std::string model = "ml/alpha.onnx", file, bars, research, symbol = "both";
    int count = 20000, seed = 73;
    Config c;
    std::map<std::string, double *> params = {
        {"--network-us", &c.network}, {"--match-us", &c.matching},   {"--sigma", &c.sigma},
        {"--maker-bps", &c.maker},    {"--taker-bps", &c.taker},     {"--slip-bps", &c.slip},
        {"--queue", &c.queue},        {"--threshold", &c.threshold}, {"--stop-bps", &c.stopBps},
        {"--take-bps", &c.takeBps}};
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 == argc)
            throw std::runtime_error("missing argument");
        std::string k = argv[i], v = argv[i + 1];
        if (k == "--research")
            research = v;
        else if (k == "--minutes")
            bars = v;
        else if (k == "--csv")
            file = v;
        else if (k == "--model")
            model = v;
        else if (k == "--symbol")
            symbol = v;
        else if (k == "--ticks")
            count = std::stoi(v);
        else if (k == "--seed")
            seed = std::stoi(v);
        else if (k == "--single")
            c.single = std::stoi(v) != 0;
        else if (k == "--passive")
            c.passive = std::stoi(v) != 0;
        else if (params.contains(k)) {
            double p = std::stod(v);
            if (!(p >= 0 && p <= 1e7))
                throw std::runtime_error("out of range: " + k);
            *params.at(k) = p;
        } else
            throw std::runtime_error("unknown option " + k);
    }
    if (c.stopBps < 1 || c.stopBps > 500 || c.takeBps < 1 || c.takeBps > 500 || c.threshold <= .5 ||
        c.threshold >= 1 || c.sigma > 2 || count < 1 ||
        (symbol != "both" && symbol != symbols[0] && symbol != symbols[1]))
        throw std::runtime_error("invalid simulation settings");
    Models models(model.c_str());
    if (!research.empty() && (file.empty() || !bars.empty()))
        throw std::runtime_error("sentiment requires a contemporaneous tick CSV");
    if (!bars.empty()) {
        if (!file.empty() || symbol == "both")
            throw std::runtime_error("choose one symbol for --minutes");
        std::cout << replayMinutes(bars, symbol == symbols[1], models, c).dump() << '\n';
        return 0;
    }
    Core core(models, c);
    Analytics metrics;
    std::vector<Research> reports;
    size_t cursor = 0;
    if (!research.empty()) {
        core.research(0, 0, 0);
        std::ifstream log(research);
        std::string line;
        while (std::getline(log, line)) {
            auto r = Research::parse(Json::parse(line));
            if (!reports.empty() && reports.back().from > r.from)
                throw std::runtime_error("out-of-order report");
            reports.push_back(r);
        }
        if (reports.empty())
            throw std::runtime_error("missing sentiment history");
    }
    bool overlap = false;
    Time last = 0;
    auto replay = [&](const Tick &t) {
        if (t.us < last)
            throw std::runtime_error("out-of-order event");
        last = t.us;
        if (symbol != "both" && symbol != symbols[t.sym])
            return;
        while (cursor < reports.size() && reports[cursor].from <= t.us) {
            const auto &r = reports[cursor++];
            core.research(r.mask, r.from, r.until);
        }
        if (cursor && reports[cursor - 1].until > t.us)
            overlap = true;
        core.tick(t);
        metrics.add(core.pnl());
    };
    if (file.empty()) {
        Synthetic feed(seed);
        for (int j = 0; j < count; ++j)
            replay(feed.next(symbol == "both" ? j % 2 : symbol == symbols[1],
                             1735689600000000LL + 50000LL * j));
    } else {
        std::ifstream input(file);
        std::string row;
        if (!std::getline(input, row) || !row.starts_with("ts_us,symbol,seq,"))
            throw std::runtime_error("invalid CSV header or path");
        while (std::getline(input, row))
            replay(parse(row));
    }
    if (!research.empty() && !overlap)
        throw std::runtime_error("no contemporaneous research coverage");
    std::cout << metrics.report(core).dump() << '\n';
} catch (std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
