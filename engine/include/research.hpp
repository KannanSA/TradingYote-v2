#pragma once
#include "analytics.hpp"
#include <fstream>
namespace ty {
// A bounded decision with an explicit availability time. Untrusted text is never
// interpreted by the trading core. Unknown, partial or stale evidence grants nothing.
struct Research {
    Time from{}, until{};
    unsigned mask{};
    static Research parse(const Json &j) {
        Research result;
        const auto at = j.at("at").get<Time>();
        if (at < 0 || at > 100000000000LL)
            throw std::runtime_error("invalid research timestamp");
        // Round the completion second upwards so replay cannot act early.
        result.from = (at + 1) * 1000000;
        if (j.at("state") != "ready")
            return result;
        const auto end = j.at("until").get<Time>();
        if (end <= at || end > at + 900 || j.at("model") != "Qwen3.6-35B-A3B-4bit")
            return result;
        result.until = end * 1000000;
        for (unsigned i = 0; i < 2; ++i) {
            const auto &v = j.at("assets").at(i ? "ETH" : "BTC");
            auto score = v.at("score").get<double>();
            auto support = v.at("positive").get<int>();
            auto total = v.at("publishers").get<int>();
            if (v.at("allow") == true && score >= .25 && score <= 1 && support >= 2 &&
                support <= total && total <= 4)
                result.mask |= 1U << i;
        }
        return result;
    }
};
inline Research readReport(const std::string &path) {
    std::ifstream stream(path);
    if (!stream)
        return {};
    try {
        auto report = Research::parse(Json::parse(stream));
        auto ts = now();
        if (report.from > ts || report.until <= ts)
            return {};
        // A stalled file reader cannot indefinitely preserve a permission.
        report.until = std::min<Time>(report.until, ts + 3000000);
        return report;
    } catch (const std::exception &) {
        return {};
    }
}
} // namespace ty
