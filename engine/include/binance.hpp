#pragma once
#include "execution.hpp"
#include <string>
#include <thread>
namespace ty {
using Feed = Spsc<Tick, 8192>;
class Binance final : public IExchangeAdapter {
    Feed &feed;
    Risk &guard;
    bool trading, testnet;
    std::string api, secret;
    Spsc<Order, 64> requests;
    Spsc<Report, 256> reports;
    void execute(std::stop_token);
    void connect(std::atomic<bool> &);

  public:
    std::atomic<bool> connected{};
    Binance(Feed &, Risk &, bool, bool);
    void stream(std::atomic<bool> &stop) override;
    bool send(const Order &o) override { return trading && requests.push(o); }
    bool receive(Report &r) override { return reports.pop(r); }
};
} // namespace ty
