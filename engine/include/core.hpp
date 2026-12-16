#pragma once
#include "execution.hpp"
#include "model.hpp"
namespace ty {
class Core {
    Models &models;
    IExchangeAdapter *broker;
    Strategy strategy;
    Features features[2];
    Sequence history[2]{};
    std::mt19937_64 rng{127};
    Normal normal;
    uint64_t serial;
    Time cooldown[2]{};
    Time entryCooldown[2]{};
    bool exitLatched[2]{};
    bool stopLatched[2]{};
    int streak[2]{};
    double available = 0;
    bool gated = false;
    unsigned mask = 0;
    Time validFrom = 0, validUntil = 0;
    void apply(const Report &r) {
        auto &o = orders[r.sym];
        auto &a = account[r.sym];
        if (r.id != o.id || !o.active())
            return;
        if (!std::isfinite(r.amount) || r.amount < 0 || r.amount > o.left() + 1e-9 ||
            (r.amount && (!(r.px > 0) || !std::isfinite(r.px) || !std::isfinite(r.fee)))) {
            risk.kill();
            return;
        }
        if (r.amount) {
            double q = std::copysign(r.amount, o.qty);
            a.fill(q, r.px, r.fee, r.us);
            stats.fees += r.fee;
            if (!o.filled)
                ++risk.trades;
            if (o.passive)
                ++stats.makerFills;
            o.filled += r.amount;
            stats.recent[stats.fills % stats.recent.size()] = {
                stats.fills + 1, r.us, r.sym, q, r.px, r.fee};
            ++stats.fills;
            if (!a.position) {
                const Time cd = stopLatched[r.sym]
                                    ? std::max(cfg.closeCooldownUs, cfg.stopCooldownUs)
                                    : cfg.closeCooldownUs;
                if (cd > 0)
                    entryCooldown[r.sym] = std::max(entryCooldown[r.sym], r.us + cd);
                exitLatched[r.sym] = false;
                stopLatched[r.sym] = false;
                double result = a.realized - a.startPnL;
                stats.profit += std::max(result, 0.);
                stats.loss += std::max(-result, 0.);
                ++stats.closed;
                stats.wins += result > 0;
                stats.seconds += (r.us - a.opened) * 1e-6;
            }
        }
        o.state = r.state;
        if (r.state == State::Rejected) {
            ++stats.rejected;
            cooldown[r.sym] = r.us + 1000000;
        }
    }
    void match(Order &o, const Tick &t, double amount, double px, Time ts) {
        amount = std::min(amount, o.left());
        if (amount <= 1e-12)
            return;
        auto state = amount >= o.left() - 1e-12 ? State::Filled : State::PartiallyFilled;
        apply({o.id, t.sym, state, amount, px, amount * px * (o.passive ? cfg.maker : cfg.taker) * 1e-4,
               ts});
    }
    // Time advances before installing the next market event. IOC orders can
    // consume only the depth known at their arrival, at or inside the limit.
    void arrive(Order &o, Time ts) {
        if (o.state != State::Pending || o.arrival > ts)
            return;
        const auto &t = book[o.sym];
        const bool buy = o.qty > 0;
        auto &side = buy ? t.asks : t.bids;
        if (o.passive) {
            if (buy ? side[0].px <= o.limit : side[0].px >= o.limit) {
                o.state = State::Rejected;
                ++stats.rejected;
                return;
            }
            o.state = State::Open;
            for (auto l : buy ? t.bids : t.asks)
                if (l.px == o.limit)
                    o.ahead = l.qty * cfg.queue;
        } else {
            for (auto l : side) {
                double px = l.px * (1 + std::copysign(cfg.slip * 1e-4, o.qty));
                if (!o.active() || (buy ? px > o.limit : px < o.limit))
                    break;
                match(o, t, l.qty, px, o.arrival);
            }
            if (o.active())
                o.state = State::Canceled;
        }
    }
    void cancel(Order &o) {
        if (!o.active() || o.canceling)
            return;
        if (!broker) {
            o.state = State::Canceled;
            return;
        }
        o.canceling = true;
        if (!broker->send(o)) {
            o.canceling = false;
            risk.kill();
        }
    }
    bool place(int i, double q, bool passive, Time ts, bool emergency = false) {
        auto &o = orders[i];
        if (o.active() || !q || ts < cooldown[i])
            return false;
        if (q > 0 && ts < entryCooldown[i])
            return false;
        const Tick &t = book[i];
        double px = q > 0 ? t.bids[0].px : t.asks[0].px;
        if (!passive)
            px = std::round(t.mid() * (q > 0 ? 1.004 : .996) * 100) / 100;
        o = {++serial, i, q, px, 0, 0, ts, ts, passive, emergency, false, State::Pending};
        double reserved = 0;
        for (int j = 0; j < 2; ++j) {
            reserved += account[j].position * account[j].mark;
            if (j != i && orders[j].active() && orders[j].qty > 0)
                reserved += orders[j].left() * orders[j].limit;
        }
        if ((q > 0 && available > 0 && q * px * 1.002 + reserved > available + pnl()) ||
            !risk.allow(o, account[i], ts)) {
            if (emergency)
                cooldown[i] = ts + 200000;
            o.state = State::Rejected;
            ++stats.rejected;
            return false;
        }
        if (broker) {
            if (!broker->send(o)) {
                o.state = State::Rejected;
                risk.kill();
                return false;
            }
        } else {
            const auto network = cfg.network * std::exp(cfg.sigma * normal(rng));
            const auto matching = cfg.matching * std::exp(cfg.sigma * normal(rng));
            o.arrival += std::max<Time>(1, Time(network + matching));
            if (emergency) {
                o.arrival = ts;
                arrive(o, ts);
            }
        }
        ++outgoing[i];
        return true;
    }

  public:
    uint64_t incoming[2]{}, outgoing[2]{};
    void attach(IExchangeAdapter &b) {
        serial = uint64_t(now());
        broker = &b;
    }
    Config cfg;
    Risk risk;
    Metrics stats;
    Account account[2]{};
    Tick book[2]{};
    Order orders[2]{};
    float score[2]{};
    explicit Core(Models &m, Config c = {}, IExchangeAdapter *b = nullptr)
        : models(m), broker(b), serial(b ? uint64_t(now()) : 0), cfg(c) {}
    double pnl() const { return account[0].total() + account[1].total(); }
    uint64_t vetoes{};
    void research(unsigned grants, Time from, Time until) {
        gated = true;
        mask = grants & 3U;
        validFrom = from;
        validUntil = until;
    }
    unsigned entries(Time ts) const {
        return !gated ? 3U : (ts >= validFrom && ts < validUntil ? mask : 0U);
    }
    void service(Time ts) {
        if (broker) {
            Report r;
            while (broker->receive(r))
                apply(r);
        }
        for (auto &o : orders) {
            if (gated && o.active() && o.qty > 0 && !(entries(ts) & (1U << o.sym)))
                cancel(o);
            if (!broker && (!risk.killed || o.exit))
                arrive(o, ts);
            if (!o.exit &&
                ((!cfg.enabled && (o.passive || o.qty > 0)) || risk.killed ||
                 (cfg.orderTtlUs > 0 && ts - o.sent >= cfg.orderTtlUs)))
                cancel(o);
        }
        risk.mark(ts, pnl());
        stats.high = std::max(stats.high, pnl());
        stats.maxDD = std::max(stats.maxDD, stats.high - pnl());
        if (risk.killed) {
            for (auto &o : orders)
                if (!o.exit)
                    cancel(o);
            for (int i = 0; i < 2; i++)
                if (account[i].position > 0 && !orders[i].active())
                    place(i, -account[i].position, false, ts, true);
        }
    }
    void budget(double cash) { available = cash; }
    // Only for historical bar playback. The simulator supplies the first trade of
    // the new minute after the previous decision, never its high, low or close.
    void minuteOpen(int i, Time ts, double price, bool traded, bool gap) {
        if (broker || cfg.passive)
            throw std::logic_error("minute playback requires taker simulation");
        auto &o = orders[i];
        if (gap || !traded) {
            cancel(o);
            if (gap)
                streak[i] = 0;
        }
        auto &t = book[i];
        t.sym = i;
        t.us = ts;
        t.bids[0] = t.asks[0] = {price, 1.};
        account[i].mark = price;
        if (traded && o.active())
            arrive(o, std::max(ts, o.arrival));
        service(ts);
    }
    void minuteClose(int i, Time ts, double price, const Input &input, bool tradable) {
        auto start = nanos();
        auto &t = book[i];
        t.us = ts;
        t.sym = i;
        t.bids[0] = t.asks[0] = {price, 1.};
        account[i].mark = price;
        ++incoming[i];
        service(ts);
        if (!risk.killed)
            decide(t, input, start, tradable);
    }
    void tick(const Tick &t) {
        Time start = nanos();
        service(t.us);
        int i = t.sym;
        auto &o = orders[i];
        if (!broker && o.active() && o.passive && o.state != State::Pending &&
            ((o.qty > 0 && t.flow < 0 && t.trade <= o.limit) ||
             (o.qty < 0 && t.flow > 0 && t.trade >= o.limit))) {
            double volume = std::abs(t.flow);
            double ahead = std::min(volume, o.ahead);
            o.ahead -= ahead;
            match(o, t, volume - ahead, o.limit, t.us);
        }
        ++incoming[i];
        book[i] = t;
        account[i].mark = t.mid();
        service(t.us);
        if (risk.killed)
            return;
        decide(t, features[i](t), start, true);
    }

  private:
    void decide(const Tick &t, const Input &x, Time start, bool tradable) {
        int i = t.sym;
        auto &o = orders[i];
        auto &seq = history[i];
        std::move(seq.begin() + 1, seq.end(), seq.begin());
        seq.back() = x;
        if (incoming[i] < 8)
            return;
        Time before = nanos();
        try {
            score[i] = models.predict(seq);
        } catch (...) {
            risk.kill();
            service(t.us);
            return;
        }
        stats.inference.add(nanos() - before);
        if (!tradable)
            return;
        auto q = strategy.signal(score[i], account[i], i, cfg);
        const double exitLo = cfg.exitThreshold > 0 ? cfg.exitThreshold
                            : cfg.exitThreshold < 0 ? -1.
                                                    : 1. - cfg.threshold;
        if (score[i] > cfg.threshold)
            streak[i] = streak[i] > 0 ? streak[i] + 1 : 1;
        else if (score[i] < exitLo)
            streak[i] = streak[i] < 0 ? streak[i] - 1 : -1;
        else
            streak[i] = 0;
        const auto &a = account[i];
        const double stop = std::clamp(cfg.stopBps, 1., 500.) * .0001;
        const bool stopped = t.bids[0].px <= a.basis * (1 - stop);
        const bool targeted = t.bids[0].px >= a.basis * (1 + cfg.takeBps * .0001);
        const bool timedOut = cfg.maxHoldUs > 0 && t.us - a.opened >= cfg.maxHoldUs;
        if (a.position > 0 && !exitLatched[i] && (stopped || targeted || timedOut)) {
            exitLatched[i] = true;
            stopLatched[i] = stopped;
            stats.stops += stopped;
            stats.targets += targeted;
        }
        bool protective = exitLatched[i] && a.position > 0;
        if (protective) {
            if (o.active() && (o.passive || o.qty > 0))
                cancel(o);
            q = -a.position;
        } else {
            if (a.position > 0 && cfg.minHoldUs > 0 && t.us - a.opened < cfg.minHoldUs)
                return;
            if (cfg.confirmTicks > 1) {
                if (q > 0 && streak[i] < cfg.confirmTicks)
                    q = 0;
                else if (q < 0 && -streak[i] < cfg.confirmTicks)
                    q = 0;
            }
            if (q > 0 && cfg.maxSpreadBps > 0 && t.mid() > 0 &&
                1e4 * (t.asks[0].px - t.bids[0].px) / t.mid() > cfg.maxSpreadBps)
                q = 0;
            if (cfg.single && q > 0 && (orders[1 - i].active() || account[1 - i].position))
                return;
        }
        if (q > 0 && !(entries(t.us) & (1U << i))) {
            ++vetoes;
            return;
        }
        const bool passive = !protective && cfg.passive &&
                             (cfg.makerOnly || std::abs(score[i] - .5) < .37);
        if (q && place(i, q, passive, t.us))
            stats.decision.add(nanos() - start);
    }
};
} // namespace ty
