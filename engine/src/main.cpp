#include "binance.hpp"
#include "data.hpp"
#include "research.hpp"
#include <arpa/inet.h>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sys/socket.h>
#include <unistd.h>

namespace {
using namespace ty;
using namespace std::chrono_literals;
volatile std::sig_atomic_t interrupted{};
void shutdownSignal(int) {
    interrupted = 1;
}
struct Snapshot {
    Time ts{}, started{};
    bool killed{}, connected{}, enabled{}, passive{}, single{};
    double pnl{}, dd{}, threshold{}, stopBps{}, takeBps{};
    double decision[3]{}, inference[3]{};
    uint64_t fills{}, drops{}, pong{};
    bool agent{};
    unsigned mask{};
    uint64_t vetoes{};
    Fill recent[16]{};
    struct Instrument {
        Tick t;
        uint64_t in{}, out{};
        Account a;
        float score{};
        bool pending{};
    } items[2]{};
};
struct Channels {
    Feed feed, record;
    Spsc<Snapshot, 64> telemetry;
    Spsc<Research, 16> research;
    Spsc<int, 32> commands;
    std::atomic<bool> stop{};
};
Json encode(const Snapshot &s, std::string_view mode) {
    Json data = {{"type", "telemetry"},      {"mode", mode},
                 {"ts", s.ts / 1000},        {"started", s.started / 1000},
                 {"pong", s.pong},           {"killed", s.killed},
                 {"connected", s.connected}, {"enabled", s.enabled},
                 {"passive", s.passive},     {"threshold", s.threshold},
                 {"stopBps", s.stopBps},     {"takeBps", s.takeBps},
                 {"single", s.single},       {"pnl", s.pnl},
                 {"drawdown", s.dd},         {"decision", s.decision},
                 {"inference", s.inference}, {"fills", s.fills},
                 {"dropped", s.drops},       {"agentEnabled", s.agent},
                 {"entryMask", s.mask},      {"vetoes", s.vetoes},
                 {"recent", Json::array()}};
    for (int i = 0; i < 2; i++) {
        const auto &row = s.items[i];
        auto &t = row.t;
        auto &a = row.a;
        Json item = {{"name", symbols[i]},
                     {"mid", t.mid()},
                     {"in", row.in},
                     {"out", row.out},
                     {"inventory", a.position},
                     {"pending", row.pending},
                     {"ageMs", t.us ? (s.ts - t.us) / 1000 : -1},
                     {"realized", a.realized},
                     {"unrealized", a.unrealized()},
                     {"score", row.score}};
        for (auto l : t.bids)
            item["bids"].push_back({l.px, l.qty});
        for (auto l : t.asks)
            item["asks"].push_back({l.px, l.qty});
        data["items"].push_back(std::move(item));
    }
    for (auto f : s.recent)
        if (f.id)
            data["recent"].push_back({{"id", f.id},
                                      {"ts", f.us / 1000},
                                      {"symbol", symbols[f.sym]},
                                      {"qty", f.qty},
                                      {"price", f.px},
                                      {"fee", f.fee}});
    return data;
}
sockaddr_in local(int port) {
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = htons(port);
    return a;
}
int run(int argc, char **argv) {
    std::string mode = "synthetic", path = "ml/alpha.onnx", record, research;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc)
            throw std::runtime_error("missing argument");
        std::string k = argv[i];
        if (k == "--mode")
            mode = argv[i + 1];
        else if (k == "--model")
            path = argv[i + 1];
        else if (k == "--research")
            research = argv[i + 1];
        else if (k == "--record")
            record = argv[i + 1];
        else
            throw std::runtime_error("unknown argument " + k);
    }
    bool synthetic = mode == "synthetic", live = mode == "live" || mode == "testnet";
    if (!synthetic && !live && mode != "paper")
        throw std::runtime_error("mode must be synthetic, paper, testnet or live");
    if (mode == "live" && (!getenv("YOTE_ALLOW_LIVE") ||
                           std::string_view(getenv("YOTE_ALLOW_LIVE")) != "I_ACCEPT_REAL_ORDERS"))
        throw std::runtime_error("real orders require explicit live authorization");
    Models models(path.c_str());
    auto chan = std::make_unique<Channels>();
    Core core(models);
    if (mode == "paper") {
        // Anti-churn fee-safe preset for live paper tick stream (synthetic keeps default parity).
        core.cfg.makerOnly = true;
        core.cfg.threshold = 0.80;
        core.cfg.confirmTicks = 4;
        core.cfg.minHoldUs = 60'000'000;
        core.cfg.closeCooldownUs = 60'000'000;
        core.cfg.stopCooldownUs = 300'000'000;
        core.cfg.maxHoldUs = 1'800'000'000;
        core.cfg.maxSpreadBps = 2.0;
        core.cfg.orderTtlUs = 5'000'000;
    }
    if (!research.empty()) {
        if (mode != "paper")
            throw std::runtime_error("research requires paper mode");
        core.research(0, 0, 0);
    }
    if (!live)
        core.budget(641.25);
    std::ofstream csv;
    if (!record.empty()) {
        if (std::filesystem::exists(record))
            throw std::runtime_error("recording already exists");
        csv.open(record);
        if (!csv)
            throw std::runtime_error("cannot write recording");
        header(csv);
    }
    auto src = local(9711), dest = local(9710);
    int fd = socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0 || bind(fd, reinterpret_cast<sockaddr *>(&src), sizeof(src)))
        throw std::runtime_error("cannot bind 127.0.0.1:9711");
    std::unique_ptr<Binance> adapter;
    if (!synthetic) {
        adapter = std::make_unique<Binance>(chan->feed, core.risk, live, mode == "testnet");
        if (live)
            core.attach(*adapter);
    }
    std::signal(SIGINT, shutdownSignal);
    std::signal(SIGTERM, shutdownSignal);
    std::jthread market([&] {
        if (adapter) {
            adapter->stream(chan->stop);
            return;
        }
        Synthetic gen(123);
        while (!chan->stop) {
            for (int i = 0; i < 2; i++)
                chan->feed.push(gen.next(i, now()));
            std::this_thread::sleep_for(50ms);
        }
    });
    std::jthread loader([&] {
        std::filesystem::file_time_type previous{};
        while (!chan->stop) {
            try {
                if (!research.empty())
                    chan->research.push(readReport(research));
                auto stamp = std::filesystem::last_write_time(path);
                if (previous != std::filesystem::file_time_type{} && stamp != previous) {
                    models.stage(path.c_str());
                    std::cerr << "model staged\n";
                }
                previous = stamp;
            } catch (const std::exception &e) {
                std::cerr << "keeping current model: " << e.what() << '\n';
            }
            for (int i = 0; i < 10 && !chan->stop; i++)
                std::this_thread::sleep_for(100ms);
        }
    });
    std::jthread io([&] {
        std::array<std::string_view, 16> names{"pause",  "resume", "maker",  "taker", "ping", "strict",
                                               "normal", "kill",   "single", "dual",  "sl10", "sl20",
                                               "sl30",   "tp30",   "tp60",   "tp90"};
        do {
            char buf[64];
            auto n = recv(fd, buf, sizeof(buf), MSG_DONTWAIT);
            if (n > 0)
                for (size_t i = 0; i < names.size(); i++)
                    if (std::string_view(buf, n) == names[i]) {
                        if (i == 7)
                            core.risk.kill();
                        else
                            chan->commands.push(int(i));
                    }
            Snapshot s;
            while (chan->telemetry.pop(s)) {
                auto msg = encode(s, mode).dump();
                sendto(fd, msg.data(), msg.size(), MSG_DONTWAIT, reinterpret_cast<sockaddr *>(&dest),
                       sizeof(dest));
            }
            Tick t;
            while (chan->record.pop(t))
                write(csv, t);
            std::this_thread::sleep_for(2ms);
        } while (!chan->stop);
        Tick t;
        while (chan->record.pop(t))
            write(csv, t);
    });
    std::cerr << "TradingYote " << mode << " | UDP 127.0.0.1:9710\n";
    Time started = now(), next = started, deadline = 0;
    uint64_t drops = 0, pong = 0;
    int rc = 0;
    try {
        for (;;) {
            Time ts = now();
            if (interrupted && !deadline) {
                core.risk.kill();
                deadline = ts + 8000000;
            }
            Research decision;
            while (chan->research.pop(decision))
                core.research(decision.mask, decision.from, decision.until);
            int cmd;
            while (chan->commands.pop(cmd))
                switch (cmd) {
                case 0:
                    core.cfg.enabled = false;
                    break;
                case 1:
                    core.cfg.enabled = true;
                    break;
                case 2:
                    core.cfg.passive = true;
                    break;
                case 3:
                    core.cfg.passive = false;
                    break;
                case 4:
                    ++pong;
                    next = ts;
                    break;
                case 5:
                    core.cfg.threshold = .8;
                    break;
                case 6:
                    core.cfg.threshold = .68;
                    break;
                case 8:
                    core.cfg.single = true;
                    break;
                case 10:
                case 11:
                case 12:
                    core.cfg.stopBps = 10 * (cmd - 9);
                    break;
                case 13:
                case 14:
                case 15:
                    core.cfg.takeBps = 30 * (cmd - 12);
                    break;
                case 9:
                    core.cfg.single = false;
                    break;
                }
            bool connected = synthetic || adapter->connected;
            if (live && connected)
                for (auto &t : core.book)
                    if (t.us && ts - t.us > 3000000)
                        core.risk.kill();
            Tick t;
            if (chan->feed.pop(t)) {
                if (connected && !record.empty() && !chan->record.push(t))
                    ++drops;
                if (live && ts - t.us > 500000)
                    core.risk.kill();
                if (connected)
                    core.tick(t);
            } else {
                core.service(ts);
                std::this_thread::sleep_for(50us);
            }
            if (ts >= next) {
                Snapshot s{ts,
                           started,
                           core.risk.killed.load(),
                           connected,
                           core.cfg.enabled,
                           core.cfg.passive,
                           core.cfg.single,
                           core.pnl(),
                           core.risk.drawdown,
                           core.cfg.threshold,
                           core.cfg.stopBps,
                           core.cfg.takeBps};
                s.agent = !research.empty();
                s.mask = core.entries(ts);
                s.vetoes = core.vetoes;
                s.fills = core.stats.fills;
                s.drops = drops;
                s.pong = pong;
                for (size_t i = 0; i < 3; i++) {
                    double p = i == 0 ? .5 : i == 1 ? .99 : .999;
                    s.decision[i] = core.stats.decision.percentile(p);
                    s.inference[i] = core.stats.inference.percentile(p);
                }
                for (int i = 0; i < 2; i++)
                    s.items[i] = {core.book[i],    core.incoming[i], core.outgoing[i],
                                  core.account[i], core.score[i],    core.orders[i].active()};
                for (size_t i = 0; i < std::min<uint64_t>(s.fills, 16); i++)
                    s.recent[i] = core.stats.recent[(s.fills - i - 1) % core.stats.recent.size()];
                if (!chan->telemetry.push(s))
                    ++drops;
                next = ts + 200000;
            }
            if (deadline) {
                if (!core.orders[0].active() && !core.orders[1].active() && !core.account[0].position &&
                    !core.account[1].position)
                    break;
                if (ts > deadline) {
                    std::cerr << "UNRESOLVED exposure, reconcile account immediately\n";
                    rc = 2;
                    break;
                }
            }
        }
    } catch (...) {
        core.risk.kill();
        chan->stop = true;
        throw;
    }
    chan->stop = true;
    io.join();
    close(fd);
    return rc;
}
} // namespace
int main(int argc, char **argv) try { return run(argc, argv); } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
