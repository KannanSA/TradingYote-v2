#include "binance.hpp"
#include <boost/asio/ssl.hpp>
#include <boost/beast.hpp>
#include <boost/beast/ssl.hpp>
#include <curl/curl.h>
#include <iomanip>
#include <iostream>
#include <nlohmann/json.hpp>
#include <openssl/hmac.h>
#include <sstream>

namespace ty {
using Json = nlohmann::json;
namespace net = boost::asio;
namespace beast = boost::beast;
namespace ws = beast::websocket;
using namespace std::chrono_literals;
namespace {
std::string env(const char *key) {
    const char *s = std::getenv(key);
    if (!s || !*s)
        throw std::runtime_error(std::string("missing ") + key);
    return s;
}
double num(const Json &j) {
    return std::stod(j.get<std::string>());
}
std::string decimal(double x) {
    std::ostringstream s;
    s << std::fixed << std::setprecision(8) << x;
    return s.str();
}
std::string signature(const std::string &query, const std::string &secret) {
    unsigned char out[EVP_MAX_MD_SIZE];
    unsigned len = 0;
    if (!HMAC(EVP_sha256(), secret.data(), int(secret.size()),
              reinterpret_cast<const unsigned char *>(query.data()), query.size(), out, &len))
        throw std::runtime_error("HMAC failed");
    std::ostringstream s;
    for (unsigned i = 0; i < len; i++)
        s << std::hex << std::setw(2) << std::setfill('0') << int(out[i]);
    return s.str();
}
size_t collect(char *data, size_t size, size_t n, void *dst) {
    auto &buf = *static_cast<std::string *>(dst);
    if (buf.size() + size * n > 8000000)
        return 0;
    buf.append(data, size * n);
    return size * n;
}
class Rest {
    std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> handle{curl_easy_init(), curl_easy_cleanup};
    std::string host, key, secret;

  public:
    Rest(bool test, std::string k = {}, std::string s = {})
        : host(test ? "https://testnet.binance.vision" : "https://api.binance.com"), key(k), secret(s) {
        if (!handle)
            throw std::runtime_error("curl init");
    }
    Json call(const char *method, std::string endpoint, std::string query) {
        auto *h = handle.get();
        if (!key.empty()) {
            query += (query.empty() ? "" : "&") + std::string("recvWindow=3000&timestamp=") +
                     std::to_string(now() / 1000);
            query += "&signature=" + signature(query, secret);
        }
        auto url = host + "/api/v3/" + endpoint + "?" + query;
        std::string body;
        std::unique_ptr<curl_slist, decltype(&curl_slist_free_all)> headers(
            key.empty() ? nullptr : curl_slist_append(nullptr, ("X-MBX-APIKEY: " + key).c_str()),
            curl_slist_free_all);
        curl_easy_setopt(h, CURLOPT_URL, url.c_str());
        curl_easy_setopt(h, CURLOPT_HTTPHEADER, headers.get());
        curl_easy_setopt(h, CURLOPT_CUSTOMREQUEST, method);
        curl_easy_setopt(h, CURLOPT_NOSIGNAL, 1L);
        curl_easy_setopt(h, CURLOPT_TIMEOUT_MS, 5000L);
        curl_easy_setopt(h, CURLOPT_WRITEFUNCTION, collect);
        curl_easy_setopt(h, CURLOPT_WRITEDATA, &body);
        if (curl_easy_perform(h) != CURLE_OK)
            throw std::runtime_error("REST transport failure");
        long code = 0;
        curl_easy_getinfo(h, CURLINFO_RESPONSE_CODE, &code);
        if (code == 429 || code == 418 || code >= 500)
            throw std::runtime_error("REST unavailable " + std::to_string(code));
        return Json::parse(body);
    }
};
std::vector<Level> levels(const Json &rows) {
    std::vector<Level> v;
    v.reserve(rows.size());
    for (auto &row : rows)
        v.push_back({num(row.at(0)), num(row.at(1))});
    return v;
}
} // namespace
Binance::Binance(Feed &q, Risk &r, bool live, bool test)
    : feed(q), guard(r), trading(live), testnet(test) {
    if (curl_global_init(CURL_GLOBAL_DEFAULT))
        throw std::runtime_error("curl unavailable");
    if (trading) {
        api = env("BINANCE_KEY");
        secret = env("BINANCE_SECRET");
        Rest rest(testnet, api, secret);
        auto account = rest.call("GET", "account", "");
        if (!account.at("canTrade").get<bool>())
            throw std::runtime_error("trading unavailable");
        for (auto sym : symbols) {
            auto open = rest.call("GET", "openOrders", std::string("symbol=") + sym);
            if (!open.is_array() || !open.empty())
                throw std::runtime_error("resolve existing orders first");
        }
        if (!testnet)
            for (auto &b : account.at("balances")) {
                if ((b.at("asset") == "BTC" || b.at("asset") == "ETH") &&
                    num(b.at("free")) + num(b.at("locked")) >= .00001)
                    throw std::runtime_error("live mode requires a flat, dedicated account");
            }
    }
}
void Binance::connect(std::atomic<bool> &stop) {
    std::string host = testnet ? "stream.testnet.binance.vision" : "stream.binance.com";
    net::io_context io;
    net::ssl::context ctx(net::ssl::context::tls_client);
    ctx.set_default_verify_paths();
    ctx.set_verify_mode(net::ssl::verify_peer);
    ws::stream<beast::ssl_stream<beast::tcp_stream>> socket(io, ctx);
    socket.next_layer().set_verify_callback(net::ssl::host_name_verification(host));
    if (!SSL_set_tlsext_host_name(socket.next_layer().native_handle(), host.c_str()))
        throw std::runtime_error("TLS SNI failed");
    net::ip::tcp::resolver resolver(io);
    auto endpoints = resolver.resolve(host, "443");
    auto &tcp = beast::get_lowest_layer(socket);
    tcp.expires_after(8s);
    tcp.connect(endpoints);
    socket.next_layer().handshake(net::ssl::stream_base::client);
    tcp.expires_never();
    auto timeouts = ws::stream_base::timeout::suggested(beast::role_type::client);
    timeouts.idle_timeout = 10s;
    socket.set_option(timeouts);
    socket.handshake(
        host, "/stream?streams=btcusdt@depth@100ms/btcusdt@trade/ethusdt@depth@100ms/ethusdt@trade");
    Rest rest(testnet);
    auto books = std::make_unique<Book[]>(2);
    bool ready[2]{};
    beast::flat_buffer buffer;
    std::function<void()> read;
    read = [&] {
        socket.async_read(buffer, [&](boost::system::error_code ec, size_t) {
            if (ec)
                throw boost::system::system_error(ec);
            auto event = Json::parse(beast::buffers_to_string(buffer.data())).at("data");
            buffer.consume(buffer.size());
            read();
            int i = event.at("s") == symbols[0] ? 0 : 1;
            auto &book = books[i];
            Tick tick{now(), i};
            if (event.at("e") == "depthUpdate") {
                if (!book.seq) {
                    // The socket stays open while the snapshot is in flight. TCP
                    // retains subsequent diffs, which are checked against its ID.
                    auto snap =
                        rest.call("GET", "depth", std::string("symbol=") + symbols[i] + "&limit=1000");
                    book.reset(snap.at("lastUpdateId"));
                    for (auto l : levels(snap.at("bids")))
                        if (!book.bids.set(l))
                            throw std::runtime_error("bad bids");
                    for (auto l : levels(snap.at("asks")))
                        if (!book.asks.set(l))
                            throw std::runtime_error("bad asks");
                }
                auto status = book.diff(event.at("U"), event.at("u"), levels(event.at("b")),
                                        levels(event.at("a")));
                if (status == Update::Gap)
                    throw std::runtime_error("depth gap, resynchronizing");
                if (status == Update::Stale)
                    return;
                ready[i] = true;
                connected = ready[0] && ready[1];
            } else if (event.at("e") == "trade" && ready[i]) {
                tick.flow = num(event.at("q")) * (event.at("m").get<bool>() ? -1 : 1);
                tick.trade = num(event.at("p"));
            } else
                return;
            if (!book.copy(tick) || !tick.valid() || !feed.push(tick))
                throw std::runtime_error("invalid or overloaded feed");
        });
    };
    read();
    while (!stop)
        io.run_for(100ms);
}
void Binance::stream(std::atomic<bool> &stop) {
    std::jthread worker;
    if (trading)
        worker = std::jthread([this](std::stop_token s) { execute(s); });
    while (!stop)
        try {
            connect(stop);
        } catch (const std::exception &e) {
            connected = false;
            if (trading)
                guard.kill();
            std::cerr << "market reconnect: " << e.what() << '\n';
            for (int j = 0; j < 20 && !stop; j++)
                std::this_thread::sleep_for(100ms);
        }
}
void Binance::execute(std::stop_token stop) {
    Rest rest(testnet, api, secret);
    struct Remote {
        Order order;
        double qty{}, value{};
        bool cancel{};
        Time poll{};
    };
    Remote remote[2]{};
    while (!stop.stop_requested()) {
        Order req;
        bool has = requests.pop(req);
        for (int i = 0; i < 2; i++) {
            auto &r = remote[i];
            auto &o = r.order;
            bool submit = false;
            if (has && req.sym == i) {
                if (req.canceling) {
                    if (req.id == o.id)
                        r.cancel = true;
                } else {
                    r = Remote{req};
                    submit = true;
                }
            }
            if (!o.active() || (!submit && now() < r.poll))
                continue;
            auto report = [&](State s, double q = 0, double px = 0) {
                o.state = s;
                Report update{o.id, i, s, q, px, q * px * .001, now()};
                while (!reports.push(update) && !stop.stop_requested())
                    std::this_thread::sleep_for(1ms);
            };
            try {
                std::string pair = std::string("symbol=") + symbols[i];
                std::string id = "ty" + std::to_string(o.id);
                Json result;
                if (submit) {
                    if (!o.exit && (!connected || guard.killed || now() - o.sent > 250000)) {
                        report(State::Rejected);
                        continue;
                    }
                    auto query = pair + "&newClientOrderId=" + id +
                                 "&side=" + (o.qty > 0 ? "BUY" : "SELL") +
                                 (o.passive ? "&type=LIMIT_MAKER" : "&type=LIMIT&timeInForce=IOC") +
                                 "&quantity=" + decimal(std::abs(o.qty)) + "&price=" + decimal(o.limit) +
                                 "&newOrderRespType=RESULT";
                    result = rest.call("POST", "order", query);
                } else {
                    bool cancel = (guard.killed && !o.exit) || r.cancel;
                    result =
                        rest.call(cancel ? "DELETE" : "GET", "order", pair + "&origClientOrderId=" + id);
                    if (cancel && result.contains("code"))
                        result = rest.call("GET", "order", pair + "&origClientOrderId=" + id);
                }
                if (result.contains("code")) {
                    int code = result.at("code");
                    if (submit && (code == -2010 || code == -1013 || code == -1021 || code == -1111)) {
                        report(State::Rejected);
                        continue;
                    }
                    throw std::runtime_error("unresolved order " + id);
                }
                double qty = num(result.at("executedQty")),
                       value = num(result.at("cummulativeQuoteQty"));
                double delta = qty - r.qty;
                auto status = result.at("status").get<std::string>();
                State state;
                if (status == "NEW")
                    state = State::Open;
                else if (status == "PARTIALLY_FILLED")
                    state = State::PartiallyFilled;
                else if (status == "FILLED")
                    state = State::Filled;
                else if (status == "EXPIRED" || status == "CANCELED" || status == "EXPIRED_IN_MATCH")
                    state = State::Canceled;
                else if (status == "REJECTED")
                    state = State::Rejected;
                else
                    throw std::runtime_error("unexpected order state");
                report(state, delta, delta ? (value - r.value) / delta : 0);
                r.qty = qty;
                r.value = value;
                r.poll = now() + 250000;
            } catch (const std::exception &e) {
                // Never replay an ambiguous POST. Reconcile by client ID until terminal.
                guard.kill();
                r.poll = now() + 2000000;
                std::cerr << "execution halted: " << e.what() << '\n';
            }
        }
        if (!has)
            std::this_thread::sleep_for(1ms);
    }
}
} // namespace ty
