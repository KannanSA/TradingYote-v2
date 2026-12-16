#include "analytics.hpp"
#include "data.hpp"
#include "research.hpp"
#include <gtest/gtest.h>
#include <thread>
using namespace ty;
TEST(Book, Reconciliation) {
    Book b;
    b.reset(100);
    b.bids.set({98, 4});
    b.bids.set({99, 2});
    b.asks.set({101, 1});
    std::array<Level, 1> del{{{99, 0}}}, add{{{100, 3}}};
    EXPECT_EQ(b.diff(88, 100, del, add), Update::Stale);
    EXPECT_EQ(b.bids.best(), 99);
    EXPECT_EQ(b.diff(99, 102, del, add), Update::Applied);
    EXPECT_EQ(b.bids.best(), 98);
    EXPECT_EQ(b.asks.best(), 100);
    EXPECT_EQ(b.diff(104, 105, del, add), Update::Gap);
    EXPECT_EQ(b.diff(103, 103, del, add), Update::Gap);
    b.reset(105);
    b.bids.set({99, 2});
    EXPECT_EQ(b.diff(106, 106, add, del), Update::Gap);
}
TEST(Book, Crossed) {
    Book b;
    b.reset(10);
    b.bids.set({99, 1});
    b.asks.set({101, 1});
    std::vector<Level> bids{{102, 1}}, empty;
    EXPECT_EQ(b.diff(11, 11, bids, empty), Update::Gap);
}
TEST(Queue, BoundedAndOrdered) {
    Spsc<int, 4> q;
    int v;
    EXPECT_FALSE(q.pop(v));
    for (int i = 0; i < 4; i++)
        ASSERT_TRUE(q.push(i));
    EXPECT_FALSE(q.push(5));
    for (int i = 0; i < 4; i++) {
        ASSERT_TRUE(q.pop(v));
        EXPECT_EQ(i, v);
    }
    std::thread writer([&] {
        for (int i = 0; i < 100000; i++)
            while (!q.push(i))
                std::this_thread::yield();
    });
    for (int i = 0; i < 100000; i++) {
        while (!q.pop(v))
            std::this_thread::yield();
        EXPECT_EQ(i, v);
    }
    writer.join();
}
TEST(Risk, CollarExposureAndRatio) {
    Risk r;
    Account a;
    a.mark = 100000;
    Order o{1, 0, .001, 100000};
    EXPECT_TRUE(r.allow(o, a, 0));
    o.limit = 101000;
    EXPECT_FALSE(r.allow(o, a, 0));
    o.limit = NAN;
    EXPECT_FALSE(r.allow(o, a, 0));
    o.limit = 100000;
    a.position = .005;
    EXPECT_FALSE(r.allow(o, a, 0));
    a.position = 0;
    a.mark = o.limit = 125000;
    o.qty = .005;
    EXPECT_FALSE(r.allow(o, a, 0));
    o.qty = .001;
    for (int i = 1; i < 20; i++)
        EXPECT_TRUE(r.allow(o, a, i * 500000));
    EXPECT_FALSE(r.allow(o, a, 12000000));
    r.kill();
    EXPECT_FALSE(r.allow(o, a, 13000000));
    o.exit = true;
    EXPECT_FALSE(r.allow(o, a, 14000000));
}
TEST(Risk, Bucket) {
    Bucket b;
    for (int i = 0; i < 10; i++)
        EXPECT_TRUE(b.take(5));
    EXPECT_FALSE(b.take(6));
    EXPECT_TRUE(b.take(200005));
}
TEST(Risk, RollingAndDaily) {
    Risk a;
    a.mark(1000000, 100);
    a.mark(30000000, 70);
    EXPECT_TRUE(a.killed);
    Risk b;
    b.mark(1000000, 30);
    b.mark(70000000, -15);
    EXPECT_FALSE(b.killed);
    b.mark(140000000, -71);
    EXPECT_TRUE(b.killed);
}
TEST(Risk, KillCancelsAndFlattens) {
    Models m(MODEL_PATH);
    Core c(m);
    Synthetic g(5);
    c.cfg.enabled = false;
    for (int i = 0; i < 2; i++) {
        auto t = g.next(i, 100 + i);
        c.tick(t);
        c.account[i].fill(lots[i], t.mid(), 0, t.us);
        c.orders[i] = {1, i, .001, t.mid(), 0, 0, 100, 200, true, false, false, State::Pending};
    }
    c.cfg.enabled = true;
    c.risk.kill();
    c.service(201);
    EXPECT_TRUE(c.risk.killed);
    EXPECT_EQ(c.stats.fills, 2);
    for (int i = 0; i < 2; i++) {
        EXPECT_EQ(c.account[i].position, 0);
        EXPECT_FALSE(c.orders[i].active());
    }
    c.tick(g.next(0, 500));
    EXPECT_EQ(c.stats.fills, 2);
}
TEST(Execution, PassiveQueueAndPartial) {
    Models m(MODEL_PATH);
    Core c(m);
    Synthetic g(2);
    auto t = g.next(0, 1000);
    c.cfg.enabled = false;
    c.tick(t);
    c.cfg.enabled = true;
    double px = t.bids[0].px;
    c.orders[0] = {1, 0, .001, px, 0, .002, 1000, 1000, true, false, false, State::Open};
    t.trade = px;
    t.flow = -.0025;
    t.us += 100;
    c.tick(t);
    EXPECT_EQ(c.orders[0].state, State::PartiallyFilled);
    EXPECT_NEAR(c.account[0].position, .0005, 1e-9);
    t.us += 100;
    c.tick(t);
    EXPECT_NEAR(c.account[0].position, .001, 1e-9);
}
TEST(Execution, ArrivalUsesPreviousBook) {
    Models m(MODEL_PATH);
    Core c(m);
    Synthetic g(4);
    auto t = g.next(0, 1000);
    c.cfg.enabled = false;
    c.tick(t);
    c.cfg.enabled = true;
    double price = t.asks[0].px;
    c.orders[0] = {1, 0, .001, price * 1.004, 0, 0, 1000, 1200, false, false, false, State::Pending};
    c.service(1199);
    EXPECT_EQ(c.stats.fills, 0);
    t.us = 1400;
    for (auto &l : t.asks)
        l.px += 2000;
    c.tick(t);
    EXPECT_NEAR(c.account[0].basis, price * (1 + c.cfg.slip * .0001), 1e-8);
}
TEST(Model, InferenceAndReload) {
    Models m(MODEL_PATH);
    auto p = m.predict({});
    EXPECT_GT(p, 0);
    EXPECT_LT(p, 1);
    EXPECT_THROW(m.stage("missing.onnx"), Ort::Exception);
    EXPECT_EQ(p, m.predict({}));
    for (int i = 0; i < 4; i++) {
        m.stage(MODEL_PATH);
        EXPECT_EQ(p, m.predict({}));
    }
}
TEST(Replay, ValidationAndRoundTrip) {
    Synthetic g(6);
    auto t = g.next(0, 1000);
    std::ostringstream out;
    out << std::setprecision(15);
    write(out, t);
    auto copy = parse(out.str());
    EXPECT_NEAR(copy.mid(), t.mid(), 1e-7);
    EXPECT_THROW(parse("1,BTCUSDT,1,0,nan"), std::runtime_error);
}
TEST(Model, DirectRuntimeParity) {
    Model model(MODEL_PATH);
    Sequence seq{};
    Synthetic g(44);
    Features features;
    for (int i = 0; i < 100; i++) {
        auto t = g.next(0, 1000 + i);
        seq[i % 8] = features(t);
        EXPECT_NEAR(model.ort(seq), model.predict(seq), 2e-5);
    }
}
TEST(Execution, SingleAndProtective) {
    Models m(MODEL_PATH);
    Core c(m);
    Synthetic g(777);
    for (int i = 0; i < 4000; i++) {
        c.tick(g.next(i % 2, 1000000LL + i * 50000LL));
        EXPECT_FALSE(c.account[0].position && c.account[1].position);
    }
    EXPECT_GT(c.stats.closed, 0);
    c.cfg.enabled = false;
    c.service(210000000);
    c.account[0] = {};
    c.orders[0] = {};
    auto t = g.next(0, 220000000);
    c.account[0].mark = t.mid();
    c.account[0].fill(.001, t.mid() * 1.01, 0, t.us);
    c.tick(t);
    c.service(t.us + 20000);
    EXPECT_EQ(c.account[0].position, 0);
}
TEST(Execution, TakeProfitAndStopLossWhilePaused) {
    Models models(MODEL_PATH);
    for (bool stop : {true, false}) {
        Core c(models);
        c.cfg.enabled = false;
        c.cfg.stopBps = 20;
        c.cfg.takeBps = 30;
        Synthetic market(32);
        for (int j = 0; j < 8; ++j)
            c.tick(market.next(0, 1000 + j));
        auto t = market.next(0, 2000);
        double basis = t.mid() * (stop ? 1.0025 : .9965);
        c.account[0].fill(.001, basis, 0, 1500);
        c.tick(t);
        ASSERT_TRUE(c.orders[0].active());
        EXPECT_FALSE(c.orders[0].passive);
        c.service(30000);
        EXPECT_EQ(c.account[0].position, 0.);
        EXPECT_EQ(c.stats.stops, stop ? 1U : 0U);
        EXPECT_EQ(c.stats.targets, stop ? 0U : 1U);
    }
}
TEST(Replay, NextOpenAndGap) {
    Models m(MODEL_PATH);
    Config config;
    config.passive = false;
    Core c(m, config);
    c.orders[0] = {12, 0, .001, 100500, 0, 0, 1000, 1250, false, false, false, State::Pending};
    c.minuteOpen(0, 1001, 100100, true, false);
    EXPECT_NEAR(c.account[0].basis, 100100 * (1 + config.slip * .0001), 1e-6);
    c.orders[1] = {13, 1, .03, 3000, 0, 0, 1000, 1250, false, false, false, State::Pending};
    c.minuteOpen(1, 600000000, 2900, true, true);
    EXPECT_EQ(c.account[1].position, 0.);
    EXPECT_EQ(c.orders[1].state, State::Canceled);
}

TEST(Research, BoundedPermissions) {
    Json good = {{"score", .4}, {"positive", 2}, {"publishers", 3}, {"allow", true}};
    Json j = {{"at", 100},
              {"until", 900},
              {"state", "ready"},
              {"model", "Qwen3.6-35B-A3B-4bit"},
              {"assets", {{"BTC", good}, {"ETH", good}}}};
    j["assets"]["ETH"]["positive"] = 1;
    auto r = Research::parse(j);
    Models m(MODEL_PATH);
    Core c(m);
    c.research(r.mask, r.from, r.until);
    EXPECT_EQ(c.entries(100999999), 0U);
    EXPECT_EQ(c.entries(101000000), 1U);
    EXPECT_EQ(c.entries(900000000), 0U);
    j["until"] = 1001;
    EXPECT_EQ(Research::parse(j).mask, 0U);
    EXPECT_EQ(readReport("missing").mask, 0U);
}
TEST(Research, BlockBuysAllowProtectiveSells) {
    Models m(MODEL_PATH);
    Core c(m);
    Synthetic g(777);
    c.research(0, 0, 0);
    for (int i = 0; i < 400; ++i)
        c.tick(g.next(0, 1000 + i * 50000LL));
    EXPECT_EQ(c.stats.fills, 0U);
    EXPECT_GT(c.vetoes, 0U);
    c.orders[0] = {1, 0, .001, 100500, 0, 0, 20000000, 20000020, false, false, false, State::Pending};
    c.service(20000030);
    EXPECT_EQ(c.orders[0].state, State::Canceled);
    auto t = g.next(0, 21000000);
    c.account[0].fill(.001, t.mid() * 1.01, 0, t.us);
    c.tick(t);
    c.service(t.us + 10000);
    EXPECT_EQ(c.account[0].position, 0.);
    EXPECT_EQ(c.stats.stops, 1U);
    c.research(3, t.us, 50000000);
    for (int i = 0; i < 400; ++i)
        c.tick(g.next(0, 22000000 + i * 50000LL));
    EXPECT_GT(c.stats.fills, 1U);
}
