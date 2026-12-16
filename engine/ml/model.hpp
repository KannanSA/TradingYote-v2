#pragma once
#include "market.hpp"
#include <cstdlib>
#include <memory>
#include <onnxruntime_cxx_api.h>
#include <random>
#include <sstream>
#include <stdexcept>
namespace ty {
using Sequence = std::array<Input, 8>;
struct FixedRnn {
    // Same affine transforms and recurrent tanh as ml/train.py, batch size 1.
    float obs[12][8]{}, bias[12]{}, memory[12][12]{}, out[12]{}, offset{};
    void load(const char *raw) {
        std::istringstream stream(raw);
        auto read = [&](float &f) {
            if (!(stream >> f) || !std::isfinite(f))
                throw std::runtime_error("invalid RNN weight");
        };
        for (auto &row : obs)
            for (auto &v : row)
                read(v);
        for (auto &v : bias)
            read(v);
        for (auto &row : memory)
            for (auto &v : row)
                read(v);
        for (auto &v : out)
            read(v);
        read(offset);
        std::string extra;
        if (stream >> extra)
            throw std::runtime_error("unexpected RNN weight");
    }
    float predict(const Sequence &seq) const noexcept {
        std::array<float, 12> state{}, next{};
        for (auto &x : seq) {
            for (int h = 0; h < 12; ++h) {
                float z = bias[h];
                for (int j = 0; j < 8; j++)
                    z += obs[h][j] * x[j];
                for (int j = 0; j < 12; j++)
                    z += memory[h][j] * state[j];
                next[h] = std::tanh(z);
            }
            state = next;
        }
        float z = offset;
        for (int i = 0; i < 12; i++)
            z += out[i] * state[i];
        return 1.f / (1.f + std::exp(-z));
    }
};
class Model {
    FixedRnn kernel;
    bool direct{};
    static Ort::Env &env() {
        static Ort::Env e(ORT_LOGGING_LEVEL_ERROR, "yote");
        return e;
    }
    static Ort::SessionOptions options() {
        Ort::SessionOptions o;
        o.SetIntraOpNumThreads(1);
        o.SetInterOpNumThreads(1);
        o.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        return o;
    }
    Ort::Session session;
    Ort::RunOptions run;
    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    alignas(64) Sequence input{};
    float output{};
    int64_t shape[3]{1, 8, 8}, outshape[2]{1, 1};
    Ort::Value x = Ort::Value::CreateTensor<float>(memory, input.front().data(), 64, shape, 3);
    Ort::Value y = Ort::Value::CreateTensor<float>(memory, &output, 1, outshape, 2);

  public:
    explicit Model(const char *path) : session(env(), path, options()) {
        if (session.GetInputCount() != 1 || session.GetOutputCount() != 1)
            throw std::runtime_error("bad model interface");
        Ort::AllocatorWithDefaultOptions allocator;
        auto weights =
            session.GetModelMetadata().LookupCustomMetadataMapAllocated("yote.rnn.v1", allocator);
        auto flag = std::getenv("YOTE_INFERENCE");
        direct = flag && std::string_view(flag) == "ort";
        if (!direct) {
            if (!weights)
                throw std::runtime_error("missing RNN weights");
            kernel.load(weights.get());
        }
        std::mt19937 rng(15);
        std::normal_distribution<float> noise;
        for (int i = 0; i < 64; i++) {
            Sequence sample{};
            if (i)
                for (auto &row : sample)
                    for (auto &value : row)
                        value = noise(rng);
            auto reference = ort(sample);
            if (!direct && !(std::abs(reference - kernel.predict(sample)) < 2e-5f))
                throw std::runtime_error("model/ORT mismatch");
        }
    }
    Model(const Model &) = delete;
    float predict(const Sequence &features) {
        if (direct)
            return ort(features);
        auto p = kernel.predict(features);
        if (!std::isfinite(p))
            throw std::runtime_error("model failed");
        return p;
    }
    float ort(const Sequence &features) {
        input = features;
        static constexpr const char *ins[] = {"features"}, *outs[] = {"prob"};
        session.Run(run, ins, &x, 1, outs, &y, 1);
        if (!(output >= 0 && output <= 1))
            throw std::runtime_error("invalid score");
        return output;
    }
};
// The loader owns construction and reclamation. Only the consumer touches active.
class Models {
    Model *active;
    std::atomic<Model *> staged{}, retired{};

  public:
    explicit Models(const char *path) : active(new Model(path)) {}
    ~Models() {
        delete active;
        delete staged.load();
        delete retired.load();
    }
    void stage(const char *path) {
        delete retired.exchange(nullptr);
        auto next = std::make_unique<Model>(path);
        delete staged.exchange(next.release());
    }
    float predict(const Sequence &x) {
        if (!retired.load(std::memory_order_acquire) && staged.load(std::memory_order_acquire)) {
            if (auto next = staged.exchange(nullptr)) {
                retired.store(active, std::memory_order_release);
                active = next;
            }
        }
        return active->predict(x);
    }
};
} // namespace ty
