#include "core.hpp"
#include "data.hpp"
#include <cstdlib>
#include <fstream>
#include <iostream>

static thread_local bool measuring = false;
static thread_local size_t allocations = 0;

void *operator new(std::size_t n) {
    if (measuring)
        ++allocations;
    if (auto p = std::malloc(n ? n : 1))
        return p;
    throw std::bad_alloc();
}
void operator delete(void *p) noexcept {
    std::free(p);
}
void operator delete(void *p, std::size_t) noexcept {
    std::free(p);
}
void *operator new[](std::size_t n) {
    return ::operator new(n);
}
void operator delete[](void *p) noexcept {
    std::free(p);
}
void operator delete[](void *p, std::size_t) noexcept {
    std::free(p);
}

using namespace ty;
int main(int argc, char **argv) {
    Models model(MODEL_PATH);
    Core core(model);
    Synthetic g(98);
    Features calc[2];
    std::ifstream input;
    std::string row;
    if (argc > 1) {
        input.open(argv[1]);
        if (!std::getline(input, row))
            return 2;
        std::cout << std::setprecision(9);
    }
    for (int i = 0; i < 20000; ++i) {
        if (argc > 1 && !std::getline(input, row))
            break;
        Tick t = argc > 1 ? parse(row) : g.next(i % 2, 1000000LL + 50000LL * i);
        measuring = true;
        core.tick(t);
        measuring = false;
        if (argc > 1) {
            for (auto v : calc[t.sym](t))
                std::cout << v << ',';
            std::cout << core.score[t.sym] << '\n';
        }
    }
    std::cerr << "Measured " << allocations << " operator new calls in core.tick\n";
    return allocations ? 1 : 0;
}
