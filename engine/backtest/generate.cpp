#include "data.hpp"
#include <iostream>
int main(int argc, char **argv) try {
    int count = argc > 1 ? std::stoi(argv[1]) : 20000;
    ty::Synthetic g(argc > 2 ? std::stoull(argv[2]) : 43);
    std::string mode = argc > 3 ? argv[3] : "both";
    if (count < 1 || (mode != "BTCUSDT" && mode != "ETHUSDT" && mode != "both"))
        throw std::runtime_error("generate count seed BTCUSDT|ETHUSDT|both");
    ty::header(std::cout);
    for (int j = 0; j < count; j++) {
        int s = mode == "both" ? j % 2 : mode == "ETHUSDT";
        ty::write(std::cout, g.next(s, 1735689600000000LL + 50000LL * j));
    }
} catch (std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
