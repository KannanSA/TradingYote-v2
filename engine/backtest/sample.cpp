// Consume clean, chronologically ordered minute records. Share the native
// history adapter and never bridge a missing observation in a sequence.
#include "minutes.hpp"
#include <iostream>
using namespace ty;
int main(int argc, char **argv) {
    if (argc != 4)
        return 1;
    std::ifstream bars(argv[1], std::ios::binary);
    std::ofstream out(argv[2], std::ios::binary);
    if (!bars || !out)
        return 2;
    Time origin = std::stoll(argv[3]);
    Time prev = -1;
    Sequence history{};
    BarFeatures features;
    Bar b{};
    while (bars.read(reinterpret_cast<char *>(&b), sizeof(b))) {
        if (b.ms <= prev || b.ms % 60000 || b.trades <= 0)
            return 3;
        if (b.ms - prev != 60000)
            features = {};
        prev = b.ms;
        std::move(history.begin() + 1, history.end(), history.begin());
        history.back() = features.update(b);
        Time end = b.ms / 60000 - origin + 1;
        if (end % 15 == 0 && features.n >= 27) {
            out.write(reinterpret_cast<const char *>(&end), sizeof(end));
            out.write(reinterpret_cast<const char *>(&history), sizeof(history));
        }
    }
    out.flush();
    return (!bars.eof() || bars.gcount() != 0 || !out) ? 4 : 0;
}
