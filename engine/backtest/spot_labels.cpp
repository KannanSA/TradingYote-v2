// Independent hypothetical spot entries for supervised learning. No account mutation.
// Do not use a label unless the entire maximum holding window precedes the split.
#include <algorithm>
#include <cmath>
#include <cstdint>
struct BarPrice {
    double open, high, low, close;
};
extern "C" void labels(const BarPrice *px, std::int64_t n, std::int64_t frequency,
                       int hold, double stop, double take, double *out) {
    constexpr double fee=.001;
    constexpr double slip=.0002;
    for(std::int64_t decision=frequency; decision+hold+1<n; decision+=frequency){
        const auto entry=decision+1;
        double price=px[entry].open*(1.+slip);
        if(!std::isfinite(px[decision-1].close) || price>px[decision-1].close*1.005)
            continue;
        auto exit=entry+hold;
        bool valid=true;
        for(auto t=entry;t<exit;++t){
            if(!std::isfinite(px[t].close)){valid=false; break;}
            if(px[t].low<=price*(1-stop)||px[t].high>=price*(1+take)){
                exit=std::min(exit,t+2);
                break;
            }
        }
        double last=px[exit].open;
        if(valid && std::isfinite(last))
            out[decision/frequency]=(last*(1-slip)*(1-fee)/(price*(1+fee))-1)/stop;
    }
}
