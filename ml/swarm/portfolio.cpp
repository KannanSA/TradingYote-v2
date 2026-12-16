// Research-only account. Two spot assets and cash. Targets only trigger trades when they change.
#include <algorithm>
#include <cmath>
#include <cstdint>
struct Bar{double open[2], close[2],last[2];};
struct State{double equity, cash, qty[2], fees, slip, fills, stale;};
extern "C" int run(const Bar *px, const double *targets,int size,double fee,double slip,double initial,
                    double *marks, State *states,double *fills){
  State s{};s.cash=initial;
  double previous[2]={-1.,-1.};
  for(int i=0;i<size;i++){
    auto &p=px[i];
    auto w=targets+2*i;
    if(w[0]<0||w[1]<0||!std::isfinite(w[0]+w[1])||w[0]+w[1]>1.0000001)return -1;
    if(previous[0]!=w[0] || previous[1]!=w[1]){
      if(std::isfinite(p.open[0])&&std::isfinite(p.open[1])&&p.open[0]>0&&p.open[1]>0){
        double equity=s.cash+s.qty[0]*p.open[0]+s.qty[1]*p.open[1];
        double need[2]={}; double total=0;
        for(int j=0;j<2;j++){
          double delta=equity*w[j]/p.open[j]-s.qty[j];
          if(delta<0){
            double gross=-delta*p.open[j]*(1-slip);
            s.cash+=gross*(1-fee);s.qty[j]+=delta;s.fees+=gross*fee;s.slip+=-delta*p.open[j]*slip;
            if(fills)fills[i*2+j]=delta;
            s.fills++;
          }else{
            need[j]=delta;
            total+=delta*p.open[j]*(1+slip)*(1+fee);
          }
        }
        double ratio=total>0?std::min(1.,s.cash/total):0.;
        for(int j=0;j<2;j++){
          double q=need[j]*ratio;
          if(q>0){
            double gross=q*p.open[j]*(1+slip);
            s.cash-=gross*(1+fee);s.qty[j]+=q;s.fees+=gross*fee;s.slip+=q*p.open[j]*slip;
            if(fills)fills[i*2+j]=q;
            s.fills++;
          }
          previous[j]=w[j];
        }
        if(s.cash < -1e-7 || s.qty[0]<0 || s.qty[1]<0)return -2;
        s.cash=std::max(0.,s.cash);
      }else s.stale++;
    }
    if(i==size-1)for(int j=0;j<2;j++)if(s.qty[j]>0){
      if(!std::isfinite(p.last[j]))return -3;
      double gross=s.qty[j]*p.last[j]*(1-slip);
      s.cash+=gross*(1-fee);s.fees+=gross*fee;s.slip+=s.qty[j]*p.last[j]*slip;
      if(fills)fills[size*2+j]=-s.qty[j];
      s.qty[j]=0;s.fills++;
    }
    s.equity=s.cash+s.qty[0]*p.close[0]+s.qty[1]*p.close[1];
    if(!(s.equity>0))return -4;
    marks[i]=s.equity;
    if(states)states[i]=s;
  }
  return int(s.fills);
}
