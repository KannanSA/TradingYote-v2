// Carry quantities before the delayed fill. Mark any missing bar at the last known trade.
#include <algorithm>
#include <cmath>
extern "C" double draw(const double *a,const double *b,int length,const double *states,const double *fills,
                       int delay,double finalCash,double initial,double fee,double slip,double *out){
    double peak=initial,worst=0,btc=0,eth=0;
    const auto terminal=states+(length-1)*8;
    double cash=terminal[1],q0=-fills[2*length],q1=-fills[2*length+1];
    cash-=(q0*a[4*(length*240-5)]+q1*b[4*(length*240-5)])*(1-slip)*(1-fee);
    double pos0=0,pos1=0,current=initial;
    for(int i=0;i<length;++i){
        const auto row=states+8*i;
        for(int j=0;j<240;++j){
            if(j==delay){
                if(i==length-1){current=cash;pos0=q0;pos1=q1;}
                else{current=row[1];pos0=row[2];pos1=row[3];}
            }
            if(i==length-1 && j==235){current=finalCash;pos0=pos1=0.;}
            const int k=i*240+j;
            const auto ac=a[k*4+3],bc=b[k*4+3];
            if(std::isfinite(ac))btc=ac;
            if(std::isfinite(bc))eth=bc;
            double equity=current+pos0*btc+pos1*eth;
            peak=std::max(peak,equity);
            worst=std::max(worst,1-equity/peak);
            if(out)out[k]=equity;
        }
    }
    return worst;
}
