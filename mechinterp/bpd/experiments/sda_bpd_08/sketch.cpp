// Streaming edge observations; link against the SDA07 native update.
#include <cstdint>
#include <cmath>
extern "C" double update(int,int,int,const uint16_t*,double*,double*,double*,const double*,const double*,double,int,double*);
extern "C" void train_sketch(int d,int b,int r,int k,int n,const uint16_t* p,double* B,double* U,double* V,const double* X,const double* Y,double lr,double* work,const uint16_t* nbr,double* sums,int mode,const uint16_t* response_perm,double* losses){
    for(int t=0;t<n;++t){
        const double* x=X+t*d;const double* y=Y+t*d;
        losses[t]=update(d,b,r,p,B,U,V,x,y,lr,0,work);
        if(mode<0)continue;
        const double* z=mode==1?work:y;
        for(int i=0;i<d;++i){
            const double a=z[mode==2?response_perm[i]:i];
            for(int j=0;j<k;++j)sums[i*k+j]+=a*x[nbr[i*k+j]];
        }
    }
}
