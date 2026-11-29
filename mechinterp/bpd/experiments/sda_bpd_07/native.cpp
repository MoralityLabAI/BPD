// SDA-BPD-07 FP64 CPU reference. Caller owns all memory; row-major buffers.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cblas.h>
#include <omp.h>

#ifdef SCIPY_BLAS
extern "C" {
void scipy_cblas_dgemv(CBLAS_LAYOUT,CBLAS_TRANSPOSE,int,int,double,const double*,int,const double*,int,double,double*,int);
void scipy_cblas_dgemm(CBLAS_LAYOUT,CBLAS_TRANSPOSE,CBLAS_TRANSPOSE,int,int,int,double,const double*,int,const double*,int,double,double*,int);
void scipy_openblas_set_num_threads(int);
}
#define GEMV scipy_cblas_dgemv
#define GEMM scipy_cblas_dgemm
#define BLAS_THREADS scipy_openblas_set_num_threads
#else
extern "C" void openblas_set_num_threads(int);
#define GEMV cblas_dgemv
#define GEMM cblas_dgemm
#define BLAS_THREADS openblas_set_num_threads
#endif

static inline double dot(const double* x,const double* y,int n){
    double s=0;
    #pragma omp simd reduction(+:s)
    for(int i=0;i<n;++i)s+=x[i]*y[i];
    return s;
}
extern "C" void threads(int n){omp_set_dynamic(0);omp_set_num_threads(n);BLAS_THREADS(n);}
static inline void read_one(int d,int b,int r,const uint16_t* p,const double* B,const double* U,const double* V,const double* x,double* y){
    for(int h=0;h<d;h+=b){
        for(int i=0;i<b;++i){double s=0;
            for(int j=0;j<b;++j)s+=B[(h+i)*b+j]*x[p[h+j]];
            y[p[h+i]]=s;
        }
    }
    for(int k=0;k<r;++k){const double z=dot(V+k*d,x,d);
        #pragma omp simd
        for(int i=0;i<d;++i)y[i]+=U[k*d+i]*z;
    }
}
extern "C" void packed(int d,int b,int r,int batch,const uint16_t* p,const double* B,const double* U,const double* V,const double* X,double* Y){
    #pragma omp parallel for if(batch>=4 && omp_get_max_threads()>1) schedule(static)
    for(int j=0;j<batch;++j)read_one(d,b,r,p,B,U,V,X+j*d,Y+j*d);
}
extern "C" void dense(int d,int batch,const double* A,const double* X,double* Y){
    if(batch==1)GEMV(CblasRowMajor,CblasNoTrans,d,d,1,A,d,X,1,0,Y,1);
    else GEMM(CblasRowMajor,CblasNoTrans,CblasTrans,batch,d,d,1,X,d,A,d,0,Y,d);
}
// One-sample SGD on 1/2||y-target||^2; all factor gradients use old U,V.
// workspace exactly d+2*r doubles; no dense state or allocations.
// mode=0 normal; 1 freezes V (random-feature control).
extern "C" double update(int d,int b,int r,const uint16_t* p,double* B,double* U,double* V,const double* x,const double* target,double lr,int mode,double* work){
    double* e=work;double* z=e+d;double* g=z+r;
    read_one(d,b,r,p,B,U,V,x,e);
    for(int i=0;i<d;++i)e[i]=target[i]-e[i];
    for(int k=0;k<r;++k){z[k]=dot(V+k*d,x,d);g[k]=dot(U+k*d,e,d);}
    double norm2=0;
    for(int h=0;h<d;h+=b)for(int i=0;i<b;++i)for(int j=0;j<b;++j){const double q=e[p[h+i]]*x[p[h+j]];norm2+=q*q;}
    norm2+=dot(e,e,d)*dot(z,z,r);
    if(mode==0)norm2+=dot(x,x,d)*dot(g,g,r);
    const double a=lr/std::max(1.0,std::sqrt(norm2));
    for(int h=0;h<d;h+=b)for(int i=0;i<b;++i)for(int j=0;j<b;++j)B[(h+i)*b+j]+=a*e[p[h+i]]*x[p[h+j]];
    for(int k=0;k<r;++k){
        for(int i=0;i<d;++i)U[k*d+i]+=a*z[k]*e[i];
        if(mode==0)for(int i=0;i<d;++i)V[k*d+i]+=a*g[k]*x[i];
    }
    return dot(e,e,d);
}
extern "C" double dense_update(int d,double* A,const double* x,const double* target,double lr,double* e){
    dense(d,1,A,x,e);
    for(int i=0;i<d;++i)e[i]=target[i]-e[i];
    const double loss=dot(e,e,d),a=lr/std::max(1.0,std::sqrt(loss*dot(x,x,d)));
    for(int i=0;i<d;++i){
        #pragma omp simd
        for(int j=0;j<d;++j)A[i*d+j]+=a*e[i]*x[j];
    }
    return loss;
}
extern "C" void train_packed(int d,int b,int r,int count,const uint16_t* p,double* B,double* U,double* V,const double* X,const double* Y,double lr,int mode,double* work,double* losses){
    for(int i=0;i<count;++i)losses[i]=update(d,b,r,p,B,U,V,X+i*d,Y+i*d,lr,mode,work);
}
extern "C" void train_dense(int d,int count,double* A,const double* X,const double* Y,double lr,double* work,double* losses){
    for(int i=0;i<count;++i)losses[i]=dense_update(d,A,X+i*d,Y+i*d,lr,work);
}
