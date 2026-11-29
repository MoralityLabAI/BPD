// SDA09 native bounded routing. FP64, caller supplies valid arrays and route.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <numeric>
#include <chrono>
#include <limits>
extern "C" double update(int,int,int,const uint16_t*,double*,double*,double*,const double*,const double*,double,int,double*);
struct Edge { int a,b; double w; };
struct Router {
    int d,k,m,mode; uint32_t rng;
    std::vector<uint16_t> nbr, next, route, perm;
    std::vector<double> sums, px, py, invnorm, migrated;
    std::vector<Edge> edges, second;
    std::vector<int> link, head, order, group, mate, pairs, pairmate, inv, used;
    Router(int D,int K,int M,int Mode,uint32_t seed):d(D),k(K),m(M),mode(Mode),rng(seed?seed:1),nbr(d*k),next(d*k),route(d),perm(d),sums(d*k),px(d*m),py(d*m),invnorm(d),migrated(d*4),link(4*d),head(4*256),order(d),group(d),mate(d),pairs(d),pairmate(d/2),inv(d),used(d) {
        edges.reserve(d*k);second.reserve(d*k);
        std::iota(order.begin(),order.end(),0);std::iota(perm.begin(),perm.end(),0);for(int i=d-1;i>0;--i)std::swap(perm[i],perm[draw(i+1)]);
        for(int i=0;i<d;++i)for(int j=0;j<k;++j){int x;do{x=draw(d);}while(x==i||contains(&nbr[i*k],j,x));nbr[i*k+j]=x;}
    }
    uint32_t rand(){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;}
    int draw(int n){return int(rand()%uint32_t(n));}
    static bool contains(const uint16_t* p,int n,int j){for(int i=0;i<n;++i)if(p[i]==j)return true;return false;}
    static void compress(std::vector<Edge>& e){
        std::sort(e.begin(),e.end(),[](auto&a,auto&b){return a.a!=b.a?a.a<b.a:a.b<b.b;});
        size_t n=0;for(auto x:e){if(n&&e[n-1].a==x.a&&e[n-1].b==x.b)e[n-1].w+=x.w;else e[n++]=x;}e.resize(n);
        std::sort(e.begin(),e.end(),[](auto&a,auto&b){return a.w!=b.w?a.w>b.w:a.a!=b.a?a.a<b.a:a.b<b.b;});
    }
    void match(const std::vector<Edge>& e,int n,std::vector<int>& out){
        std::fill(out.begin(),out.begin()+n,-1);
        for(auto x:e)if(out[x.a]<0&&out[x.b]<0){out[x.a]=x.b;out[x.b]=x.a;}
        int first=-1;for(int i=0;i<n;++i)if(out[i]<0){if(first<0)first=i;else{out[first]=i;out[i]=first;first=-1;}}
    }
    void observe(const double*x,const double*y){
        for(int i=0;i<d;++i){double a=y[mode==2?perm[i]:i];for(int j=0;j<k;++j)sums[i*k+j]+=a*x[nbr[i*k+j]];}
        if(m){int h=draw(m);double s=(rand()&1)?1.:-1.;for(int i=0;i<d;++i){px[i*m+h]+=s*x[i];py[i*m+h]+=s*y[mode==2?perm[i]:i];}}
    }
    unsigned code(const double* a,int table){unsigned h=0;for(int j=0;j<8;++j)h|=unsigned(a[8*table+j]>=0)<<j;return h;}
    void buckets(){
        std::fill(head.begin(),head.end(),-1);
        for(int i=0;i<d;++i){double s=0;for(int h=0;h<m;++h)s+=px[i*m+h]*px[i*m+h];invnorm[i]=1/std::sqrt(std::max(s,1e-30));
            for(int t=0;t<4;++t){int h=t*256+code(&px[i*m],t);link[t*d+i]=head[h];head[h]=i;}}
    }
    int best(int i,const uint16_t* taken,int n){
        double bw=-1;int bj=-1;
        for(int t=0;t<4;++t){unsigned h=code(&py[i*m],t);for(int sign=0;sign<2;++sign){int j=head[t*256+(sign?(h^255):h)],vis=0;
            for(;j>=0&&vis<24;j=link[t*d+j],++vis){if(j==i||contains(taken,n,j))continue;double z=0;for(int a=0;a<m;++a)z+=px[j*m+a]*py[i*m+a];z=std::abs(z)*invnorm[j];if(z>bw||(z==bw&&j<bj)){bw=z;bj=j;}}}}
        return bj;
    }
    void refresh(){
        if(m)buckets();
        for(int i=0;i<d;++i){std::iota(order.begin(),order.begin()+k,0);std::sort(order.begin(),order.begin()+k,[&](int a,int b){double x=std::abs(sums[i*k+a]),y=std::abs(sums[i*k+b]);return x!=y?x>y:a<b;});auto dest=&next[i*k];int keep=k/2;
            for(int j=0;j<keep;++j)dest[j]=nbr[i*k+order[j]];
            for(int j=keep;j<k;++j){int x=-1;if(m&&j<k-2)x=best(i,dest,j);if(x<0){do{x=draw(d);}while(x==i||contains(dest,j,x));}dest[j]=x;}}
        nbr.swap(next);std::fill(sums.begin(),sums.end(),0);std::fill(px.begin(),px.end(),0);std::fill(py.begin(),py.end(),0);
    }
    void propose(){
        edges.clear();second.clear();for(int i=0;i<d;++i)for(int j=0;j<k;++j){int a=nbr[i*k+j];edges.push_back({std::min(a,i),std::max(a,i),std::abs(sums[i*k+j])});}compress(edges);match(edges,d,mate);
        int h=0;for(int i=0;i<d;++i)if(i<mate[i]){pairs[2*h]=i;pairs[2*h+1]=mate[i];group[i]=group[mate[i]]=h++;}
        for(auto e:edges){int a=group[e.a],b=group[e.b];if(a!=b)second.push_back({std::min(a,b),std::max(a,b),e.w});}compress(second);match(second,d/2,pairmate);
        h=0;for(int i=0;i<d/2;++i)if(i<pairmate[i]){int j=pairmate[i];route[h++]=pairs[2*i];route[h++]=pairs[2*i+1];route[h++]=pairs[2*j];route[h++]=pairs[2*j+1];}
    }
    void regroup(uint16_t*p,double*B,int gate,double*out){
        propose();for(int i=0;i<d;++i){inv[p[i]]=i;group[route[i]]=i/4;}
        double total=0,oldscore=0,newscore=0,energy=0,kept=0;
        for(auto e:edges){total+=e.w;if(inv[e.a]/4==inv[e.b]/4)oldscore+=e.w;if(group[e.a]==group[e.b])newscore+=e.w;}
        std::fill(migrated.begin(),migrated.end(),0);for(int i=0;i<d*4;++i)energy+=B[i]*B[i];
        for(int h=0;h<d;h+=4)for(int i=0;i<4;++i)for(int j=0;j<4;++j){int a=inv[route[h+i]],b=inv[route[h+j]];if(a/4==b/4){double x=B[a*4+b%4];migrated[(h+i)*4+j]=x;kept+=x*x;}}
        double lost=std::max(0.,energy-kept),gain=(newscore-oldscore)/std::max(total,1e-30),threshold=.02+.08*lost/std::max(energy,1e-30);bool accept=!gate||gain>threshold;
        int changed=0;for(int i=0;i<d;++i)changed+=inv[route[i]]/4!=i/4;
        if(accept){std::copy(route.begin(),route.end(),p);std::copy(migrated.begin(),migrated.end(),B);}
        out[0]=accept;out[1]=lost;out[2]=gain;out[3]=threshold;out[4]=changed;out[5]=edges.size();out[6]=second.size();refresh();
    }
    size_t bytes(bool scratch){
        if(!scratch)return sizeof(uint16_t)*(nbr.capacity()+perm.capacity())+sizeof(double)*(sums.capacity()+px.capacity()+py.capacity());
        return sizeof(uint16_t)*(next.capacity()+route.capacity())+sizeof(double)*(invnorm.capacity()+migrated.capacity())+sizeof(Edge)*(edges.capacity()+second.capacity())+sizeof(int)*(link.capacity()+head.capacity()+order.capacity()+group.capacity()+mate.capacity()+pairs.capacity()+pairmate.capacity()+inv.capacity()+used.capacity());
    }
};
extern "C" void* create_router(int d,int k,int m,int mode,uint32_t seed){if(d%4||k>=d||k<2||(m!=0&&m!=32)||d>65535)return nullptr;return new Router(d,k,m,mode,seed);}
extern "C" void destroy_router(void* p){delete static_cast<Router*>(p);}
extern "C" size_t router_bytes(void* p,int scratch){return static_cast<Router*>(p)->bytes(scratch!=0);}
extern "C" void train_epoch(void* h,int d,int b,int r,int n,uint16_t*p,double*B,double*U,double*V,const double*X,const double*Y,double lr,double*work,double*losses){auto* a=static_cast<Router*>(h);for(int t=0;t<n;++t){losses[t]=update(d,b,r,p,B,U,V,X+t*d,Y+t*d,lr,0,work);if(a)a->observe(X+t*d,Y+t*d);}}
extern "C" void regroup_router(void* h,uint16_t*p,double*B,int gate,double*out){static_cast<Router*>(h)->regroup(p,B,gate,out);}
extern "C" double route_coverage(void* h,const uint16_t* truth){auto*a=static_cast<Router*>(h);std::vector<int> g(a->d);for(int i=0;i<a->d;++i)g[truth[i]]=i/4;int n=0;for(int i=0;i<a->d;++i)for(int j=0;j<a->k;++j)n+=g[i]==g[a->nbr[i*a->k+j]];return double(n)/(3*a->d);}
