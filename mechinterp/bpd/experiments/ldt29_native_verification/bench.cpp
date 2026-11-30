#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <immintrin.h>
#include <iostream>
#include <list>
#include <memory>
#include <memory_resource>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using U=uint64_t; using Clock=std::chrono::steady_clock; using Vec=std::vector<U>;
static void need(bool b,const char* s){if(!b)throw std::runtime_error(s);}
static double us(Clock::time_point a){return std::chrono::duration<double,std::micro>(Clock::now()-a).count();}
struct Mask{std::array<U,16> w{};bool operator==(const Mask&)const=default;};
struct Hash{size_t operator()(const Mask& f)const noexcept{U h=0xcbf29ce484222325ULL;for(U v:f.w){h^=v;h*=0x100000001b3ULL;}return h;}};
static bool bit(const Mask& f,int x){return (f.w[x/64]>>(x%64))&1;}
static void set(Mask& f,int x){f.w[x/64]|=U(1)<<(x%64);}
struct Arc{int j,a,b;};
struct State{int k,b,d,n;Mask s;std::vector<Arc> arcs;};
struct Topo{int m,h,N,nw,nc;std::vector<State> s;std::vector<Vec> z,o;Vec all;
 Topo(int m_,int h_):m(m_),h(h_),N(1<<m),nw(N/64){std::unordered_map<int,int> ids;auto add=[&](int k,int b,int d){int key=(k<<m)|b;auto it=ids.find(key);if(it!=ids.end())return it->second;int id=s.size();State v{k,b,d,1<<(m-d),{}, {}};for(int x=0;x<N;x++)if((x&k)==b)set(v.s,x);s.push_back(std::move(v));ids.emplace(key,id);return id;};add(0,0,0);for(size_t i=0;i<s.size();i++){int k=s[i].k,b=s[i].b,d=s[i].d;if(d==h)continue;for(int j=0;j<m;j++)if(!(k>>j&1)){int a=add(k|(1<<j),b,d+1),c=add(k|(1<<j),b|(1<<j),d+1);s[i].arcs.push_back({j,a,c});}}nc=(s.size()+63)/64;z.assign(m,Vec(nc));o=z;all.assign(nc,~U(0));if(s.size()%64)all.back()=(U(1)<<(s.size()%64))-1;for(size_t i=0;i<s.size();i++)for(int j=0;j<m;j++)if(s[i].k>>j&1)((s[i].b>>j&1)?o:z)[j][i/64]|=U(1)<<(i%64);}
};
static Mask normalize(Mask f,int nw){if(f.w[0]&1)for(int i=0;i<nw;i++)f.w[i]=~f.w[i];return f;}
static bool constant_scalar(const Mask& f,const Mask& s,int nw){bool yes=false,no=false;for(int k=0;k<nw;k++){yes|=bool(f.w[k]&s.w[k]);no|=bool(~f.w[k]&s.w[k]);if(yes&&no)return false;}return true;}
static bool constant_avx(const Mask& f,const Mask& s,int nw){bool yes=false,no=false;for(int k=0;k<nw;k+=4){auto a=_mm256_loadu_si256((const __m256i*)&f.w[k]);auto b=_mm256_loadu_si256((const __m256i*)&s.w[k]);yes|=!_mm256_testz_si256(a,b);no|=!_mm256_testc_si256(a,b);if(yes&&no)return false;}return true;}
struct Track:std::pmr::memory_resource{size_t live=0,peak=0,allocs=0;void* do_allocate(size_t n,size_t a) override{auto p=std::pmr::new_delete_resource()->allocate(n,a);live+=n;peak=std::max(peak,live);allocs++;return p;}void do_deallocate(void*p,size_t n,size_t a)override{need(live>=n,"allocator underflow");live-=n;std::pmr::new_delete_resource()->deallocate(p,n,a);}bool do_is_equal(const memory_resource& x)const noexcept override{return this==&x;}};
using PV=std::pmr::vector<U>;
struct Entry{Mask f;PV v;size_t payload;Entry(const Mask& f_,const Vec& v_,size_t p,Track* r):f(f_),v(v_.begin(),v_.end(),r),payload(p){}};
struct FullCache{Track& mem;size_t cap,used=0,peak=0,hits=0,miss=0,evict=0;std::pmr::list<Entry> l;std::pmr::unordered_map<Mask,decltype(l.begin()),Hash> index;
 FullCache(Track& r,size_t c):mem(r),cap(c),l(&r),index(&r){}
 const PV* get(const Mask& f){auto it=index.find(f);if(it==index.end()){miss++;return nullptr;}hits++;l.splice(l.begin(),l,it->second);return &it->second->v;}
 void put(const Mask& f,const Vec& v,size_t p){if(p>cap)return;need(!index.contains(f),"duplicate put");while(used+p>cap){auto& e=l.back();used-=e.payload;index.erase(e.f);l.pop_back();evict++;}l.emplace_front(f,v,p,&mem);index.emplace(f,l.begin());used+=p;peak=std::max(peak,used);need(used<=cap,"payload cap");}
};
struct Pattern{std::array<uint8_t,81> p{};int n=0;};
struct Patterns{std::pmr::unordered_map<uint32_t,Pattern> map;size_t cap,used=0,peak=0,hits=0,miss=0;Patterns(Track& r,size_t c):map(&r),cap(c){};};
struct Support{int k=0;std::array<int,10> vars{};uint16_t f=0;};
static Support support(const Topo& t,const Mask& f){Support r;for(int j=0;j<t.m;j++){bool active=false;if(j<6){int sh=1<<j;U low=0;for(int i=0;i<64;i++)if(!(i&sh))low|=U(1)<<i;for(int w=0;w<t.nw;w++)if(((f.w[w]^(f.w[w]>>sh))&low)!=0){active=true;break;}}else{int sh=1<<(j-6);for(int w=0;w<t.nw;w++)if(!(w&sh)&&f.w[w]!=f.w[w|sh]){active=true;break;}}if(active)r.vars[r.k++]=j;}if(r.k<=4){for(int x=0;x<(1<<r.k);x++){int y=0;for(int j=0;j<r.k;j++)if(x>>j&1)y|=1<<r.vars[j];if(bit(f,y))r.f|=uint16_t(1u<<x);}if(r.f&1){unsigned all=(1u<<(1<<r.k))-1;r.f^=uint16_t(all);}}return r;}
static Pattern build_patterns(const Support& r,int horizon){Pattern p;int k=r.k,limit=1<<k;auto unanimous=[&](int a,int b){int v=-1;for(int x=0;x<limit;x++)if((x&a)==b){int y=(r.f>>x)&1;if(v>=0&&v!=y)return false;v=y;}return true;};for(int a=0;a<limit;a++){if(std::popcount((unsigned)a)>horizon)continue;for(int b=a;;b=(b-1)&a){if(unanimous(a,b)){bool min=true;for(int j=0;j<k;j++)if((a>>j&1)&&unanimous(a&~(1<<j),b&~(1<<j))){min=false;break;}if(min){need(p.n<81,"pattern overflow");p.p[p.n++]=uint8_t((a<<4)|b);}}if(!b)break;}}return p;}
static Vec lift(const Topo& t,const Support& r,const Pattern& p){Vec c(t.nc);for(int i=0;i<p.n;i++){int a=p.p[i]>>4,b=p.p[i]&15;for(int q=0;q<t.nc;q++){U z=t.all[q];for(int j=0;j<r.k;j++)if(a>>j&1)z&=((b>>j&1)?t.o:t.z)[r.vars[j]][q];c[q]|=z;}}return c;}
static Vec column(const Topo& t,const Mask& f,bool bytes){Vec c(bytes?(t.s.size()+7)/8:t.nc);if(bytes){auto* a=reinterpret_cast<uint8_t*>(c.data());for(size_t i=0;i<t.s.size();i++)a[i]=constant_avx(f,t.s[i].s,t.nw);}else for(size_t i=0;i<t.s.size();i++)if(constant_avx(f,t.s[i].s,t.nw))c[i/64]|=U(1)<<(i%64);return c;}
struct Event{std::vector<Mask> fs;std::vector<int> cost;};
struct Proof{std::vector<uint8_t> c;std::vector<int> v,j;};
static Proof produce(const Topo& t,const Event& e){Proof p;p.c.resize(t.s.size());p.v.resize(t.s.size());p.j.assign(t.s.size(),-1);for(int i=int(t.s.size())-1;i>=0;i--){auto& s=t.s[i];int c=0;for(auto& f:e.fs){int seen=0;for(int x=0;x<t.N;x++)if(bit(s.s,x)){seen|=1<<bit(f,x);if(seen==3)break;}c+=seen!=3;}p.c[i]=c;int v=s.n*c;for(auto& a:s.arcs){int z=p.v[a.a]+p.v[a.b]-s.n*e.cost[a.j];if(z>v){v=z;p.j[i]=a.j;}}p.v[i]=v;}return p;}
static int verify(const Topo& t,const Event& e,const Proof& p,const std::vector<uint8_t>& c){need(c.size()==t.s.size()&&p.v.size()==t.s.size()&&p.j.size()==t.s.size(),"proof size");for(size_t i=0;i<t.s.size();i++){auto& s=t.s[i];need(p.v[i]>=s.n*c[i],"stop inequality");for(auto& a:s.arcs)need(p.v[i]>=p.v[a.a]+p.v[a.b]-s.n*e.cost[a.j],"query inequality");}auto lower=[&](auto&& self,int i)->int{const auto& s=t.s[i];if(p.j[i]==-1)return s.n*c[i];for(auto& a:s.arcs)if(a.j==p.j[i])return self(self,a.a)+self(self,a.b)-s.n*e.cost[a.j];throw std::runtime_error("illegal query");};int lo=lower(lower,0);need(lo==p.v[0],"lower mismatch");return lo;}
static Mask sample(const Topo& t,std::mt19937_64& r,bool sparse){Mask f;if(!sparse){for(int j=0;j<t.nw;j++)f.w[j]=r();return normalize(f,t.nw);}std::array<int,10> vs{};std::iota(vs.begin(),vs.end(),0);std::shuffle(vs.begin(),vs.begin()+t.m,r);int k=1+r()%4,kind=r()%3;for(int x=0;x<t.N;x++){int a=kind==1?1:0;if(kind==2)a=x>>vs[(x>>vs[0]&1)?2:1]&1;else for(int j=0;j<k;j++){int b=x>>vs[j]&1;if(kind==0)a^=b;else a&=b;}if(a)set(f,x);}return normalize(f,t.nw);}
static std::vector<Event> stream(const Topo& t,int seed,const std::string& kind,int n){std::mt19937_64 r(seed);bool shared=kind=="sparse_repeat"||kind=="dense_repeat";bool sparse=kind=="sparse_repeat"||kind=="sparse_fresh";std::vector<Mask> pool;for(int i=0;i<48;i++)pool.push_back(sample(t,r,sparse));std::vector<Event> events;for(int i=0;i<n;i++){Event e;for(int j=0;j<24;j++){Mask f=shared&&r()%100<92?pool[r()%48]:sample(t,r,sparse||(kind=="mixed"&&r()%2==0));if(r()%2)for(int k=0;k<t.nw;k++)f.w[k]=~f.w[k];e.fs.push_back(f);}for(int j=0;j<t.m;j++)e.cost.push_back(1+r()%3);events.push_back(std::move(e));}return events;}
struct Checker{const Topo& t;std::string mode;Track mem;FullCache full;Patterns pats;std::pmr::unordered_set<Mask,Hash> seen;std::array<Vec,5> planes;size_t direct=0,supported=0,historyClears=0;double miss_us=0,pattern_us=0;size_t missBuilds=0;
 Checker(const Topo& T,std::string m,size_t cap):t(T),mode(std::move(m)),full(mem,mode=="guard"?cap*3/4:cap),pats(mem,mode=="guard"?cap/4:0),seen(&mem){for(auto& v:planes)v.resize(t.nc);}
 void add_direct(std::vector<uint8_t>& c,const Mask& f,int n,bool avx){for(size_t i=0;i<c.size();i++)if(avx?constant_avx(f,t.s[i].s,t.nw):constant_scalar(f,t.s[i].s,t.nw))c[i]+=n;direct++;}
 void add_bytes(std::vector<uint8_t>& c,const U* p,int n){const auto* a=reinterpret_cast<const uint8_t*>(p);size_t i=0;const auto mult=_mm256_set1_epi8(n),zero=_mm256_setzero_si256();for(;i+32<=c.size();i+=32){auto v=_mm256_loadu_si256((const __m256i*)(a+i));auto x=_mm256_loadu_si256((const __m256i*)(c.data()+i));x=_mm256_add_epi8(x,_mm256_and_si256(_mm256_cmpgt_epi8(v,zero),mult));_mm256_storeu_si256((__m256i*)(c.data()+i),x);}for(;i<c.size();i++)c[i]+=a[i]*n;}
 void add_bits(const U* col,int n){for(int b=0;n;n>>=1,b++)if(n&1)for(int q=0;q<t.nc;q++){U carry=col[q];for(int k=b;carry;k++){need(k<5,"plane overflow");U x=planes[k][q]&carry;planes[k][q]^=carry;carry=x;}}}
 Pattern get_pattern(const Support& r){uint32_t key=(uint32_t(r.k)<<16)|r.f;auto it=pats.map.find(key);if(it!=pats.map.end()){pats.hits++;return it->second;}pats.miss++;auto st=Clock::now();auto p=build_patterns(r,t.h);pattern_us+=us(st);size_t n=4+p.n;if(n<=pats.cap){if(pats.used+n>pats.cap){pats.map.clear();pats.used=0;}pats.map.emplace(key,p);pats.used+=n;pats.peak=std::max(pats.peak,pats.used);}return p;}
 std::vector<uint8_t> coverage(const Event& e){std::vector<std::pair<Mask,int>> F;F.reserve(24);for(auto f:e.fs){f=normalize(f,t.nw);auto it=std::find_if(F.begin(),F.end(),[&](const auto& x){return x.first==f;});if(it==F.end())F.push_back({f,1});else it->second++;}std::vector<uint8_t> c(t.s.size());bool any=false,byte=mode=="byte";for(auto& p:planes)std::fill(p.begin(),p.end(),0);for(auto& [f,n]:F){if(mode=="scalar"||mode=="avx"){add_direct(c,f,n,mode=="avx");continue;}
   if(mode=="support_cold"){auto r=support(t,f);if(r.k>4){add_direct(c,f,n,true);continue;}auto st=Clock::now();auto col=lift(t,r,build_patterns(r,t.h));miss_us+=us(st);missBuilds++;supported++;add_bits(col.data(),n);any=true;continue;}
   auto* hit=full.get(f);if(hit){if(byte)add_bytes(c,hit->data(),n);else{add_bits(hit->data(),n);any=true;}continue;}
   Vec col;auto st=Clock::now();if(mode=="guard"){auto r=support(t,f);if(r.k<=4){col=lift(t,r,get_pattern(r));supported++;}else{bool repeat=seen.contains(f);if(!repeat){if(seen.size()>=128){seen.clear();historyClears++;}seen.insert(f);add_direct(c,f,n,true);continue;}col=column(t,f,false);}}
   else col=column(t,f,byte);
   miss_us+=us(st);missBuilds++;if(byte)add_bytes(c,col.data(),n);else{add_bits(col.data(),n);any=true;}full.put(f,col,t.nw*8+col.size()*8);
  }if(any)for(int b=0;b<5;b++)for(int q=0;q<t.nc;q++){U z=planes[b][q];while(z){unsigned j=std::countr_zero(z);size_t i=q*64+j;if(i<c.size())c[i]+=uint8_t(1<<b);z&=z-1;}}return c;}
};
static size_t checked=0,proofs_checked=0;
struct Run{double init=0,prime=0,total=0,check=0,build=0,patterns=0,teardown=0;size_t peak=0,live=0,payload=0,hits=0,miss=0,patternHits=0,patternMiss=0,direct=0,supported=0,allocs=0,builds=0;};
static Run run(const Topo& t,const std::vector<Event>& ev,const std::vector<Proof>& ps,const std::string& mode,size_t cap,bool warm){Run r;auto st=Clock::now();auto c=std::make_unique<Checker>(t,mode,cap);r.init=us(st);auto pass=[&](bool prime){double total=0,check=0;for(size_t i=0;i<ev.size();i++){auto s=Clock::now();auto coverage=c->coverage(ev[i]);auto mid=Clock::now();int v=verify(t,ev[i],ps[i],coverage);check+=us(mid);total+=us(s);need(coverage==ps[i].c&&v==ps[i].v[0],"reference mismatch");checked+=coverage.size();proofs_checked++;}if(prime)r.prime=total;else{r.total=total;r.check=check;}};if(warm)pass(true);auto hit=c->full.hits,miss=c->full.miss,ph=c->pats.hits,pm=c->pats.miss,d=c->direct,s=c->supported,builds=c->missBuilds;double b=c->miss_us,p=c->pattern_us;pass(false);r.hits=c->full.hits-hit;r.miss=c->full.miss-miss;r.patternHits=c->pats.hits-ph;r.patternMiss=c->pats.miss-pm;r.direct=c->direct-d;r.supported=c->supported-s;r.builds=c->missBuilds-builds;r.build=c->miss_us-b;r.patterns=c->pattern_us-p;r.peak=c->mem.peak;r.live=c->mem.live;r.payload=c->full.peak+c->pats.peak;r.allocs=c->mem.allocs;st=Clock::now();c.reset();r.teardown=us(st);return r;}
int main(int argc,char**argv){try{int trials=argc>1?std::stoi(argv[1]):5;int roots=argc>2?std::stoi(argv[2]):3;int requests=argc>3?std::stoi(argv[3]):16;size_t cap=argc>4?std::stoull(argv[4]):65536;std::vector<std::string> modes={"scalar","avx","byte","packed","support_cold","guard"};std::cout<<"m,kind,root,trial,warm,mode,requests,states,cap,init_us,prime_us,verify_us,proof_us,build_us,pattern_us,teardown_us,cache_peak_requested_bytes,cache_live_requested_bytes,peak_payload_bound,hits,misses,pattern_hits,pattern_misses,direct_functions,support_functions,allocations,column_builds\n";std::cout<<std::setprecision(12);for(int m:{8,10}){Topo t(m,4);for(std::string kind:{"sparse_repeat","sparse_fresh","dense_unique","dense_repeat","mixed"})for(int root=0;root<roots;root++){auto ev=stream(t,29001+m*1000+root*17+int(kind.size())*101,kind,requests);std::vector<Proof> ps;for(auto& e:ev)ps.push_back(produce(t,e));if(root==0){auto c=ps[0].c;auto bad=ps[0];bad.v[0]=-1;bool rejected=false;try{verify(t,ev[0],bad,c);}catch(...){rejected=true;}need(rejected,"bad proof accepted");}for(int trial=0;trial<trials;trial++){std::mt19937_64 order(12001+m*177+root*23+trial);auto arms=modes;std::shuffle(arms.begin(),arms.end(),order);for(bool warm:{false,true})for(auto& mode:arms){auto r=run(t,ev,ps,mode,cap,warm);std::cout<<m<<','<<kind<<','<<root<<','<<trial<<','<<warm<<','<<mode<<','<<requests<<','<<t.s.size()<<','<<cap<<','<<r.init<<','<<r.prime<<','<<r.total<<','<<r.check<<','<<r.build<<','<<r.patterns<<','<<r.teardown<<','<<r.peak<<','<<r.live<<','<<r.payload<<','<<r.hits<<','<<r.miss<<','<<r.patternHits<<','<<r.patternMiss<<','<<r.direct<<','<<r.supported<<','<<r.allocs<<','<<r.builds<<'\n';}std::cout.flush();}}}std::cerr<<"coverage_checks="<<checked<<" proof_checks="<<proofs_checked<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
