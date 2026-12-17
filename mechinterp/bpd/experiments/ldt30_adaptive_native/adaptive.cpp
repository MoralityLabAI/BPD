// LDT30 native measured-cost dispatch. Reuse the exact LDT29 implementation.
#define main ldt29_original_main
#include "../ldt29_native_verification/bench.cpp"
#undef main
#include "calibration.h"
#include <cmath>

static const std::array<std::string,5> NAMES={"avx","byte","packed","support_cold","guard"};
static const std::array<std::string,8> SCENARIOS={"sparse_repeat","sparse_fresh","dense_repeat","dense_unique","mixed","sparse_to_dense","dense_to_sparse","alternating"};
static const std::array<std::string,8> ARMS={"avx","byte","packed","support_cold","guard","light4","table4","table1"};
// Exact small-support predicate: stop once five active coordinates are found.
static bool small_support(const Topo& t,const Mask& f){
 static constexpr U low[6]={0x5555555555555555ULL,0x3333333333333333ULL,0x0f0f0f0f0f0f0f0fULL,0x00ff00ff00ff00ffULL,0x0000ffff0000ffffULL,0x00000000ffffffffULL};
 int k=0;for(int j=0;j<t.m;j++){bool active=false;if(j<6){int sh=1<<j;for(int w=0;w<t.nw;w++)if(((f.w[w]^(f.w[w]>>sh))&low[j])!=0){active=true;break;}}else{int sh=1<<(j-6);for(int w=0;w<t.nw;w++)if(!(w&sh)&&f.w[w]!=f.w[w|sh]){active=true;break;}}if(active&&++k>4)return false;}return true;
}
struct Decision {int mode;double p=0,r=0;};
struct Router {
 const Topo& t; int capidx;std::string arm; Track mem; std::pmr::unordered_set<Mask,Hash> past; size_t age=0,clears=0,probes=0;int current=-1;
 Router(const Topo& t_,int idx,std::string a):t(t_),capidx(idx),arm(std::move(a)),past(&mem){}
 Decision choose(const Event& e,int i){
  if(arm=="light4"){
   if(i%4&&current>=0)return {current};
   int n=0;for(int k=0;k<4;k++){n+=small_support(t,e.fs[k]);probes++;}
   return {n>=3?4:n>0?3:capidx?2:1,double(n)/4,0};
  }
  int sparse=0,repeat=0; std::array<Mask,8> observed;
  for(int k=0;k<8;k++){auto f=normalize(e.fs[k],t.nw);observed[k]=f;sparse+=small_support(t,f);repeat+=past.contains(f);probes++;}
  // Prior history only: within-request duplicates cannot create a repeat observation.
  for(auto& f:observed){if(past.size()>=256&&!past.contains(f)){past.clear();clears++;}past.insert(f);}
  const double p=double(sparse)/8,r=std::min(1.0,double(repeat)/4),mix=4*p*(1-p);
  if(arm=="table4"&&i%4&&current>=0)return {current,p,r};
  // Interpolate five measured classes. Estimates use only current sample and
  // past sample recurrence, never scenario identity, future arrivals or oracle.
  const std::array<double,5> wt={(1-mix)*p*r,(1-mix)*p*(1-r),(1-mix)*(1-p)*r,(1-mix)*(1-p)*(1-r),mix};
  double best=1e100;int chosen=0;double incumbent=1e100;
  for(int a=0;a<5;a++){
   double c=0;for(int k=0;k<5;k++){
    const double cold=CAL[capidx][k][a][0],warm=CAL[capidx][k][a][1];
    // Heuristic residency interpolation; warm archive repeats exactly the same
    // stream. It is an optimistic proxy, not a calibrated live hit prediction.
    double z=cold;if(a==current)z=cold+(warm-cold)*r*std::min(0.75,double(age)/8);
    else if(current>=0)z+=std::max(0.,cold-warm)*.25;
    c+=wt[k]*z;
   }if(a==current)incumbent=c;if(c<best){best=c;chosen=a;}
  }
  if(current>=0&&chosen!=current&&best>=.95*incumbent)chosen=current;
  return {chosen,p,r};
 }
};
static std::vector<Event> fresh(const Topo& t,int scenario,int root,int n){
 const int seed=51030+scenario*193+root*1009;
 if(scenario<5)return stream(t,seed,SCENARIOS[scenario],n);
 std::vector<Event> out;int blocks=scenario==7?4:2;
 for(int b=0;b<blocks;b++){std::string kind=scenario==5?(b==0?"sparse_repeat":"dense_repeat"):scenario==6?(b==0?"dense_unique":"sparse_fresh"):(b%2==0?"sparse_repeat":"dense_repeat");auto v=stream(t,seed+b*113,kind,n/blocks);for(auto& e:v)out.push_back(std::move(e));}
 need(int(out.size())==n,"stream size");return out;
}
struct Timing {
 double total=0,selection=0,switching=0,coverage=0,proof=0,teardown=0,first=0,second=0;size_t switches=0,cacheHits=0,cacheMiss=0,cachePeak=0,historyPeak=0,cachePayloadPeak=0,builds=0,historyClears=0,probes=0;std::array<int,5> selected{};
};
static Timing measure(const Topo& t,const std::vector<Event>& ev,const std::vector<Proof>& ps,const std::string& arm,int idx,size_t cap){
 Timing r;const bool adaptive=arm=="light4"||arm=="table4"||arm=="table1";
 auto start=Clock::now();std::unique_ptr<Router> router;if(adaptive)router=std::make_unique<Router>(t,idx,arm);double startcost=us(start);r.total+=startcost;r.selection+=startcost;
 std::unique_ptr<Checker> c;int current=-1;
 auto harvest=[&](){if(!c)return;r.cacheHits+=c->full.hits;r.cacheMiss+=c->full.miss;r.builds+=c->missBuilds;r.cachePeak=std::max(r.cachePeak,c->mem.peak);r.cachePayloadPeak=std::max(r.cachePayloadPeak,c->full.peak+c->pats.peak);};
 for(size_t i=0;i<ev.size();i++){
  auto begin=Clock::now();int next=-1;auto t0=Clock::now();
  if(adaptive)next=router->choose(ev[i],i).mode;else next=int(std::find(NAMES.begin(),NAMES.end(),arm)-NAMES.begin());
  need(next>=0&&next<5,"mode");r.selection+=us(t0);
  if(next!=current){t0=Clock::now();harvest();c.reset();c=std::make_unique<Checker>(t,NAMES[next],cap);r.switching+=us(t0);if(current>=0)r.switches++;current=next;if(router){router->current=next;router->age=0;}}
  if(router)router->age++;
  r.selected[next]++;t0=Clock::now();auto cov=c->coverage(ev[i]);r.coverage+=us(t0);t0=Clock::now();int v=verify(t,ev[i],ps[i],cov);r.proof+=us(t0);
  double dt=us(begin);r.total+=dt;(i<ev.size()/2?r.first:r.second)+=dt;
  // Independent producer audit outside measured path, as in LDT29.
  need(cov==ps[i].c&&v==ps[i].v[0],"adaptive reference mismatch");checked+=cov.size();proofs_checked++;
 }
 start=Clock::now();harvest();c.reset();if(router){r.historyPeak=router->mem.peak;r.historyClears=router->clears;r.probes=router->probes;router.reset();}r.teardown=us(start);r.total+=r.teardown;
 need(std::accumulate(r.selected.begin(),r.selected.end(),0)==int(ev.size()),"selection count");return r;
}
int main(int argc,char**argv){try{
 int trials=argc>1?std::stoi(argv[1]):3,roots=argc>2?std::stoi(argv[2]):3,requests=argc>3?std::stoi(argv[3]):24;need(requests>0&&requests%4==0&&trials>0&&roots>0,"arguments");Topo t(10,4);
 // Independent audit of optimized support predicate, complements and all stream functions.
 size_t support_checks=0;std::cout<<"kind,root,trial,cap,mode,requests,states,total_us,selection_us,switch_us,coverage_us,proof_us,teardown_us,first_us,second_us,switches,cache_hits,cache_misses,cache_peak_requested_bytes,history_peak_requested_bytes,peak_payload_bound,column_builds,history_clears,profile_probes,n_avx,n_byte,n_packed,n_support,n_guard\n";std::cout<<std::setprecision(12);
 for(int s=0;s<int(SCENARIOS.size());s++)for(int root=0;root<roots;root++){
  auto ev=fresh(t,s,root,requests);std::vector<Proof> ps;for(auto& e:ev){for(auto& f:e.fs){need(small_support(t,f)==(support(t,f).k<=4),"support predicate");support_checks++;}ps.push_back(produce(t,e));}
  for(int idx=0;idx<2;idx++){size_t cap=idx?65536:8192;for(int trial=0;trial<trials;trial++){
   auto arms=ARMS;std::mt19937_64 order(77319+s*181+root*13+idx*23+trial);std::shuffle(arms.begin(),arms.end(),order);
   for(auto& arm:arms){auto r=measure(t,ev,ps,arm,idx,cap);std::cout<<SCENARIOS[s]<<','<<root<<','<<trial<<','<<cap<<','<<arm<<','<<requests<<','<<t.s.size()<<','<<r.total<<','<<r.selection<<','<<r.switching<<','<<r.coverage<<','<<r.proof<<','<<r.teardown<<','<<r.first<<','<<r.second<<','<<r.switches<<','<<r.cacheHits<<','<<r.cacheMiss<<','<<r.cachePeak<<','<<r.historyPeak<<','<<r.cachePayloadPeak<<','<<r.builds<<','<<r.historyClears<<','<<r.probes;for(auto n:r.selected)std::cout<<','<<n;std::cout<<'\n';}std::cout.flush();
  }}
 }
 std::cerr<<"coverage_checks="<<checked<<" proof_checks="<<proofs_checked<<" support_checks="<<support_checks<<"\n";return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
