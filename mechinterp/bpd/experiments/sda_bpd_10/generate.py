"""Generate SDA10 C++ from exact SDA09 source; no implicit source drift."""
import pathlib,hashlib,sys
H=pathlib.Path(__file__).resolve().parent
p=pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else H.parent/'sda_bpd_09'/'routing.cpp'
s=p.read_text(); assert hashlib.sha256(s.encode()).hexdigest()=='dc8b73f80a243e4bd90e54af625bd351961a25f222ac9ede187efcac8da4322c'
def change(a,b):
 global s
 assert s.count(a)==1,a
 s=s.replace(a,b)
change('int d,k,m,mode; uint32_t rng;','''int d,k,m,mode; uint32_t rng;
    int stride=1,interval=1,adaptive=0,sham=0,epoch=0,observed=0,last_proj=0,sketch_samples=0;
    double evidence=1.;uint32_t sham_rng=912811;
    std::vector<uint8_t> source,nextsource;
    std::vector<uint16_t> trial,winner,mapping;''')
change('rng(seed?seed:1),nbr(d*k)','rng(seed?seed:1),source(d*k,2),nextsource(d*k),trial(d),winner(d),mapping(d),nbr(d*k)')
change('if(m){int h=draw(m);','if(m && observed++%stride==0){++sketch_samples;int h=draw(m);')
change('        if(m)buckets();','''        double ps=0.,rs=0.;int pn=0,rn=0;
        for(int i=0;i<d*k;++i){if(source[i]==1){ps+=std::abs(sums[i]);++pn;}if(source[i]==2){rs+=std::abs(sums[i]);++rn;}}
        if(pn&&rn)evidence=(ps/pn)/std::max(rs/rn,1e-30);
        bool allow=m && epoch%interval==0 && (!adaptive || epoch%2==0 || evidence>1.15);
        if(allow)buckets();last_proj=0;''')
change('for(int j=0;j<keep;++j)dest[j]=nbr[i*k+order[j]];','for(int j=0;j<keep;++j){dest[j]=nbr[i*k+order[j]];nextsource[i*k+j]=0;}')
change('if(m&&j<k-2)x=best(i,dest,j);if(x<0){do{x=draw(d);}while(x==i||contains(dest,j,x));}dest[j]=x;','if(allow&&j<k-2)x=best(i,dest,j);nextsource[i*k+j]=x<0?2:1;if(x<0){do{x=draw(d);}while(x==i||contains(dest,j,x));}else ++last_proj;dest[j]=x;')
change('nbr.swap(next);std::fill(sums.begin()','nbr.swap(next);source.swap(nextsource);++epoch;std::fill(sums.begin()')
# Migration null uses the exact old/new support intersection cardinality on its own trajectory.
change('    void regroup(uint16_t*p,double*B,int gate,double*out){','''    uint32_t sr(){sham_rng^=sham_rng<<13;sham_rng^=sham_rng>>17;sham_rng^=sham_rng<<5;return sham_rng;}
    double retained(const uint16_t* q,const double* B,bool copy,int &count){
        double kept=0;count=0;if(copy)std::fill(migrated.begin(),migrated.end(),0.);
        for(int h=0;h<d;h+=4)for(int i=0;i<4;++i)for(int j=0;j<4;++j){int a=inv[q[h+i]],b=inv[q[h+j]];if(a/4==b/4){double x=B[a*4+b%4];kept+=x*x;++count;if(copy)migrated[(h+i)*4+j]=x;}}
        return kept;
    }
    void regroup(uint16_t*p,double*B,int gate,double*out){''')
change('        int changed=0;for(int i=0;i<d;++i)changed+=inv[route[i]]/4!=i/4;','''        const double orig_lost=lost;int orig_count=0,actual_count=0;
        retained(route.data(),B,false,orig_count);actual_count=orig_count;
        if(sham&&accept){
            double bestdiff=std::numeric_limits<double>::infinity();
            for(int t=0;t<8;++t){
                for(int h=0;h<d;h+=4){uint16_t z[4]={p[h],p[h+1],p[h+2],p[h+3]};for(int j=3;j>0;--j)std::swap(z[j],z[sr()%(j+1)]);for(int j=0;j<4;++j)mapping[p[h+j]]=z[j];}
                for(int i=0;i<d;++i)trial[i]=mapping[route[i]];
                int count=0;double kl=retained(trial.data(),B,false,count);double diff=std::abs((energy-kl)-orig_lost);
                if(count!=orig_count)std::abort();
                if(diff<bestdiff){bestdiff=diff;winner=trial;}
            }
            route=winner;kept=retained(route.data(),B,true,actual_count);lost=std::max(0.,energy-kept);
        }
        int changed=0;for(int i=0;i<d;++i)changed+=inv[route[i]]/4!=i/4;''')
change('out[6]=second.size();refresh();','out[6]=second.size();out[7]=orig_lost;out[8]=std::abs(lost-orig_lost);out[9]=orig_count;out[10]=actual_count;out[11]=sketch_samples;refresh();out[12]=last_proj;out[13]=evidence;sketch_samples=0;')
change('if(!scratch)return sizeof(uint16_t)*(nbr.capacity()+perm.capacity())','if(!scratch)return sizeof(uint8_t)*source.capacity()+sizeof(uint16_t)*(nbr.capacity()+perm.capacity())')
change('return sizeof(uint16_t)*(next.capacity()+route.capacity())','return sizeof(uint8_t)*nextsource.capacity()+sizeof(uint16_t)*(next.capacity()+route.capacity()+trial.capacity()+winner.capacity()+mapping.capacity())')
s += '''\nextern "C" void* create_router10(int d,int k,int m,int mode,uint32_t seed,int stride,int interval,int adaptive,int sham){
    if(stride<1||interval<1)return nullptr;auto* h=static_cast<Router*>(create_router(d,k,m,mode,seed));if(!h)return nullptr;
    h->stride=stride;h->interval=interval;h->adaptive=adaptive;h->sham=sham;h->sham_rng=seed^0x1d8b72; if(!h->sham_rng)h->sham_rng=1;return h;
}
'''
(H/'routing10.cpp').write_text(s)
