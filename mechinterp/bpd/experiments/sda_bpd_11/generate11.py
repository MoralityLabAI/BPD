"""Pinned SDA10 source transformation; generate FP64/FP32 variants."""
import hashlib,pathlib,re
H=pathlib.Path(__file__).resolve().parent
parent=H.parent/'sda_bpd_10'/'routing10.cpp'
s=parent.read_text();assert hashlib.sha256(s.encode()).hexdigest()=='31a50f20a47d55325e2a50c009ce592dd05baf7bc982966827b09fc77f256df3'
def change(a,b):
 global s
 assert s.count(a)==1,a
 s=s.replace(a,b)
change('    double evidence=1.;','    int edge_stride=1,edge_step=0,edge_samples=0,fast=0,hold=1;\n    double evidence=1.;')
change('    void observe(const double*x,const double*y){\n        for','    void observe_edges(const double*x,const double*y){\n        if(edge_step++%edge_stride!=0)return; ++edge_samples;\n        for')
change('        if(m && observed++%stride==0)','    }\n    void observe_projection(const double*x,const double*y){\n        if(m && observed++%stride==0)')
change('    unsigned code(const double* a,int table)', '    void observe(const double*x,const double*y){observe_edges(x,y);observe_projection(x,y);}\n    unsigned code(const double* a,int table)')
# Exact top-four candidate selection in one bucket scan. Fixed stack (4 ids/scores).
change('    void refresh(){','''    int best_four(int i,const uint16_t* taken,int n,int* out){
        double score[4]={-1.,-1.,-1.,-1.};int count=0;
        for(int t=0;t<4;++t){unsigned h=code(&py[i*m],t);for(int sign=0;sign<2;++sign){int j=head[t*256+(sign?(h^255):h)],vis=0;
            for(;j>=0&&vis<24;j=link[t*d+j],++vis){if(j==i||contains(taken,n,j))continue;
                bool dup=false;for(int a=0;a<count;++a)dup|=out[a]==j;if(dup)continue;
                double z=0;for(int a=0;a<m;++a)z+=px[j*m+a]*py[i*m+a];z=std::abs(z)*invnorm[j];
                int pos=0;while(pos<count&&(score[pos]>z||(score[pos]==z&&out[pos]<j)))++pos;
                if(pos>=4)continue;int end=std::min(count,3);for(int a=end;a>pos;--a){score[a]=score[a-1];out[a]=out[a-1];}score[pos]=z;out[pos]=j;count=std::min(count+1,4);
            }}}
        return count;
    }
    void refresh(){''')
change('            for(int j=keep;j<k;++j){int x=-1;if(allow&&j<k-2)x=best(i,dest,j);','''            int top[4],ntop=0;if(allow&&fast)ntop=best_four(i,dest,keep,top);
            for(int j=keep;j<k;++j){int x=-1;if(allow&&j<k-2)x=fast?(j-keep<ntop?top[j-keep]:-1):best(i,dest,j);''')
# When holding, still refresh sketch proposals (not a no-observation interval).
change('        propose();for(int i=0;i<d;++i)', '''        if(epoch%hold!=0){std::fill(out,out+14,0.);out[11]=sketch_samples;refresh();out[12]=last_proj;out[13]=evidence;sketch_samples=0;return;}
        propose();for(int i=0;i<d;++i)''')
s += '''
extern "C" void* create_router11(int d,int k,int m,int mode,uint32_t seed,int stride,int edge_stride,int fast,int hold){
    if(edge_stride<1||hold<1||(fast&&k!=12))return nullptr;
    auto* h=static_cast<Router*>(create_router10(d,k,m,mode,seed,stride,1,0,0));if(!h)return nullptr;
    h->edge_stride=edge_stride;h->fast=fast;h->hold=hold;return h;
}
extern "C" int take_edge_samples11(void* h){auto*r=static_cast<Router*>(h);int n=r->edge_samples;r->edge_samples=0;return n;}
extern "C" void train_profile11(void* h,int d,int b,int r,int n,uint16_t*p,double*B,double*U,double*V,const double*X,const double*Y,double lr,double*work,double*losses,double*ns){
    auto*a=static_cast<Router*>(h);using clock=std::chrono::steady_clock;
    ns[0]=ns[1]=ns[2]=0;
    for(int t=0;t<n;++t){auto start=clock::now();losses[t]=update(d,b,r,p,B,U,V,X+t*d,Y+t*d,lr,0,work);auto a1=clock::now();a->observe_edges(X+t*d,Y+t*d);auto a2=clock::now();a->observe_projection(X+t*d,Y+t*d);auto a3=clock::now();ns[0]+=std::chrono::duration<double,std::nano>(a1-start).count();ns[1]+=std::chrono::duration<double,std::nano>(a2-a1).count();ns[2]+=std::chrono::duration<double,std::nano>(a3-a2).count();}
}
'''
(H/'routing11.cpp').write_text(s)
# Replace numeric state, accumulator and timing scalar types; constants requiring
# exact template type equality get explicit float suffix. Routing IDs unchanged.
f=s.replace('double','float');f=re.sub(r'(?<![\w.])(1e-30|0\.)(?![\w.])',r'\1f',f)
(H/'routing11f.cpp').write_text(f)
n=(H.parent/'sda_bpd_09'/'parent_native.cpp').read_text();assert hashlib.sha256(n.encode()).hexdigest()=='17f365df848b0e8e59e31548e6210d7456331cb883372feddae8a8bd94c30d8e'
(H/'native32.cpp').write_text(n.replace('FP64','FP32').replace('double','float').replace('dgemv','sgemv').replace('dgemm','sgemm').replace('std::max(1.0,','std::max(1.0f,'))
