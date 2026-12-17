/* Exact finite lower/upper certificates for budget-truncated acquisition. */
export function boundedCampaign(){
  const assert=(x,m="assertion")=>{if(!x)throw Error(m)};
  const rng=seed=>{let x=seed>>>0;return n=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)%n}};
  const pop=x=>{let n=0;while(x){x&=x-1n;n++}return n};
  const T=[[0,1,1,0,0,3,3,0],[0,1,0,1,1,2,2,1],[3,2,3,2,1,2,1,2],[3,2,2,3,0,3,0,3]],Y=[0,0,1,0];
  function world(root){const R=rng(20261130+root*7919),cells=[],used=new Set();while(cells.length<6){const i=R(32);if(used.has(i))continue;used.add(i);let a=T[Math.floor(i/8)][i%8],b=R(3);if(b>=a)b++;cells.push({i,options:R(2)?[a,b]:[b,a]})}const length=6+R(13),words=[],seen=new Set();while(words.length<64){const w=Array.from({length},()=>R(8)),s=w.join(",");if(!seen.has(s)){seen.add(s);words.push(w)}}return {root,cells,words:words.slice(0,32)}}
  function prepare(w){const n=1<<w.cells.length,all=(1n<<BigInt(n))-1n;const qs=w.cells.map((_,j)=>{let a=0n;for(let t=0;t<n;t++)if(t>>j&1)a|=1n<<BigInt(t);return a});
    const fs=w.words.map(word=>{let a=0n;for(let t=0;t<n;t++){let s=0;for(const x of word){const j=w.cells.findIndex(c=>c.i===8*s+x);s=j<0?T[s][x]:w.cells[j].options[t>>j&1]}if(Y[s])a|=1n<<BigInt(t)}return a});
    const cache=new Map();function coverage(S){if(!cache.has(S))cache.set(S,fs.reduce((n,f)=>n+Number(!(S&f)||(S&f)===S),0));return cache.get(S)}
    function splits(S){return qs.map((q,j)=>({j,a:S&~q,b:S&q})).filter(q=>q.a&&q.b)}
    return {all,qs,fs,coverage,splits,cache}
  }
  function solve(P,depth,upperMode){
    const {all,qs,fs,coverage,splits}=P,cache=new Map(),clair=new Map();let arcs=0,clairArcs=0;
    // With oracle knowledge of the true completion, a separate best query
    // sequence can be chosen for each truth. This is a valid but stronger-information
    // relaxation of adaptive planning; never used to select an actual query.
    function clairvoyant(S,h,t){const k=`${S}:${h}:${t}`;if(clair.has(k))return clair.get(k);let best=coverage(S);if(h)for(const {j,a,b} of splits(S)){clairArcs++;best=Math.max(best,clairvoyant(t>>j&1?b:a,h-1,t)-1)}clair.set(k,best);return best}
    function upper(S,h){const C=coverage(S),n=pop(S);if(!h||!splits(S).length)return n*C;
      if(upperMode==="free_info")return n*Math.max(C,fs.length-1);
      let v=0;for(let t=0;t<64;t++)if(S&(1n<<BigInt(t)))v+=clairvoyant(S,h,t);
      return v
    }
    function dp(S,h,d){const k=`${S}:${h}:${d}`;if(cache.has(k))return cache.get(k);const n=pop(S),stop=coverage(S)*n;let out={lo:stop,hi:d?stop:upper(S,h),a:-1};
      if(d&&h)for(const {j,a,b} of splits(S)){arcs++;const l=dp(a,h-1,d-1),r=dp(b,h-1,d-1),lo=l.lo+r.lo-n,hi=l.hi+r.hi-n;if(lo>out.lo){out.lo=lo;out.a=j}out.hi=Math.max(out.hi,hi)}
      assert(out.lo<=out.hi);cache.set(k,out);return out
    }
    const r=dp(all,3,depth);
    function run(t){let S=all,h=3,d=depth,calls=0;while(h&&d){const j=dp(S,h,d).a;if(j<0)break;S=t>>j&1?S&qs[j]:S&~qs[j];h--;d--;calls++}return coverage(S)-calls}
    assert(Array.from({length:64},(_,i)=>run(i)).reduce((s,x)=>s+x,0)===r.lo);
    return {...r,states:cache.size,arcs,clairStates:clair.size,clairArcs}
  }
  const rows=[];let inequalities=0;
  for(let root=19001;root<19065;root++){
    const P=prepare(world(root)),exact=solve(P,3,"free_info"),arms={};
    assert(exact.lo===exact.hi);
    for(const mode of ["free_info","clairvoyant"])for(let d=0;d<=2;d++){
      const v=solve(P,d,mode);assert(v.lo<=exact.lo&&exact.lo<=v.hi);inequalities+=2;arms[mode+"_"+d]={...v,regret:exact.lo-v.lo,gap:v.hi-v.lo};
      if(d){const p=arms[mode+"_"+(d-1)];assert(v.lo>=p.lo&&v.hi<=p.hi)}
    }
    rows.push({root,exact,arms});
  }
  const mean=(a,k)=>a.reduce((s,x)=>s+x[k],0)/a.length;
  const arms=Object.fromEntries(Object.keys(rows[0].arms).map(k=>{const a=rows.map(r=>r.arms[k]);return [k,{meanLower:mean(a,"lo")/64,meanUpper:mean(a,"hi")/64,meanRegret:mean(a,"regret")/64,meanCertifiedGap:mean(a,"gap")/64,exactCertificates:a.filter(v=>v.lo===v.hi).length,meanStates:mean(a,"states"),meanArcs:mean(a,"arcs"),meanClairStates:mean(a,"clairStates"),meanClairArcs:mean(a,"clairArcs")}]}));
  return {evidence:"exact synthetic bound audit on exposed LDT19 planning roots, not heldout or runtime; optimistic bound has clairvoyant query selection, no use of its truth labels in deployed policy",roots:64,inequalities,exactMean:mean(rows.map(r=>r.exact),"lo")/64,exactMeanStates:mean(rows.map(r=>r.exact),"states"),exactMeanArcs:mean(rows.map(r=>r.exact),"arcs"),arms,rows}
}
