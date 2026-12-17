"use strict";
function codecAudit(shards){
 const MAX=56,CAP=208,TAG_BYTES=14,MAGIC=0x11;let checks=0;
 function check(x,m){if(!x)throw Error(m);checks++}
 function lead(w){for(let i=63;i>=0;i--)if(w&(1n<<BigInt(i)))return i;return -1}
 function reduce(B,w){let c=0;for(let i=0;i<B.length;i++)if(w&(1n<<BigInt(B[i].p))){w^=B[i].w;c|=1<<i}return [w,c]}
 function materialize(B,c){let w=0n;for(let i=0;i<B.length;i++)if(c&(1<<i))w^=B[i].w;return w}
 function putBit(a,off,v){if(v)a[off>>3]|=1<<(off&7)}
 function getBit(a,off){return(a[off>>3]>>(off&7))&1}
 function encode(B,C){
  const n=C.length,r=B.length,len=4+TAG_BYTES+9*r+Math.ceil(r*n/8),a=new Uint8Array(len);
  a[0]=MAGIC;a[1]=r;a[2]=n;a[3]=0;
  for(let id=0;id<n;id++)putBit(a,32+2*id,1);
  for(let i=0;i<r;i++){let w=B[i].w,at=4+TAG_BYTES+9*i;for(let j=0;j<8;j++)a[at+j]=Number((w>>BigInt(8*j))&255n);a[at+8]=B[i].p}
  const off=8*(4+TAG_BYTES+9*r);
  for(let i=0;i<n;i++)for(let j=0;j<r;j++)putBit(a,off+i*r+j,(C[i]>>j)&1);
  return a;
 }
 function decode(a){
  check(a[0]===MAGIC&&a[3]===0,"header");const r=a[1],n=a[2];check(r<=10&&n<=MAX&&a.length===4+TAG_BYTES+9*r+Math.ceil(r*n/8),"length");
  for(let i=0;i<MAX;i++)check(getBit(a,32+2*i)===+(i<n)&&getBit(a,33+2*i)===0,"tags");
  let B=[],C=[];
  for(let i=0;i<r;i++){let w=0n,at=4+TAG_BYTES+9*i;for(let j=0;j<8;j++)w|=BigInt(a[at+j])<<BigInt(8*j);let p=a[at+8];check(lead(w)===p&&reduce(B,w)[0]===w&&p>=0,"echelon record");B.push({w,p})}
  const off=8*(4+TAG_BYTES+9*r);
  for(let i=0;i<n;i++){let c=0;for(let j=0;j<r;j++)c|=getBit(a,off+i*r+j)<<j;C.push(c)}
  return {B,C};
 }
 function insert(a,w){let {B,C}=decode(a),[res,c]=reduce(B,w);if(res!==0n){check(B.length<10,"rank limit");c|=1<<B.length;B.push({w:res,p:lead(res)})}C.push(c);check(materialize(B,c)===w,"insert exact");let out=encode(B,C);check(out.length<=CAP,"packed capacity");return out}
 let roots=[];
 for(const s of shards)for(const r of s.rows){
  let all=[...r.prior,...r.phases.flatMap(p=>p.offers)].map(w=>BigInt("0x"+w)),a=encode([],[]),phases=[],peak=a.length;
  for(let i=0;i<all.length;i++){
   a=insert(a,all[i]);peak=Math.max(peak,a.length);let t=decode(a);check(t.C.length===i+1,"head count");
   for(let j=0;j<=i;j++)check(materialize(t.B,t.C[j])===all[j],"all earlier masks exact");
   check(encode(t.B,t.C).every((v,k)=>v===a[k]),"byte roundtrip");
   if((i+1)%8===0)phases.push({admitted:i+1,rank:t.B.length,bytes:a.length});
  }
  roots.push({root:r.root,peakBytes:peak,finalBytes:a.length,finalRank:a[1],finalServed:a[2],phases});
 }
 return {schema:"KCCL-11/posthoc-bitpacked-codec-v1",scope:"post-run exact storage witness on acquired masks; no change to registered outcomes",roots:roots.length,assertions:checks,peakBytes:Math.max(...roots.map(r=>r.peakBytes)),meanFinalBytes:roots.reduce((s,r)=>s+r.finalBytes,0)/roots.length,totalServed:roots.reduce((s,r)=>s+r.finalServed,0),allRoots:roots};
}
if(typeof process!=="undefined"){const fs=require("node:fs"),path=require("node:path");const shards=Array.from({length:8},(_,i)=>JSON.parse(fs.readFileSync(path.join(__dirname,`receipts/roots_${i*8}_${i*8+7}.json`))));console.log(JSON.stringify(codecAudit(shards),null,2));}
