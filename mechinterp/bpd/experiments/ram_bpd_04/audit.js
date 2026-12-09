function sha256(s){
  const bytes=[];for(const c of s){const x=c.codePointAt(0);if(x<128)bytes.push(x);else if(x<2048)bytes.push(192|(x>>6),128|(x&63));else if(x<65536)bytes.push(224|(x>>12),128|((x>>6)&63),128|(x&63));else bytes.push(240|(x>>18),128|((x>>12)&63),128|((x>>6)&63),128|(x&63))}
  const bits=bytes.length*8;bytes.push(128);while(bytes.length%64!==56)bytes.push(0);for(let i=7;i>=0;i--)bytes.push(Math.floor(bits/2**(8*i))&255);
  const k=[0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2];
  const h=[0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19],rr=(x,n)=>(x>>>n)|(x<<(32-n)),w=new Int32Array(64);
  for(let off=0;off<bytes.length;off+=64){for(let i=0;i<16;i++){let j=off+i*4;w[i]=(bytes[j]<<24)|(bytes[j+1]<<16)|(bytes[j+2]<<8)|bytes[j+3]}for(let i=16;i<64;i++){let a=w[i-15],b=w[i-2];w[i]=(w[i-16]+(rr(a,7)^rr(a,18)^(a>>>3))+w[i-7]+(rr(b,17)^rr(b,19)^(b>>>10)))|0}
    let [a,b,c,d,e,f,g,z]=h;for(let i=0;i<64;i++){let t1=(z+(rr(e,6)^rr(e,11)^rr(e,25))+((e&f)^(~e&g))+k[i]+w[i])|0,t2=((rr(a,2)^rr(a,13)^rr(a,22))+((a&b)^(a&c)^(b&c)))|0;z=g;g=f;f=e;e=(d+t1)|0;d=c;c=b;b=a;a=(t1+t2)|0}for(let i=0;i<8;i++)h[i]=(h[i]+[a,b,c,d,e,f,g,z][i])|0}
  return h.map(x=>(x>>>0).toString(16).padStart(8,"0")).join("")
}
function decode(s){
  const chars="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/", t=s.trim(),raw=new Uint8Array(t.length/4*3-(t.endsWith("==")?2:t.endsWith("=")?1:0));let j=0;
  for(let i=0;i<t.length;i+=4){const a=chars.indexOf(t[i]),b=chars.indexOf(t[i+1]),c=t[i+2]==="="?0:chars.indexOf(t[i+2]),d=t[i+3]==="="?0:chars.indexOf(t[i+3]);if(Math.min(a,b,c,d)<0)throw Error("bad base64");const x=(a<<18)|(b<<12)|(c<<6)|d;raw[j++]=(x>>16)&255;if(j<raw.length)raw[j++]=(x>>8)&255;if(j<raw.length)raw[j++]=x&255}
  if(raw.length%8)throw Error("not float64");const v=new DataView(raw.buffer);return Array.from({length:raw.length/8},(_,i)=>v.getFloat64(i*8,true))
}
function audit(cases,shards,firstRoot,pilot){
 const assert=(p,m)=>{if(!p)throw Error(m)},A=16,L=15,range=n=>Array.from({length:n},(_,i)=>i),scores=shards.flatMap(decode),n=cases.length;
 assert(n%64===0&&scores.length===n*A*L,"coverage");
 const a={cases:n,scalarScores:scores.length,maskErrors:0,hits:Array(A).fill(0),bits:Array(A).fill(0),prefix:range(A).map(()=>Array(4).fill(0)),recover:Array(A).fill(0),corrupt:Array(A).fill(0),maxRadiusError:0,maxChordError:0,minCoordinate:0,delivered:0,donorDelivered:0,graph:0,decoded:0,graphDonor:0,decodedDonor:0,cleanOld:0,cleanNoisy:0,correctDecodedOldFail:0,correctDecodedNoisyFail:0,stepHardDiff:0,rootEffects:[]};
 for(let i=0;i<n;i++){
  const c=cases[i],root=firstRoot+Math.floor(i/64),k=i%64;assert(c[0]===root&&c[1]===Math.floor(k/16)&&c[2]===Math.floor(k/4)%4&&c[3]===k%4&&c[6]!==c[7],"case identity");
  const o=c[17],r=c[18],ch=c[19],dc=c[20],rr=c[21],dd=c[22],mi=c[23];
  assert(o.length===A&&rr.length===17&&dd.length===17&&c[16].length===4&&c[16].every(x=>Math.floor(x/4)===c[1]&&x!==c[8]),"shape/sham");
  const rad=Math.max(...rr.map(x=>Math.abs(x-r))),err=Math.max(...dd.slice(7,13).map(x=>Math.abs(x-(ch<=1e-12?0:ch))),...dd.slice(15,17).map(x=>Math.abs(x-(dc<=1e-12?0:dc))));
  assert(rad<=1e-8&&err<=1e-8&&mi>=-1e-12&&Math.abs(r-1)<=1e-8&&Math.abs(ch-Math.min(...dd.slice(1,7)))<=1e-8&&Math.abs(dc-Math.min(...dd.slice(13,15)))<=1e-8,"geometry");
  a.maxRadiusError=Math.max(a.maxRadiusError,rad);a.maxChordError=Math.max(a.maxChordError,err);a.minCoordinate=Math.min(a.minCoordinate,mi);a.delivered+=+(ch>1e-12);a.donorDelivered+=+(dc>1e-12);
  for(let j=0;j<A;j++){
   let mask=0;const target=j<12?c[6]:c[7];for(let t=0;t<L;t++){const v=scores[(i*A+j)*L+t];assert(Number.isFinite(v),"score");const bit=+(v>=0);mask|=bit<<t;a.bits[j]+=+(bit===((target>>t)&1))}
   a.maskErrors+=+(mask!==o[j]);a.hits[j]+=+(mask===target);for(let d=0;d<4;d++){const pm=(1<<((1<<(d+1))-1))-1;a.prefix[j][d]+=+((mask&pm)===(target&pm))}
   if(j<12){a.recover[j]+=+(o[1]!==target&&mask===target);a.corrupt[j]+=+(o[1]===target&&mask!==target)}
  }
  const dec=c[8]===c[1]*4+c[4];a.graph+=+(c[12]===c[6]);a.decoded+=+dec;a.graphDonor+=+(c[13]===c[7]);a.decodedDonor+=+(c[9]===c[1]*4+c[5]);a.cleanOld+=+(c[14]===c[6]);a.cleanNoisy+=+(c[15]===c[6]);a.correctDecodedOldFail+=+(dec&&o[0]!==c[6]);a.correctDecodedNoisyFail+=+(dec&&o[1]!==c[6]);a.stepHardDiff+=+(o[2]!==o[4]);
 }
 assert(a.maskErrors===0,"mask parity");
 for(let i=0;i<n/64;i++){const cs=cases.slice(i*64,(i+1)*64),h=range(6).map(j=>cs.reduce((s,c)=>s+ +(c[17][j+6]===c[6]),0)),effect=`${h[1]-h[0]}/64`,sham=[];for(let j=2;j<6;j++)for(let k=j+1;k<6;k++)sham.push(`${h[j]-h[k]}/64`);const row=pilot[firstRoot+i];assert(row.paired_effect===effect&&JSON.stringify(row.sham_effects)===JSON.stringify(sham),"root parity");a.rootEffects.push({root:firstRoot+i,effect,sham})}
 return a
}
if(typeof module!=="undefined")module.exports={sha256,decode,audit};
if(typeof require!=="undefined"&&require.main===module){const fs=require("fs"),read=p=>fs.readFileSync(p,"utf8");const p=JSON.parse(read("pilot.json")).pilot;const a=[0,1].map(g=>audit([0,1].flatMap(i=>JSON.parse(read("cases_"+(2*g+i)+".json"))),Array.from({length:8},(_,i)=>read("scores_"+(8*g+i)+".b64")),32*g,p));console.log(JSON.stringify(a));}
