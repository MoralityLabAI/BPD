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
  const a=(p,m)=>{if(!p)throw Error(m)};
  const scores=shards.flatMap(decode),n=cases.length,arms=9,words=15;
  a(n%64===0&&scores.length===n*arms*words,"shape");
  const out={cases:n,scalarScores:scores.length,maskErrors:0,maxRadiusError:0,maxChordError:0,minCoordinate:0,signatureHits:Array(arms).fill(0),bitHitsByDepth:Array.from({length:arms},()=>Array(4).fill(0)),prefixHits:Array.from({length:arms},()=>Array(4).fill(0)),correctDecodedNative:[0,0,0,0],correctDecodedDonor:[0,0,0,0],graph:0,graphDonor:0,identity:0,decoded:0,clean:0,delivered:0,recoveries:0,corruptions:0,prototypeRecoveries:0,prototypeCorruptions:0,rootEffects:[]};
  for(let k=0;k<n;k++){
    const c=cases[k],root=firstRoot+Math.floor(k/64),local=k%64;
    a(c[0]===root&&c[1]===Math.floor(local/16)&&c[2]===Math.floor(local/4)%4&&c[3]===local%4,"case ordering");
    a(c[6]!==c[7],"target collision");a(c[17].length===4&&c[17].every(x=>x!==c[2]&&x!==(c[2]+1)%4),"sham cue");
    const p=c[18],r=c[19],full=c[20],ch=c[21],rr=c[22],dd=c[23];a(rr.length===arms&&dd.length===arms&&p.length===arms,"arm shape");
    const rad=Math.max(...rr.map(x=>Math.abs(x-r))),dose=Math.max(...dd.slice(3).map(x=>Math.abs(x-(ch<=1e-12?0:ch))));
    a(rad<=1e-8&&dose<=1e-8&&c[24]>=-1e-12&&Math.abs(r-1)<=1e-8&&Math.abs(dd[1]-full)<=1e-8&&ch<=full+1e-8,"delivery");
    out.maxRadiusError=Math.max(out.maxRadiusError,rad);out.maxChordError=Math.max(out.maxChordError,dose);out.minCoordinate=Math.min(out.minCoordinate,c[24]);
    for(let j=0;j<arms;j++){let mask=0;const target=j===0?c[6]:c[7];for(let i=0;i<words;i++){const v=scores[(k*arms+j)*words+i];a(Number.isFinite(v),"nonfinite score");const bit=+(v>=0);mask|=bit<<i;const depth=Math.floor(Math.log2(i+1));out.bitHitsByDepth[j][depth]+=+(bit===((target>>i)&1))}
      out.maskErrors+=+(mask!==p[j]);out.signatureHits[j]+=+(mask===target);
      for(let dep=0;dep<4;dep++){const pm=(1<<((1<<(dep+1))-1))-1;out.prefixHits[j][dep]+=+((mask&pm)===(target&pm))}
    }
    out.correctDecodedNative[(c[8]===c[4]?2:0)+ +(p[0]===c[6])]++;
    out.correctDecodedDonor[(c[9]===c[5]?2:0)+ +(p[1]===c[7])]++;
    out.graph+=+(c[12]===c[6]);out.graphDonor+=+(c[13]===c[7]);out.identity+=+(c[14]===c[6]);out.decoded+=+(c[15]===c[6]);out.clean+=+(c[16]===c[6]);out.delivered+=+(ch>1e-12);
    out.recoveries+=+(p[0]!==c[6]&&p[3]===c[6]);out.corruptions+=+(p[0]===c[6]&&p[3]!==c[6]);out.prototypeRecoveries+=+(p[0]!==c[6]&&p[4]===c[6]);out.prototypeCorruptions+=+(p[0]===c[6]&&p[4]!==c[6]);
  }
  a(out.maskErrors===0,"mask parity");
  for(let i=0;i<n/64;i++){const cs=cases.slice(i*64,(i+1)*64),counts=Array.from({length:6},(_,j)=>cs.reduce((s,c)=>s+ +(c[18][j+3]===c[7]),0));const eff=`${counts[0]-counts[1]}/64`,sh=[];for(let j=2;j<6;j++)for(let k=j+1;k<6;k++)sh.push(`${counts[j]-counts[k]}/64`);const p=pilot[firstRoot+i];a(p.paired_effect===eff&&JSON.stringify(p.sham_effects)===JSON.stringify(sh),"root effect");out.rootEffects.push({root:firstRoot+i,effect:eff,sham:sh})}
  return out
}
if(typeof module!=="undefined")module.exports={sha256,decode,audit};
if(typeof require!=="undefined"&&require.main===module){const fs=require("fs"),read=p=>fs.readFileSync(p,"utf8");if(sha256("abc")!=="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")throw Error("hash test");const p=JSON.parse(read("pilot.json")).pilot;const audits=[0,1].map(g=>audit([0,1].flatMap(i=>JSON.parse(read("cases_"+(2*g+i)+".json"))),Array.from({length:8},(_,i)=>read("scores_"+(8*g+i)+".b64")),32*g,p));console.log(JSON.stringify(audits));}
