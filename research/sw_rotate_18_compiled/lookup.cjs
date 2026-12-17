"use strict";
function lookupLibrary(hex,denseText){
 const A=170,M=17,L=14706,C=604,assert=(v,m)=>{if(!v)throw Error(m)};
 const hidx=h=>h.length===0?0:h.length===1?1+h[0]:171+h[0]*A-h[0]*(h[0]-1)/2+h[1]-h[0];
 const valid=h=>{assert(Array.isArray(h)&&h.length<=2&&h.every(x=>Number.isInteger(x)&&x>=0&&x<A),"history");return h.slice().sort((a,b)=>a-b)};
 const transforms=[];
 for(let gs=0;gs<2;gs++)for(let cs=0;cs<4;cs++)for(let ss=0;ss<4;ss++)for(let f=0;f<16;f++){
  const qm=[],flip=[];
  for(let g=0;g<2;g++){const ng=g^gs,ca=(cs>>g)&1,side=(ss>>g)&1,fa=(f>>(2*g))&1,fb=(f>>(2*g+1))&1;
   qm[g]=ng;flip[g]=fa^fb;
   for(let k=0;k<2;k++)for(let s=0;s<2;s++){const q=2+2*(g*2+k)+s;qm[q]=2+2*(ng*2+(k^ca))+(s^side);flip[q]=s===0?fa:fb}
  }
  const codes=Array.from({length:A},(_,x)=>qm[Math.floor(x/M)]*M+(flip[Math.floor(x/M)]?16-x%M:x%M));
  transforms.push({qm,codes});
 }
 assert(hex.length===3*C*8&&/^[0-9a-f]+$/.test(hex),"packed bytes");
 const maps=[new Map(),new Map(),new Map()];for(let n=0;n<3;n++)for(let i=0;i<C;i++){
  const at=(n*C+i)*8,w=j=>parseInt(hex.slice(at+j*2,at+j*2+2),16),id=w(0)+256*w(1),mask=w(2)+256*w(3);
  assert(id<L&&mask>0&&mask<1024&&!maps[n].has(id),"record");maps[n].set(id,mask);
 }
 const dense=denseText.split("\n");assert(dense.length===3&&dense.every(s=>s.length===L&&/^[0-9]+$/.test(s)),"dense table");
 function canonicalInfo(h){h=valid(h);let best=Infinity,tr=null;for(const s of transforms){const a=h.map(x=>s.codes[x]).sort((a,b)=>a-b),id=hidx(a);if(id<best){best=id;tr=s}}return{best,tr}}
 function packed(n,info){assert(Number.isInteger(n)&&n>=0&&n<3,"noise index");const mask=maps[n].get(info.best);assert(mask!==undefined,"missing canonical record");for(let q=0;q<10;q++)if(mask&(1<<info.tr.qm[q]))return {q,maskTests:q+1};throw Error("empty mask")}
 function query(n,h,format="dense"){assert(Number.isInteger(n)&&n>=0&&n<3,"noise index");if(format==="dense")return Number(dense[n][hidx(valid(h))]);assert(format==="packed","format");return packed(n,canonicalInfo(h)).q}
 function verify(){let actions=0,transformsVisited=0,maskTests=0,histories=0;const all=[[],...Array.from({length:A},(_,i)=>[i])];for(let a=0;a<A;a++)for(let b=a;b<A;b++)all.push([a,b]);for(const h of all){const info=canonicalInfo(h);transformsVisited+=transforms.length;histories++;for(let n=0;n<3;n++){const x=packed(n,info);assert(x.q===query(n,h),"packed/dense mismatch");actions++;maskTests+=x.maskTests}}return {histories,actions,transformsVisited,maskTests,decodedPackedBytes:hex.length/2,denseActionBytes:dense.join("").length}}
 return {query,verify};
}
const fs=require("node:fs"),path=require("node:path");
const lib=lookupLibrary(fs.readFileSync(path.join(__dirname,"policy.hex"),"utf8").trim(),fs.readFileSync(path.join(__dirname,"dense.txt"),"utf8").trim());
if(require.main===module){const args=process.argv.slice(2);if(args[0]==="verify")console.log(JSON.stringify(lib.verify()));else{const [format,n,...hs]=args;const history=hs.map(x=>{const z=x.split(":").map(Number);if(z.length!==2||!Number.isInteger(z[0])||z[0]<0||z[0]>9||!Number.isInteger(z[1])||z[1]<0||z[1]>16)throw Error("expected q:count");return 17*z[0]+z[1]});console.log(lib.query(Number(n),history,format));}}
module.exports=lib;
