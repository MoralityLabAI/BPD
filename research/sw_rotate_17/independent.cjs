"use strict";
function independentCheck(rows,lib){
 const sum=a=>a.reduce((s,x)=>s+x,0),norm=a=>{let z=sum(a);return a.map(x=>x/z)},sgA=[1,1,-1,-1],sgB=[1,-1,1,-1],C=32,H=128,close=(a,b)=>Math.abs(a-b)<2e-10,assert=(x,m)=>{if(!x)throw Error(m)},checks={roots:0,episodes:0,queries:0,actions:0,scoreFields:0,context:0};
 for(const r of rows){checks.roots++;let m=lib.make(r.e),all=[...r.tapes.flat(),...r.target];assert(all.length===44,"episode count");
 const raw=(tr,b)=>norm(Array.from({length:H},(_,h)=>tr.slice(0,b).reduce((s,x)=>{let q=m.qs[Math.floor(x/17)];return s*q.l[q.cls[h]][x%17]},1)));
 for(let ep of all){checks.episodes++;assert(ep.latent>=0&&ep.latent<H,"latent");for(let x of ep.trace){assert(Number.isInteger(x)&&x>=0&&x<68*17,"trace");checks.queries++}}
 const L=r.tapes[0].map(ep=>{let p=raw(ep.trace,16);return Array.from({length:C},(_,c)=>sum(p.slice(4*c,4*c+4)))});
 const truth=Array.from({length:C},(_,c)=>(1-r.lambda)/C+r.lambda*Number(c===r.z));
 function reward(p,a){let c=a>>2,s=a&3,v=0;for(let h=0;h<4;h++)v+=p[4*c+h]*(sgA[h]*sgA[s]+sgB[h]*sgB[s]);return .5+.1875*v}
 for(let [h,b] of lib.settings){let key=h+"/"+b,rec=r.out[key],w=norm(Array.from({length:C},(_,c)=>L.slice(0,h).reduce((s,l)=>s*((1-r.lambda)/C+r.lambda*l[c]),1))),pred=w.map(x=>(1-r.lambda)/C+r.lambda*x),st=Object.fromEntries(lib.arms.map(a=>[a,{expected:0,reward:0,exact:0,regret:0}]));
 assert(close(w[r.z],rec.context.mass),"context mass");checks.context++;
 for(let t=0;t<r.target.length;t++){let ep=r.target[t],l=raw(ep.trace,b),pb=norm(l.map((x,i)=>x*pred[i>>2])),po=norm(l.map((x,i)=>x*truth[i>>2])),vb=Math.max(...Array.from({length:H},(_,a)=>reward(pb,a)));for(let i=0;i<lib.arms.length;i++){let a=rec.actions[t][i],k=lib.arms[i],s=a&3,truthS=ep.latent&3;assert(Number.isInteger(a)&&a>=0&&a<H,"action");st[k].expected+=reward(po,a)/8;st[k].reward+=(a>>2)===(ep.latent>>2)?(.5+.1875*(sgA[s]*sgA[truthS]+sgB[s]*sgB[truthS]))/8:.5/8;st[k].exact+=Number(a===ep.latent)/8;st[k].regret+=(vb-reward(pb,a))/8;checks.actions++}}
 for(let a of lib.arms)for(let k of Object.keys(st[a])){assert(close(st[a][k],rec.stats[a][k]),"score parity "+a+" "+k);checks.scoreFields++}
 }}
 return checks
}
module.exports=independentCheck;
