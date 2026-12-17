/* Independent FIBER-03 discrete policy, query and certificate audit. */
function audit(d){
 const A=(x,m)=>{if(!x)throw Error(m)},seq=n=>Array.from({length:n},(_,i)=>i),sum=a=>a.reduce((s,v)=>s+v,0);
 const parity=x=>{let v=0;while(x){v^=1;x&=x-1}return v};
 const b=(p,x)=>parity((p>>1)&x)^(p&1),aff=seq(7).map(i=>sum(seq(8).map(c=>parity((i+1)&c)*(1<<c))));
 const gates=aff.slice();for(let i=0;i<8;i++)for(let j=i+1;j<8;j++){const g=(1<<i)|(1<<j);gates.push(g&1?255^g:g)}
 const dict=seq(32).map(p=>Array(8).fill(p));
 for(const g of gates)for(let p=0;p<32;p++)for(let q=0;q<32;q++)if(p!==q)dict.push(seq(8).map(c=>g&(1<<c)?q:p));
 A(dict.length===34752,"dictionary");
 const equal=(x,y)=>JSON.stringify(x)===JSON.stringify(y),read=(r,id,c,x)=>b(dict[id][c],r.codes[c][x]);
 let n=0,decisions=0,doseMatched=0,noops=0,queries=0,queryScores=0,sourceFitChecks=0,certDecisions=0,truthConditionalCert=0,truthConditionalFalse=0;
 const diagnostic={positive:0,negative:0,tied:0,targeted:{exactSource:{roots:0,certified:0,falsecert:0},inexactSource:{roots:0,certified:0,falsecert:0},truthCompatible:{roots:0,certified:0,falsecert:0},truthIncompatible:{roots:0,certified:0,falsecert:0},invalid:0},entropy:{invalid:0},strictScreen:{roots:0,cases:0,certified:0,falsecert:0,correct:0,recovered:0,corrupted:0},queryDifferentRoots:0};
 const names=Object.keys(d.roots[0].stats);
 for(const [i,r] of d.roots.entries()){
   A(r.id==="fiber03-dev-"+i,"root id");A(r.source.length===6&&r.held.length===2&&new Set([...r.source,...r.held]).size===8,"context split");
   A(r.table.length===8&&r.table.every(t=>/^[01]{16}$/.test(t)),"table");A(r.codes.every(t=>t.length===16&&t.every(x=>Number.isInteger(x)&&x>=0&&x<16)),"code");
   A(r.split.every(t=>t.length===16&&new Set(t).size===16&&t.every(x=>x>=0&&x<16)),"state split");
   const rows=[],pool=[];
   for(const c of r.held){const xs=r.split[c].slice(4),set=new Set(xs);
      for(const x of r.split[c].slice(0,4))pool.push({c,x,code:r.codes[c][x]});
      for(const x of seq(16))if(set.has(x)){const js=seq(4).filter(j=>set.has(x^(1<<j)));if(js.length>=2)for(let t=0;t<2;t++)rows.push({c,x,js,t})}
   }
   A(equal(pool,r.pool)&&rows.length===r.n,"pool rows");n+=r.n;
   const err=r.source.map(c=>seq(32).map(p=>seq(16).filter(x=>b(p,r.codes[c][x])!==Number(r.table[c][x])).length));
   let best=Infinity,restrictedBest=Infinity,ids=[],restrictedIds=[];
   for(const [id,m] of dict.entries()){
     const e=sum(r.source.map((c,k)=>err[k][m[c]]));sourceFitChecks++;
     if(e<best){best=e;ids=[]}if(e===best)ids.push(id);
     if(id<32+7*32*31){if(e<restrictedBest){restrictedBest=e;restrictedIds=[]}if(e===restrictedBest)restrictedIds.push(id)}
   }
   A(best===r.start.min&&equal(ids,r.start.ids)&&restrictedBest===r.restricted.min&&equal(restrictedIds,r.restricted.ids),"minimum source version set");
   const part=(v,q)=>[v.filter(id=>read(r,id,q.c,q.x)===0),v.filter(id=>read(r,id,q.c,q.x)===1)];
   const coverage=v=>v.length?rows.filter(z=>z.js.some(j=>v.every(id=>read(r,id,z.c,z.x^(1<<j))===z.t))).length:0;
   function checkTrace(start,trace,policy){
      let v=start.slice(),valid=true,used=new Set();
      for(const t of trace){A(t.k>=0&&t.k<8&&!used.has(t.k),"unique query");const q=pool[t.k];A(t.y===Number(r.table[q.c][q.x])&&t.before===v.length,"query label and size");queries++;
        if((policy==="targeted"||policy==="entropy")&&valid){
          const scores=[];for(let k=0;k<8;k++)if(!used.has(k)){
            const p=part(v,pool[k]);scores.push([k,policy==="entropy"?Math.min(p[0].length,p[1].length):p[0].length*coverage(p[0])+p[1].length*coverage(p[1])]);queryScores++;
          }
          A(equal(scores,t.scores),"query score replay");A(t.k===scores.reduce((a,b)=>b[1]>a[1]?b:a)[0],"query selection");
        }
        const p=part(v,q);if(p[t.y].length)v=p[t.y];else valid=false;
        if(policy!=="restricted")A(t.valid===valid&&t.after===v.length,"query update");
        used.add(t.k);
      }A(used.size===2,"query budget");return {ids:v,valid};
   }
   const finals={zero_vote:{ids,valid:true},zero_point:{ids,valid:true},zero_abstain:{ids,valid:true}};
   for(const [name,v] of Object.entries(r.traces)){
      const got=checkTrace(ids,v.trace,name);A(equal(got.ids,v.ids)&&got.valid===v.valid,"final version set");
      finals[name]=got;if(name==="targeted"||name==="entropy")finals[name+"_abstain"]=got;
   }
   // Restricted trace reuses labels, its version counts differ from the unrestricted trace.
   let rv=restrictedIds.slice(),rvValid=true;
   for(const t of r.traces.entropy.trace){const p=part(rv,pool[t.k]);if(p[t.y].length)rv=p[t.y];else rvValid=false}
   A(equal(rv,r.restrictedFinal.ids)&&rvValid===r.restrictedFinal.valid,"restricted update");finals.restricted={ids:rv,valid:rvValid};
   finals.oracle={ids,valid:false};
   const delta=r.stats.targeted.correct-r.stats.entropy.correct;diagnostic[delta>0?"positive":delta<0?"negative":"tied"]++;
   diagnostic.queryDifferentRoots+=+!equal(r.traces.targeted.trace.map(t=>t.k),r.traces.entropy.trace.map(t=>t.k));
   for(const name of names){
      const s=r.stats[name];A(s.choices.length===r.n,"choice count");const v=finals[name];let c=0,rec=0,cor=0,cert=0,falsecert=0,available=0;
      const compatible=v?v.ids.some(id=>r.held.every(c=>seq(16).every(x=>read(r,id,c,x)===Number(r.table[c][x])))):false;
      for(const [k,z] of rows.entries()){
        const j=Number(s.choices[k]);A(j===4?name.endsWith("_abstain"):z.js.includes(j),"legal dose or abstention");
        const pre=Number(r.table[z.c][z.x])===z.t,post=Number(r.table[z.c][j===4?z.x:z.x^(1<<j)])===z.t;
        c+=+post;rec+=+(!pre&&post);cor+=+(pre&&!post);decisions++;if(j===4)noops++;else doseMatched++;
        if(v){
          const counts=z.js.map(a=>v.ids.filter(id=>read(r,id,z.c,z.x^(1<<a))===z.t).length);
          const has=v.valid&&counts.includes(v.ids.length);available+=+has;
          const chosenCert=j!==4&&v.valid&&counts[z.js.indexOf(j)]===v.ids.length;
          A(s.certBits[k]===(chosenCert?"1":"0"),"certificate bit");cert+=+chosenCert;falsecert+=+(chosenCert&&!post);certDecisions++;
          if(compatible&&v.valid){truthConditionalCert+=+chosenCert;truthConditionalFalse+=+(chosenCert&&!post);A(!chosenCert||post,"membership-conditional soundness")}
          if(name==="oracle")A(post||z.js.every(a=>Number(r.table[z.c][z.x^(1<<a)])!==z.t),"oracle bound");
          else{
            const votes=name==="zero_point"?z.js.map(a=>+(read(r,v.ids[0],z.c,z.x^(1<<a))===z.t)):counts;
            let want=z.js[votes.indexOf(Math.max(...votes))];if(name.endsWith("_abstain")&&!has)want=4;
            A(j===want,"policy ranking");
          }
        }
      }
      A(c===s.correct&&rec===s.recovered&&cor===s.corrupted,"outcome recount");
      if(v)A(cert===s.certified&&falsecert===s.falsecert&&available===s.availableCert&&compatible===s.compatible,"certificate tally");
   }
   const t=r.stats.targeted,ds=diagnostic.targeted;for(const key of [best===0?"exactSource":"inexactSource",t.compatible?"truthCompatible":"truthIncompatible"]){ds[key].roots++;ds[key].certified+=t.certified;ds[key].falsecert+=t.falsecert}
   ds.invalid+=+!finals.targeted.valid;diagnostic.entropy.invalid+=+!finals.entropy.valid;
   const sc=diagnostic.strictScreen;sc.roots+=+(best===0);sc.cases+=r.n;
   if(best===0){const s=r.stats.targeted_abstain;sc.certified+=s.certified;sc.falsecert+=s.falsecert;sc.correct+=s.correct;sc.recovered+=s.recovered;sc.corrupted+=s.corrupted;}
   else sc.correct+=r.n/2;
   const p=d.pilot.pilot[i];A(p.unit_id===r.id&&p.paired_effect===delta+"/"+r.n,"pilot primary");
   for(let j=0;j<4;j++)A(p.sham_effects[j]===(r.stats["random"+2*j].correct-r.stats["random"+(2*j+1)].correct)+"/"+r.n,"pilot sham");
 }
 A(n===d.summary.cases&&truthConditionalFalse===0,"totals");
 return {roots:d.roots.length,cases:n,arms:names.length,decisions,doseMatched,noops,queries,queryScores,sourceFitChecks,certDecisions,truthConditionalCert,truthConditionalFalse,diagnostic};
}
if(typeof require!=='undefined'&&require.main===module){const fs=require('node:fs');process.stdout.write(JSON.stringify(audit(JSON.parse(fs.readFileSync(process.argv[2]||'receipt.json','utf8'))),null,2)+'\n');}
