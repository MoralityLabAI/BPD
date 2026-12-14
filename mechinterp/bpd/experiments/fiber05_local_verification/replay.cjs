/* Node host replay, including all registered root shards. */
const fs=require('node:fs'),assert=require('node:assert/strict'),campaign=require('./experiment.cjs');
for(const mode of ['cal','dev']){
 const d=campaign(mode),{roots,...head}=d;
 for(let i=0;i<8;i++)assert.equal(JSON.stringify(roots.slice(i*8,i*8+8))+'\n',fs.readFileSync(mode+'_'+String(i).padStart(2,'0')+'.json','utf8'));
 assert.equal(JSON.stringify(head)+'\n',fs.readFileSync(mode+'_summary.json','utf8'));
 if(mode==='dev')assert.equal(JSON.stringify(d.pilot)+'\n',fs.readFileSync('pilot.json','utf8'));
 console.log(mode+': all root shards and summary byte identical');
}
