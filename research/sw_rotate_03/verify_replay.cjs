// Compare complete archived replay against standalone run.cjs output.
const fs=require("node:fs");
const read=p=>JSON.parse(fs.readFileSync(p,"utf8"));
const actual=read(process.argv[2]||"replay.json"),expected=read("summary.json");
const eq=(a,b,label)=>{if(JSON.stringify(a)!==JSON.stringify(b))throw Error("Mismatch: "+label)};
const {roots,...header}=actual;
eq(header,expected,"summary");
eq(actual.pilot,read("pilot.json"),"pilot");
eq(roots,Array.from({length:8},(_,i)=>read("roots_"+i+".json")).flat(),"roots");
console.log("Replay archive matched exactly");
