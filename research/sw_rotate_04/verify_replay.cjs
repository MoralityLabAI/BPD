// Replay from this directory: node run.cjs > replay.json; node verify_replay.cjs replay.json
const fs=require("node:fs");
const read=p=>JSON.parse(fs.readFileSync(p,"utf8"));
const actual=read(process.argv[2]||"replay.json"),expected=read("summary.json");
const equal=(a,b,label)=>{if(JSON.stringify(a)!==JSON.stringify(b))throw Error("Mismatch: "+label)};
const {roots,...header}=actual;
equal(header,expected,"summary");
equal(actual.pilot,read("pilot.json"),"pilot");
equal(roots,Array.from({length:8},(_,i)=>read("roots_"+i+".json")).flat(),"roots");
console.log("Replay archive matched exactly");
