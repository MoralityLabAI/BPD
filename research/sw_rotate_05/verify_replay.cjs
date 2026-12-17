// Run from bundle directory: node run.cjs > replay.json; node verify_replay.cjs replay.json
const fs=require("node:fs");
const read=p=>JSON.parse(fs.readFileSync(p,"utf8"));
const actual=read(process.argv[2]||"replay.json"),{roots,calibration,fixedTables,...header}=actual;
const equal=(a,b,name)=>{if(JSON.stringify(a)!==JSON.stringify(b))throw Error("Mismatch: "+name)};
equal(header,read("summary.json"),"summary");equal(actual.pilot,read("pilot.json"),"pilot");
equal(roots,Array.from({length:4},(_,i)=>read("roots_"+i+".json")).flat(),"roots");
equal(calibration,read("calibration.json"),"calibration");
equal(fixedTables,Array.from({length:4},(_,i)=>read("fixed_"+i+".json")).flat(),"fixed tables");
console.log("All registered replay receipts match");
