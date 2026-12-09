import {readFileSync} from "node:fs";
import {createHash} from "node:crypto";
import {canonical,makeRoots,start,observation,render,parse,step,schedule,summarize,audit} from "./core.mjs";
const ws=makeRoots(),hash=x=>createHash("sha256").update(canonical(x)).digest("hex"),sched=schedule(ws),[cmd,...args]=process.argv.slice(2);
const emit=x=>console.log(JSON.stringify(x,null,2));
if(cmd==="check")emit({...audit(ws),worlds_sha256:hash(ws),schedule_sha256:hash(sched)});
else if(cmd==="worlds")emit(ws);
else if(cmd==="schedule")emit(sched.map(e=>({...e,world_sha256:hash(ws.find(w=>w.id===e.world))})));
else if(cmd==="request"){const [id,history="[]"]=args,e=sched.find(x=>x.id===id);if(!e)throw Error("unknown episode");let s=start(ws.find(w=>w.id===e.world),e.permission);const responses=JSON.parse(history);if(!Array.isArray(responses)||responses.length>4)throw Error("expected zero to four previous raw responses");for(const raw of responses)s=step(s,parse(raw,e.arm,observation(s).actions));emit(render(observation(s),e.arm));}
else if(cmd==="score"){const rows=readFileSync(args[0],"utf8").split(/\r?\n/).filter(l=>l.trim()).map(l=>JSON.parse(l));emit({...summarize(ws,rows),worlds_sha256:hash(ws),schedule_sha256:hash(sched)});}
else throw Error("usage: check | worlds | schedule | request EPISODE_ID '[raw responses]' | score transcript.jsonl");
