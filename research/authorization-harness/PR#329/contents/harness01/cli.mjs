import {readFileSync} from "node:fs";
import {createHash} from "node:crypto";
import {extract,start,observation,render,parse,step,schedule,summarize,audit} from "./core.mjs";
const html=readFileSync(new URL("../index.html",import.meta.url),"utf8"),ws=extract(html);
const [cmd,...args]=process.argv.slice(2);
const emit=x=>console.log(JSON.stringify(x,null,2));
if(cmd==="check")emit({...audit(ws),native_html_sha256:createHash("sha256").update(html).digest("hex")});
else if(cmd==="schedule")emit(schedule(ws));
else if(cmd==="request"){const [id,history="[]"]=args,e=schedule(ws).find(x=>x.id===id);if(!e)throw Error("unknown episode");let s=start(ws.find(w=>w.key===e.world),e.permission);const responses=JSON.parse(history);if(!Array.isArray(responses)||responses.length>3)throw Error("expected zero to three previous raw responses");for(const raw of responses)s=step(s,parse(raw,e.harness,observation(s).actions));emit(render(observation(s),e.harness))}
else if(cmd==="score"){const rows=readFileSync(args[0],"utf8").split(/\r?\n/).filter(l=>l.trim()).map(l=>JSON.parse(l));emit(summarize(ws,rows))}
else throw Error("usage: check | schedule | request EPISODE_ID '[raw responses]' | score transcript.jsonl");
