"""Create an offline interactive explorer directly from the public panels and forecasts."""

import base64
import json
import sys
from pathlib import Path

import numpy as np

from branch_gym import canonical


def build(data, run, out):
    cases = {
        p: json.loads((data / "bank" / (p + ".json")).read_text())
        for p in ["long", "dense", "same"]
    }
    scores = {}
    addresses = {}
    for f in sorted((run / "predictions").glob("*.npz")):
        [log] = [
            q
            for k in ("controls", "distill")
            if (q := run / k / (f.stem + ".json")).exists()
        ]
        report = json.loads(log.read_text())
        addresses[f.stem] = [
            np.argmax(report["address" + step], axis=1).tolist()
            for step in ("80", "320")
        ]
        with np.load(f, allow_pickle=False) as w:
            scores[f.stem] = {
                name: base64.b64encode(
                    np.packbits(w[name], axis=-1, bitorder="little").tobytes()
                ).decode()
                for name in cases
            }
    if len(scores) != 80:
        raise ValueError("requires all 80 checkpoints")
    payload = canonical([cases, scores, addresses]).replace("<", "\\u003c")
    out.write_text(TEMPLATE.replace("/*DATA*/", payload), encoding="utf-8")


TEMPLATE = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Inside a matched graph • BPD 02</title>
<style>
*{box-sizing:border-box}body{background:#f5f6f4;color:#122c38;font:16px/1.46 system-ui,sans-serif;margin:0}
main{max-width:1120px;margin:auto;padding:34px 26px}h1{font-size:clamp(27px,4.1vw,44px);letter-spacing:-1.6px;margin:8px 0 0;line-height:1.12}
p{margin:.5em 0 1.2em}header{color:#00716b;letter-spacing:2px;font:bold 12px system-ui}small,label{font-size:13px;color:#415b65}
.row,.choices,.tabs{display:flex;gap:10px;align-items:center;flex-wrap:wrap}.choices{align-items:flex-end;margin:22px 0}
select,button,input{font:inherit;color:inherit;border:1px solid #b6c8ce;border-radius:7px;background:#fff;padding:9px 11px;height:41px;cursor:pointer}
input{width:85px}label{display:grid;gap:4px;font-weight:600}
select,input{font-size:15px;color:#123643}button{font-size:14px;font-weight:600}
button:hover{border-color:#00796d}button[aria-pressed=true]{background:#143746;color:white;border-color:#143746}
article{background:white;border:1px solid #cedbde;box-shadow:0 6px 18px #11374408;border-radius:14px;padding:20px}
.tabs{justify-content:space-between}#perf{color:#02715e;font-size:15px;font-weight:700}.fig{overflow:auto}svg{width:100%;min-width:630px;display:block}
.key{font-size:13px;gap:18px;color:#405b66}i{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:5px;vertical-align:0}
section{display:flex;flex-wrap:wrap;gap:12px;margin:16px 0 0}section>div{flex:1;min-width:180px;border-top:1px solid #d3dfe0;padding:12px 0 0}
strong{display:block;margin-top:3px;font-size:18px}#summary{margin:15px 0 8px}#explain{font-size:14px;color:#375768}footer{font-size:13px;color:#425e68;max-width:920px;margin:19px 0}
@media(max-width:700px){main{padding:20px 12px}article{padding:12px}.choices{margin:14px 0}}
table{width:100%;border-spacing:5px;font-size:14px}td,th{text-align:center;padding:8px;border-radius:5px}
th:first-child{text-align:left;width:120px}td{background:#e0f1ec;color:#065851;font-weight:650}td.err{color:#a01547;background:#ffe5eb}
h2{margin:0;font-size:20px}#reads{overflow:auto}article p{font-size:14px;margin-bottom:6px}
</style>
<main><header>BPD &nbsp; / &nbsp; DISTILLFALL &nbsp; / &nbsp; STUDY 02</header>
<h1>Which destinations can the student reach?</h1>
<p>Change two interior edges while keeping the endpoint neighborhoods fixed. Compare the student's predictions with every reachable vertex.</p>
<div class="choices">
<label>Development panel<select id="panel"><option value="long">Six layers</option><option value="dense">Six layers · dense</option><option value="same">Four layers</option></select></label>
<label>Family<input type="number" min="1" value="1" id="case"></label>
<label>Training target and loop<select id="model"></select></label>
<label>Seed<select id="seed"></select></label>
<button id="next">Next family →</button><button id="miss">Find a miss</button>
</div>
<article>
<div class="tabs"><div class="row" id="tabs"><button>Original</button><button>Answer flips</button><button>Off-path edit</button></div><div id="perf"></div></div>
<div id="summary"></div>
<div class="fig"><svg id="plot" viewBox="0 0 960 400" role="img" aria-label="A layered graph with true reachable nodes highlighted and prediction errors outlined"></svg></div>
<div class="row key"><span><i style="background:#00776e"></i>Reachable</span><span><i style="background:#edf2f4;border:1px solid #8aa5af"></i>Unreachable</span><span><i style="background:#d77413"></i>Rewired edge</span><span><i style="border:2px solid #c61d58"></i>Prediction error</span></div>
<section><div><small>True terminal set</small><strong id="true"></strong></div><div><small>Predicted terminal set</small><strong id="guess"></strong></div><div><small>Correct layer sets in this view</small><strong id="steps"></strong></div><div><small>All three terminal sets</small><strong id="result"></strong></div></section>
</article>
<p id="explain"></p>
<article><h2>Which row gets the most attention?</h2>
<p>Each column shows the row selected for a given source ID. Pink marks a wrong address. These are first reads for this model, shared across graph families.</p>
<div id="reads"></div>
<small>At update 80, the final-answer and verified-trace controls had already seen complete graphs. The other readers had trained only on lookups. All readers had seen complete graphs by update 320.</small></article>
<footer>Public development data. Every panel score counts a family only when the entire terminal set is right on all three views. The orange edges and reference answers are added by the viewer after inference. Each numbered column has its own vertices. No teacher activations are needed to view these results.</footer>
</main>
<script>
const [banks,forecasts,addresses]=/*DATA*/;
const by=id=>document.getElementById(id), tabs=Array.from(by('tabs').children), views=['base','flip','off'];
const names={'patch-rlt':'Activation patch · RLT','input-rlt':'Input edit · RLT','exact-rlt':'Exact address · RLT','uniform-rlt':'Uniform · RLT','shuffle1-rlt':'Shuffle 1 · RLT','shuffle2-rlt':'Shuffle 2 · RLT','terminal-rlt':'Final answers · RLT','trace-rlt':'Verified traces · RLT','patch-direct':'Activation patch · direct','patch-damped':'Activation patch · damped'};
for(const [id,name] of Object.entries(names))by('model').add(new Option(name,id));
for(const n of [7,19,91,137,311,419,557,661])by('seed').add(new Option(n,n));
const nodes=[0,1,2,3,4,5,6,7], has=(m,k)=>!!(m&(1<<k)), fmt=m=>'{ '+nodes.filter(n=>has(m,n)).join(', ')+' }';
function truth(c,k){
 let m=1<<c.start, sets=[m];
 for(let layer of c[k]){
   let next=0;
   for(let u of nodes) if(has(m,u)) for(let v of layer[u]) next|=1<<v;
   sets.push(next);m=next;
 }
 return sets
}
let selected=1;
function draw(find=false){
 const panel=by('panel').value, data=banks[panel], count=data.length, depth=data[0].base.length;
 const pred=atob(forecasts[by('model').value+'-'+by('seed').value][panel]);
 const guess=(i,j,t)=>pred.charCodeAt((i*3+j)*depth+t-1);
 const passed=data.map((c,i)=>views.every((v,j)=>truth(c,v)[depth]===guess(i,j,depth)));
 let id=by('case');id.max=count;
 let i=Math.min(count-1,Math.max(0,Math.floor(Number(id.value)||1)-1));
 if(find){for(let d=1;d<=count;d++){let k=(i+d)%count;if(!passed[k]){i=k;selected=views.findIndex((v,j)=>truth(data[k],v)[depth]!==guess(k,j,depth));break}}}
 id.value=i+1;by('miss').hidden=passed.every(Boolean);
 by('perf').textContent=passed.filter(Boolean).length+' / '+count+' complete families';
 const c=data[i], view=views[selected], actual=truth(c,view), g=c[view];
 tabs.forEach((b,j)=>b.setAttribute('aria-pressed',j===selected));
 by('summary').textContent='Start at '+c.start+'. The answer-flipping edit removes destination '+c.lost+' and adds '+c.gained+'.';
 const x=t=>40+t*(880/depth), y=u=>56+45*u;
 let dim='',live='',swap='',points='',correct=0;
 for(let t=0;t<=depth;t++){
   points+='<text x="'+x(t)+'" y="21" font-size="14" fill="#496674">'+(t===0?'Start':t===depth?'End':'Layer '+t)+'</text>';
   if(t&&actual[t]===guess(i,selected,t))correct++;
   for(let u of nodes){
     let on=has(actual[t],u),err=t>0&&on!==has(guess(i,selected,t),u);
     if(t<depth)for(let v of g[t][u]){
       const edit=!c.base[t][u].includes(v);
       let link='<line x1="'+x(t)+'" y1="'+y(u)+'" x2="'+x(t+1)+'" y2="'+y(v)+'" stroke="'+(edit?'#d77413':on?'#158d80':'#dce5e8')+'" stroke-width="'+(edit?4:on?2.5:1.5)+'"/>';
       if(edit)swap+=link;else if(on)live+=link;else dim+=link;
     }
     if(err)points+='<circle cx="'+x(t)+'" cy="'+y(u)+'" r="18.5" fill="none" stroke="#c61d58" stroke-width="3"/>';
     points+='<circle cx="'+x(t)+'" cy="'+y(u)+'" r="14.5" fill="'+(on?'#00776e':'#edf2f4')+'" stroke="'+(on?'#00776e':'#a3bdc5')+'"/><text x="'+x(t)+'" y="'+(y(u)+5)+'" fill="'+(on?'#fff':'#476474')+'">'+u+'</text>';
   }
 }
 by('plot').innerHTML=dim+live+swap+'<g text-anchor="middle" font-size="14" font-weight="600">'+points+'</g>';
 by('true').textContent=fmt(actual[depth]);by('guess').textContent=fmt(guess(i,selected,depth));
 by('steps').textContent=correct+' / '+depth;by('result').textContent=passed[i]?'Passed':'Missed';
 const reads=addresses[by('model').value+'-'+by('seed').value];
 const lookup=(v,t)=>'<tr><th>Update '+t+'</th>'+v.map((m,k)=>'<td class="'+(m===k?'ok':'err')+'">'+m+'</td>').join('')+'</tr>';
 by('reads').innerHTML='<table><thead><tr><th>Source ID</th>'+nodes.map(n=>'<th>'+n+'</th>').join('')+'</tr></thead><tbody>'+lookup(reads[0],80)+lookup(reads[1],320)+'</tbody></table>';
 let edits=[];
 for(let u of nodes)for(let v of g[c.layer][u])if(!c.base[c.layer][u].includes(v))edits.push(u+' → '+v);
 by('explain').textContent=c.id+'  ·  '+(edits.length?'At layer '+(c.layer+1)+', the new edges are '+edits.join(' and ')+'.':'Both alternate views change two edges entering layer '+(c.layer+1)+'.');
}
tabs.forEach((b,j)=>b.onclick=()=>{selected=j;draw()});
for(const k of ['case','panel','model','seed'])by(k).onchange=()=>draw();
by('next').onclick=()=>{let c=by('case');c.value=Number(c.value)%Number(c.max)+1;draw()};
by('miss').onclick=()=>draw(true);
draw();
</script></html>"""

if __name__ == "__main__":
    build(*(Path(arg) for arg in sys.argv[1:]))
