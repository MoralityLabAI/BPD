// Reconstruct exact rational inputs from committed integer root aggregates.
import fs from "node:fs";
for(const name of ["archive","routing"]){
  const rec=JSON.parse(fs.readFileSync(new URL(name.toUpperCase()+"_RECEIPT.json",import.meta.url),"utf8"));
  const den=name==="archive"?576:64;
  const rat=n=>n+"/"+den;
  const pilot=rec.roots.map(r=>{
    const score=a=>name==="archive"?Object.values(r.regimes).reduce((s,x)=>s+x.arms[a].good,0):r.regimes.hidden.arms[a].good;
    const base=score(name==="archive"?"ema_reserve":"fixed_block4");
    return{unit_id:r.id,paired_effect:rat(score(name==="archive"?"drift_reserve":"learned_block4")-base),sham_effects:[0,1,2,3].map(i=>rat(score((name==="archive"?"delay":"sham")+i)-base))};
  });
  const spec={schema_version:1,experiment_id:"SDA-BPD-03-"+name,independent_unit:name==="archive"?"synthetic generator root, three nested regimes":"synthetic generator root, hidden quartet regime primary",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.15",measurement_resolution:rat(1),sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:1,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:true,pilot};
  fs.writeFileSync(new URL(name+"_input.json",import.meta.url),JSON.stringify(spec,null,2)+"\n");
}
