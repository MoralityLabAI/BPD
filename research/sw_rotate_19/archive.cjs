"use strict";
// Lossless positional encoding of all episode and aggregate fields.
// Archive schema frozen before generating any roots.
const labels=["H","F","D85","D50","W4","C","S","U","O","H1","H2"];
const fields=["trace","action","expected","reward","exact","oracle","pred","mass","logLoss","postMass","reset","favoredGroup","favoredCell","work"];
const workFields=["visits","posteriorEntries","contextEvidenceTerms","windowTerms"];
const outFields=["expected","reward","exact","oracle","mass","logLoss","postMass","reset","favoredGroup","favoredCell","map","delays","work"];
const obj=(keys,vs)=>Object.fromEntries(keys.map((k,i)=>[k,vs[i]]));
function pack(row){return [row.seed,row.rho,row.e,row.episodes.map(e=>[e.z,e.latent,labels.map(a=>fields.map(k=>k==="work"?workFields.map(j=>e.arms[a][k][j]):e.arms[a][k]))]),labels.map(a=>outFields.map(k=>k==="work"?workFields.map(j=>row.out[a][k][j]):row.out[a][k])),row.checks||null]}
function unpack(r){const [seed,rho,e,episodes,out,checks]=r;
 const row={seed,rho,e,episodes:episodes.map(([z,latent,as])=>({z,latent,arms:obj(labels,as.map(a=>obj(fields,a.map((v,i)=>fields[i]==="work"?obj(workFields,v):v))))})),out:obj(labels,out.map(a=>obj(outFields,a.map((v,i)=>outFields[i]==="work"?obj(workFields,v):v))))};
 if(checks)row.checks=checks;return row}
function encode(rows){return JSON.stringify({schema:"sw19-positional-v1",labels,fields,workFields,outFields,rows:rows.map(pack)})+"\n"}
function decode(s){let r=JSON.parse(s);if(r.schema!=="sw19-positional-v1"||JSON.stringify([r.labels,r.fields,r.workFields,r.outFields])!==JSON.stringify([labels,fields,workFields,outFields]))throw Error("schema");return r.rows.map(unpack)}
module.exports={encode,decode};
