import fs from "node:fs"; import path from "node:path"; import {fileURLToPath} from "node:url";
import NoCloudModule from "../web/engine.js";
const HERE=path.dirname(fileURLToPath(import.meta.url)); const ART=path.join(HERE,"..","reference","artifacts");
const M=await NoCloudModule();
const man=fs.readFileSync(path.join(ART,"weights_q4.manifest")), blob=fs.readFileSync(path.join(ART,"weights_q4.bin"));
const mp=M._malloc(man.length); M.HEAPU8.set(man,mp); const bp=M._malloc(blob.length); M.HEAPU8.set(blob,bp);
M._nc_load(mp,man.length,bp,blob.length,1,2); M._free(mp); M._free(bp);
const V=M._nc_vocab();
function fwd(t){const p=M._malloc(t.length*4);M.HEAP32.set(Int32Array.from(t),p>>2);const l=M._nc_forward(p,t.length);M._free(p);return l;}
const P=[504,3575,282,4649,314];
let t0=performance.now(); fwd(P); let ttft=performance.now()-t0;
let cur=260,n=30,t1=performance.now();
for(let i=0;i<n;i++){const l=fwd([cur]);let b=0;const a=M.HEAPF32.subarray(l>>2,(l>>2)+V);for(let j=1;j<V;j++)if(a[j]>a[b])b=j;cur=b;}
let dt=performance.now()-t1;
console.log(`TTFT(prefill 5 tok)=${ttft.toFixed(1)}ms  decode=${(n/(dt/1000)).toFixed(1)} tok/s  (${(dt/n).toFixed(1)}ms/tok)`);
