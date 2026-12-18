// SPDX-License-Identifier: MIT
// Gate and byte-level UTF-8 verification for the pinned browser pack.
import { createGate, createDecoder } from "./weights.ts";
import {strict as assert} from "node:assert";
import {readFile} from "node:fs/promises";
const directory = process.argv[2];
assert(directory, "Pass the merged model directory");
const read = async (name: string) => new Uint8Array(await readFile(directory + "/" + name));
const gate=await createGate(read),decoder=await createDecoder(read);
const trace=JSON.parse(new TextDecoder().decode(await read("convfill_v2_parity_trace.json")));
const h=new Float32Array((await read("convfill_v2_val0_h_f32le.bin")).buffer);
function assertClose(a:number,b:number,e:number){assert(Number.isFinite(a)&&Math.abs(a-b)<e,JSON.stringify({a,b,e}))}
const actual=gate(h);
console.log(actual);
assertClose(actual.probability,trace.cases[0].fp16_gate_p,0.00001);
assertClose(actual.predictedTokens,trace.cases[0].fp16_pred_think,0.01);
for(const x of trace.cases){
 const dec=decoder();
 const text=(x.fp16_ids.map((id:number)=>dec(id)).join("")+dec()).trim();
 assert.equal(text,x.fp16_bridge)
}
for(const x of [new Float32Array(0),new Float32Array(2303),new Float32Array(25*2304),new Float32Array(2304).fill(NaN),new Float32Array(2304).fill(Infinity)])assert.throws(()=>gate(x));
for(const n of [0,1,2,3,16,-1,49152])assert.throws(()=>decoder()(n));
const voc=JSON.parse(new TextDecoder().decode(await read("tokenizer.json"))).model.vocab;
const abc=decoder();assert.equal(abc(voc["Ã"]),"");assert.equal(abc(voc["©"]),"é");assert.equal(abc(),"");
await assert.rejects(createGate(async name=>(await read(name)).slice(1)));
await assert.rejects(createGate(async name=>{const b=await read(name);b[800]=b[800]!^1;return b}));
console.log("gate, all six strings, split UTF-8, size and hash rejection passed");
