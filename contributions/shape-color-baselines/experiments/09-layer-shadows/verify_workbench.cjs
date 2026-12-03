const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const html = fs.readFileSync(process.argv[2], "utf8");
const page = html.match(/<script>([\s\S]+)<\/script>/)[1];
const before = page.slice(0, page.lastIndexOf("makeCards();"));
const scope = vm.createContext({ atob, document: { querySelector: () => ({}) } });
vm.runInContext(before, scope);
const report = vm.runInContext(`(() => {
  const n=27,m=(n-1)/2;
  const compare=(a,b)=>a.length===b.length && a.every((v,i)=>v===b[i]);
  const verify=(valid,detail)=>{if(!valid)throw Error(detail);};
  const cast=positions=> {
    const flat=new Uint8Array(n*n);
    positions.forEach(([x,y,z])=>flat[(m-z)*n+x+m]=1);
    return flat;
  };
  function replay(object){
    let points=Array.from(object.body.keys()).filter(i=>object.body[i]).map(i=>[Math.floor(i/(n*n))-m,Math.floor(i/n)%n-m,i%n-m]);
    const original=points.map(point=>[...point]);
    const unique=set=>new Set(set.map(point=>point.join(','))).size;
    const legal=(cells,axis,layer,sign)=>cells.map(([x,y,z])=>{
      if(Math.floor(([x,y,z][axis]+m)/(n/3))-1!==layer) return [x,y,z];
      if(axis===0)return [x,-sign*z,sign*y];
      if(axis===1)return [sign*z,y,-sign*x];
      return [-sign*y,sign*x,z];
    });
    verify(compare(cast(points),object.casts[0]),'initial mask');
    object.route.sequence.forEach(([axis,layer,sign],i)=>{
      points=legal(points,axis,layer,sign);
      verify(unique(points)===points.length,'quarter turn must be bijective');
      const take=object.route.stops.indexOf(i+1);
      if(take>=0)verify(compare(cast(points),object.casts[take]),'computed wall does not agree at a named pose');
    });
    [...object.route.sequence].reverse().forEach(([axis,layer,sign])=>points=legal(points,axis,layer,-sign));
    verify(points.every((one,i)=>compare(one,original[i])),'reverse must restore all points');
    const mesh=ShadowWorkbench.mesh(object.body,n);
    const count=mesh.vertices.length/8;
    verify(mesh.indices.length>0 && mesh.indices.every(i=>i<count),'mesh primitive indices');
    verify(mesh.vertices.every(Number.isFinite),'mesh numeric coordinates');
    return count;
  }
  const examples=presets.map(entry=>{
    const targets=entry.masks.map(word=>Uint8Array.from(atob(word),c=>c.charCodeAt(0)));
    const part=ShadowWorkbench.fit(targets,n);
    return {example:entry.label,scores:part.scores,turns:part.route.sequence.length,vertices:replay(part)};
  });
  const manual=[0,1,2].map(i=>Uint8Array.from({length:n*n},(_,cell)=>{
    const x=cell%n,y=Math.floor(cell/n);
    return Number(Math.abs(x-10-i*2)+Math.abs(y-13-i)<9);
  }));
  const edited=ShadowWorkbench.fit(manual,n);
  replay(edited);
  let emptyRejected=false;
  try{ShadowWorkbench.fit([new Uint8Array(n*n),...manual.slice(1)],n);}catch{emptyRejected=true;}
  verify(emptyRejected,'empty input rejected');
  return {examples,customScores:edited.scores,emptyRejected,realBrowserVerified:false};
})()`,scope);
assert.equal(report.examples.length,3);

if (process.argv[3]) {
  const samples = vm.runInContext(`presets.map(entry => {
    const masks=entry.masks.map(word=>Uint8Array.from(atob(word),c=>c.charCodeAt(0)));
    const made=ShadowWorkbench.fit(masks,n);
    return {name:entry.label,n,filled:Array.from(made.body.keys()).filter(i=>made.body[i]),
            moves:made.route.sequence,checkpoints:made.route.stops,
            walls:made.casts.map(image=>Array.from(image)),targets:masks.map(image=>Array.from(image))};
  })`, scope);
  fs.writeFileSync(process.argv[3],JSON.stringify(samples));
}

function node(tag = "") {
  const events = new Map();
  const children = [];
  return {
    tag, children, value: "0", disabled: false,
    append(...elements) { children.push(...elements); },
    setAttribute() {},
    addEventListener(event, action) { events.set(event, action); },
    fire(event, parameter = {}) { return events.get(event)?.(parameter); },
    getContext(kind) {
      if (kind === "webgl2") return null;
      return { fillRect() {}, fillText() {}, strokeRect() {} };
    },
  };
}

async function testControls() {
  const ids = new Map();
  const document = {
    querySelector(id) {
      if(!ids.has(id)) ids.set(id, node(id));
      return ids.get(id);
    },
    createElement: node,
  };
  const frame = fun => queueMicrotask(() => fun(33));
  const test = vm.createContext({ document, atob, setTimeout: frame, requestAnimationFrame: frame,
                                  matchMedia: () => ({ matches: false }) });
  vm.runInContext(page, test);
  await new Promise(setImmediate);
  const read = command => vm.runInContext(command, test);
  assert.equal(read("current"), 0);
  assert.equal(read("typeof paintFallback"), "function");
  assert.equal(document.querySelector("#previous").disabled, true);
  await document.querySelector("#next").onclick();
  assert.equal(read("current"), 1);
  await document.querySelector("#previous").onclick();
  assert.equal(read("current"), 0);
  document.querySelector("#presets").value = "2";
  document.querySelector("#presets").onchange();
  assert.equal(read("model"), null);
  assert.equal(document.querySelector("#play").disabled, true);
  assert.equal(read("outputs.every(row=>row.percentage.textContent==='')"), true);
  document.querySelector("#erase").onclick({ target: { id: "erase" } });
  read(`inputs[0].fire("keydown",{ key:" ", preventDefault(){} });`);
  await document.querySelector("#build").onclick();
  assert.equal(read("current"), 0);
  await document.querySelector("#play").onclick();
  assert.equal(read("current"), read("model.route.sequence.length"));
  assert.equal(document.querySelector("#next").disabled, true);
  document.querySelector("#clear").onclick();
  await document.querySelector("#build").onclick();
  assert.match(document.querySelector("#status").textContent, /세 칸/);
  assert.equal(document.querySelector("#play").disabled, true);
  assert.equal(document.querySelector("#build").disabled, false);
}

testControls().then(() => {
  process.stdout.write(JSON.stringify({ ...report, controlsTestedWith2dFallback: true },null,2)+"\n");
}).catch(error => {
  console.error(error);
  process.exitCode=1;
});
