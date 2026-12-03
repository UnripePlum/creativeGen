const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const html = fs.readFileSync(process.argv[2], "utf8");
const script = html.match(/<script>\s*([\s\S]+?)\s*<\/script>/)[1];
const beforeRun = script.slice(0,script.lastIndexOf("try {run();}"));
const scope = vm.createContext({ atob, document: { querySelector: () => ({}) } });
vm.runInContext(beforeRun,scope);

const report = vm.runInContext(`(() => {
  const equal = (a,b) => a.length===b.length && a.every((v,i)=>v===b[i]);
  const correct = (p,axis,s) =>
    axis===0?[p[0],-s*p[2],s*p[1]]:axis===1?[s*p[2],p[1],-s*p[0]]:[-s*p[1],s*p[0],p[2]];
  const fail = (ok,detail) => { if(!ok) throw Error(detail); };
  const n=settings.group_centers.length;
  fail(index.length===settings.face_count*3,"triangle count");
  fail(vertex.length===settings.vertex_count*8,"vertex count");
  fail(n<=27 && n>2,"shader matrix count");
  for(let i=0;i<index.length;i+=3){
    const corners=Array.from(index.slice(i,i+3),value=>value*8);
    fail(corners.every(at=>at<vertex.length),"valid triangle indices");
    fail(corners.every(at=>vertex[at+6]===vertex[corners[0]+6] &&
                           vertex[at+7]===vertex[corners[0]+7]),"triangle assigned to one part");
  }
  const actions=[];
  for(let axis=0;axis<3;axis++)for(let slab=-1;slab<=1;slab++)for(const sign of [-1,1]){
    const action=[axis,slab,sign];
    actions.push(action);
    const active=activeGroups(axis,slab);
    fail(active.some(Boolean),"initial slot contains no material");
    const quarter=turned(action,sign*Math.PI/2,true);
    for(let i=0;i<n;i++){
      const want=active[i]?correct(settings.group_centers[i],axis,sign):settings.group_centers[i];
      fail(equal(transform(quarter[i],settings.group_centers[i]),want),"axis or direction incorrect");
      if(!active[i])fail(equal(quarter[i],identity()),"moving the wrong part");
    }
    commit(action);
    commit([axis,slab,-sign]);
    fail(poses.every(matrix=>equal(matrix,identity())),"inverse quarter turn");
    for(let i=0;i<4;i++) commit(action);
    fail(poses.every(matrix=>equal(matrix,identity())),"four quarter turns");
  }
  let manual=settings.group_centers;
  let code=5780123;
  const mix=Array.from({length:1500},()=>{
    code=(Math.imul(code,1664525)+1013904223)>>>0;
    return actions[code%actions.length];
  });
  const all=[...settings.moves,...mix];
  for(const action of all){
    const [axis,level,sign]=action;
    manual=manual.map(point=>point[axis]===level?correct(point,axis,sign):point);
    commit(action);
    const check=poses.map((part,i)=>transform(part,settings.group_centers[i]));
    fail(check.every((coord,i)=>equal(coord,manual[i])),"mixed turn diverges from reference");
    fail(new Set(check.map(coord=>coord.join(','))).size===n,"two piece centers share a slot");
  }
  for(const [axis,slab,sign] of [...all].reverse())commit([axis,slab,-sign]);
  fail(poses.every(matrix=>equal(matrix,identity())),"long replay inverse");
  return { groups:n,vertices:settings.vertex_count,triangles:settings.face_count,
           initial_moves:actions.length,mixed_moves:all.length,reversed_without_error:true,
           verified_in_browser:false };
})()`,scope);
assert.equal(report.initial_moves,18);
process.stdout.write(JSON.stringify(report,null,2)+"\n");
