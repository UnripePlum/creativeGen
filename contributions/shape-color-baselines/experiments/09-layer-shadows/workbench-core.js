"use strict";

const ShadowWorkbench = (() => {
  const directions = [[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]];
  const centers = Array.from({length:27},(_,i)=>[Math.floor(i/9)-1,Math.floor(i/3)%3-1,i%3-1]);
  const options = Array.from({length:18},(_,i)=>[Math.floor(i/6),Math.floor(i/2)%3-1,i%2?1:-1]);

  function trialRoutes() {
    const recipes=[];
    for(const sign of [1,-1]){
      const first = [1,-1,sign];
      for(const action of options){
        if(action[0]===1 && action[1]===-1) continue;
        recipes.push({sequence:[first,action],stops:[0,1,2]});
        const third=options.find(turn=>turn[0]===2 && turn[1]===action[1] && turn[2]===-sign);
        if(action[0]!==2) recipes.push({sequence:[first,action,third],stops:[0,1,3]});
      }
    }
    let key=56141;
    for(let i=0;i<56;i++){
      const rolls=[[1,-1,i%2?1:-1]];
      for(let k=1;k<4+i%3;k++){
        key=(Math.imul(key,1664525)+1013904223)>>>0;
        const turn=options[(key>>>8)%options.length];
        if(turn[0]===rolls.at(-1)[0] && turn[1]===rolls.at(-1)[1]) continue;
        rolls.push(turn);
      }
      if(rolls.length>2) recipes.push({sequence:rolls,stops:[0,Math.floor(rolls.length/2),rolls.length]});
    }
    return recipes;
  }

  const quarter = (p,[axis,level,sign],slot) => {
    if(Math.floor((p[axis]+1.5*slot)/slot)-1!==level) return p;
    const result=p.slice();
    const a=(axis+1)%3,b=(axis+2)%3;
    result[a]=-p[b]*sign;
    result[b]=p[a]*sign;
    return result;
  };

  function trace(recipe,n) {
    const m = (n-1)/2;
    const slot = n/3;
    const cells = new Uint16Array(3*n*n*n);
    const ray = p => (m-p[2])*n+m+p[0];
    for(let i=0;i<n*n*n;i++){
      const source=[Math.floor(i/(n*n))-m,Math.floor(i/n)%n-m,i%n-m];
      let p=source;
      cells[3*i]=ray(p);
      for(let j=0;j<recipe.stops[2];j++){
        p=quarter(p,recipe.sequence[j],slot);
        if(j+1===recipe.stops[1]) cells[3*i+1]=ray(p);
      }
      cells[3*i+2]=ray(p);
    }
    return cells;
  }

  function outlines(grids,n) {
    return grids.map(mask=>{
      const grown=mask.slice();
      for(let i=0;i<n*n;i++){
        if(!mask[i]) continue;
        const x=i%n,y=Math.floor(i/n);
        if(x>0) grown[i-1]=1;
        if(y>0) grown[i-n]=1;
        if(x<n-1) grown[i+1]=1;
        if(y<n-1) grown[i+n]=1;
      }
      return grown;
    });
  }

  function cover(rays,grids,n,edge=null) {
    const shape=new Uint8Array(n*n*n);
    const count=new Uint16Array(3*n*n);
    const additions=[];
    for(let v=0;v<shape.length;v++){
      const a=rays[3*v],b=rays[3*v+1],c=rays[3*v+2];
      if(grids[0][a] && grids[1][b] && grids[2][c]){
        shape[v]=1;
        count[a]++;count[n*n+b]++;count[2*n*n+c]++;
      }else if(edge && edge[0][a] && edge[1][b] && edge[2][c]){
        additions.push(v);
      }
    }
    // Prefer necessary strokes over adding excess color outside the drawings.
    if(edge){
      const addedLimit=Math.round(n*n*.80);
      for(let step=0;step<addedLimit;step++){
        let best=-1,bestGain=0.;
        for(const candidate of additions){
          if(shape[candidate]) continue;
          let gain=0.;
          for(let pose=0;pose<3;pose++){
            const xy=rays[3*candidate+pose];
            if(!count[pose*n*n+xy]) gain+=grids[pose][xy] ? 1.0 : -0.94;
          }
          if(gain>bestGain){bestGain=gain;best=candidate;}
        }
        if(best<0) break;
        shape[best]=1;
        for(let pose=0;pose<3;pose++) count[pose*n*n+rays[3*best+pose]]++;
      }
    }
    return {count,shape};
  }

  function evaluate(count,grids,n) {
    const comparisons=[];
    for(let pose=0;pose<3;pose++){
      let shared=0,union=0;
      for(let p=0;p<n*n;p++){
        const actual=count[pose*n*n+p]>0;
        const expected=grids[pose][p]>0;
        shared+=actual&&expected;
        union+=actual||expected;
      }
      comparisons.push(shared/Math.max(union,1));
    }
    return comparisons;
  }

  function fit(grids,n) {
    if(n%6!==3 || grids.length!==3 || grids.some(mask=>mask.length!==n*n || !mask.some(Boolean))){
      throw new Error("세 칸에 각각 빛을 가릴 그림을 그려 주세요.");
    }
    const ranks=[];
    const merit=scores=>.74*Math.min(...scores)+.26*scores.reduce((a,b)=>a+b)/3;
    for(const recipe of trialRoutes()){
      const rays=trace(recipe,n);
      const {count}=cover(rays,grids,n);
      const iou=evaluate(count,grids,n);
      ranks.push({recipe,rays,rank:merit(iou)-.003*recipe.sequence.length});
    }
    ranks.sort((a,b)=>b.rank-a.rank);
    let best=null;
    const soft=outlines(grids,n);
    const room=n/3;
    for(const option of ranks.slice(0,8)){
      for(const margin of [null,soft]){
        const {count,shape}=cover(option.rays,grids,n,margin);
        const scores=evaluate(count,grids,n);
        const grade=merit(scores)-.003*option.recipe.sequence.length;
        if(!best || grade>best.grade) best={...option,count,shape,scores,grade};
      }
    }
    if(!best.shape.some(Boolean)) throw new Error("세 그림에 공통으로 빛을 가릴 위치를 찾지 못했어요. 그림을 넓혀 보세요.");
    // Reduce redundant interior material while retaining all held shadows exactly.
    const ideal=best.count.slice();
    const allowed=Array.from(best.shape.keys()).filter(i=>best.shape[i]);
    allowed.sort((a,b)=>rankInterior(b,n,room)-rankInterior(a,n,room));
    let extra=Math.floor(allowed.length*.23);
    for(const cell of allowed){
      if(extra===0) break;
      const indices=[0,1,2].map(i=>i*n*n+best.rays[3*cell+i]);
      if(indices.some(ray=>best.count[ray]<=1)) continue;
      best.shape[cell]=0;
      for(const ray of indices) best.count[ray]--;
      extra--;
    }
    if(ideal.some((count,i)=>Boolean(count)!==Boolean(best.count[i]))) throw new Error('Changed a held ray during trimming');
    return {grid:n,body:best.shape,route:best.recipe,scores:best.scores,
            casts:[0,1,2].map(i=>Uint8Array.from(best.count.slice(i*n*n,(i+1)*n*n),Boolean))};
  }

  function rankInterior(cell,n,slot){
    const coords=[Math.floor(cell/(n*n)),Math.floor(cell/n)%n,cell%n];
    return Math.min(...coords.map(q=>Math.min(q%slot,slot-1-q%slot)));
  }

  function mesh(shape,n){
    const slot=n/3,m=(n-1)/2;
    const vertices=[],indices=[];
    for(let i=0;i<shape.length;i++){
      if(!shape[i]) continue;
      const grid=[Math.floor(i/(n*n)),Math.floor(i/n)%n,i%n];
      const tags=grid.map(k=>Math.floor(k/slot));
      const group=tags[0]*9+tags[1]*3+tags[2];
      const core=centers[group].map(i=>i*slot);
      for(const normal of directions){
        const next=grid.map((v,k)=>v+normal[k]);
        const other=(next[0]*n+next[1])*n+next[2];
        if(next.every((v,k)=>Math.floor(v/slot)===tags[k]) && shape[other]) continue;
        const axis=normal.findIndex(v=>v!==0);
        const a=(axis+1)%3,b=(axis+2)%3;
        const start=vertices.length/8;
        for(const [u,v] of [[-1,-1],[1,-1],[1,1],[-1,1]]){
          const corners=grid.map((p,k)=>p-m+normal[k]*.5);
          corners[a]+=.5*u;corners[b]+=.5*v;
          const position=corners.map((p,k)=>(core[k]+(p-core[k])*(1-.10/slot))/n);
          vertices.push(...position,...normal,group,tags[1]);
        }
        indices.push(start,start+1,start+2,start,start+2,start+3);
      }
    }
    return {vertices:Float32Array.from(vertices),indices:Uint32Array.from(indices)};
  }

  return {fit,mesh,quarter,trace,centers};
})();

if(typeof module!=='undefined') module.exports=ShadowWorkbench;
