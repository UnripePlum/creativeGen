// Verify the packed scene and turn math in Node, independent of WebGL support.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const html = fs.readFileSync(process.argv[2], 'utf8');
const script = html.match(/<script>\s*([\s\S]+?)\s*<\/script>/)[1];
const demoStart = script.lastIndexOf('try{run();}');
assert.ok(demoStart > 0);
const context = vm.createContext({
    atob: globalThis.atob,
    document: {getElementById: () => ({getContext: () => null})},
});
vm.runInContext(script.slice(0, demoStart), context);
const result = vm.runInContext(`(() => {
    const compare = (a,b) => a.every((value, index) => value === b[index]);
    const check = (condition, label) => { if (!condition) throw Error(label); };
    const expected = (location, axis, sign) => {
        if (axis === 0) return [location[0], -sign*location[2], sign*location[1]];
        if (axis === 1) return [sign*location[2], location[1], -sign*location[0]];
        return [-sign*location[1], sign*location[0], location[2]];
    };
    check(mesh.length % 30 === 0, 'triangle packing');
    let tested = 0;
    for (const axis of [0,1,2]) for (const layer of [-1,0,1]) for (const sign of [-1,1]) {
        commit([axis,layer,sign]);
        let affected = 0;
        for (let i=0; i<initial.length; i+=10) {
            const active = initial[i+6+axis] === layer*N/3;
            for (const j of [i,i+3,i+6]) {
                const at = initial.slice(j,j+3);
                const actual = mesh.slice(j,j+3);
                check(compare(actual, active ? expected(at,axis,sign) : at), 'incorrect rigid turn');
            }
            check(initial[i+9] === mesh[i+9], 'material followed the wrong part');
            affected += Number(active);
        }
        check(affected > 0 && affected < mesh.length/10, 'invalid moved/held group');
        commit([axis,layer,-sign]);
        check(compare(mesh,initial), 'inverse turn changed data');
        for (let i=0;i<4;i++) commit([axis,layer,sign]);
        check(compare(mesh,initial), 'four turns changed data');
        tested += 1;
    }
    for (const action of config.moves) commit(action);
    check(!compare(mesh,initial), 'demonstration did not move the sculpture');
    for (const [axis,layer,sign] of config.moves.slice().reverse()) commit([axis,layer,-sign]);
    check(compare(mesh,initial), 'reverse demonstration changed data');
    return {vertices:mesh.length/10, quarter_turns:tested, demonstration_turns:config.moves.length,
            rigid_turns:true, inverse:true, four_turn_identity:true, webgl_rendered:false};
})()`, context);
process.stdout.write(JSON.stringify(result) + '\n');
