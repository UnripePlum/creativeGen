const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const root = process.argv[2];
const record = JSON.parse(fs.readFileSync(path.join(root, "turntable.json"), "utf8"));
const html = fs.readFileSync(path.join(root, "turntable.html"), "utf8");
const source = html.match(/<script>([\s\S]+)<\/script>/)[1];

function control(dataset = {}) {
  return {
    dataset,
    setAttribute() {},
    append(child) { this.firstElementChild ??= child; },
    addEventListener(name, onClick) {
      if (name === "click") this.click = onClick;
    }
  };
}

async function verify(reducedMotion, colored) {
  const controls = Array.from({ length: 6 }, (_, i) =>
    control({ layer: String(Math.floor(i / 2)), direction: i % 2 ? "1" : "-1" }));
  const outputs = [{}, {}, {}];
  let draws = [];
  const canvas = control();
  canvas.getContext = () => ({ drawImage: (...arguments_) => draws.push(arguments_) });
  const reset = control();
  const material = control();
  const atlas = control();
  let milliseconds = 0;

  class OfflineImage {
    async decode() {
      assert(fs.statSync(path.join(root, this.src)).size > 500);
    }
  }

  const document = {
    querySelector(selector) {
      return { "#stage": canvas, "#status": {}, "#reset": reset, "#atlas": atlas, "#material": material }[selector];
    },
    querySelectorAll(selector) {
      return selector === "output" ? outputs : controls;
    },
    createElement() { return control(); }
  };
  const runtime = vm.createContext({
    document,
    Image: OfflineImage,
    matchMedia: () => ({ matches: reducedMotion }),
    requestAnimationFrame(callback) {
      milliseconds += 37;
      queueMicrotask(() => callback(milliseconds));
    }
  });
  vm.runInContext(source, runtime);
  await new Promise(setImmediate);
  const prefix = colored ? "color/" : "";
  if (colored) {
    assert.equal(material.hidden,false);
    await controls[1].click();
    const before=vm.runInContext("state",runtime);
    await material.click();
    assert.equal(vm.runInContext("state",runtime),before);
    assert.match(draws.at(-1)[0].src,/^color\/pose-16\.webp$/);
  }
  for (const [index, state] of record.static.entries()) {
    for (let axis = 0; axis < 3; axis++) {
      for (const direction of [-1, 1]) {
        draws = [];
        vm.runInContext(`settle(${index})`, runtime);
        await controls[2 * axis + (direction > 0 ? 1 : 0)].click();
        const pose = [...state.pose];
        pose[axis] = (pose[axis] + direction + 4) % 4;
        const target = 16 * pose[0] + 4 * pose[1] + pose[2];
        assert.equal(vm.runInContext("state", runtime), target);
        assert.equal(outputs[axis].value, pose[axis] * 90 + "°");
        assert.equal(draws.at(-1)[0].src, `${prefix}pose-${String(target).padStart(2,"0")}.webp`);
        const sprite = draws.filter(args => args.length === 9);
        if (reducedMotion) {
          assert.equal(sprite.length, 0);
        } else {
          assert(sprite.length >= record.frames);
          assert(sprite.every(args => args[0].src.startsWith(`${prefix}turn-`)));
          const cell = args => args[1] / record.size[0] + record.columns * args[2] / record.size[1];
          assert.equal(cell(sprite[0]), direction > 0 ? 0 : record.frames - 1);
          assert.equal(cell(sprite.at(-1)), direction > 0 ? record.frames - 1 : 0);
        }
      }
    }
  }
  for (let index=0;index<64;index++){
    vm.runInContext("settle(0)",runtime);
    await vm.runInContext(`thumbnails[${index}].click()`,runtime);
    assert.equal(vm.runInContext("state",runtime),index);
  }
  await reset.click();
  assert.equal(vm.runInContext("state", runtime), 0);
  if (colored) {
    await material.click();
    assert.equal(draws.at(-1)[0].src,"pose-00.webp");
  }
}

(async () => {
  assert.equal(record.state_count, 64);
  assert.equal(record.available_turns, 192);
  assert.equal(record.unique_wall_projections, 64);
  assert.equal(record.exact_transition_endpoints, 384);
  await verify(false);
  await verify(true);
  console.log("Each of 384 arrow actions and 64 destination controls selects the right poses with motion on and off.");
  if (fs.existsSync(path.join(root,"material-check.json"))) {
    await verify(false,true);
    await verify(true,true);
    console.log("The colored actions use the aligned sprites and switching material retains the selected pose.");
  }
})().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
