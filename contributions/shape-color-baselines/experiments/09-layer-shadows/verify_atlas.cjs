const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const file = process.argv[2];
const html = fs.readFileSync(file, 'utf8');
const source = html.match(/<script>([\s\S]*?)<\/script>/)[1];

function element() {
  const events = new Map();
  const caption = { textContent: '' };
  return {
    src: '',
    textContent: '',
    querySelector: () => caption,
    addEventListener: (name, action) => events.set(name, action),
    click: (shiftKey = false) => events.get('click')({ shiftKey }),
  };
}

const elements = Object.fromEntries(['scene', 'state', 'area', 'reset'].map(name => [name, element()]));
const controls = Array.from({ length: 3 }, element);
const shortcuts = new Map();
const document = {
  getElementById: name => elements[name],
  querySelectorAll: selector => {
    assert.equal(selector, '[data-layer]');
    return controls;
  },
};
const window = { addEventListener: (name, handler) => shortcuts.set(name, handler) };
const context = vm.createContext({ document, window });
vm.runInContext(source, context);
const frames = vm.runInContext('frames', context);
const areas = vm.runInContext('areas', context);
assert.equal(frames.length, 64);
assert.equal(new Set(frames).size, 64);
const sourceAt = index => `data:image/webp;base64,${frames[index]}`;
const indexAt = ([front, middle, rear]) => 16 * front + 4 * middle + rear;
const press = (layer, shiftKey) => shortcuts.get('keydown')({
  code: `Digit${layer + 1}`,
  shiftKey,
  preventDefault: () => {},
});

function check(angles) {
  const index = indexAt(angles);
  assert.equal(elements.scene.src, sourceAt(index));
  assert.ok(elements.state.textContent.includes(`${index + 1} / 64`));
  assert.ok(elements.area.textContent.includes(`${areas[index]}`));
  controls.forEach((button, i) => assert.equal(button.querySelector('span').textContent, `${90 * angles[i]}°`));
}

for (let state = 0; state < frames.length; state++) {
  elements.reset.click();
  const angles = [Math.floor(state / 16), Math.floor(state / 4) % 4, state % 4];
  angles.forEach((angle, layer) => {
    for (let i = 0; i < angle; i++) controls[layer].click();
  });
  check(angles);

  for (let layer = 0; layer < 3; layer++) {
    for (const direction of [1, -1]) {
      const desired = angles.map((angle, j) => (angle + (j === layer ? direction : 0) + 4) % 4);
      if (direction === 1) controls[layer].click();
      else press(layer, true);
      check(desired);
      if (direction === 1) controls[layer].click(true);
      else press(layer, false);
      check(angles);
    }
  }
  const bytes = Buffer.from(frames[state], 'base64');
  assert.equal(bytes.subarray(0, 4).toString(), 'RIFF');
  assert.equal(bytes.subarray(8, 12).toString(), 'WEBP');
}

const report = { uniqueImages: 64, verifiedForwardAndReverseTransitions: 384, buttonsAndKeyboard: true };
if (process.argv[3]) fs.writeFileSync(process.argv[3], JSON.stringify(report, null, 2) + '\n');
console.log(JSON.stringify(report));
