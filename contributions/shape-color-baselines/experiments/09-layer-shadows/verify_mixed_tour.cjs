const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const page = fs.readFileSync(process.argv[2], 'utf8');
const embedded = page.split('<script type="application/json" id="tour-data">')[1].split('</script>')[0];
const script = page.split('<script>')[1].split('</script>')[0];
const data = JSON.parse(embedded);
assert.equal(data.poses.length, 64);
assert.equal(new Set(data.poses.map(entry => entry.shadow_hash)).size, 64);
assert.equal(data.first_last_identical, true);
for (const pose of data.poses) {
  for (const image of [pose.scene, pose.shadow]) {
    const pixels = Buffer.from(image.split(',')[1], 'base64');
    assert.equal(pixels.toString('ascii', 0, 4), 'RIFF');
    assert.equal(pixels.toString('ascii', 8, 12), 'WEBP');
  }
}

function element() {
  return {
    children: [], attributes: {}, handlers: {},
    append(item) { this.children.push(item); },
    setAttribute(name, value) { this.attributes[name] = value; },
    removeAttribute(name) { delete this.attributes[name]; },
    addEventListener(name, callback) { this.handlers[name] = callback; },
  };
}

const nodes = new Map();
const events = {};
let timer;
const fakeDocument = {
  getElementById(id) {
    if (!nodes.has(id)) nodes.set(id, element());
    return nodes.get(id);
  },
  createElement: element,
  addEventListener(name, callback) { events[name] = callback; },
};
fakeDocument.getElementById('tour-data').textContent = embedded;
vm.runInNewContext(script, {
  document: fakeDocument,
  setInterval(callback) { timer = callback; return 1; },
  clearInterval() { timer = undefined; },
});

function check(state) {
  assert.equal(nodes.get('scene').src, data.poses[state].scene);
  const highlighted = nodes.get('tiles').children.filter(tile => tile.attributes['aria-current']);
  assert.equal(highlighted.length, 1);
  assert.equal(highlighted[0], nodes.get('tiles').children[state]);
}

check(0);
for (let i = 1; i <= 64; i++) {
  nodes.get('next').handlers.click();
  check(i % 64);
}
for (let i = 63; i >= 0; i--) {
  nodes.get('prev').handlers.click();
  check(i);
}
nodes.get('tiles').children[35].handlers.click();
check(35);
events.keydown({key: 'ArrowRight', preventDefault() {}});
check(36);
nodes.get('play').handlers.click();
assert.equal(nodes.get('play').attributes['aria-pressed'], 'true');
timer();
check(37);
nodes.get('play').handlers.click();
assert.equal(timer, undefined);
assert.equal(nodes.get('play').attributes['aria-pressed'], 'false');
console.log(JSON.stringify({poses: 64, webpImagesVerified: 128, transitions: 128, directSelection: true,
  keyboard: true, autoplay: true, browserRun: false}));
