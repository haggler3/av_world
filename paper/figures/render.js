// Print every figure page (paper/figures/src/*.html) to a vector PDF and a PNG preview with headless Chromium.
//   NODE_PATH=$(npm root -g) node paper/figures/render.js [name ...]
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path');
(async () => {
  const here = __dirname, names = process.argv.slice(2);
  let srcs = fs.readdirSync(path.join(here, 'src')).filter(f => f.endsWith('.html')).sort();
  if (names.length) srcs = srcs.filter(s => names.includes(s.slice(0, -5)));
  for (const d of ['pdf', 'png']) fs.mkdirSync(path.join(here, d), { recursive: true });
  const b = await chromium.launch();
  for (const s of srcs) {
    const name = s.slice(0, -5);
    const pg = await b.newPage({ deviceScaleFactor: 2 });
    await pg.goto('file://' + path.join(here, 'src', s));
    await pg.evaluate(() => document.fonts.ready);
    const [w, h] = await pg.evaluate(() => { const v = document.querySelector('svg'); return [+v.getAttribute('width'), +v.getAttribute('height')]; });
    await pg.setViewportSize({ width: Math.ceil(w), height: Math.ceil(h) });
    await pg.pdf({ path: path.join(here, 'pdf', name + '.pdf'), width: (w / 96).toFixed(4) + 'in', height: (h / 96).toFixed(4) + 'in', printBackground: true, pageRanges: '1' });
    await pg.screenshot({ path: path.join(here, 'png', name + '.png'), fullPage: true });
    await pg.close();
    console.log('rendered', name);
  }
  await b.close();
})();
