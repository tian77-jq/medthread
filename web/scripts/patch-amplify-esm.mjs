// The project uses "type": "module" in package.json, so Next's standalone
// server.js is emitted as ESM. The Amplify Gen 3 Next.js adapter currently
// hardcodes moduleSystem: "cjs" in proxy-entrypoint.mjs. Patch the generated
// bundle so the runtime loads server.js with dynamic import().
import { readFileSync, writeFileSync } from 'node:fs';

const target = '.amplify/compute/default/proxy-entrypoint.mjs';
const src = readFileSync(target, 'utf8');
if (src.includes('moduleSystem: "cjs"')) {
  writeFileSync(target, src.replace('moduleSystem: "cjs"', 'moduleSystem: "esm"'));
  console.log('Patched proxy-entrypoint.mjs: moduleSystem = esm');
} else {
  console.log('proxy-entrypoint.mjs already uses esm');
}
