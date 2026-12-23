// Uruchamia kod tutoriali i porównuje wyniki z polami `output` w content/*.yml.
//   npm run outputs                     porównaj wszystkie
//   npm run outputs -- --write 03 14    zapisz wyniki wybranych (początek nazwy pliku)
import { execFile } from 'node:child_process';
import { mkdtemp, readFile, readdir, rm, writeFile } from 'node:fs/promises';
import { availableParallelism, tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { isMap, parseDocument } from 'yaml';
import { sameOutput } from './compare.mjs';

const content = new URL('../content/', import.meta.url);
const LIBRARY = fileURLToPath(new URL('../../lib', import.meta.url));
const MARKER = '=====next step=====';
const args = process.argv.slice(2);
const write = args.includes('--write');
const selected = args.filter((arg) => arg !== '--write');

async function outputs(codes) {
  const directory = await mkdtemp(join(tmpdir(), 'tutorial-'));
  try {
    await writeFile(join(directory, 'tutorial.rb'), codes.join(`\nputs '${MARKER}'\n`));
    // Programy działają równolegle, więc każdy dostaje jeden wątek obliczeń.
    const env = { ...process.env, RUBYLIB: LIBRARY, OMP_NUM_THREADS: process.env.OMP_NUM_THREADS ?? '1' };
    const { stdout, stderr } = await promisify(execFile)('ruby', ['tutorial.rb'], { cwd: directory, env });
    if (stderr) throw new Error(stderr);
    return stdout.split(`${MARKER}\n`);
  } finally {
    await rm(directory, { recursive: true });
  }
}

async function check(name) {
  const path = new URL(name, content);
  const document = parseDocument(await readFile(path, 'utf8'));
  const parts = [...document.get('steps').items, document.get('exercise')].filter(isMap);
  const results = await outputs(parts.map((part) => part.get('code')));
  const changed = parts.filter((part, index) => !sameOutput(results[index], part.get('output') ?? ''));
  if (write && changed.length) {
    parts.forEach((part, index) => (results[index] ? part.set('output', results[index]) : part.delete('output')));
    await writeFile(path, document.toString({ lineWidth: 0 }));
  }
  return changed.map((part) => part.getIn(['title', 'pl']) ?? 'ćwiczenie');
}

const names = (await readdir(content))
  .filter((name) => /^\d/.test(name) && (!selected.length || selected.some((prefix) => name.startsWith(prefix))))
  .sort();

async function worker() {
  for (let name = names.shift(); name; name = names.shift()) {
    try {
      const changed = await check(name);
      if (changed.length && !write) process.exitCode = 1;
      console.log(`${name}: ${changed.length ? `${write ? 'zapisano' : 'różnice'}: ${changed.join(', ')}` : 'zgodne'}`);
    } catch (error) {
      process.exitCode = 1;
      console.error(`${name}: ${error.message}`);
    }
  }
}

await Promise.all(Array.from({ length: availableParallelism() }, worker));
