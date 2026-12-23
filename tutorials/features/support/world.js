import { execFile, execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { After, AfterAll, Before, BeforeAll, World, setDefaultTimeout, setWorldConstructor } from '@cucumber/cucumber';
import { chromium } from 'playwright';

// Każdy krok uruchamia program od początku, razem z uczeniem.
setDefaultTimeout(900_000);

// Strona otwierana z dysku, tak jak po sklonowaniu repozytorium.
export const SITE = new URL('../../../docs/index.html', import.meta.url).href;
export const REPOSITORY = fileURLToPath(new URL('../../../', import.meta.url));
// Katalog domowy z gemem zainstalowanym według instrukcji (npm run test:install).
export const HOME = fileURLToPath(new URL('../../.home', import.meta.url));

// Środowisko z gemami tylko z tego katalogu, żeby instalacja nie skorzystała z gemów komputera.
function cleanGems() {
  const env = { ...process.env, HOME };
  const gems = execFileSync('ruby', ['-e', 'print Gem.user_dir'], { env, encoding: 'utf8' });
  return { HOME, GEM_HOME: gems, GEM_PATH: gems };
}

// Ruby na Windows kończy wiersze znakami CR LF.
const lines = (text) => text.replaceAll('\r\n', '\n');

let browser;

class Reader extends World {
  open(route) {
    return this.page.goto(`${SITE}#/${route}`);
  }

  button(name, scope = this.page) {
    return scope.getByRole('button', { name, exact: true });
  }

  // Kod trafia do pliku przez schowek, jak u użytkownika klikającego „Kopiuj”.
  async copyCode(section) {
    await this.page.evaluate(() => navigator.clipboard.writeText(''));
    await section.locator('.copy').click();
    await section.getByText(/^(Skopiowano|Copied)$/).waitFor();
    return this.page.evaluate(() => navigator.clipboard.readText());
  }

  async shownOutput(section) {
    const output = section.locator('.output');
    return (await output.count()) ? output.textContent() : '';
  }

  run(command, args) {
    const env = { ...process.env, OMP_NUM_THREADS: process.env.OMP_NUM_THREADS ?? '1' };
    if (existsSync(HOME)) Object.assign(env, cleanGems());
    else env.RUBYLIB = join(REPOSITORY, 'lib');
    return new Promise((resolve) => {
      execFile(command, args, { cwd: this.directory, env, maxBuffer: 2 ** 26 }, (error, stdout, stderr) =>
        resolve({ code: error ? (error.code ?? error.signal) : 0, stdout: lines(stdout), stderr: lines(stderr) }),
      );
    });
  }
}

setWorldConstructor(Reader);

BeforeAll(async () => {
  browser = await chromium.launch();
});

AfterAll(() => browser.close());

Before(async function () {
  this.directory = await mkdtemp(join(tmpdir(), 'rbtorchrl-tutorial-'));
  this.context = await browser.newContext({ acceptDownloads: true, locale: 'pl-PL' });
  await this.context.grantPermissions(['clipboard-read', 'clipboard-write']);
  this.page = await this.context.newPage();
  this.problems = [];
  this.page.on('pageerror', (error) => this.problems.push(error.message));
  this.page.on('console', (message) => message.type() === 'error' && this.problems.push(message.text()));
});

After(async function () {
  await this.context.close();
  await rm(this.directory, { recursive: true, force: true });
  if (this.problems.length) throw new Error(`Błędy strony: ${this.problems.join('\n')}`);
});
