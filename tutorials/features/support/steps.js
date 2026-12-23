import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { appendFile, mkdir, readFile, rm } from 'node:fs/promises';
import { join } from 'node:path';
import { Given, Then, When } from '@cucumber/cucumber';
import { sameOutput } from '../../scripts/compare.mjs';
import { HOME, REPOSITORY } from './world.js';

const LANGUAGES = { 'po polsku': 'pl', 'in Polish': 'pl', 'po angielsku': 'en', 'in English': 'en' };

// Ten sam krok po polsku i po angielsku.
const step = (define, polish, english, ...definition) => {
  define(polish, ...definition);
  define(english, ...definition);
};

async function openSite(language) {
  await this.open(LANGUAGES[language]);
  await this.page.locator('h1').waitFor();
}
Given(/^że otwieram stronę z tutorialami (po \w+)$/, openSite);
Given(/^I open the tutorial site (in \w+)$/, openSite);

async function chooseTutorial(title) {
  await this.page.locator('a.list-group-item').filter({ has: this.page.getByText(title, { exact: true }) }).click();
  await this.page.getByRole('heading', { level: 1, name: title, exact: true }).waitFor();
}
step(When, 'wybieram z listy tutorial {string}', 'I choose the tutorial {string} from the list', chooseTutorial);

// Plik rośnie o kod kolejnego kroku, a wynik kroku to to, co przybyło na wyjściu programu.
async function addAndRun(world, section) {
  await appendFile(join(world.directory, world.file), `${await world.copyCode(section)}\n`);
  const { code, stdout, stderr } = await world.run('ruby', [world.file]);
  assert.equal(code, 0, `ruby ${world.file}: ${code}\n${stderr}`);
  assert.equal(stderr, '', 'program nie powinien wypisywać ostrzeżeń');
  // Wcześniejsze kroki wypisują to samo co poprzednio; liczby po znaku ≈, np. czas, mogą się różnić.
  const lines = stdout.split('\n');
  const earlier = world.output.split('\n').length - 1;
  const repeated = lines.slice(0, earlier).join('\n');
  assert.ok(sameOutput(repeated, world.output), `wcześniejsze kroki dały inny wynik:\n${stdout}\nzamiast:\n${world.output}`);
  world.lastOutput = lines.slice(earlier).join('\n');
  world.output = stdout;
  const shown = await world.shownOutput(section);
  assert.ok(sameOutput(world.lastOutput, shown), `wynik inny niż na stronie:\n${world.lastOutput}\nzamiast:\n${shown}`);
}

async function followSteps() {
  const commands = await this.page.locator('article > p code').allTextContents();
  this.file = commands.find((text) => text.endsWith('.rb'));
  assert.ok(commands.includes(`ruby ${this.file}`));
  this.output = '';
  const sections = await this.page.locator('.step').all();
  assert.ok(sections.length >= 3, 'tutorial ma mniej niż trzy kroki');
  for (const section of sections) await addAndRun(this, section);
}
step(
  When,
  'dopisuję kod każdego kroku do pliku i uruchamiam go, za każdym razem dostając wynik ze strony',
  'I add the code of each step to a file and run it, getting the output shown on the page every time',
  followSteps,
);

async function addSolution() {
  const exercise = this.page.locator('.exercise');
  await exercise.getByRole('button', { name: /^(Pokaż rozwiązanie|Show the solution)$/ }).click();
  await exercise.locator('.accordion-collapse.show').waitFor();
  await addAndRun(this, exercise);
}
step(When, 'dopisuję rozwiązanie ćwiczenia', 'I add the solution of the exercise', addSolution);

function solutionPrints(expected) {
  assert.equal(this.lastOutput.trim().split(/\s*\n\s*/).join(' '), expected);
}
step(Then, 'program wypisuje na końcu {string}', 'the program finally prints {string}', solutionPrints);

async function countTutorials(count, level) {
  const section = this.page.locator('section').filter({ has: this.page.getByRole('heading', { name: level, exact: true }) });
  assert.equal(await section.locator('a.list-group-item').count(), count);
}
step(
  Then,
  'widzę {int} tutoriali na poziomie {string}',
  'I see {int} tutorials at the {string} level',
  countTutorials,
);

step(When, 'przełączam język na {string}', 'I switch the language to {string}', async function (code) {
  await this.page.getByRole('link', { name: code, exact: true }).click();
});

step(Then, 'widzę nagłówek {string}', 'I see the heading {string}', async function (title) {
  await this.page.getByRole('heading', { level: 1, name: title, exact: true }).waitFor();
});

step(When, 'przechodzę do strony {string}', 'I go to the {string} page', async function (name) {
  await this.page.getByRole('link', { name, exact: true }).click();
  await this.page.getByRole('heading', { level: 1, name, exact: true }).waitFor();
});

step(When, 'klikam przycisk {string}', 'I click the {string} button', async function (name) {
  await this.button(name).click();
});

step(When, 'otwieram stronę ponownie', 'I open the site again', async function () {
  await this.page.goto('about:blank');
  await this.open('');
  await this.page.locator('h1').waitFor();
});

step(Then, 'postęp poziomu {string} to {string}', 'the progress of the {string} level is {string}', async function (level, progress) {
  const section = this.page.locator('section').filter({ has: this.page.getByRole('heading', { name: level, exact: true }) });
  await section.getByText(progress).waitFor();
});

step(
  Then,
  'pobrany plik zawiera kod wszystkich kroków',
  'the downloaded file contains the code of all steps',
  async function () {
    const [download] = await Promise.all([
      this.page.waitForEvent('download'),
      this.page.getByRole('link', { name: /^(Pobierz cały plik|Download the whole file)$/ }).click(),
    ]);
    const saved = join(this.directory, 'downloaded.rb');
    await download.saveAs(saved);
    const parts = [];
    for (const section of await this.page.locator('.step').all()) parts.push(await this.copyCode(section));
    // Schowek Windows zamienia końce wierszy na CRLF.
    assert.equal(await readFile(saved, 'utf8'), parts.join('\n').replaceAll('\r\n', '\n'));
    assert.match(download.suggestedFilename(), /^[a-z_]+\.rb$/);
  },
);

step(Then, 'każdy tutorial da się przeczytać na telefonie', 'every tutorial is readable on a phone', async function () {
  await this.page.setViewportSize({ width: 375, height: 700 });
  const links = await this.page.locator('a.list-group-item').evaluateAll((items) => items.map((item) => item.href));
  for (const link of links) {
    await this.page.goto(link);
    await this.page.locator('.step').first().waitFor();
    const overflow = await this.page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    assert.ok(overflow <= 0, `${link} wystaje poza ekran o ${overflow} px`);
  }
});

// Zamiast wydanego gema instalujemy zbudowany z bieżącej wersji repozytorium. Zależności pochodzą z rubygems.org.
function useSources(command) {
  return command.replace(/^(gem install .+) rbtorchrl_ai$/m, 'gem build rbtorchrl_ai.gemspec\n$1 rbtorchrl_ai-*.gem');
}

// Instalacja w pustym katalogu domowym.
step(
  When,
  'wykonuję polecenia ze strony instalacji w pustym katalogu domowym',
  'I run the commands from the installation page in an empty home directory',
  { timeout: 5_400_000 },
  async function () {
    await rm(HOME, { recursive: true, force: true });
    const sources = join(HOME, 'RbTorchRL_AI');
    await mkdir(sources, { recursive: true });
    const files = execFileSync('git', ['ls-files', '-z'], { cwd: REPOSITORY });
    execFileSync('tar', ['--null', '-T', '-', '-cf', join(HOME, 'sources.tar')], { cwd: REPOSITORY, input: files });
    execFileSync('tar', ['-xf', join(HOME, 'sources.tar'), '-C', sources]);

    const sections = await this.page.locator('.step').all();
    const commands = [];
    for (const section of sections) commands.push(await this.copyCode(section));
    const script = useSources(commands.join('\n'));
    assert.match(script, / rbtorchrl_ai-\*\.gem$/m);
    this.directory = sources;
    const { code, stdout, stderr } = await this.run('bash', ['-ec', script]);
    assert.equal(code, 0, `${stdout}\n${stderr}`);
    this.output = stdout;
    this.expected = await this.shownOutput(sections.at(-1));
  },
);

step(Then, 'ostatnie polecenie wypisuje wynik ze strony', 'the last command prints the output shown on the page', function () {
  assert.equal(this.output.trimEnd().split('\n').at(-1), this.expected);
});
