import install from '../content/install.yml';

const files = import.meta.glob('../content/[0-9]*.yml', { eager: true, import: 'default' });

export const LEVELS = ['basic', 'intermediate', 'expert'];

export const tutorials = Object.keys(files)
  .sort()
  .map((path, index) => ({ ...files[path], number: index + 1, file: `${files[path].id.replaceAll('-', '_')}.rb` }));

export const byLevel = (level) => tutorials.filter((tutorial) => tutorial.level === level);

const fill = (text) =>
  text?.replaceAll('{{gem}}', __GEM_VERSION__).replaceAll('{{libtorch}}', __LIBTORCH_VERSION__);

export const installSteps = install.steps.map((step) => ({ ...step, code: fill(step.code) }));
export const installIntro = install.intro;

// Kod kroków w jednym pliku, tak jak dopisuje go użytkownik.
export const program = (tutorial) => tutorial.steps.map((step) => step.code).join('\n');
