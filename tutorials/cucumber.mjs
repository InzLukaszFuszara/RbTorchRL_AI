const common = { import: ['features/support/*.js'], paths: ['features/**/*.feature'] };

export default { ...common, tags: 'not @install', parallel: 4 };
export const install = { ...common, tags: '@install' };
