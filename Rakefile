# frozen_string_literal: true

require 'bundler/gem_tasks'
require 'minitest/test_task'
require 'rdoc/task'
require 'rubocop/rake_task'

Minitest::TestTask.create(:test) do |task|
  task.test_globs = ['test/*_test.rb']
end

# Osobny proces, bo zastępcze urządzenie zmienia klasy RbTorchAI.
Minitest::TestTask.create(:test_device) do |task|
  task.test_globs = ['test/device/*_test.rb']
end

RuboCop::RakeTask.new

RDoc::Task.new do |task|
  task.main = 'README.md'
  task.title = 'RbTorchRL_AI'
  task.rdoc_dir = 'doc'
  task.rdoc_files.include('README.md', 'CHANGELOG.md', 'docs/*.md', 'lib/**/*.rb')
end

task default: %i[test test_device rubocop]
