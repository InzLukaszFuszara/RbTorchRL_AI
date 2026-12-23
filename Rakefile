# frozen_string_literal: true

require 'bundler/gem_tasks'
require 'minitest/test_task'
require 'rubocop/rake_task'

Minitest::TestTask.create(:test) do |task|
  task.test_globs = ['test/*_test.rb']
end

# Osobny proces, bo zastępcze urządzenie zmienia klasy RbTorchAI.
Minitest::TestTask.create(:test_device) do |task|
  task.test_globs = ['test/device/*_test.rb']
end

RuboCop::RakeTask.new

task default: %i[test test_device rubocop]
