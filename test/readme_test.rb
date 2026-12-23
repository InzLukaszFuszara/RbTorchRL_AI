# frozen_string_literal: true

require_relative 'test_helper'

# Uruchamia przykłady kodu z README.
class ReadmeTest < TorchTest
  README = File.read(File.join(__dir__, '..', 'README.md'), encoding: 'UTF-8')

  def test_examples_run
    examples = README.scan(/^```ruby\n(.*?)^```/m).flatten
    refute_empty examples
    scope = Module.new
    output, = capture_io do
      examples.each { |code| scope.module_eval(code, 'README.md') }
    end
    assert_equal "[4, 50]\n[4, 50, 1]\n2048\ntrue\n[2, 50]\n[2, 50]\n8\n[4, 50, 3]\n[2, 5, 1]\ntrue\n[22]\n4\n" \
                 "[2, 5, 1]\n",
                 output
  end

  def test_every_link_to_a_file_exists
    %w[README.md ROADMAP.md].each do |name|
      links = File.read(File.join(__dir__, '..', name), encoding: 'UTF-8').scan(/\]\(([^)#:]+)\)/).flatten
      links.each { |link| assert_path_exists File.join(__dir__, '..', link) }
    end
  end
end
