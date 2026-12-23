# frozen_string_literal: true

require 'etc'
require 'open3'
require 'tmpdir'
require 'yaml'

# Sprawdza zainstalowany gem na bieżącej wersji Ruby: uruchamia 35 tutoriali ze strony, tutoriale z docs i krótkie
# wersje przykładów z włączonymi ostrzeżeniami, bez katalogu lib z repozytorium i bez Bundlera.
#   ruby tools/check_installed.rb [fragment nazwy]
class InstalledGemCheck
  ROOT = File.expand_path('..', __dir__)
  MARKER = '=====next step====='
  # Argumenty przykładów, które kończą się szybko, a wykonują choć jeden krok uczenia.
  EXAMPLES = {
    'c51_cartpole' => [1500], 'crossq_pendulum' => [1500], 'dqn_cartpole' => [1500], 'dqn_pixels_catch' => [1500],
    'dreamer_pendulum' => [800], 'dreamer_pixels_catch' => [400], 'mappo_spread' => [1500],
    'offline_iql_pendulum' => [50, 'dane'], 'planning_pendulum' => [1100], 'ppo_cartpole' => [1500],
    'ppo_trainer_cartpole' => [1500, 'kopia'], 'recurrent_ppo_cartpole' => [1500], 'sac_pendulum' => [1500],
    'td_mpc2_pendulum' => [900]
  }.freeze
  # Ten przykład wymaga pakietu Gymnasium w Pythonie.
  SKIPPED = %w[parallel_ppo_gymnasium].freeze
  Program = Struct.new(:name, :code, :arguments, :expected)

  def initialize(filter = nil)
    @programs = (site_tutorials + docs_tutorials + examples).select { |program| program.name.include?(filter.to_s) }
  end

  # Zwraca liczbę programów, które nie przeszły.
  def run
    queue = Queue.new(@programs).close
    failures = Queue.new
    Array.new(Etc.nprocessors) { Thread.new { work(queue, failures) } }.each(&:join)
    puts "Ruby #{RUBY_VERSION}, rbtorchrl_ai #{gem_version}: #{@programs.size} programs, #{failures.size} failed"
    failures.size
  end

  private

  def work(queue, failures)
    while (program = queue.pop)
      started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      problem = problem_with(program)
      failures << program if problem
      seconds = (Process.clock_gettime(Process::CLOCK_MONOTONIC) - started).round
      puts "#{problem ? 'FAIL' : 'ok'} #{program.name} (#{seconds} s)#{"\n#{problem}" if problem}"
    end
  end

  def problem_with(program)
    output, errors, status = execute(program)
    return "#{status}\n#{errors}" unless status.success?

    # Ostrzeżenia z innych gemów, np. rbtorch_ai i csv, nie zależą od tego.
    warnings = errors.lines.grep_v(%r{/gems/(?!rbtorchrl_ai-)[^/]+/(?!gems/).*: warning: })
    return warnings.join if warnings.any?

    actual = output.split("#{MARKER}\n", -1).map { |text| mask(text) }
    return if program.expected.nil? || actual == program.expected.map { |text| mask(text) }

    "Expected:\n#{program.expected.join("\n")}\nActual:\n#{output}"
  end

  def execute(program)
    Dir.mktmpdir do |directory|
      File.write(File.join(directory, 'program.rb'), program.code)
      environment = { 'RUBYLIB' => nil, 'RUBYOPT' => nil, 'OMP_NUM_THREADS' => '1' }
      Open3.capture3(environment, 'ruby', '-w', 'program.rb', *program.arguments.map(&:to_s), chdir: directory)
    end
  end

  # Liczba po znaku ≈ zależy od procesora, tak jak w tutorials/scripts/compare.mjs.
  def mask(text) = text.rstrip.gsub(/≈ -?\d+(\.\d+)?/, '≈')

  def site_tutorials
    Dir[File.join(ROOT, 'tutorials/content/[0-9]*.yml')].map do |path|
      document = YAML.safe_load_file(path)
      parts = [*document['steps'], document['exercise']].compact
      code = parts.map { |part| part['code'] }.join("\nputs '#{MARKER}'\n")
      Program.new("tutorials/#{File.basename(path, '.yml')}", code, [], parts.map { |part| part['output'].to_s })
    end
  end

  def docs_tutorials
    Dir[File.join(ROOT, 'docs/tutorial-*.md')].map do |path|
      code = File.read(path, encoding: 'UTF-8').scan(/^```ruby\n(.*?)^```/m).join("\n")
      expected = code.lines.grep(/^p /).map { |line| "#{line.split(' # ').last.strip}\n" }.join
      Program.new("docs/#{File.basename(path, '.md')}", code, [], [expected])
    end
  end

  def examples
    names = Dir[File.join(ROOT, 'examples/*.rb')].map { |path| File.basename(path, '.rb') } - SKIPPED
    names.map do |name|
      Program.new("examples/#{name}", File.read(File.join(ROOT, 'examples', "#{name}.rb"), encoding: 'UTF-8'),
                  EXAMPLES.fetch(name))
    end
  end

  def gem_version = Gem::Specification.find_by_name('rbtorchrl_ai').version
end

exit(InstalledGemCheck.new(ARGV.first).run.zero? ? 0 : 1) if $PROGRAM_NAME == __FILE__
