# frozen_string_literal: true

# Wypisuje publiczne klasy i metody bez opisu. Kod wyjścia 1 oznacza braki.
#
#   ruby -Ilib tools/doc_coverage.rb
#
# Opisem jest komentarz bezpośrednio nad definicją. Metoda nadpisana korzysta z opisu przodka, a konstruktor bez
# własnego opisu z opisu klasy. Metody wspólnych interfejsów opisuje docs/interfejsy.md.
require 'rbtorchrl_ai'

# Zbiera publiczne moduły gema i sprawdza ich komentarze.
class DocCoverage
  ROOT = File.expand_path('../lib', __dir__)
  INTERFACES = File.expand_path('../docs/interfejsy.md', __dir__)

  def initialize
    @lines = Hash.new { |cache, path| cache[path] = File.readlines(path, encoding: 'UTF-8') }
    rows = File.readlines(INTERFACES, encoding: 'UTF-8').grep(/\A\| `/)
    @common = rows.flat_map { |row| row.split('|')[1].scan(/`(.+?)`/).flatten }.map(&:to_sym)
  end

  # Opisy braków: "plik:linia nazwa".
  def missing
    modules.flat_map { |mod| missing_in(mod) }.uniq.sort
  end

  # Publiczne moduły i klasy gema, także zagnieżdżone.
  def modules(root = RbTorchRLAI, found = [])
    root.constants.sort.map { |name| root.const_get(name) }.grep(Module).each do |mod|
      next if found.include?(mod) || !mod.name.to_s.start_with?('RbTorchRLAI::')

      found << mod
      modules(mod, found)
    end
    found
  end

  private

  def missing_in(mod)
    methods = own(mod).reject { |name| described?(mod, name) }.map { |name| [mod.instance_method(name), "##{name}"] }
    singleton = mod.singleton_methods(false).map { |name| [mod.method(name), ".#{name}"] }
    methods += singleton.select { |method, _| in_gem?(method) && !commented?(method) }
    methods.map { |method, name| "#{place(method)} #{mod.name.delete_prefix('RbTorchRLAI::')}#{name}" }
  end

  def own(mod)
    names = mod.public_instance_methods(false)
    names << :initialize if mod.is_a?(Class) && mod.private_method_defined?(:initialize, false)
    names.select { |name| in_gem?(mod.instance_method(name)) }
  end

  def described?(mod, name)
    return true if @common.include?(name) || (name == :initialize && documented_class?(mod))

    mod.ancestors.select { |ancestor| defines?(ancestor, name) }.any? do |ancestor|
      method = ancestor.instance_method(name)
      in_gem?(method) && commented?(method)
    end
  end

  def defines?(mod, name) = mod.method_defined?(name, false) || mod.private_method_defined?(name, false)

  # Czy nad definicją klasy, w której jest konstruktor, stoi opis?
  def documented_class?(mod)
    path, line = mod.instance_method(:initialize).source_location
    name = mod.name.split('::').last
    index = (0...line).to_a.reverse.find { |row| @lines[path][row].match?(/\A\s*class #{name}\b/) }
    index&.positive? && @lines[path][index - 1].strip.start_with?('#')
  end

  def in_gem?(method) = method.source_location&.first.to_s.start_with?(ROOT)

  def place(method)
    path, line = method.source_location
    "#{path.delete_prefix("#{ROOT}/")}:#{line}"
  end

  def commented?(method)
    path, line = method.source_location
    line > 1 && @lines[path][line - 2].strip.start_with?('#')
  end
end

if $PROGRAM_NAME == __FILE__
  missing = DocCoverage.new.missing
  puts missing
  puts "#{missing.size} undocumented"
  exit missing.empty?
end
