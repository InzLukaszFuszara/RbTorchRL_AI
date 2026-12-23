# frozen_string_literal: true

require_relative 'test_helper'
require_relative '../tools/doc_coverage'

# Dokumentacja zgodna z kodem.
class DocumentationTest < TorchTest
  RL = RbTorchRLAI
  DOCS = File.join(__dir__, '..', 'docs')
  API = JSON.parse(File.read(File.join(__dir__, 'fixtures', 'torchrl_api.json')))
  # Moduły, w których klasa o tej samej nazwie jest odpowiednikiem.
  SPACES = [RL::Data, RL::Envs, RL::Modules, Distributions, RL::Objectives, RL::Collectors, RL::Trainers,
            RL::Record].freeze

  def test_every_public_method_is_described
    assert_empty DocCoverage.new.missing
  end

  def test_every_torchrl_name_is_listed_once
    sections = File.read(File.join(DOCS, 'zgodnosc.md'), encoding: 'UTF-8').split(/^## /).drop(1)
    assert_equal(API['names'].keys, sections.map { |section| section.lines.first.strip })
    sections.each do |section|
      name = section.lines.first.strip
      same = names(section[/^Te same nazwy: .*$/].to_s)
      other = section.lines.grep(/\A\| `/).flat_map { |row| names(row.split('|')[1]) }
      assert_equal API['names'][name].sort, (same + other).sort, name
      same.each { |item| assert SPACES.any? { |space| found?(space, item) }, item }
    end
  end

  def test_every_ruby_counterpart_exists
    rows = File.readlines(File.join(DOCS, 'zgodnosc.md'), encoding: 'UTF-8').grep(/\A\| `/)
    counterparts = rows.flat_map { |row| names(row.split('|')[2]) }.uniq
    refute_empty counterparts
    counterparts.each do |text|
      path, kind, method = text.partition(/[#.]/)
      owner = RL.const_get(path)
      assert owner.method_defined?(method), text if kind == '#'
      assert_respond_to owner, method if kind == '.'
    end
  end

  private

  def names(text) = text.scan(/`(.+?)`/).flatten
  def found?(space, name) = name.match?(/\A[A-Z]/) ? space.const_defined?(name, false) : space.respond_to?(name)
end
