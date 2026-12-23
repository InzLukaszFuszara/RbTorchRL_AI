# frozen_string_literal: true

require_relative 'lib/rbtorchrl_ai/version'

Gem::Specification.new do |spec|
  spec.name = 'rbtorchrl_ai'
  spec.version = RbTorchRLAI::VERSION
  spec.authors = ['Łukasz Fuszara']
  spec.summary = 'Uczenie ze wzmocnieniem w Ruby: port biblioteki TorchRL na gemie rbtorch_ai.'
  spec.description = 'TensorDict, środowiska z transformacjami, bufory powtórek, polityki, 38 funkcji straty ' \
                     '(m.in. DQN, SAC, PPO, IQL, QMIX, Dreamer V3, TD-MPC2), planery i gotowe trenery. ' \
                     'Wyniki są porównane z oryginalną biblioteką TorchRL.'
  spec.homepage = 'https://github.com/InzLukaszFuszara/RbTorchRL_AI'
  spec.license = 'GPL-3.0-only'
  spec.required_ruby_version = '>= 3.1'
  spec.metadata = {
    'source_code_uri' => spec.homepage,
    'changelog_uri' => "#{spec.homepage}/blob/main/CHANGELOG.md",
    'rubygems_mfa_required' => 'true'
  }

  spec.files = Dir['lib/**/*.{rb,py}', 'examples/*.rb', 'LICENSES/*', '*.md', 'docs/*.md', base: __dir__]
  spec.require_paths = ['lib']

  spec.add_dependency 'csv', '~> 3.2'
  spec.add_dependency 'rbtorch_ai', '~> 2.11'
end
