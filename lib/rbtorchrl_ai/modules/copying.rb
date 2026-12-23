# frozen_string_literal: true

module RbTorchRLAI
  module Modules # :nodoc:
    # Zapamiętuje argumenty konstruktora, dzięki czemu podklasę Ruby klasy Nn::Module można skopiować.
    #
    # Dołącz go przez extend do własnej sieci, z której korzysta funkcja straty z siecią docelową.
    # Moduły wśród argumentów są kopiowane.
    module Rebuildable
      # Tworzy moduł i zapamiętuje argumenty.
      def new(*args, **options, &block)
        super.tap { |network| network.instance_variable_set(:@build_arguments, [args, options, block]) }
      end
    end

    module_function

    # Niezależna kopia modułu o tych samych wagach.
    def deep_copy(network)
      return network.deep_copy if network.respond_to?(:deep_copy)

      arguments = network.instance_variable_get(:@build_arguments)
      return network.clone unless arguments

      copy = copy_state(network, rebuild(network.class, *arguments))
      device = device_of(network)
      copy.to(device) unless device == device_of(copy)
      copy
    rescue RuntimeError => e
      raise ArgumentError, "Cannot copy #{network.class}: extend it with RbTorchRLAI::Modules::Rebuildable " \
                           "or define deep_copy (#{e.message.lines.first&.strip})"
    end

    # Kopiuje parametry i bufory z source do target.
    def copy_state(source, target)
      T::NoGradGuard.new do
        %i[named_parameters named_buffers].each do |list|
          values = source.public_send(list)
          target.public_send(list).each { |name, tensor| tensor.copy_(values.fetch(name)) }
        end
      end
      target
    end

    # Urządzenie parametrów sieci albo modułu TensorDict, 'cpu' bez parametrów.
    def device_of(network) = network.parameters.first&.device || 'cpu'

    # Przenosi podane sieci na urządzenie; nil nic nie zmienia. Sieci mogą być w tablicy.
    def place(device, *networks)
      networks.flatten.each { |network| network.to(device.to_s) } if device
    end

    # Wywołuje politykę na jej urządzeniu, a wynik zwraca na urządzeniu danych. device: nil nic nie przenosi.
    def call_on(device, policy, dict)
      return policy.call(dict) if device.nil? || device == dict.device

      policy.call(dict.to(device: device)).to(device: dict.device)
    end

    # Losuje wagi od nowa we wszystkich warstwach, które to obsługują.
    def reset_parameters(network)
      network.modules.each { |layer| layer.reset_parameters if layer.respond_to?(:reset_parameters) }
      network
    end

    # Wyłącza śledzenie gradientu podanych parametrów na czas bloku.
    def hold_out(parameters)
      tracked = parameters.select(&:requires_grad)
      tracked.each { |parameter| parameter.set_requires_grad(false) }
      yield
    ensure
      tracked&.each { |parameter| parameter.set_requires_grad(true) }
    end

    def rebuild(type, args, options, block)
      copy = ->(value) { value.is_a?(T::Nn::Module) ? deep_copy(value) : value }
      type.new(*args.map(&copy), **options.transform_values(&copy), &block)
    end
    private_class_method :rebuild
  end
end
