# frozen_string_literal: true

# Zastępuje kartę graficzną urządzeniem "meta", które ma kształty i typy, ale nie ma wartości.
#
# Działanie na tensorach z różnych urządzeń zgłasza błąd, więc testy znajdują tensory pozostawione na procesorze.
# Odczytane wartości są zerami, a wartości logiczne prawdą. Warstwy C++ nie działają na "meta", dlatego kształt ich
# wyniku liczy procesor, ale tylko wtedy, gdy ich wagi zostały przeniesione.
module FakeDevice
  NAME = 'meta'
  MOVED = {} # rubocop:disable Style/MutableConstant -- wagi przeniesione na "meta", według adresu danych

  module_function

  def fake?(value) = value.is_a?(T::Tensor) && value.device == NAME

  def check(*tensors)
    devices = tensors.grep(T::Tensor).map(&:device).uniq
    raise "Tensors are on different devices: #{devices.inspect}" if devices.size > 1
  end

  # Odpowiednik parametru po przeniesieniu modułu.
  def moved(tensor) = MOVED.fetch(tensor.data_ptr.to_s, [tensor]).first

  def move_module(network)
    (network.original_parameters + network.original_buffers).each do |tensor|
      copy = T.zeros(tensor.sizes, dtype: tensor.dtype, device: NAME).set_requires_grad(tensor.requires_grad)
      # Zapamiętany oryginał nie zwolni adresu dla innego tensora.
      MOVED[tensor.data_ptr.to_s] ||= [copy, tensor]
    end
    replace(network, {}.compare_by_identity)
  end

  # Podmienia zarejestrowane tensory zapamiętane w obiektach Ruby. Pozostałe zostają na procesorze.
  def replace(object, seen)
    return moved(object) if object.is_a?(T::Tensor)
    return object if seen.key?(object)

    seen[object] = true
    replace_in_module(object, seen) if object.is_a?(T::Nn::Module)
    replace_in_collection(object, seen) if [Array, Hash].include?(object.class) && !object.frozen?
    object
  end

  def replace_in_collection(items, seen)
    return items.map! { |item| replace(item, seen) } if items.is_a?(Array)

    items.transform_values! { |item| replace(item, seen) }
  end

  def replace_in_module(network, seen)
    network.instance_variables.each do |name|
      network.instance_variable_set(name, replace(network.instance_variable_get(name), seen))
    end
    network.children.each { |child| replace(child, seen) }
  end

  def meta_like(value, source)
    return value.map { |item| meta_like(item, source) } if value.is_a?(Array)
    return value unless value.is_a?(T::Tensor)

    result = T.zeros(value.sizes, dtype: value.dtype, device: NAME)
    value.is_floating_point ? source.inject(result) { |sum, tensor| sum + (tensor.sum * 0) } : result
  end

  # Zmiany w Nn::Module: przenoszenie i lista parametrów.
  module Movable
    def self.prepended(base)
      base.class_eval do
        define_method(:original_parameters) { method(:parameters).super_method.call.to_a }
        define_method(:original_buffers) { named_buffers_without_fake.map(&:last) }
      end
    end

    def to(*arguments, **options)
      return super unless arguments.first == NAME

      FakeDevice.move_module(self)
      nil
    end

    def named_buffers_without_fake = method(:named_buffers).super_method.call.to_a
    def parameters(...) = super.to_a.map { |tensor| FakeDevice.moved(tensor) }
    def named_parameters(...) = super.to_a.to_h.transform_values { |tensor| FakeDevice.moved(tensor) }
    def named_buffers(...) = super.to_a.to_h.transform_values { |tensor| FakeDevice.moved(tensor) }
  end

  # Warstwy C++.
  module Layer
    def forward(*inputs, **options)
      tensors = inputs.flatten.grep(T::Tensor)
      return super if tensors.none? { |tensor| FakeDevice.fake?(tensor) }

      FakeDevice.check(*tensors, *parameters)
      result = T::NoGradGuard.new { super(*FakeDevice.zeros(inputs), **options) }
      FakeDevice.meta_like(result, tensors.select(&:is_floating_point) + parameters)
    end
  end

  # Odczyt wartości z tensora bez wartości.
  module Values
    def item = FakeDevice.fake?(self) ? (dtype == :bool || cpu.item) : super
    def cpu = FakeDevice.fake?(self) ? T.zeros(sizes, dtype: dtype) : super

    def to(*arguments, **options)
      return super unless FakeDevice.fake?(self) && options[:device].to_s == 'cpu'

      arguments.empty? ? cpu : cpu.to(*arguments)
    end

    # Wszystkie pozycje, tak jakby żadna wartość nie była zerem.
    def nonzero
      return super unless FakeDevice.fake?(self)

      T.zeros([numel, dim], dtype: :int64, device: NAME)
    end

    def copy_(source, ...) = FakeDevice.fake?(source) && !FakeDevice.fake?(self) ? self : super

    # Gradient wszystkich przeniesionych wag jest zerem.
    def backward(...)
      return super unless FakeDevice.fake?(self)

      MOVED.each_value { |copy, _| copy.sum.real_backward if copy.requires_grad }
      nil
    end
  end

  # Funkcje, które na "meta" nie sprawdzają urządzeń albo nie działają.
  module Functions
    def stack(tensors, ...)
      FakeDevice.check(*tensors)
      super
    end

    def cat(tensors, ...)
      FakeDevice.check(*tensors)
      super
    end

    def multinomial(weights, count, *)
      FakeDevice.fake?(weights) ? T.zeros([weights.size(0), count], dtype: :int64, device: NAME) : super
    end

    def equal(first, second) = FakeDevice.fake?(first) || super
  end

  # Norma gradientów odczytuje wartości w C++.
  module Clipping
    def clip_grad_norm_(parameters, ...)
      return super if parameters.none? { |tensor| FakeDevice.fake?(tensor) }

      FakeDevice.check(*parameters)
    end
  end

  # Część działań nie ma w LibTorch wersji "meta". Kształt ich wyniku liczy wtedy procesor.
  def fallback(names)
    Module.new do
      names.each do |name|
        define_method(name) do |*arguments, **options, &block|
          super(*arguments, **options, &block)
        rescue RuntimeError, ArgumentError => e
          raise unless e.message.include?('Meta tensors') || e.message.include?('meta tensors')

          FakeDevice.on_cpu(name, self, arguments, options)
        end
      end
    end
  end

  def on_cpu(name, receiver, arguments, options)
    tensors = [receiver, *arguments, *options.values].flatten.grep(T::Tensor)
    check(*tensors.select { |tensor| tensor.dim.positive? })
    return receiver if name.end_with?('_')

    receiver, arguments = [receiver, arguments].map { |value| zeros(value) }
    options = options.transform_values { |item| zeros(item) }
    result = T::NoGradGuard.new { receiver.public_send(name, *arguments, **options) }
    meta_like(result, tensors.select(&:is_floating_point))
  end

  # Zera na procesorze w miejsce tensorów "meta".
  def zeros(value)
    return value.map { |item| zeros(item) } if value.is_a?(Array)

    fake?(value) ? T.zeros(value.sizes, dtype: value.dtype) : value
  end

  EXCLUDED = %i[item cpu to copy_ nonzero backward real_backward device dtype sizes dim numel data_ptr
                is_floating_point requires_grad grad set_requires_grad equal].freeze
  private_constant :EXCLUDED

  def install
    return if @installed

    @installed = true
    T::Nn::Module.prepend(Movable)
    T::Tensor.alias_method(:real_backward, :backward)
    methods = T::Tensor.public_instance_methods(false).grep(/\A[a-z]\w*\z/) - EXCLUDED
    T::Tensor.prepend(fallback(methods), Values)
    functions = T.singleton_methods(false).grep(/\A[a-z]\w*\z/) - EXCLUDED
    T.singleton_class.prepend(fallback(functions), Functions)
    names = T::Nn::Functional.singleton_methods(false).grep(/\A[a-z]\w*\z/)
    T::Nn::Functional.singleton_class.prepend(fallback(names))
    T::Nn::Utils.singleton_class.prepend(Clipping)
    layers = T::Nn.constants.map { |name| T::Nn.const_get(name) }.grep(Class).select { |type| type < T::Nn::Module }
    layers.each { |type| type.prepend(Layer) if type.method_defined?(:forward) }
  end
end
