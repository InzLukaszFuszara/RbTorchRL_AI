# frozen_string_literal: true

# Porównanie sieci i strat z wagami zapisanymi przez tools/torchrl_reference.py pod nazwami "numer_sieci.nazwa".
module ReferenceNetwork
  # Python i Ruby tworzą warstwy w tej samej kolejności, ale nadają im inne nazwy.
  def load_parts(parts, state)
    T::NoGradGuard.new { each_pair(parts, state) { |parameter, value| parameter.copy_(value) } }
  end

  def each_pair(parts, state)
    parts.each_with_index do |part, index|
      values = state.select { |key, _| key.start_with?("#{index}.") }
      next if values.empty?

      part.parameters.zip(values.to_a) { |parameter, (key, value)| yield parameter, Reference.tensor(value), key }
    end
  end

  # Zastępuje losowy szum zerami, a wyniki randn kolejnymi tensorami z queue.
  def without_noise(queue = [], &block)
    T.stub(:randn_like, ->(tensor, **) { T.zeros_like(tensor) }) do
      T.stub(:randn, ->(size, **) { queue.shift || T.zeros(size) }, &block)
    end
  end

  def check_losses(losses, output)
    output.each do |key, entry|
      expected = Reference.tensor(entry)
      assert_close expected, losses[key.to_sym], key, tolerance: 1e-4 * [1, expected.abs.max.item].max
    end
  end

  def check_gradients(parts, grads)
    each_pair(parts, grads) do |parameter, value, key|
      assert_close value, parameter.grad, "gradient of #{key}", tolerance: 1e-4 * [1, value.abs.max.item].max
    end
  end

  def check_loss(loss, dict, reference, parts)
    losses = without_noise { loss.call(dict) }
    check_losses(losses, reference['output'])
    loss.total(losses).backward
    check_gradients(parts, reference['grads'])
  end
end
