# frozen_string_literal: true

module RbTorchRLAI
  module Data
    # Losuje partie złożone z danych kilku buforów, np. zbioru offline i nowych doświadczeń.
    #
    #   mixed = ReplayBufferEnsemble.new(offline, online, batch_size: 256, fractions: [0.5, 0.5])
    #   mixed.sample[:buffer_ids] # numer bufora każdego elementu
    #
    # Dane dopisuje się do poszczególnych buforów: mixed[1].extend(data). Wszystkie bufory muszą mieć te same wpisy.
    class ReplayBufferEnsemble
      include Enumerable

      # Połączone bufory, domyślna wielkość partii i przekształcenie partii.
      attr_reader :buffers, :batch_size, :transform

      # fractions: stały udział buforów w partii, domyślnie równy.
      # probabilities: prawdopodobieństwa wyboru bufora dla każdego elementu z osobna.
      def initialize(*buffers, batch_size: nil, fractions: nil, probabilities: nil, transform: nil)
        raise ArgumentError, 'Pass at least one buffer' if buffers.empty?
        raise ArgumentError, 'Pass either fractions or probabilities' if fractions && probabilities

        @buffers = buffers
        @batch_size = batch_size
        @random = Random.new(Ops.random_seed)
        @probabilities = normalize(probabilities) if probabilities
        @fractions = normalize(fractions || ([1] * buffers.size))
        @transform = transform
      end

      # Bufor o podanym numerze.
      def [](number) = buffers.fetch(number)

      def size = buffers.sum(&:size)
      alias length size

      def empty? = size.zero?

      # Losuje partię. Wpis :index zawiera pozycje w poszczególnych buforach.
      def sample(count = batch_size)
        raise ArgumentError, 'Pass batch_size to the constructor or to sample' unless count

        parts = counts(count).each_with_index.filter_map do |share, number|
          next if share.zero?

          part = buffers[number].sample(share)
          part.set(:buffer_ids, T.full(part.batch_size, number, dtype: :int64, device: part.device))
        end
        batch = TensorDict.cat(fill_weights(parts))
        transform ? transform.call(batch) : batch
      end

      # Losuje partie bez końca.
      def each
        return enum_for(:each) unless block_given?

        loop { yield sample }
      end

      # Zgłasza błąd: dane dodaje się do poszczególnych buforów.
      def extend(_dict)
        raise NotImplementedError, 'Extend one of the buffers: ensemble[0].extend(dict)'
      end

      def clear
        buffers.each(&:clear)
        self
      end

      # Zapisuje każdy bufor w osobnym podkatalogu.
      def save(directory)
        FileUtils.mkdir_p(directory)
        each_directory(directory) { |buffer, path| buffer.save(path) }
        TensorDict.new({ random: Ops.random_state(@random) }).save(File.join(directory, 'state.pt'))
        self
      end

      # Odtwarza bufory zapisane przez save. Używaj wyłącznie zaufanych plików.
      def load(directory)
        each_directory(directory) { |buffer, path| buffer.load(path) }
        @random = Ops.random_from_state(TensorDict.load(File.join(directory, 'state.pt')).get(:random))
        self
      end

      # Przekazuje priorytety do buforów, z których pochodzą elementy.
      def update_tensordict_priority(dict, priority_key: :td_error)
        owners = Ops.flat_values(dict.get(:buffer_ids).reshape([dict.size, -1]).select(1, 0))
        rows = owners.each_index.group_by { |row| owners[row] }
        rows.each { |number, own| buffers[number].update_tensordict_priority(dict[own], priority_key: priority_key) }
      end

      private

      def each_directory(directory)
        buffers.each_with_index { |buffer, number| yield buffer, File.join(directory, "buffer#{number}") }
      end

      def normalize(weights)
        valid = weights.size == buffers.size && weights.none?(&:negative?) && weights.sum.positive?
        raise ArgumentError, "Expected #{buffers.size} non-negative weights, got #{weights.inspect}" unless valid

        weights.map { |weight| weight.fdiv(weights.sum) }
      end

      def counts(count)
        @probabilities ? drawn_counts(count) : quotas(count)
      end

      def drawn_counts(count)
        limits = @probabilities.each_with_object([]) { |value, sums| sums << (value + (sums.last || 0)) }
        last = @probabilities.rindex(&:positive?)
        drawn = Array.new(count) do
          point = @random.rand
          limits.index { |limit| point < limit } || last
        end
        buffers.each_index.map { |number| drawn.count(number) }
      end

      # Resztę z zaokrąglenia dostają bufory, którym brakuje najwięcej.
      def quotas(count)
        exact = @fractions.map { |fraction| fraction * count }
        shares = exact.map(&:floor)
        order = exact.each_index.sort_by { |number| [shares[number] - exact[number], number] }
        order.first(count - shares.sum).each { |number| shares[number] += 1 }
        shares
      end

      # Elementy buforów bez priorytetów mają wagę 1.
      def fill_weights(parts)
        weight = parts.filter_map { |part| part.get(:priority_weight, nil) }.first
        return parts unless weight

        parts.each do |part|
          next if part.key?(:priority_weight)

          part.set(:priority_weight, T.ones(part.batch_size.first(weight.dim), dtype: weight.dtype,
                                                                               device: weight.device))
        end
      end
    end
  end
end
