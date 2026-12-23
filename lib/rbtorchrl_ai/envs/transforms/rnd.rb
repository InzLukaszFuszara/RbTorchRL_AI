# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Średnia i wariancja wszystkich dotychczasowych danych. shape: kształt jednego elementu.
    class RunningMeanStd
      # Średnia, wariancja i liczba uwzględnionych elementów.
      attr_reader :mean, :var, :count

      # epsilon: początkowa liczba elementów, która chroni przed dzieleniem przez zero.
      def initialize(shape: [], epsilon: 1e-4)
        @shape = Array(shape)
        @mean = T.zeros(@shape)
        @var = T.ones(@shape)
        @count = epsilon
      end

      # Uwzględnia nowe elementy o kształcie [*wsad, *shape].
      def update(values)
        rows = values.detach.to(:float32).reshape([-1, *@shape])
        size = rows.size(0)
        follow(rows)
        total = count + size
        change = rows.mean([0]) - mean
        squares = (var * count) + (rows.var([0], false) * size) + (change.square * (count * size / total))
        @mean += change * (size / total)
        @var = squares / total
        @count = total
        self
      end

      def state_dict
        TensorDict.new({ mean: mean, var: var, count: T.tensor(count.to_f, dtype: :float64) })
      end

      def load_state_dict(state)
        @mean = state.get(:mean).clone
        @var = state.get(:var).clone
        @count = state.get(:count).item
        self
      end

      # Odejmuje średnią i dzieli przez odchylenie.
      def normalize(values)
        follow(values)
        (values.to(:float32) - mean) / std
      end

      # Odchylenie standardowe.
      def std = var.clamp_min(1e-8).sqrt

      private

      # Statystyki są na urządzeniu danych.
      def follow(values)
        @mean, @var = [mean, var].map { |value| Ops.on(value, values) }
      end
    end

    # Nagroda za nowość stanu (Burda i in., Random Network Distillation).
    #
    # Zapisuje we wpisie :intrinsic_reward błąd, z jakim predictor_network odtwarza wynik losowej, nieuczonej sieci
    # target_network. Rzadko odwiedzane stany mają większy błąd. predictor_network uczy Objectives::RNDLoss z tymi
    # samymi sieciami i obs_rms.
    class RNDTransform < Transform
      # Sieci oraz statystyki obserwacji i nagród (nil, gdy normalizacja jest wyłączona).
      attr_reader :target_network, :predictor_network, :obs_rms, :reward_rms
      # false zatrzymuje aktualizację statystyk, np. przy ocenie polityki.
      attr_accessor :updating

      # observation_size: liczba cech obserwacji; nil wyłącza jej normalizację.
      def initialize(target_network, predictor_network, observation_size:, in_key: :observation,
                     out_key: :intrinsic_reward, normalize_reward: true, obs_clip: 5.0, reward_clip: 5.0)
        super(in_keys: [in_key], out_keys: [out_key])
        @target_network = target_network
        @predictor_network = predictor_network
        @obs_rms = RunningMeanStd.new(shape: [observation_size]) if observation_size
        @reward_rms = RunningMeanStd.new if normalize_reward
        @clips = { observation: obs_clip, reward: reward_clip }
        @updating = true
      end

      # Nagroda jest liczona tylko w środowisku.
      def call(dict) = dict

      def reset(_dict, fresh)
        fresh.set(out_keys.first, T.zeros(parent.batch_size + [1], device: device))
      end

      def step(_dict, following)
        T::NoGradGuard.new { following.set(out_keys.first, novelty(following.get(in_keys.first))) }
      end

      def transform_observation_spec(spec)
        spec[*Array(out_keys.first)] = Data::Unbounded.new(shape: parent.batch_size + [1])
        spec
      end

      # Statystyki i wagi obu sieci. Bez tej samej sieci docelowej wznowione uczenie miałoby inną nagrodę.
      def state_dict
        TensorDict.new(parts.transform_values(&:state_dict))
      end

      def load_state_dict(state)
        parts.each { |name, part| part.load_state_dict(state.get(name)) }
        self
      end

      private

      def parts
        networks = Modules::TensorDictSequential.new(
          [predictor_network, target_network].map do |network|
            Modules::TensorDictModule.new(network, in_keys: in_keys, out_keys: out_keys)
          end
        )
        { networks: networks, obs_rms: obs_rms, reward_rms: reward_rms }.compact
      end

      def novelty(observation)
        obs_rms.update(observation) if obs_rms && updating
        input = obs_rms ? limit(obs_rms.normalize(observation), :observation) : observation
        error = (predictor_network.forward(input) - target_network.forward(input)).square.mean([-1], true)
        return error unless reward_rms

        reward_rms.update(error) if updating
        limit(error / reward_rms.std, :reward)
      end

      def limit(tensor, name) = tensor.clamp(-@clips[name], @clips[name])
    end
  end
end
