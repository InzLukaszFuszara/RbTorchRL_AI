# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Kółko i krzyżyk, odpowiednik torchrl.envs.TicTacToeEnv.
    #
    # Wpis :board widzi gracz, który ma teraz ruch: 1 to jego pola, 0 pola przeciwnika, -1 wolne. Akcja jest numerem
    # pola 0...9, a :mask wskazuje wolne pola. :turn to numer gracza. Nagroda wynosi 1, gdy wygrał gracz 0,
    # i -1, gdy wygrał gracz 1.
    class TicTacToeEnv < EnvBase
      # single_player: true wykonuje losowe ruchy za gracza 1.
      def initialize(batch_size: [], seed: nil, single_player: false)
        super(batch_size: batch_size, seed: seed)
        @single_player = single_player
        shape = self.batch_size
        self.observation_spec = Data::Composite.new(
          { board: Data::Bounded.new(low: -1, high: 1, shape: shape + [3, 3], dtype: :int64),
            turn: Data::Categorical.new(2, shape: shape + [1]), mask: Data::Binary.new(shape: shape + [9]) },
          shape: shape
        )
        self.action_spec = Data::Categorical.new(9, shape: shape)
        self.reward_spec = Data::Bounded.new(low: -1, high: 1, shape: shape + [1])
      end

      def action_mask_key = :mask

      def reset_env(_dict)
        TensorDict.new({ board: T.full(batch_size + [3, 3], -1, dtype: :int64, device: device),
                         turn: T.zeros(batch_size + [1], dtype: :int64, device: device),
                         mask: T.ones(batch_size + [9], dtype: :bool, device: device) }, batch_size)
      end

      def step_env(dict)
        moved = move(dict, dict.get(:action))
        return moved unless @single_player

        done = moved.get(:terminated)
        answered = move(moved, action_spec.masked_rand(moved.get(:mask) | done))
        moved.named_apply { |key, value| Ops.where_right(done, value, answered.get(key)) }
      end

      private

      def move(dict, action)
        turn = dict.get(:turn)
        fields = dict.get(:board).flatten(-2, -1).scatter(-1, action.unsqueeze(-1), 1)
        won = line?(fields)
        free = fields.eq(-1)
        reward = won.to(:float32) * (1 - (turn * 2))
        board = T.where(free, fields, 1 - fields).reshape(batch_size + [3, 3])
        TensorDict.new({ board: board, turn: 1 - turn, mask: free, reward: reward,
                         terminated: won | ~free.any(-1, true) }, batch_size)
      end

      LINES = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6], [1, 4, 7], [2, 5, 8], [0, 4, 8], [2, 4, 6]].freeze
      private_constant :LINES

      # Czy gracz wykonujący ruch zajął całą linię?
      def line?(fields)
        lines = fields.index_select(-1, T.tensor(LINES.flatten, device: device)).reshape(batch_size + [8, 3])
        lines.eq(1).all(-1).any(-1, true)
      end
    end
  end
end
