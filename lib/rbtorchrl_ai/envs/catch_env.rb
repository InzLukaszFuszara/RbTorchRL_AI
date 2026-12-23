# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Łapanie spadającej piłki, gra Catch z bsuite z obrazem jako obserwacją.
    #
    # Piłka zaczyna w losowej kolumnie i spada o wiersz na krok. Akcje przesuwają paletkę w dolnym wierszu:
    # 0 w lewo, 1 bez ruchu, 2 w prawo. Ostatni krok daje nagrodę 1 za złapanie i -1 za spudłowanie, pozostałe 0.
    #
    # Wpis :pixels to obraz RGB [wysokość, szerokość, 3] typu uint8: piłka jest czerwona, a paletka zielona.
    # Wpisy :ball ([wiersz, kolumna]) i :paddle to stan gry; polityka ucząca się z obrazu nie powinna ich używać.
    class CatchEnv < EnvBase
      # cell: bok jednego pola w pikselach.
      def initialize(rows: 10, columns: 5, cell: 2, batch_size: [], seed: nil)
        super(batch_size: batch_size, seed: seed)
        raise ArgumentError, 'Expected at least 2 rows and 1 column' if rows < 2 || columns < 1

        @rows = rows
        @columns = columns
        @cell = cell
        make_specs
      end

      def reset_env(_dict)
        column = T.randint(@columns, batch_size, generator: generator).to(device: device)
        with_pixels(T.stack([T.zeros_like(column), column], -1),
                    T.full(batch_size, @columns / 2, dtype: :int64, device: device))
      end

      def step_env(dict)
        row, column = dict.get(:ball).unbind(-1)
        paddle = (dict.get(:paddle) + dict.get(:action) - 1).clamp(0, @columns - 1)
        row += 1
        finished = row >= @rows - 1
        reward = ((paddle.eq(column).to(:float32) * 2) - 1) * finished.to(:float32)
        with_pixels(T.stack([row, column], -1), paddle).set(:reward, reward.unsqueeze(-1))
                                                       .set(:terminated, finished.unsqueeze(-1))
      end

      private

      def make_specs
        shape = batch_size
        ball = Data::Bounded.new(low: [0, 0], high: [@rows - 1, @columns - 1], shape: shape + [2], dtype: :int64)
        pixels = Data::Bounded.new(low: 0, high: 255, dtype: :uint8,
                                   shape: shape + [@rows * @cell, @columns * @cell, 3])
        self.observation_spec = Data::Composite.new(
          { ball: ball, paddle: Data::Categorical.new(@columns, shape: shape), pixels: pixels }, shape: shape
        )
        self.action_spec = Data::Categorical.new(3, shape: shape)
        self.reward_spec = Data::Bounded.new(low: -1, high: 1, shape: shape + [1])
      end

      def with_pixels(ball, paddle)
        row, column = ball.unbind(-1)
        floor = T.full_like(paddle, @rows - 1)
        channels = [plane(row, column), plane(floor, paddle),
                    T.zeros(batch_size + [@rows, @columns], dtype: :uint8, device: device)]
        pixels = T.stack(channels, -1).repeat_interleave(@cell, -3).repeat_interleave(@cell, -2)
        TensorDict.new({ ball: ball, paddle: paddle, pixels: pixels }, batch_size)
      end

      # Kanał obrazu z jednym zapalonym polem.
      def plane(row, column)
        (T.one_hot((row * @columns) + column, @rows * @columns) * 255).to(:uint8)
          .reshape(batch_size + [@rows, @columns])
      end
    end
  end
end
