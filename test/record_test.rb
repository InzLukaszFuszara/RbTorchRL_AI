# frozen_string_literal: true

require_relative 'test_helper'
require 'stringio'
require 'zlib'

# Obrazy środowisk i dzienniki.
class RecordTest < TorchTest
  D = RbTorchRLAI::Data
  Record = RbTorchRLAI::Record

  # Bloki pliku PNG: [typ, dane].
  def chunks(bytes)
    assert_equal "\x89PNG\r\n\x1A\n".b, bytes.byteslice(0, 8)
    position = 8
    result = []
    while position < bytes.bytesize
      size = bytes.byteslice(position, 4).unpack1('N')
      type, data = bytes.byteslice(position + 4, size + 4).unpack('a4a*')
      assert_equal Zlib.crc32(type + data), bytes.byteslice(position + 8 + size, 4).unpack1('N')
      result << [type, data]
      position += size + 12
    end
    result
  end

  def pixels(data) = Zlib::Inflate.inflate(data).bytes

  def test_png_image
    image = T.arange(12).to(:uint8).reshape([1, 2, 2, 3])
    parts = chunks(Record::PNG.encode(image))
    assert_equal %w[IHDR IDAT IEND], parts.map(&:first)
    assert_equal [2, 2, 8, 2, 0, 0, 0], parts[0][1].unpack('N2C5')
    assert_equal [0, 0, 1, 2, 3, 4, 5, 0, 6, 7, 8, 9, 10, 11], pixels(parts[1][1])
  end

  def test_animated_png
    frames = T.stack([1, 2, 3].map { |value| T.full([1, 1, 3], value, dtype: :uint8) })
    parts = chunks(Record::PNG.encode(frames, fps: 10))
    assert_equal %w[IHDR acTL fcTL IDAT fcTL fdAT fcTL fdAT IEND], parts.map(&:first)
    assert_equal [3, 0], parts[1][1].unpack('N2')
    ordered = parts.to_a.values_at(2, 4, 5, 6, 7)
    assert_equal([0, 1, 2, 3, 4], ordered.map { |_, data| data.unpack1('N') })
    assert_equal [0, 3, 3, 3], pixels(parts[7][1].byteslice(4..))
    assert_raises(ArgumentError) { Record::PNG.encode(T.zeros([1, 2, 2, 3])) }
    assert_raises(ArgumentError) { Record::PNG.encode(T.zeros([2, 2, 3], dtype: :uint8)) }
  end

  # Rekordy pliku zdarzeń. Poprawność sum kontrolnych sprawdza osobny test.
  def events(path)
    bytes = File.binread(path)
    result = []
    until bytes.empty?
      size = bytes.unpack1('Q<')
      result << bytes.byteslice(12, size)
      bytes = bytes.byteslice((size + 16)..)
    end
    result
  end

  def test_tensorboard_logger
    Dir.mktmpdir do |directory|
      logger = Record::TensorboardLogger.new('run', log_dir: directory)
      other = Record::TensorboardLogger.new('run', log_dir: directory)
      refute_equal logger.path, other.path
      logger.log_scalar('loss/actor', 0.5, step: 300)
      logger.log_hparams({ lr: 0.1 })
      logger.log_video('film', T.zeros([2, 4, 6, 3], dtype: :uint8), step: 1)
      logger.close
      version, scalar, text, video = events(logger.path)
      assert_includes version, 'brain.Event:2'
      # Po polu czasu (9 bajtów): krok 300, a potem podsumowanie z nazwą i wartością 0.5.
      assert_equal "\x10\xAC\x02\x2A\x13\x0A\x11\x0A\x0Aloss/actor\x15\x00\x00\x00\x3F".b, scalar.byteslice(9..)
      assert_includes text, '| lr | 0.1 |'
      assert_includes video, 'acTL'
      assert_raises(ArgumentError) { other.log_scalar('x', 1.0, step: -1) }
      other.close
    end
  end

  # Wartość kontrolna CRC-32C dla "123456789" to 0xE3069283; plik używa jej postaci z przesunięciem bitów.
  def test_tensorboard_checksums
    Dir.mktmpdir do |directory|
      logger = Record::TensorboardLogger.new('run', log_dir: directory)
      expected = (((0xe3069283 >> 15) | (0xe3069283 << 17)) + 0xa282ead8) & 0xffffffff
      assert_equal expected, logger.send(:checksum, '123456789').unpack1('L<')
      logger.close
    end
  end

  def test_rendering
    env = Envs::CartPoleEnv.new(batch_size: [2], seed: 0)
    dict = TensorDict.new({ state: T.tensor([[0.0, 0.0, 0.0, 0.0], [2.4, 0.0, 0.0, 0.0]]) }, [2])
    image = env.render(dict)
    assert_equal [2, *env.render_shape], image.sizes
    assert_equal [40, 40, 40], to_a(image.select(0, 0).select(0, 78).select(0, 64))
    assert_equal [255, 255, 255], to_a(image.select(0, 1).select(0, 40).select(0, 72))
    pendulum = Envs::PendulumEnv.new(seed: 0)
    up = pendulum.render(TensorDict.new({ th: T.tensor(0.0) }))
    assert_equal [204, 77, 77], to_a(up.select(0, 20).select(0, 48))
    assert_equal [255, 255, 255], to_a(up.select(0, 76).select(0, 48))
    assert_raises(NotImplementedError) { Envs::TicTacToeEnv.new.render(dict) }
  end

  def test_video_recorder
    output = StringIO.new
    recorder = Record::VideoRecorder.new(Record::ConsoleLogger.new(output), 'film', skip: 2)
    env = Envs::TransformedEnv.new(Envs::PendulumEnv.new(batch_size: [2], seed: 0), Envs::PixelRenderTransform.new,
                                   recorder)
    assert Envs.check_env_specs(env)
    recorder.clear
    data = env.rollout(4)
    assert_equal [3, 96, 96, 3], recorder.frames.sizes
    assert_equal to_a(data[:next, :pixels].select(0, 0).select(0, 1)), to_a(recorder.frames.select(0, 1))
    recorder.dump(step: 7)
    recorder.dump(step: 8)
    assert_equal "[7] film: 3 frames 96x96\n", output.string
    assert_nil recorder.frames
  end

  def test_csv_logger_saves_videos
    Dir.mktmpdir do |directory|
      logger = Record::CSVLogger.new('run', log_dir: directory)
      logger.log_video('a/b', T.zeros([1, 2, 2, 3], dtype: :uint8), step: 5)
      assert_equal 'IHDR', chunks(File.binread(File.join(directory, 'run', 'videos', 'a_b_5.png'))).first.first
    end
  end

  def test_evaluator_records_videos
    videos = []
    logger = Object.new
    logger.define_singleton_method(:log_video) { |name, frames, step:, **| videos << [name, frames.size(0), step] }
    logger.define_singleton_method(:log_scalar) { |*, **| nil }
    recorder = Record::VideoRecorder.new(logger, 'ocena')
    env = Envs::TransformedEnv.new(Envs::PendulumEnv.new(seed: 0), Envs::PixelRenderTransform.new, recorder)
    evaluator = RbTorchRLAI::Trainers::Evaluator.new(env, ->(dict) { env.rand_action(dict) }, interval: 8, max_steps: 5,
                                                                                              recorder: recorder)
    trained = Envs::CartPoleEnv.new(seed: 0)
    RbTorchRLAI::Trainers::DQNTrainer.from_env(
      trained, network: Modules::MLP.new(in_features: 4, out_features: 2, num_cells: [4]), total_frames: 16,
               frames_per_batch: 8, logger: logger
    ).attach(evaluator).train
    assert_equal [['ocena', 6, 8], ['ocena', 6, 16]], videos
  end
end
