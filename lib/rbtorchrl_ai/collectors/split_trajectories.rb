# frozen_string_literal: true

module RbTorchRLAI
  module Collectors # :nodoc:
    module_function

    # Układa trajektorie w wierszach: wynik ma wsad [trajektorie, najdłuższa trajektoria].
    #
    # Krótsze wiersze są dopełnione zerami, a wpis maski (:mask obok wpisu z numerami) wskazuje prawdziwe kroki.
    # traj_key: wpis z numerami trajektorii, domyślnie [:collector, :traj_ids]. Bez niego trajektorie rozdziela
    # wpis [:next, done_key], a ich numery trafiają do wpisu :traj_ids.
    def split_trajectories(dict, traj_key: nil, done_key: :done)
      dict = dict.clone(recurse: false)
      traj_key ||= dict.key?(%i[collector traj_ids]) ? %i[collector traj_ids] : :traj_ids
      dict.set(traj_key, ids_from_done(dict.get([:next, *done_key]), dict.batch_size)) unless dict.key?(traj_key)
      dict.set([*Array(traj_key)[0...-1], :mask], T.ones(dict.batch_size, dtype: :bool, device: dict.device))

      ids = Ops.flat_values(dict.get(traj_key))
      starts = ids.each_index.map { |index| index.zero? || ids[index] != ids[index - 1] }
      padding = Modules::TrajectoryPadding.new(T.tensor([starts]))
      flat = dict.flatten.unsqueeze(0)
      flat.apply(batch_size: [padding.lengths.size, padding.width]) { |tensor| padding.pad(tensor) }
    end

    # Numery kolejnych trajektorii. Każda sekwencja zaczyna nową.
    def ids_from_done(done, shape)
      ends = Ops.flat_values(done)
      current = -1
      ids = ends.each_index.map do |index|
        current += 1 if (index % shape.last).zero? || ends[index - 1]
        current
      end
      T.tensor(ids, dtype: :int64, device: done.device).reshape(shape)
    end
    private_class_method :ids_from_done
  end
end
