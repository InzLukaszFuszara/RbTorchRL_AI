# frozen_string_literal: true

require 'socket'

module RbTorchRLAI
  # Procesy potomne dla ParallelEnv i kolektorów wieloprocesowych.
  module Workers
    # Błąd zgłoszony w procesie potomnym albo jego nagłe zakończenie.
    class WorkerError < StandardError; end

    # Proces potomny, który wykonuje metody jednego obiektu.
    #
    #   worker = WorkerProcess.new(seed: 1) { Calculator.new }
    #   worker.send_call(:add, 1, 2)
    #   worker.receive # => 3
    #
    # Każde send_call wymaga jednego receive przed kolejnym wywołaniem. Proces kończy się po close albo gdy
    # skończy się proces nadrzędny; obiekt otrzymuje wtedy close, jeśli ma taką metodę.
    class WorkerProcess
      HEADER = 'Q<'
      private_constant :HEADER

      @sockets = []

      class << self
        # Gniazda procesu nadrzędnego. Proces potomny zamyka odziedziczone kopie, aby zauważyć koniec rodzica.
        attr_reader :sockets
      end

      # Gniazdo do użycia w IO.select.
      attr_reader :socket, :pid

      # Blok tworzy obiekt już w procesie potomnym. seed: ziarno globalnego generatora LibTorch.
      def initialize(seed:, &factory)
        unless Process.respond_to?(:fork)
          raise NotImplementedError, 'Worker processes need fork, which is not available on this platform; ' \
                                     'use SerialEnv and Collector'
        end

        @socket, remote = UNIXSocket.pair
        [socket, remote].each(&:binmode)
        self.class.sockets << socket
        @pid = fork { serve(remote, seed, factory) }
        remote.close
        @waiter = Process.detach(pid)
      end

      # Zleca wywołanie metody i nie czeka na wynik.
      def send_call(name, *args)
        write(socket, Packing.dump([name, args]))
      rescue Errno::EPIPE, Errno::ECONNRESET, IOError
        raise WorkerError, "Worker process #{pid} has terminated"
      end

      # Czeka na wynik ostatniego wywołania.
      def receive
        status, value, trace = read(socket) || raise(WorkerError, "Worker process #{pid} has terminated")
        return value if status == :ok

        raise WorkerError, "#{value}\n#{trace.map { |line| "    #{line}" }.join("\n")}"
      end

      def call(...)
        send_call(...)
        receive
      end

      # Czy proces działa?
      def alive?
        @waiter.alive?
      end

      # Kończy proces. Po timeout sekundach proces jest zabijany.
      def close(timeout: 5)
        self.class.sockets.delete(socket)
        socket.close
        return if @waiter.join(timeout)

        Process.kill(:KILL, pid)
        @waiter.join
      end

      private

      def write(stream, bytes)
        stream.write([bytes.bytesize].pack(HEADER), bytes)
      end

      def read(stream)
        header = stream.read(8)
        return unless header && header.bytesize == 8

        size = header.unpack1(HEADER)
        bytes = stream.read(size)
        Packing.load(bytes) if bytes && bytes.bytesize == size
      rescue Errno::ECONNRESET
        nil
      end

      # Pętla procesu potomnego. exit! pomija zakończenie programu nadrzędnego, np. jego bloki at_exit.
      def serve(remote, seed, factory)
        trap(:INT, 'IGNORE')
        self.class.sockets.each(&:close)
        T.set_num_threads(1)
        T.manual_seed(seed)
        target = nil
        while (message = read(remote))
          write(remote, answer { (target ||= factory.call).public_send(message[0], *message[1]) })
        end
        target.close if target.respond_to?(:close)
      ensure
        exit!(0)
      end

      def answer
        Packing.dump([:ok, yield])
      rescue StandardError, NotImplementedError => e
        Packing.dump([:error, "#{e.class}: #{e.message}", e.backtrace.first(10)])
      end
    end
  end
end
