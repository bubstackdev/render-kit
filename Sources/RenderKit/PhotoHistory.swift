/// Render snapshots preserve transient effects without storing or replaying simulation state. Each snapshot also
/// keeps a `Trace`: what the game needs to rebuild the snapshot's effects (its effect inputs and ship anchors), so a
/// replay can regenerate them at another density or camera (#168).
public struct PhotoHistory<Subject, Trace> {
    public struct Snapshot {
        public let time: Double
        public let frame: FrameData
        public let subjects: [Subject]
        public let trace: Trace
        fileprivate let bytes: Int

        public func withCamera(_ camera: RTSCamera) -> Snapshot {
            var frame = self.frame
            frame.camera = camera
            return Snapshot(time: time, frame: frame, subjects: subjects, trace: trace, bytes: bytes)
        }
    }

    private static var duration: Double { 10 }
    public static var clipFrameRate: Int32 { 20 }
    public static var minimumClipDuration: Double { 0.25 }
    private static var interval: Double { 1 / Double(clipFrameRate) }
    private var snapshots: [Snapshot] = []
    private var bytes = 0
    private let byteLimit: Int

    public init(byteLimit: Int = 96 * 1024 * 1024) { self.byteLimit = byteLimit }

    public var availableDuration: Double { (snapshots.last?.time ?? 0) - (snapshots.first?.time ?? 0) }
    /// Estimated bytes held, never more than the limit unless a single snapshot exceeds it.
    public var storedBytes: Int { bytes }
    public var count: Int { snapshots.count }
    /// Every snapshot held, oldest first.
    public var all: [Snapshot] { snapshots }

    public func shouldRecord(at time: Double) -> Bool {
        guard let last = snapshots.last else { return true }
        return time - last.time >= Self.interval - 0.000_001
    }

    /// `traceBytes` is the trace's heap storage, counted against the byte limit with the frame's.
    public mutating func record(_ frame: FrameData, subjects: [Subject], trace: Trace, traceBytes: Int = 0,
                                at time: Double) {
        let clean = frame.withoutTacticalPresentation()
        let size = MemoryLayout<Snapshot>.stride + clean.estimatedStorage + storage(of: subjects) + traceBytes
        if let last = snapshots.last, last.time == time {
            bytes -= snapshots.removeLast().bytes
        }
        snapshots.append(Snapshot(time: time, frame: clean, subjects: subjects, trace: trace, bytes: size))
        bytes += size
        while let first = snapshots.first, snapshots.count > 1,
              first.time < time - Self.duration || bytes > byteLimit {
            bytes -= snapshots.removeFirst().bytes
        }
    }

    /// Return the nearest captured frame to a time measured backwards from the live moment.
    public func snapshot(secondsAgo: Double) -> Snapshot? {
        guard let newest = snapshots.last else { return nil }
        let time = newest.time - secondsAgo
        return snapshots.min { abs($0.time - time) < abs($1.time - time) }
    }

    /// The snapshots from `seconds` before `snapshot` up to and including it, oldest first: the traces a replay feeds
    /// through before rebuilding `snapshot`'s effects.
    public func lead(into snapshot: Snapshot, seconds: Double) -> [Snapshot] {
        snapshots.filter { $0.time >= snapshot.time - seconds - 0.000_001 && $0.time <= snapshot.time + 0.000_001 }
    }

    /// Sample the marked interval in playback order, at a fixed frame rate.
    public func clip(from start: Double, to end: Double) -> [Snapshot] {
        guard start.isFinite, end.isFinite, start <= availableDuration, end >= 0,
              start - end >= Self.minimumClipDuration - 0.000_001,
              let newest = snapshots.last else { return [] }
        let count = Int(((start - end) / Self.interval).rounded())
        let startTime = newest.time - start
        let endTime = newest.time - end
        let frames = snapshots.filter { $0.time >= startTime - 0.000_001 && $0.time <= endTime + 0.000_001 }
        var index = 0
        return (0..<count).compactMap { sample in
            let time = startTime + Double(sample) * Self.interval
            while index + 1 < frames.count, abs(frames[index + 1].time - time) < abs(frames[index].time - time) {
                index += 1
            }
            return frames.indices.contains(index) ? frames[index] : nil
        }
    }
}

extension FrameData {
    public func withoutTacticalPresentation() -> FrameData {
        var clean = self
        // The effect layer is a suffix of each array: keep its counts right as tactical entries leave.
        clean.effectLayer.overlays -= overlays.suffix(effectLayer.overlays).filter(\.tactical).count
        clean.effectLayer.beams -= beams.suffix(effectLayer.beams).filter(\.tactical).count
        clean.hud.removeAll()
        clean.ships.removeAll(where: \.tactical)
        for index in clean.ships.indices { clean.ships[index].instance.color.w = 0 }
        clean.underlays.removeAll(where: \.tactical)
        clean.overlays.removeAll(where: \.tactical)
        clean.beams.removeAll(where: \.tactical)
        return clean
    }
}

private func storage<T>(of array: [T]) -> Int {
    array.capacity * MemoryLayout<T>.stride
}

private extension FrameData {
    var estimatedStorage: Int {
        storage(of: ships) + storage(of: hullScars) + storage(of: combatLights) + storage(of: underlays) + storage(of: beltUnderlays)
            + storage(of: beltHaze) + storage(of: hazards) + storage(of: shields) + storage(of: beams) + storage(of: sprites)
            + storage(of: overlays) + storage(of: particleBursts) + (fog.map { storage(of: $0.cells) } ?? 0)
    }
}

extension PhotoHistory {
    /// The source snapshots on either side of a shutter sample, with a normalized fraction between them.
    public func bracket(at time: Double) -> (earlier: Snapshot, later: Snapshot, fraction: Float)? {
        guard time.isFinite, let first = snapshots.first, let last = snapshots.last else { return nil }
        if time <= first.time { return (first, first, 0) }
        if time >= last.time { return (last, last, 0) }
        var low = 0
        var high = snapshots.count - 1
        while high - low > 1 {
            let middle = (low + high) / 2
            if snapshots[middle].time <= time { low = middle } else { high = middle }
        }
        let a = snapshots[low]
        let b = snapshots[high]
        return (a, b, Float((time - a.time) / (b.time - a.time)))
    }

    /// Stratify the exposure around the selected moment. Slide the shutter interval inside the recorded range
    /// at its ends, so a shot at Live still has a full exposure whenever there is enough history.
    public func shutterTimes(at time: Double, duration: Double, count: Int) -> [Double] {
        guard time.isFinite, duration.isFinite, duration >= 0, count > 0,
              let first = snapshots.first?.time, let last = snapshots.last?.time else { return [] }
        let width = min(duration, last - first)
        let start = min(max(time - width / 2, first), last - width)
        return (0..<count).map { start + (Double($0) + 0.5) * width / Double(count) }
    }
}
