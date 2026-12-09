/// A damped spring for presentation (ship lean, camera settle): `value` chases `target` with natural frequency
/// `omega` (rad/s) and damping ratio `damping` (under 1 overshoots, 1 is critical). Semi-implicit Euler, so it stays
/// stable for omega × dt well under 2.
public struct SpringDamper: Equatable, Sendable {
    public var value: Float
    public var velocity: Float

    public init(value: Float = 0, velocity: Float = 0) {
        self.value = value
        self.velocity = velocity
    }

    public mutating func step(toward target: Float, omega: Float, damping: Float, dt: Float) {
        velocity += (omega * omega * (target - value) - 2 * damping * omega * velocity) * dt
        value += velocity * dt
    }
}
