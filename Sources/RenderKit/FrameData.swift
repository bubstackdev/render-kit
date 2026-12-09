import simd

// Swift mirrors of the shader structs. Only SIMD4/float4x4 members so layouts match exactly.

struct FrameUniforms {
    var viewProj: float4x4
    var invViewProj: float4x4
    var cameraPos: SIMD4<Float>    // w = time
    var sunDir: SIMD4<Float>       // w = backdrop seed
    var sunColor: SIMD4<Float>     // w = intensity
    var viewport: SIMD4<Float>     // width, height, 1/width, 1/height
    var cameraRight: SIMD4<Float>
    var cameraUp: SIMD4<Float>
    var sunViewProj: float4x4
    var sunShadow: SIMD4<Float>   // x = enabled, y = UV texel, z = world units per texel, w = depth per texel
    var sceneCounts: SIMD4<UInt32> // local lights, belt volumes, belt light mask, ion clouds
    var planet: SIMD4<Float>       // world direction, sine of angular radius
    var fillDir: SIMD4<Float>      // xyz = direction the fill comes from, w = star disc sharpness scale
    var fillColor: SIMD4<Float>    // rgb = fill radiance (color × strength)
    var ambient: SIMD4<Float>      // rgb = multiplier on sky ambient and reflections, w = strategic zoom 0–1
    var motionViewProj = matrix_identity_float4x4  // this frame's view-projection without temporal jitter
    var prevViewProj = matrix_identity_float4x4    // last frame's, also without jitter
    var jitter = SIMD4<Float>.zero                  // xy = sub-pixel offset in render pixels (x right, y down)
    var skyBand = SIMD4<Float>.zero                 // xyz = gas band normal, w = floor kind (SceneSky.FloorKind)
    var skyFloor = SIMD4<Float>.zero                // xyz = bearing to the floor feature, w = angular radius (rad)
    var skyFloorColor = SIMD4<Float>.zero           // rgb = main colour, w = intensity
    var skyFloorAccent = SIMD4<Float>.zero          // rgb = accent colour
    var skyLayers = SIMD4<Float>.zero               // x = debris density, y = traffic density
    var eclipseMoon = SIMD4<Float>.zero              // xyz = direction, w = sine of angular radius
    var sunTransmission = SIMD4<Float>(1, 1, 1, 0)  // rgb = transmitted key, w = sine of stellar radius
    var eclipseLight = SIMD4<Float>.zero             // xyz = direction to exposed limb, w = visible fraction
    var bounceDir = SIMD4<Float>.zero                // xyz = area light direction, w = sine of angular radius
    var bounceColor = SIMD4<Float>.zero
    var nebula = SIMD4<Float>.zero                  // near, log(far / near), slab blend, render mode
}

/// A map's colour grade (see `MapGradeDef`). The default is neutral.
public struct SceneGrade: Equatable, Sendable {
    public var shadowTint = SIMD3<Float>(repeating: 1)
    public var highlightTint = SIMD3<Float>(repeating: 1)
    public var saturation: Float = 1
    public var warmth: Float = 0

    public static let neutral = SceneGrade()

    public init(shadowTint: SIMD3<Float> = SIMD3(repeating: 1), highlightTint: SIMD3<Float> = SIMD3(repeating: 1),
                saturation: Float = 1, warmth: Float = 0) {
        self.shadowTint = shadowTint
        self.highlightTint = highlightTint
        self.saturation = saturation
        self.warmth = warmth
    }
}

/// The sky below the battle plane (see `MapSkyDef`). The default is the plain starfield maps had before.
public struct SceneSky: Equatable, Sendable {
    public enum FloorKind: Int, Sendable { case none = 0, galaxy, nebulaWall, ringedGiant }

    public var bandNormal: SIMD3<Float> = normalize(SIMD3(0.70, 0.65, 0.36))
    public var floorKind: FloorKind = .none
    public var floorDirection: SIMD3<Float> = SIMD3(0, -1, 0)
    public var floorAngularRadius: Float = 0.5
    public var floorColor: SIMD3<Float> = .zero
    public var floorAccent: SIMD3<Float> = .zero
    public var floorIntensity: Float = 1
    public var debris: Float = 0
    public var traffic: Float = 0

    public static let `default` = SceneSky()

    public init() {}
}

/// A system's key light (its star), cool-side fill and ambient sky level. The default reproduces the
/// lighting every map used before maps could set their own.
public struct SceneLighting: Equatable, Sendable {
    /// Unit direction toward the star.
    public var starDirection: SIMD3<Float>
    /// Linear RGB of the star.
    public var starColor: SIMD3<Float>
    public var starIntensity: Float
    /// Apparent radius of the star's disc, in degrees.
    public var starAngularRadiusDegrees: Float
    /// Unit direction the fill light arrives from.
    public var fillDirection: SIMD3<Float>
    public var fillColor: SIMD3<Float>
    public var fillStrength: Float
    public var ambientColor: SIMD3<Float>
    public var ambientStrength: Float

    /// The radius the backdrop's sun disc and highlight sharpness were tuned for.
    public static let referenceAngularRadiusDegrees: Float = 1

    public static let `default` = SceneLighting(
        starDirection: SIMD3(0.72, 0.59, -0.37), starColor: SIMD3(1.0, 0.93, 0.82), starIntensity: 2.4,
        starAngularRadiusDegrees: referenceAngularRadiusDegrees,
        fillDirection: SIMD3(0.5, 0.25, -0.6), fillColor: SIMD3(0.25, 0.35, 0.55), fillStrength: 0.9,
        ambientColor: SIMD3(repeating: 1), ambientStrength: 1)

    public init(starDirection: SIMD3<Float>, starColor: SIMD3<Float>, starIntensity: Float,
                starAngularRadiusDegrees: Float, fillDirection: SIMD3<Float>, fillColor: SIMD3<Float>,
                fillStrength: Float, ambientColor: SIMD3<Float>, ambientStrength: Float) {
        self.starDirection = normalize(starDirection)
        self.starColor = starColor
        self.starIntensity = starIntensity
        self.starAngularRadiusDegrees = starAngularRadiusDegrees
        self.fillDirection = normalize(fillDirection)
        self.fillColor = fillColor
        self.fillStrength = fillStrength
        self.ambientColor = ambientColor
        self.ambientStrength = ambientStrength
    }

    /// Scale on the exponents that shape the sun disc and its sharpest highlights. A star twice as wide
    /// gets a quarter of the exponent, so its falloff angle doubles.
    var discSharpness: Float {
        let ratio = Self.referenceAngularRadiusDegrees / max(starAngularRadiusDegrees, 0.01)
        return ratio * ratio
    }
}

/// A directional sky object whose apparent size stays fixed as the camera traverses the map.
public struct BackdropPlanet {
    let directionAndRadius: SIMD4<Float>

    public init?(direction: SIMD3<Float>, angularRadiusDegrees: Float) {
        let magnitude = length(direction)
        guard magnitude.isFinite, magnitude > 0, (1...75).contains(angularRadiusDegrees) else { return nil }
        directionAndRadius = SIMD4(direction / magnitude, sin(angularRadiusDegrees * .pi / 180))
    }
}

public struct SceneEclipse {
    let moon: SIMD4<Float>
    let transmission: SIMD3<Float>
    let exposedLimb: SIMD3<Float>
    let visibleFraction: Float

    public init(lighting: SceneLighting, offsetDegrees: Float, moonRadiusDegrees: Float,
                pathTiltDegrees: Float, obscuration: Float) {
        let sun = lighting.starDirection
        let right = normalize(cross(sun, SIMD3(0, 1, 0)))
        let up = cross(right, sun)
        let tilt = pathTiltDegrees * .pi / 180
        let path = -up * cos(tilt) - right * sin(tilt)
        let offset = offsetDegrees * .pi / 180
        moon = SIMD4(sun * cos(offset) + path * sin(offset), sin(moonRadiusDegrees * .pi / 180))
        let coverage = min(1, max(0, obscuration))
        visibleFraction = 1 - coverage
        // The unoccluded photosphere plus a small, warm contribution refracted through the limb.
        let reddening = simd_mix(SIMD3<Float>(repeating: 1), SIMD3(1, 0.65, 0.39),
                                SIMD3(repeating: coverage))
        transmission = reddening * visibleFraction + SIMD3(0.016, 0.0035, 0.0012) * (coverage * coverage)
        let limbShift = sin(lighting.starAngularRadiusDegrees * .pi / 180) * min(0.96, coverage * 1.6)
        exposedLimb = normalize(sun + path * (offset < 0 ? limbShift : -limbShift))
    }
}

/// A map hazard drawn as a lit, ray-marched gas volume over its circular or capsule footprint.
public struct HazardVolume {
    /// How the gas looks. Each look has its own density, absorption, emission and motion in the shader.
    public enum Look: Float, Sendable {
        /// Violet ion storm with rolling folds and pale filaments.
        case ion = 0
        /// Sun-lit dust that absorbs more than it glows.
        case dust = 1
        /// Thin green glow with a hot core and pulsing knots.
        case radiation = 2
        /// Dark plum turbulence with pink filaments and lightning.
        case storm = 3
        /// A flattened swirl that thickens toward a dark centre ringed with light.
        case well = 4
        /// Low glittering mineral dust over a resource deposit.
        case deposit = 5

        /// Height as a fraction of the radius, and extinction relative to the ion look.
        var shape: (height: Float, extinction: Float) {
            switch self {
            case .ion: (0.66, 1)
            case .dust: (0.52, 1.35)
            case .radiation: (0.6, 0.3)
            case .storm: (0.72, 0.85)
            case .well: (0.24, 0.32)
            case .deposit: (0.34, 0.5)
            }
        }
    }

    var startAndRadius: SIMD4<Float>
    var endAndHeight: SIMD4<Float>
    var colorAndDensity: SIMD4<Float>
    /// x = look, y = extinction scale, z = emission scale, w = per-volume seed.
    var look: SIMD4<Float>

    public init(start: SIMD2<Float>, end: SIMD2<Float>, radius: Float, color: SIMD3<Float>, look: Look = .ion,
                strength: Float = 1, altitude: Float = 7) {
        let radius = max(1, radius)
        let shape = look.shape
        startAndRadius = SIMD4(worldPosition(start, altitude: altitude), radius)
        endAndHeight = SIMD4(worldPosition(end, altitude: altitude), radius * shape.height)
        colorAndDensity = SIMD4(color, 3.25 / radius * max(0, strength))
        let seed = (start.x * 0.0137 + start.y * 0.0071).truncatingRemainder(dividingBy: 97)
        self.look = SIMD4(look.rawValue, shape.extinction, max(0, strength), seed)
    }

    var center: SIMD3<Float> {
        let middle = (startAndRadius + endAndHeight) * 0.5
        return SIMD3(middle.x, middle.y, middle.z)
    }

    var usesFroxels: Bool { look.x < Look.well.rawValue }

    var boundingRadius: Float {
        let span = endAndHeight - startAndRadius
        return length(SIMD2(span.x, span.z)) * 0.5 + startAndRadius.w * 1.17
    }
}

/// A feathered volume spanning an asteroid belt, independent of fog of war.
public struct BeltHazeVolume {
    var centerAndDensity: SIMD4<Float>
    var axisAndScale: SIMD4<Float>
    var colorAndHeight: SIMD4<Float>

    public init(start: SIMD2<Float>, end: SIMD2<Float>, radius: Float, color: SIMD3<Float>) {
        let span = end - start
        let distance = length(span)
        let axis = distance > 0 ? span / distance : SIMD2<Float>(1, 0)
        let width = max(radius * 1.65, 1)
        let height = max(radius * 0.72, 1)
        centerAndDensity = SIMD4(worldPosition((start + end) * 0.5, altitude: 3), 0.55 / width)
        axisAndScale = SIMD4(axis.x, -axis.y, 1 / (distance * 0.5 + width), 1 / width)
        let dust = simd_mix(SIMD3<Float>(0.040, 0.058, 0.083), color * 0.16, SIMD3(repeating: 0.34))
        colorAndHeight = SIMD4(dust, 1 / height)
    }

    var center: SIMD3<Float> { SIMD3(centerAndDensity.x, centerAndDensity.y, centerAndDensity.z) }
    var boundingRadius: Float { 1 / min(axisAndScale.z, axisAndScale.w, colorAndHeight.w) }

    /// A conservative test against the oriented bounds. The shader clips to the ellipsoid.
    func overlapsSphere(_ position: SIMD3<Float>, radius: Float) -> Bool {
        let delta = position - center
        let horizontal = SIMD2(delta.x, delta.z)
        let axis = SIMD2(axisAndScale.x, axisAndScale.y)
        let side = SIMD2(-axis.y, axis.x)
        return abs(dot(horizontal, axis)) <= 1 / axisAndScale.z + radius
            && abs(dot(horizontal, side)) <= 1 / axisAndScale.w + radius
            && abs(delta.y) <= 1 / colorAndHeight.w + radius
    }
}

/// Finite-range point light, stored either in model space or transformed to world space.
public struct ModelPointLight {
    var positionAndRange: SIMD4<Float>
    var colorAndIntensity: SIMD4<Float>

    init(position: SIMD3<Float>, range: Float, color: SIMD3<Float>, intensity: Float) {
        positionAndRange = SIMD4(position, range)
        colorAndIntensity = SIMD4(color, intensity)
    }

    public var position: SIMD3<Float> { SIMD3(positionAndRange.x, positionAndRange.y, positionAndRange.z) }
    public var range: Float { positionAndRange.w }

    func transformed(by transform: float4x4) -> ModelPointLight {
        let p = transform * SIMD4(position, 1)
        let x = transform.columns.0
        let scale = length(SIMD3(x.x, x.y, x.z))
        var result = self
        result.positionAndRange = SIMD4(p.x, p.y, p.z, range * scale)
        result.colorAndIntensity.w *= scale * scale
        return result
    }
}

public struct ShipInstance {
    public var model: float4x4
    public var color: SIMD4<Float>   // faction rgb, a = selected
    public var accent: SIMD4<Float>  // accent rgb, a = hull albedo
    var damage: SIMD4<UInt32>       // scar offset/count, engine offline, emission multiplier as float bits
    var armorPulse: SIMD4<Float>    // local position, w = age or -1
    public var emissionCutoffX: Float  // model-space stern-to-bow blackout, or -2 when inactive
    public var assemblyProgress: Float
    var assemblyInverseExtents: SIMD2<Float>  // model-space half-length and half-beam reciprocals
    public var strategicFade: Float = 0
    public var warpCoverage: Float = 1
    /// Direction and local longitudinal cut plane for a hull crossing a wormhole.
    public var wormholeSlice: SIMD2<Float> = .zero
    public var hullDissolve: Float = 0
    public var emission: Float { Float(bitPattern: damage.w) }

    public init(model: float4x4, color: SIMD4<Float>, accent: SIMD4<Float>,
                scarRange: Range<Int> = 0..<0, enginesOffline: Bool = false, portDriveDamaged: Bool = false,
                armorPulse: SIMD4<Float> = SIMD4(0, 0, 0, -1), emission: Float = 1, emissionCutoffX: Float = -2,
                assemblyProgress: Float = 1, assemblyInverseExtents: SIMD2<Float> = .zero) {
        self.model = model
        self.color = color
        self.accent = accent
        let driveDamage: UInt32 = enginesOffline ? 1 : (portDriveDamaged ? 2 : 0)
        damage = SIMD4(UInt32(scarRange.lowerBound), UInt32(scarRange.count), driveDamage, emission.bitPattern)
        self.armorPulse = armorPulse
        self.emissionCutoffX = emissionCutoffX
        self.assemblyProgress = assemblyProgress
        self.assemblyInverseExtents = assemblyInverseExtents
    }
}

/// A scorch stored in normalized mesh coordinates, so it follows every instance transform.
public struct HullScar {
    var positionAndRadius: SIMD4<Float>
    var normalAndStrength: SIMD4<Float>

    public init(position: SIMD3<Float>, radius: Float, normal: SIMD3<Float>, strength: Float) {
        positionAndRadius = SIMD4(position, radius)
        normalAndStrength = SIMD4(normal, strength)
    }
}

public struct ShipDraw {
    public var mesh: Int32
    public var instance: ShipInstance
    public var castsShadow: Bool
    public var emitsModelLights: Bool
    var tactical: Bool
    public var replacesWithStrategicIcon = false
    /// Stable identity across frames (an entity id), so the renderer can give a moving hull motion vectors for
    /// temporal anti-aliasing. Nil: treated as still, moving only with the camera.
    public var motionID: UInt64?

    public init(mesh: Int32, instance: ShipInstance, castsShadow: Bool = true, emitsModelLights: Bool = true,
                tactical: Bool = false) {
        self.mesh = mesh
        self.instance = instance
        self.castsShadow = castsShadow
        self.emitsModelLights = emitsModelLights
        self.tactical = tactical
    }
}

/// Flat effects lying on the play plane.
public struct DecalInstance {
    public enum Kind: Float { case ring = 0, softDisc = 1, nebula = 2 }

    public var center: SIMD4<Float>
    public var color: SIMD4<Float>
    public var params: SIMD4<Float>

    public init(kind: Kind, center: SIMD3<Float>, radius: Float, color: SIMD4<Float>,
                thickness: Float = 0.08, spin: Float = 0, tactical: Bool = false) {
        self.center = SIMD4(center, radius)
        self.color = color
        self.params = SIMD4(kind.rawValue, thickness, spin, tactical ? 1 : 0)
    }

    var tactical: Bool { params.w != 0 }
}

/// A shield bubble flash around a ship, brightest toward the impact.
public struct ShieldInstance {
    public enum Style: Float { case standard = 0, ripple = 1, fractured = 2, ion = 3 }

    public var model: float4x4
    public var color: SIMD4<Float>   // rgb, a = strength 0...1
    public var impact: SIMD4<Float>  // world-space direction from ship center to the hit, w unused
    var appearance: SIMD4<Float>     // style and normalized age
    public var style: Style { Style(rawValue: appearance.x) ?? .standard }

    public init(center: SIMD3<Float>, heading: Float, radii: SIMD3<Float>, color: SIMD3<Float>,
                strength: Float, impactDirection: SIMD3<Float>, style: Style = .standard, age: Float = 0) {
        model = .translation(center) * .rotationY(heading)
            * float4x4(diagonal: SIMD4(radii, 1))
        self.color = SIMD4(color, strength)
        impact = SIMD4(impactDirection, 0)
        appearance = SIMD4(style.rawValue, age, 0, 0)
    }
}

/// A camera-facing energy ribbon between two points (beams, projectile trails, drive exhaust).
public struct BeamInstance {
    public enum Style: Float {
        case standard = 0, pulse = 1, torpedo = 2, shard = 3, lance = 4, barb = 5, resonance = 6, discharge = 7
        case fieldRepair = 8, driver = 9
    }

    public var start: SIMD4<Float>   // xyz, w = width (negative for exhaust)
    public var end: SIMD4<Float>     // xyz, w = intensity
    public var color: SIMD4<Float>   // rgb, w = seed (negative for sparks)
    var appearance: SIMD4<Float>     // x = weapon trail style, y = tactical marker

    public init(from a: SIMD3<Float>, to b: SIMD3<Float>, width: Float, color: SIMD3<Float>,
                intensity: Float, seed: Float = 0, style: Style = .standard, tactical: Bool = false) {
        start = SIMD4(a, width)
        end = SIMD4(b, intensity)
        self.color = SIMD4(color, seed)
        appearance = SIMD4(style.rawValue, tactical ? 1 : 0, 0, 0)
    }

    var tactical: Bool { appearance.y != 0 }
    public var style: Style { Style(rawValue: appearance.x) ?? .standard }

    public static func exhaust(from outlet: SIMD3<Float>, to tail: SIMD3<Float>, width: Float,
                               color: SIMD3<Float>, intensity: Float, seed: Float) -> BeamInstance {
        BeamInstance(from: outlet, to: tail, width: -width, color: color, intensity: intensity, seed: seed)
    }

    public static func spark(from head: SIMD3<Float>, to tail: SIMD3<Float>, width: Float,
                             color: SIMD3<Float>, intensity: Float) -> BeamInstance {
        BeamInstance(from: head, to: tail, width: width, color: color, intensity: intensity, seed: -1)
    }
}

/// A camera-facing quad: glows, fireballs, health bars.
public struct SpriteInstance {
    public enum Kind: Float {
        case glow = 0, fireball = 1, bar = 2, smoke = 3, ionWake = 4, strategicIcon = 5, warpLens = 6, warpRift = 7
        case wormholeBloom = 8
    }

    public var position: SIMD4<Float>  // xyz, w = size (world units, full width)
    public var color: SIMD4<Float>     // rgb, a = intensity / opacity
    public var params: SIMD4<Float>    // x = kind, y = age 0...1, z = seed or fill, w = aspect (h / w)
    public var kind: Kind { Kind(rawValue: params.x) ?? .glow }

    public static func glow(_ p: SIMD3<Float>, size: Float, color: SIMD3<Float>, intensity: Float) -> SpriteInstance {
        SpriteInstance(position: SIMD4(p, size), color: SIMD4(color, intensity), params: SIMD4(Kind.glow.rawValue, 0, 0, 1))
    }

    public static func fireball(_ p: SIMD3<Float>, size: Float, age: Float, seed: Float) -> SpriteInstance {
        SpriteInstance(position: SIMD4(p, size), color: SIMD4(1, 1, 1, 1), params: SIMD4(Kind.fireball.rawValue, age, seed, 1))
    }

    public static func smoke(_ p: SIMD3<Float>, size: Float, age: Float, seed: Float, opacity: Float) -> SpriteInstance {
        SpriteInstance(position: SIMD4(p, size), color: SIMD4(0.085, 0.077, 0.071, opacity),
                       params: SIMD4(Kind.smoke.rawValue, age, seed, 1))
    }

    public static func ionWake(_ p: SIMD3<Float>, size: Float, age: Float, seed: Float,
                               color: SIMD3<Float>, opacity: Float) -> SpriteInstance {
        SpriteInstance(position: SIMD4(p, size), color: SIMD4(color, opacity),
                       params: SIMD4(Kind.ionWake.rawValue, age, seed, 0.71))
    }

    public static func bar(_ p: SIMD3<Float>, width: Float, height: Float, fill: Float,
                           color: SIMD3<Float>) -> SpriteInstance {
        SpriteInstance(position: SIMD4(p, width), color: SIMD4(color, 1),
                       params: SIMD4(Kind.bar.rawValue, 0, fill, height / width))
    }

    public static func strategicIcon(center: SIMD2<Float>, halfSize: SIMD2<Float>, color: SIMD3<Float>,
                                     opacity: Float, role: Float, faction: Float, selected: Bool,
                                     lastSeen: Bool = false) -> SpriteInstance {
        SpriteInstance(position: SIMD4(center.x, center.y, halfSize.x, halfSize.y), color: SIMD4(color, opacity),
                       params: SIMD4(Kind.strategicIcon.rawValue, role, faction, lastSeen ? -1 : selected ? 1 : 0))
    }

    public static func warpLens(_ center: SIMD3<Float>, size: Float, focus: Float,
                                color: SIMD3<Float>, intensity: Float, aspect: Float) -> SpriteInstance {
        SpriteInstance(position: SIMD4(center, size), color: SIMD4(color, intensity),
                       params: SIMD4(Kind.warpLens.rawValue, focus, 0, aspect))
    }

    public static func warpRift(_ center: SIMD3<Float>, size: Float, opening: Float,
                                color: SIMD3<Float>, intensity: Float, seed: Float) -> SpriteInstance {
        SpriteInstance(position: SIMD4(center, size), color: SIMD4(color, intensity),
                       params: SIMD4(Kind.warpRift.rawValue, opening, seed, 1.22))
    }

    public static func wormholeBloom(_ center: SIMD3<Float>, size: Float, opening: Float,
                                     unstable: Bool, seed: Float) -> SpriteInstance {
        SpriteInstance(position: SIMD4(center, size), color: SIMD4(unstable ? 1 : 0, 0, 0, 1),
                       params: SIMD4(Kind.wormholeBloom.rawValue, opening, seed, 0.82 + opening * 0.12))
    }
}

/// Fog of war for the viewing player. Its cells encode visibility or scouting recency.
public struct FogOverlay {
    public var cells: [UInt8]
    public var width: Int
    public var height: Int
    /// Sim-plane rectangle the grid covers.
    public var origin: SIMD2<Float>
    public var size: SIMD2<Float>
    public var scoutingCoverage: Bool

    public init(cells: [UInt8], width: Int, height: Int, origin: SIMD2<Float>, size: SIMD2<Float>,
                scoutingCoverage: Bool = false) {
        self.cells = cells
        self.width = width
        self.height = height
        self.origin = origin
        self.size = size
        self.scoutingCoverage = scoutingCoverage
    }
}

/// Everything needed to draw one frame. Built by the game from sim views + UI state.
/// Sizes of a frame's effect layer: the trailing entries of each array that `appendEffectLayer` added.
public struct EffectLayerCounts: Equatable, Sendable {
    public var beams = 0, sprites = 0, shields = 0, overlays = 0, combatLights = 0

    public init(beams: Int = 0, sprites: Int = 0, shields: Int = 0, overlays: Int = 0, combatLights: Int = 0) {
        self.beams = beams
        self.sprites = sprites
        self.shields = shields
        self.overlays = overlays
        self.combatLights = combatLights
    }
}

public struct FrameData {
    public var camera: RTSCamera
    public var time: Float
    public var backdropSeed: Float
    public var backdropPlanet: BackdropPlanet?
    public var lighting = SceneLighting.default
    public var eclipse: SceneEclipse?
    public var sky = SceneSky.default
    public var grade = SceneGrade.neutral
    /// Opaque geometry.
    public var ships: [ShipDraw] = []
    public var hullScars: [HullScar] = []
    /// Finite-range lights evaluated at this moment, in world space.
    public var combatLights: [ModelPointLight] = []
    /// Allows a matched render comparison with the same lights still shading solid surfaces.
    public var combatHazeLighting = true
    /// Ground-plane effects drawn before ships (nebulae, fields).
    public var underlays: [DecalInstance] = []
    /// Legacy belt decals for comparisons with depth-aware haze disabled.
    public var beltUnderlays: [DecalInstance] = []
    public var beltHaze: [BeltHazeVolume] = []
    /// Gas hazards drawn as lit volumes: ion, dust, radiation, plasma storms, gravity wells and deposit dust.
    public var hazards: [HazardVolume] = []
    /// Additive shield flashes.
    public var shields: [ShieldInstance] = []
    /// Beams and trails.
    public var beams: [BeamInstance] = []
    /// Depth-tested sprites: projectiles, explosions, glows.
    public var sprites: [SpriteInstance] = []
    /// New particles for the GPU pool: sparks, debris and vented gas. They live on the GPU after this frame.
    public var particleBursts: [ParticleBurst] = []
    /// Seconds the GPU particles advance this frame (0 while paused).
    public var particleStep: Float = 0
    /// Empty the GPU particle pool before this frame's bursts, so a replayed moment shows only its own particles.
    public var resetParticles = false
    /// How many trailing entries of each effect array came from the effects layer (see `appendEffectLayer`).
    public var effectLayer = EffectLayerCounts()
    /// Overlays drawn after effects (selection rings, markers).
    public var overlays: [DecalInstance] = []
    /// Sprites drawn on top of everything (health bars).
    public var hud: [SpriteInstance] = []
    /// Fog of war layer; nil = everything visible.
    public var fog: FogOverlay?

    public init(camera: RTSCamera, time: Float, backdropSeed: Float) {
        self.camera = camera
        self.time = time
        self.backdropSeed = backdropSeed
    }

    /// Appends a frame of effects (beams, sprites, shields, overlays, lights and particles) after everything else,
    /// and remembers how much of each array it added, so a replay can swap it for a rebuilt one (#168).
    public mutating func appendEffectLayer(_ layer: FrameData) {
        beams += layer.beams
        sprites += layer.sprites
        shields += layer.shields
        overlays += layer.overlays
        combatLights += layer.combatLights
        particleBursts += layer.particleBursts
        particleStep = layer.particleStep
        effectLayer = EffectLayerCounts(beams: layer.beams.count, sprites: layer.sprites.count,
                                        shields: layer.shields.count, overlays: layer.overlays.count,
                                        combatLights: layer.combatLights.count)
    }

    /// This frame with its effect layer replaced by `layer`. Particles come only from `layer`.
    public func replacingEffectLayer(with layer: FrameData) -> FrameData {
        var base = self
        base.beams.removeLast(min(effectLayer.beams, beams.count))
        base.sprites.removeLast(min(effectLayer.sprites, sprites.count))
        base.shields.removeLast(min(effectLayer.shields, shields.count))
        base.overlays.removeLast(min(effectLayer.overlays, overlays.count))
        base.combatLights.removeLast(min(effectLayer.combatLights, combatLights.count))
        base.particleBursts = []
        base.appendEffectLayer(layer)
        return base
    }

    /// Strength is incident light at half the range, using the renderer's point-light falloff.
    public mutating func addCombatLight(at position: SIMD3<Float>, range: Float, color: SIMD3<Float>, strength: Float) {
        guard strength > 0.015, range > 0 else { return }
        combatLights.append(ModelPointLight(position: position, range: range, color: color,
                                            intensity: strength * range * range * (4.0 / 15.0)))
    }
}
