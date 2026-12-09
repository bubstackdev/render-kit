// Armada Reset — R1 shaders (HDR). Compiled at runtime from source so they can be hot-reloaded.
#include <metal_stdlib>
using namespace metal;

struct FrameUniforms {
    float4x4 viewProj;
    float4x4 invViewProj;
    float4 cameraPos;   // xyz, w = time (seconds)
    float4 sunDir;      // xyz = direction *toward* the sun, w = backdrop seed
    float4 sunColor;    // rgb, w = intensity
    float4 viewport;    // width, height, 1/width, 1/height
    float4 cameraRight;
    float4 cameraUp;
    float4x4 sunViewProj;
    float4 sunShadow;    // enabled, UV texel, world units per texel, depth per texel
    uint4 sceneCounts;   // local lights, belt volumes, belt light mask, hazard volumes
    float4 planet;       // world direction, sine of angular radius
    float4 fillDir;      // xyz = direction the fill comes from, w = star disc sharpness scale
    float4 fillColor;    // rgb = fill radiance
    float4 ambient;      // rgb = multiplier on sky ambient and reflections, w = strategic zoom 0–1
    float4x4 motionViewProj;  // this frame's view-projection without the temporal jitter
    float4x4 prevViewProj;    // last frame's, also without jitter
    float4 jitter;            // xy = this frame's sub-pixel offset in render pixels (x right, y down)
    float4 skyBand;           // xyz = gas band normal, w = floor kind (0 none, 1 galaxy, 2 nebula wall, 3 ringed giant)
    float4 skyFloor;          // xyz = bearing to the floor feature, w = angular radius (rad)
    float4 skyFloorColor;     // rgb = main colour, w = intensity
    float4 skyFloorAccent;    // rgb = accent colour
    float4 skyLayers;         // x = debris density, y = traffic density
    float4 eclipseMoon;       // xyz = direction, w = sine of angular radius
    float4 sunTransmission;  // rgb = transmitted key, w = sine of stellar radius
    float4 eclipseLight;      // xyz = exposed limb, w = visible fraction
    float4 bounceDir;         // xyz = direction, w = sine of angular radius
    float4 bounceColor;
    float4 nebula;            // near, log(far / near), slab blend, render mode
};

/// What opaque scene passes write: colour, screen motion to last frame (UV units, for MetalFX) and how much the
/// temporal upscaler should distrust history here (0 = trust it).
struct SceneOut {
    float4 color [[color(0)]];
    float2 motion [[color(1)]];
    float reactive [[color(2)]];
    float depth [[color(3)]];   // distance from the camera (world units), for soft particles and later passes
};

/// What an empty sky pixel holds in the scene-depth attachment.
constant float kSkyDepth = 1.0e6;

/// Transparent effects: colour, plus a reactive weight so blended light doesn't ghost. The motion attachment is
/// write-masked off for these pipelines.
struct EffectOut {
    float4 color [[color(0)]];
    float reactive [[color(2)]];
};

/// `weight` scales how strongly the effect overrides history: fast particles and beams near 1, slow layers that
/// follow the camera (ground decals, fog) lower so what's under them keeps its anti-aliasing.
static EffectOut effect(float4 c, float weight = 0.85) {
    EffectOut o;
    o.color = c;
    o.reactive = saturate(max(c.a, dot(c.rgb, float3(0.7)))) * weight;
    return o;
}

/// Screen motion from this frame's position to last frame's, in UV units (y down), from unjittered clip positions.
static float2 screenMotion(float4 current, float4 previous) {
    float2 a = current.xy / current.w, b = previous.xy / previous.w;
    return float2(b.x - a.x, a.y - b.y) * 0.5;
}

/// The same from a fragment's window position (jittered, in render pixels) and last frame's clip position.
static float2 fragmentMotion(float4 fragmentPosition, float4 previous, constant FrameUniforms& u) {
    float2 current = (fragmentPosition.xy - u.jitter.xy) * u.viewport.zw;
    float2 b = previous.xy / previous.w;
    return float2(b.x * 0.5 + 0.5, 0.5 - b.y * 0.5) - current;
}

struct ModelPointLight {
    float4 positionAndRange;
    float4 colorAndIntensity;
};

/// Clustered lighting (#158): the view is cut into screen tiles and exponential depth slices, and a compute pass
/// lists the lights touching each cluster, so a fragment loops over its own cluster's lights instead of a short,
/// capped list for the whole frame.
struct LightClusters {
    float4x4 view;
    float4 frustum;   // x, y = tan of the half field of view (horizontal, vertical), z = near, w = far (slices)
    uint4 grid;       // x, y = tiles, z = depth slices, w = lights in the frame
    float4 screen;    // x = tile size (pixels), y = slices / log(far / near), zw = render size (pixels)
};

constant uint kMaxLightsPerCluster = 128;

static uint lightCluster(float2 pixel, float3 world, constant LightClusters& c) {
    float depth = -(c.view * float4(world, 1)).z;
    uint slice = depth <= c.frustum.z ? 0u
               : min(uint(log(depth / c.frustum.z) * c.screen.y), c.grid.z - 1);
    uint2 tile = min(uint2(pixel / c.screen.x), c.grid.xy - 1);
    return (slice * c.grid.y + tile.y) * c.grid.x + tile.x;
}

constant uint kMaxLightsPerTile = 2048;

/// One 32-thread group per screen tile. The group first culls every light against the tile's four side planes, in
/// light order (a SIMD prefix sum keeps it), into a short list; then each thread takes one depth slice and tests that
/// list against its cluster's box. Lights arrive most influential first, so a full cluster keeps the ones that matter.
kernel void cluster_lights(constant LightClusters& c [[buffer(0)]],
                           const device float4* viewLights [[buffer(1)]],   // view-space centre, w = range
                           device uint* counts [[buffer(2)]],
                           device ushort* indices [[buffer(3)]],
                           device atomic_uint* busiest [[buffer(4)]],
                           uint2 tileID [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_threadgroup]]) {
    threadgroup ushort tileLights[kMaxLightsPerTile];
    if (tileID.x >= c.grid.x || tileID.y >= c.grid.y) return;
    // The tile's edges in NDC, a pixel wider each way: temporal jitter shifts geometry under the fixed pixel grid
    // by up to half a pixel.
    float2 lo = (float2(tileID) * c.screen.x - 1.0) / c.screen.zw;
    float2 hi = (float2(tileID + 1) * c.screen.x + 1.0) / c.screen.zw;
    float2 ndcLo = float2(lo.x * 2.0 - 1.0, 1.0 - hi.y * 2.0);
    float2 ndcHi = float2(hi.x * 2.0 - 1.0, 1.0 - lo.y * 2.0);
    float2 a = ndcLo * c.frustum.xy, b = ndcHi * c.frustum.xy;   // edge slopes: x = slope * depth
    float2 normLo = rsqrt(1.0 + a * a), normHi = rsqrt(1.0 + b * b);

    uint listed = 0;
    for (uint base = 0; base < c.grid.w; base += 32) {
        uint i = base + lane;
        bool inside = false;
        if (i < c.grid.w) {
            float4 light = viewLights[i];
            float depth = -light.z;
            // Signed distances to the side planes (positive inside).
            inside = (light.x - a.x * depth) * normLo.x >= -light.w && (b.x * depth - light.x) * normHi.x >= -light.w
                  && (light.y - a.y * depth) * normLo.y >= -light.w && (b.y * depth - light.y) * normHi.y >= -light.w;
        }
        uint slot = listed + simd_prefix_exclusive_sum(inside ? 1u : 0u);
        if (inside && slot < kMaxLightsPerTile) tileLights[slot] = ushort(i);
        listed += simd_sum(inside ? 1u : 0u);
    }
    listed = min(listed, kMaxLightsPerTile);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint slice = lane;
    if (slice >= c.grid.z) return;
    float sliceScale = 1.0 / c.screen.y;
    float near = slice == 0 ? 0.0 : c.frustum.z * exp(float(slice) * sliceScale);
    float far = slice == c.grid.z - 1 ? 1e9 : c.frustum.z * exp(float(slice + 1) * sliceScale);
    float reach = min(far, 1e6);
    float3 boxMin = float3(min(min(a * near, a * reach), min(b * near, b * reach)), -far);
    float3 boxMax = float3(max(max(a * near, a * reach), max(b * near, b * reach)), -near);

    uint cluster = (slice * c.grid.y + tileID.y) * c.grid.x + tileID.x;
    uint touching = 0;
    for (uint k = 0; k < listed; ++k) {
        uint i = tileLights[k];
        float4 light = viewLights[i];
        float3 gap = light.xyz - clamp(light.xyz, boxMin, boxMax);
        if (dot(gap, gap) <= light.w * light.w) {
            if (touching < kMaxLightsPerCluster) indices[cluster * kMaxLightsPerCluster + touching] = ushort(i);
            ++touching;
        }
    }
    counts[cluster] = min(touching, kMaxLightsPerCluster);
    atomic_fetch_max_explicit(busiest, touching, memory_order_relaxed);
}

struct BeltHazeVolume {
    float4 centerAndDensity;
    float4 axisAndScale;    // horizontal axis xz, inverse length and width
    float4 colorAndHeight;  // scattered light RGB, inverse height
};

struct HazardVolume {
    float4 startAndRadius;
    float4 endAndHeight;
    float4 colorAndDensity;
    float4 look;  // x = look (0 ion, 1 dust, 2 radiation, 3 storm, 4 well, 5 deposit), y = extinction scale,
                  // z = strength, w = seed
};

// ---------------------------------------------------------------------------------------------
// Noise helpers
// ---------------------------------------------------------------------------------------------

static float hash13(float3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.zyx + 31.32);
    return fract((p.x + p.y) * p.z);
}

static float3 hash33(float3 p) {
    p = fract(p * float3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.xxy + p.yxx) * p.zyx);
}

static float valueNoise(float3 p) {
    float3 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float n000 = hash13(i), n100 = hash13(i + float3(1, 0, 0));
    float n010 = hash13(i + float3(0, 1, 0)), n110 = hash13(i + float3(1, 1, 0));
    float n001 = hash13(i + float3(0, 0, 1)), n101 = hash13(i + float3(1, 0, 1));
    float n011 = hash13(i + float3(0, 1, 1)), n111 = hash13(i + float3(1, 1, 1));
    return mix(mix(mix(n000, n100, f.x), mix(n010, n110, f.x), f.y),
               mix(mix(n001, n101, f.x), mix(n011, n111, f.x), f.y), f.z);
}

static float fbm(float3 p) {
    float v = 0, a = 0.5;
    for (int i = 0; i < 6; i++) { v += a * valueNoise(p); p = p * 2.03 + 17.1; a *= 0.5; }
    return v;
}

static float2 hazardChord(float3 eye, float3 ray, HazardVolume cloud) {
    float3 a = cloud.startAndRadius.xyz;
    float3 b = cloud.endAndHeight.xyz;
    float r = cloud.startAndRadius.w * 1.05;
    float3 bounds = float3(r, cloud.endAndHeight.w, r);
    float3 inverse = select(float3(-1), float3(1), ray >= 0.0) / max(abs(ray), float3(1e-6));
    float3 nearPlane = (min(a, b) - bounds - eye) * inverse;
    float3 farPlane = (max(a, b) + bounds - eye) * inverse;
    float3 entry = min(nearPlane, farPlane);
    float3 exit = max(nearPlane, farPlane);
    return float2(max(0.0, max(entry.x, max(entry.y, entry.z))), min(exit.x, min(exit.y, exit.z)));
}

// `local` is the sample's offset from the footprint's axis in units of radius (xz) and height (y).
static float hazardEnvelope(float3 p, HazardVolume cloud, thread float& radius, thread float3& local) {
    float2 a = cloud.startAndRadius.xz;
    float2 span = cloud.endAndHeight.xz - a;
    float2 fromStart = p.xz - a;
    float along = saturate(dot(fromStart, span) / max(dot(span, span), 1e-6));
    float2 side = (fromStart - along * span) / cloud.startAndRadius.w;
    radius = length(side);
    float y = (p.y - cloud.startAndRadius.y) / cloud.endAndHeight.w;
    local = float3(side.x, y, side.y);
    return 1.0 - smoothstep(0.71, 1.045, length(float2(radius, y)));
}

static float hazardEnvelope(float3 p, HazardVolume cloud, thread float& radius) {
    float3 local;
    return hazardEnvelope(p, cloud, radius, local);
}

static bool isNebula(HazardVolume cloud) {
    return cloud.look.x < 4.0;
}

constexpr sampler nebulaClamp(coord::normalized, address::clamp_to_edge, filter::linear);
constexpr sampler nebulaRepeat(coord::normalized, address::repeat, filter::linear);

static float periodicNebulaNoise(float3 uv, float period, float seed) {
    float3 p = uv * period;
    float3 cell = floor(p);
    float3 t = fract(p);
    t = t * t * (3.0 - 2.0 * t);
    float values[8];
    for (uint i = 0; i < 8; ++i) {
        float3 corner = cell + float3(i & 1, (i >> 1) & 1, i >> 2);
        corner -= floor(corner / period) * period;
        values[i] = hash13(corner + seed);
    }
    return mix(mix(mix(values[0], values[1], t.x), mix(values[2], values[3], t.x), t.y),
               mix(mix(values[4], values[5], t.x), mix(values[6], values[7], t.x), t.y), t.z);
}

kernel void nebula_noise(constant float& mapSeed [[buffer(0)]],
                         texture3d<float, access::write> destination [[texture(0)]],
                         uint3 cell [[thread_position_in_grid]]) {
    float3 uv = (float3(cell) + 0.5) / destination.get_width();
    destination.write(float4(periodicNebulaNoise(uv, 7.0, mapSeed + 3.1),
                             periodicNebulaNoise(uv, 17.0, mapSeed + 19.3),
                             periodicNebulaNoise(uv, 32.0, mapSeed + 43.4),
                             periodicNebulaNoise(uv, 11.0, mapSeed + 28.4)), cell);
}

static float nebulaDensity(float3 p, HazardVolume cloud, float time, texture3d<float> noise) {
    float2 span = cloud.endAndHeight.xz - cloud.startAndRadius.xz;
    float2 at = p.xz - cloud.startAndRadius.xz;
    float2 side = at - span * saturate(dot(at, span) / max(dot(span, span), 1e-5));
    float altitude = (p.y - cloud.startAndRadius.y) / cloud.endAndHeight.w;
    float footprint = dot(side, side) / (cloud.startAndRadius.w * cloud.startAndRadius.w) + altitude * altitude;
    if (footprint > 1.34) return 0;
    float3 drift = float3(time * 0.75, -time * 0.11, time * 0.28);
    float3 q = p + drift;
    float3 uv = float3(q.x + q.z * 0.37, q.y + q.z * 0.07, q.z - q.x * 0.48)
        * float3(0.00125, 0.0049, 0.00215) + cloud.look.w * 0.11;
    float4 structure = noise.sample(nebulaRepeat, uv);
    float3 twist = (structure.arb - 0.5) * float3(0.14, 0.12, 0.17);
    float4 wisps = noise.sample(nebulaRepeat, uv + twist);
    float body = structure.r * 0.31 + wisps.r * 0.29 + wisps.g * 0.26 + wisps.b * 0.14;
    float filament = (1.0 - abs(wisps.a * 2.0 - 1.0)) * wisps.g;
    // Concentrate the medium in broken filaments. Coarse noise dissolves their ends before the hazard boundary.
    float envelope = 1.0 - smoothstep(0.04, 1.28, footprint + (0.53 - structure.r) * 0.79);
    float gas = smoothstep(0.37, 0.76, body + envelope * 0.07);
    float feather = smoothstep(0.36, 0.78, filament) * smoothstep(0.40, 0.68, wisps.b);
    return envelope * (gas * gas * 0.94 + 0.65 * feather) * cloud.colorAndDensity.w * cloud.look.y;
}

static float nebulaSunVisibility(float3 point, constant FrameUniforms& u, depth2d<float> shadow) {
    if (u.sunShadow.x == 0.0) return 1.0;
    float3 light = (u.sunViewProj * float4(point, 1)).xyz;
    float edge = max(abs(light.x), abs(light.y));
    if (edge >= 1.0 || light.z <= 0.0 || light.z >= 1.0) return 1.0;
    constexpr sampler compare(coord::normalized, address::clamp_to_edge, filter::linear, compare_func::less_equal);
    float2 uv = light.xy * float2(0.5, -0.5) + 0.5;
    float visibility = shadow.sample_compare(compare, uv, light.z - u.sunShadow.w);
    return mix(visibility, 1.0, smoothstep(0.82, 1.0, edge));
}

static float3 nebulaViewRay(float2 uv, constant FrameUniforms& u) {
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    ndc += u.jitter.xy * u.viewport.zw * float2(2, -2);
    float4 far = u.invViewProj * float4(ndc, 1, 1);
    return far.xyz - far.w * u.cameraPos.xyz; // unit view depth, rather than unit ray length
}

kernel void nebula_inject(constant FrameUniforms& u [[buffer(0)]],
                          constant HazardVolume* hazards [[buffer(1)]],
                          constant LightClusters& clusters [[buffer(2)]],
                          const device ModelPointLight* lights [[buffer(3)]],
                          const device uint* counts [[buffer(4)]], const device ushort* indices [[buffer(5)]],
                          constant float4& history [[buffer(6)]],
                          texture3d<float> noise [[texture(0)]], texture3d<float> previous [[texture(1)]],
                          depth2d<float> shadow [[texture(2)]], texture3d<float, access::write> output [[texture(3)]],
                          uint3 cell [[thread_position_in_grid]]) {
    float3 size = float3(output.get_width(), output.get_height(), output.get_depth());
    float2 uv = (float2(cell.xy) + 0.5) / size.xy;
    float3 ray = nebulaViewRay(uv, u);
    float3 viewDir = normalize(ray);
    float zJitter = history.w > 0 ? mix(0.22, 0.78, fract(history.z * 0.61803399 + hash13(float3(cell)))) : 0.5;
    float depth = u.nebula.x * exp((float(cell.z) + zJitter) / size.z * u.nebula.y);
    float3 p = u.cameraPos.xyz + ray * depth;
    float extinction = 0;
    float3 albedoSum = 0;
    float3 emission = 0;
    float opticalDepthToSun = 0;
    for (uint i = 0; i < u.sceneCounts.w; ++i) {
        HazardVolume cloud = hazards[i];
        if (!isNebula(cloud)) continue;
        float sigma = nebulaDensity(p, cloud, u.cameraPos.w, noise);
        if (sigma < 1e-5) continue;
        float3 tint = cloud.colorAndDensity.rgb;
        float gray = dot(tint, float3(0.22, 0.65, 0.13));
        float3 albedo = mix(float3(gray), tint, cloud.look.x == 1.0 ? 0.60 : 0.38);
        extinction += sigma;
        albedoSum += sigma * albedo;
        float span = cloud.startAndRadius.w * 0.26;
        opticalDepthToSun += span * (
            nebulaDensity(p + u.sunDir.xyz * span * 0.65, cloud, u.cameraPos.w, noise) +
            nebulaDensity(p + u.sunDir.xyz * span * 2.25, cloud, u.cameraPos.w, noise));
        if (cloud.look.x == 2.0) {
            emission += sigma * tint * (0.047 + 0.018 * sin(dot(p, float3(0.03, 0.04, 0.023)) + u.cameraPos.w));
        } else if (cloud.look.x == 3.0) {
            float3 cellID = floor(p / 100.0);
            float beat = u.cameraPos.w * 2.8 + hash13(cellID) * 13.0;
            float pulse = step(0.81, hash13(cellID + floor(beat) * 3.17 + cloud.look.w));
            float3 core = (fract(p / 100.0) - 0.5) * float3(1, 0.4, 1);
            emission += sigma * float3(0.52, 0.67, 1.0) * pulse
                * exp(-fract(beat) * 9.0 - dot(core, core) * 16.0) * 2.8;
        }
    }

    if (extinction < 1e-5) {
        output.write(float4(0), cell);
        return;
    }

    constexpr float g = 0.59;
    float sunAngle = dot(viewDir, u.sunDir.xyz);
    float phase = (1 - g * g) * pow(1 + g * g - 2 * g * sunAngle, -1.5);
    float selfShadow = exp(-opticalDepthToSun);
    float3 star = u.sunColor.rgb * u.sunColor.w * u.sunTransmission.rgb;
    float3 illumination = star * (0.022 + 0.063 * selfShadow * phase * nebulaSunVisibility(p, u, shadow));
    // Wide-angle secondary scattering fills the shadows softly. The key beam alone sees the hull shadow map.
    illumination += star * (1 - selfShadow) * 0.036 + u.fillColor.rgb * 0.032 + float3(0.019, 0.022, 0.029);

    uint cluster = lightCluster(uv * u.viewport.xy, p, clusters);
    uint count = min(counts[cluster], 12u);
    for (uint k = 0; k < count; ++k) {
        ModelPointLight light = lights[indices[cluster * kMaxLightsPerCluster + k]];
        float3 delta = light.positionAndRange.xyz - p;
        float d2 = dot(delta, delta);
        float r2 = light.positionAndRange.w * light.positionAndRange.w;
        float falloff = saturate(1.0 - d2 / max(r2, 1e-5));
        illumination += light.colorAndIntensity.rgb * (0.22 * light.colorAndIntensity.w
            * falloff * falloff / max(d2, 0.08 * r2));
    }
    float4 sample = float4((albedoSum * illumination + emission) / extinction,
                           extinction * (1.0 - u.nebula.z));
    if (history.w > 0.0) {
        float4 clip = u.prevViewProj * float4(p, 1);
        if (clip.w > history.x) {
            float2 oldUV = clip.xy / clip.w * float2(0.5, -0.5) + 0.5;
            float oldZ = log(clip.w / history.x) / history.y;
            if (all(oldUV >= 0.0) && all(oldUV <= 1.0) && oldZ <= 1.0) {
                float4 old = previous.sample(nebulaClamp, float3(oldUV, oldZ));
                float similarity = 1.0 - smoothstep(0.0, 0.7, abs(old.w - sample.w) / max(1e-5, sample.w));
                float contrast = length(old.rgb - sample.rgb) / max(0.035, length(sample.rgb));
                float weight = 0.80 * similarity * (1.0 - smoothstep(0.22, 0.66, contrast));
                sample = mix(sample, old, weight);
            }
        }
    }
    output.write(sample, cell);
}

kernel void nebula_integrate(constant FrameUniforms& u [[buffer(0)]],
                             texture3d<float, access::read> source [[texture(0)]],
                             texture3d<float, access::write> output [[texture(1)]],
                             uint2 column [[thread_position_in_grid]]) {
    float2 size = float2(source.get_width(), source.get_height());
    float rayScale = length(nebulaViewRay((float2(column) + 0.5) / size, u));
    float stride = exp(u.nebula.y / source.get_depth());
    float depth = u.nebula.x;
    float transmission = 1;
    float3 scatter = 0;
    for (uint z = 0; z < source.get_depth(); ++z) {
        uint3 index = uint3(column, z);
        float span = depth * (z == 0 ? stride : stride - 1.0) * rayScale;
        float4 sample = source.read(index);
        float next = exp(-sample.w * span);
        scatter += transmission * (1.0 - next) * sample.rgb;
        transmission *= next;
        output.write(float4(scatter, transmission), index);
        depth *= stride;
    }
}

static float4 sampleNebula(float2 pixel, float viewDepth, constant FrameUniforms& u, texture3d<float> nebula) {
    if (u.nebula.w <= 0 || viewDepth <= 0.0) return float4(0, 0, 0, 1);
    float z = log(max(viewDepth, u.nebula.x) / u.nebula.x) / u.nebula.y;
    float slices = nebula.get_depth();
    float2 uv = (pixel - u.jitter.xy) * u.viewport.zw;
    float4 integrated = nebula.sample(nebulaClamp, float3(uv, z - 0.5 / slices));
    float firstBoundary = u.nebula.x * exp(u.nebula.y / slices);
    return mix(float4(0, 0, 0, 1), integrated, saturate(viewDepth / firstBoundary));
}

/// One sample of a hazard's gas. `sigma` scales extinction, `gas` is light scattered toward the eye per unit of
/// opacity, and `glow` is light emitted per unit of base optical depth, so thin glowing gas still shines.
struct HazardSample {
    float sigma;
    float3 gas;
    float3 glow;
};

static HazardSample ionSample(float3 p, float radius, float3 color) {
    float3 foldBase = float3(p.x + p.z * 0.31, p.y + p.x * 0.14, p.z - p.x * 0.37);
    float billow = valueNoise(foldBase * float3(0.021, 0.030, 0.020) + 8.1);
    float3 rolled = foldBase + (billow - 0.5) * float3(22.0, 38.0, -28.0);
    float filament = valueNoise(rolled * float3(0.043, 0.080, 0.048) + 16.8);
    float grit = valueNoise((rolled + filament * 9.0) * float3(0.089, 0.124, 0.095));
    float layer = smoothstep(0.27, 0.73, billow * 0.64 + filament * 0.36);
    float ridge = smoothstep(0.53, 0.82, filament) * smoothstep(0.33, 0.77, grit * 0.62 + billow * 0.38);
    float rim = smoothstep(0.63, 0.93, radius) * (1.0 - smoothstep(0.93, 1.045, radius));
    HazardSample h;
    h.sigma = mix(0.21, 1.63, layer);
    h.gas = mix(float3(0.019, 0.015, 0.052), color * 0.24, saturate(layer * 0.54 + rim * 0.44));
    h.gas += float3(0.17, 0.28, 0.48) * ridge * (0.76 + rim * 0.46);
    h.glow = 0.0;
    return h;
}

// Dust: lumpy and absorbing, lit by the star on the side that faces it and brightest looking toward it.
static HazardSample dustSample(float3 p, float3 local, float3 direction, float3 color, constant FrameUniforms& u) {
    float billow = valueNoise(p * float3(0.017, 0.028, 0.017) + 2.3);
    float3 rolled = p + (billow - 0.5) * float3(34.0, 18.0, -30.0);
    float clump = valueNoise(rolled * float3(0.046, 0.070, 0.046) + 7.7);
    float grit = valueNoise(rolled * float3(0.14, 0.19, 0.14) + 11.4);
    float dense = smoothstep(0.34, 0.72, billow * 0.55 + clump * 0.45);
    // The side facing the star is brighter, graded across the whole cloud and broken up by the clumps.
    float towardSun = dot(local * float3(1, 0.5, 1), u.sunDir.xyz) + (clump - 0.5) * 0.5;
    float lit = mix(0.3, 1.0, smoothstep(-0.9, 0.9, towardSun)) * mix(1.0, 0.6, dense);
    float forward = pow(saturate(dot(direction, u.sunDir.xyz)), 5.0);
    float3 sun = u.sunColor.rgb * u.sunColor.w * u.sunTransmission.rgb;
    HazardSample h;
    h.sigma = mix(0.12, 1.95, dense) * mix(0.8, 1.15, grit);
    h.gas = color * (sun * (0.05 + 0.32 * forward) * lit + u.fillColor.rgb * 0.06) * mix(0.6, 1.0, grit);
    h.glow = 0.0;
    return h;
}

// Radiation: thin, self-lit gas. A hot core, slow upwelling and knots that pulse out of step.
static HazardSample radiationSample(float3 p, float3 local, float3 color, float time, float seed) {
    float core = 1.0 - smoothstep(0.0, 0.95, length(local));
    float swell = valueNoise(p * float3(0.026, 0.040, 0.026) + float3(0, time * -0.11, 0) + seed);
    float knots = valueNoise((p + swell * 30.0) * float3(0.075, 0.10, 0.075) + 4.4);
    float pulse = 0.6 + 0.4 * sin(time * 2.1 + knots * 11.0 + seed);
    float knot = smoothstep(0.6, 0.86, knots) * pulse;
    HazardSample h;
    h.sigma = mix(0.35, 1.25, swell);
    h.gas = color * 0.05 * swell;
    h.glow = color * (0.035 + 0.16 * core * core + 0.22 * knot) * mix(0.55, 1.2, swell)
           + float3(0.85, 1.0, 0.8) * pow(core, 5.0) * 0.12;
    return h;
}

// Plasma storm: dark turbulent gas, hot filaments and lightning that flashes through cells of the cloud.
static HazardSample stormSample(float3 p, float radius, float3 color, float time, float seed) {
    float3 churn = p + float3(sin(time * 0.31 + p.y * 0.02), 0, cos(time * 0.27 + p.x * 0.02)) * 9.0;
    float billow = valueNoise(churn * float3(0.024, 0.034, 0.024) + seed);
    float3 rolled = churn + (billow - 0.5) * float3(-36.0, 30.0, 34.0);
    float filament = valueNoise(rolled * float3(0.055, 0.09, 0.055) + 21.3);
    float layer = smoothstep(0.3, 0.75, billow * 0.6 + filament * 0.4);
    float ridge = smoothstep(0.58, 0.84, filament) * layer;

    float3 cell = floor(p / 64.0);
    float rate = 4.0 + hash13(cell + 3.1) * 3.0;
    float beat = time * rate + hash13(cell) * 13.0;
    float strike = step(0.93, hash13(cell + floor(beat) * 1.37 + seed));
    float3 inCell = fract(p / 64.0) - 0.5;
    float flash = strike * pow(1.0 - fract(beat), 3.0) * (1.0 - smoothstep(0.15, 0.5, length(inCell)));

    HazardSample h;
    h.sigma = mix(0.25, 1.7, layer);
    h.gas = mix(float3(0.030, 0.010, 0.026), color * 0.20, layer);
    h.glow = color * ridge * 0.11 + float3(1.0, 0.82, 1.0) * flash * 0.9 * (0.3 + layer)
           * (1.0 - smoothstep(0.85, 1.0, radius));
    return h;
}

// Gravity well: a flat spiral winding in toward a dark centre with a thin bright ring at its lip.
static HazardSample wellSample(float3 p, float3 local, float radius, float3 color, float time) {
    float angle = atan2(local.z, local.x);
    float wind = angle + 1.7 / (radius + 0.3) - time * 0.22;
    float wobble = valueNoise(p * float3(0.03, 0.05, 0.03) + 5.2);
    float arms = smoothstep(0.15, 0.95, 0.5 + 0.5 * cos(wind * 2.0 + wobble * 2.4));
    float body = arms * smoothstep(0.1, 0.3, radius) * (1.0 - smoothstep(0.4, 1.0, radius)) * mix(0.6, 1.2, wobble);
    // A small dark sphere at the centre, and a thin bright ring in the plane around it.
    float core = length(float2(radius, local.y * 0.24));
    float hole = smoothstep(0.05, 0.1, core);
    float lip = 1.0 - smoothstep(0.0, 0.065, length(float2(radius - 0.14, local.y * 0.24)));
    HazardSample h;
    h.sigma = mix(0.15, 1.5, body) * hole + (1.0 - hole) * 12.0;
    h.gas = color * 0.10 * body;
    h.glow = color * 0.13 * body + mix(color, float3(0.8, 0.85, 1.0), 0.6) * lip * 0.7 * hole;
    return h;
}

// Deposit: a low veil of mineral dust in the ore's colour, with slow glints.
static HazardSample depositSample(float3 p, float3 color, float time, float strength, bool thinDust) {
    float veil = valueNoise(p * float3(0.035, 0.06, 0.035) + 1.9);
    float glint = smoothstep(0.62, 0.92, valueNoise(p * 0.08 + float3(time * 0.12, time * 0.05, -time * 0.09)));
    HazardSample h;
    h.sigma = mix(0.2, 1.0, veil);
    h.gas = color * 0.08 * veil;
    h.glow = color * (0.012 * veil + glint * 0.07 * strength);
    if (thinDust) {
        float strands = smoothstep(0.28, 0.72, valueNoise(p * float3(0.052, 0.165, 0.069) + veil * 1.9));
        h.sigma *= strands * 0.32;
        h.glow *= strands * 0.16;
    }
    return h;
}

// At the strategic map scale, project the cloud's texture onto a thin slab.
static float4 nebulaSlab(float3 eye, float3 ray, float depth, HazardVolume cloud, float blend) {
    cloud.endAndHeight.w *= 0.17;
    float2 chord = hazardChord(eye, ray, cloud);
    float finish = min(depth, chord.y);
    if (finish <= chord.x) return float4(0, 0, 0, 1);
    float3 p = eye + ray * ((finish + chord.x) * 0.5);
    float radius;
    float envelope = hazardEnvelope(p, cloud, radius);
    float3 q = float3(p.x * 0.012, cloud.look.w, p.z * 0.025);
    float knots = valueNoise(q);
    float wisps = valueNoise(q * 2.4 + knots * 1.8);
    float density = envelope * smoothstep(0.31, 0.75, knots * 0.66 + wisps * 0.34);
    float transmission = exp(-cloud.colorAndDensity.w * cloud.look.y * density * (finish - chord.x) * 3.1 * blend);
    return float4(cloud.colorAndDensity.rgb * 0.13 * (1.0 - transmission), transmission);
}

// Integrate emission and extinction from the near side, stopping at the opaque surface.
static float3 hazardHaze(float3 color, float3 direction, float depth, constant FrameUniforms& u,
                     constant HazardVolume* clouds) {
    float3 scattered = 0.0;
    float transmission = 1.0;
    float time = u.cameraPos.w;
    for (uint i = 0; i < u.sceneCounts.w; ++i) {
        HazardVolume cloud = clouds[i];
        if (isNebula(cloud) && u.nebula.w != 0.0) {
            if (u.nebula.z > 0.0) {
                float4 slab = nebulaSlab(u.cameraPos.xyz, direction, depth, cloud, u.nebula.z);
                scattered += transmission * slab.rgb;
                transmission *= slab.a;
            }
            continue;
        }
        float2 chord = hazardChord(u.cameraPos.xyz, direction, cloud);
        float finish = min(depth, chord.y);
        if (finish <= chord.x) continue;
        uint look = uint(cloud.look.x + 0.5);
        float step = (chord.y - chord.x) / 10.0;
        // Offset the steps per pixel so thin features don't band into slices. The ion look keeps fixed steps.
        float jitter = look == 0 ? 0.0 : hash13(direction * 4093.0 + cloud.look.w) - 0.5;
        for (int j = 0; j < 10; ++j) {
            float start = max(chord.x, chord.x + (float(j) + jitter) * step);
            float span = min(step, finish - start);
            if (span <= 0.0) break;
            float3 point = u.cameraPos.xyz + direction * (start + span * 0.5);
            float radius;
            float3 local;
            float envelope = hazardEnvelope(point, cloud, radius, local);
            if (envelope < 0.001) continue;
            float3 drift = float3(time * -0.13, 0, time * 0.07);
            float3 p = point - cloud.startAndRadius.xyz + drift;
            float3 tint = cloud.colorAndDensity.rgb;
            HazardSample h;
            switch (look) {
                case 1: h = dustSample(p, local, direction, tint, u); break;
                case 2: h = radiationSample(p, local, tint, time, cloud.look.w); break;
                case 3: h = stormSample(p, radius, tint, time, cloud.look.w); break;
                case 4: h = wellSample(point - cloud.startAndRadius.xyz, local, radius, tint, time); break;
                case 5: h = depositSample(p, tint, time, cloud.look.z, u.nebula.w != 0.0); break;
                default: h = ionSample(p, radius, tint); break;
            }
            float base = span * cloud.colorAndDensity.w * envelope;
            float opacity = 1.0 - exp(-base * cloud.look.y * h.sigma);
            scattered += transmission * (opacity * h.gas + base * h.glow);
            transmission *= 1.0 - opacity;
        }
    }
    return color * transmission + scattered;
}

// Effects are already composited over the background, so apply extinction without adding a second layer of gas.
static float hazardTransmission(float3 world, float2 pixel, constant FrameUniforms& u,
                                constant HazardVolume* clouds, texture3d<float> nebula) {
    if (u.sceneCounts.w == 0) return 1.0;
    float3 offset = world - u.cameraPos.xyz;
    float depth = length(offset);
    float3 direction = offset / max(depth, 1e-5);
    float extinction = 0.0;
    float transmission = sampleNebula(pixel, (u.motionViewProj * float4(world, 1)).w, u, nebula).a;
    for (uint i = 0; i < u.sceneCounts.w; ++i) {
        HazardVolume cloud = clouds[i];
        if (isNebula(cloud) && u.nebula.w != 0.0) {
            if (u.nebula.z > 0.0) transmission *= nebulaSlab(u.cameraPos.xyz, direction, depth, cloud, u.nebula.z).a;
            continue;
        }
        float2 chord = hazardChord(u.cameraPos.xyz, direction, cloud);
        float span = min(depth, chord.y) - chord.x;
        if (span <= 0.0) continue;
        float radius;
        float nearGas = hazardEnvelope(u.cameraPos.xyz + direction * (chord.x + span * 0.24), cloud, radius);
        float farGas = hazardEnvelope(u.cameraPos.xyz + direction * (chord.x + span * 0.76), cloud, radius);
        extinction += span * (nearGas + farGas) * cloud.colorAndDensity.w * cloud.look.y * 0.42;
    }
    return exp(-extinction) * transmission;
}

static float3 beltSpace(float3 world, BeltHazeVolume volume) {
    float2 axis = volume.axisAndScale.xy;
    float2 side = float2(-axis.y, axis.x);
    return float3(dot(world.xz, axis) * volume.axisAndScale.z,
                  world.y * volume.colorAndHeight.w,
                  dot(world.xz, side) * volume.axisAndScale.w);
}

// Integrate a quadratic density profile over the visible part of the ray.
// The sky uses the entire chord. Opaque shading stops at the actual surface.
static float3 beltHaze(float3 color, float3 direction, float depth, constant FrameUniforms& u,
                       constant BeltHazeVolume* volumes, constant ModelPointLight* lights) {
    float total = 0.0;
    float3 scatter = 0.0;
    float3 localScatter = 0.0;
    for (uint i = 0; i < u.sceneCounts.y; ++i) {
        BeltHazeVolume volume = volumes[i];
        float3 origin = beltSpace(u.cameraPos.xyz - volume.centerAndDensity.xyz, volume);
        float3 ray = beltSpace(direction, volume);
        float a = dot(ray, ray);
        float closest = -dot(origin, ray) / a;
        float3 offset = origin + ray * closest;
        float peak = 1.0 - dot(offset, offset);
        if (peak <= 0.0) continue;
        float radius = sqrt(peak / a);
        float entry = max(0.0, closest - radius);
        float exit = min(depth, closest + radius);
        if (exit <= entry) continue;
        float start = entry - closest;
        float end = exit - closest;
        float density = max(0.0, peak - a * (start * start + start * end + end * end) / 3.0);
        // Modulate a ray's whole chord together so adding distance never removes dust.
        float variation = mix(0.62, 1.38, valueNoise(offset * float3(10.0, 4.0, 5.0) + 13.0));
        float densityScale = variation * volume.centerAndDensity.w;
        float opticalDepth = (exit - entry) * density * densityScale;
        total += opticalDepth;
        scatter += opticalDepth * volume.colorAndHeight.rgb;

        // Sample only the overlap between this visible dust chord and a combat light's sphere.
        // Two Gaussian samples keep the narrow glow tied to the source even on long sky rays.
        for (uint j = 0, mask = u.sceneCounts.z; mask != 0; ++j, mask >>= 1) {
            if (!(mask & 1)) continue;
            ModelPointLight light = lights[j];
            float3 toLight = light.positionAndRange.xyz - u.cameraPos.xyz;
            float lightCenter = dot(toLight, direction);
            float3 miss = toLight - direction * lightCenter;
            float missSquared = dot(miss, miss);
            float rangeSquared = light.positionAndRange.w * light.positionAndRange.w;
            if (missSquared >= rangeSquared) continue;
            float extent = sqrt(rangeSquared - missSquared);
            float begin = max(entry, lightCenter - extent);
            float finish = min(exit, lightCenter + extent);
            if (finish <= begin) continue;
            float span = finish - begin;
            float middle = (begin + finish) * 0.5;
            float2 samples = middle + float2(-0.288675, 0.288675) * span;
            float2 delta = samples - lightCenter;
            float2 fraction = (missSquared + delta * delta) / rangeSquared;
            float2 falloff = (1.0 - fraction) * (1.0 - fraction) / (0.085 + fraction);
            float3 p0 = origin + ray * samples.x;
            float3 p1 = origin + ray * samples.y;
            float2 rho = max(0.0, 1.0 - float2(dot(p0, p0), dot(p1, p1)));
            float before = middle - closest;
            float frontDensity = max(0.0, peak - a * (start * start + start * before + before * before) / 3.0);
            float transmission = exp(-densityScale * (middle - entry) * frontDensity);
            float3 world = u.cameraPos.xyz + direction * middle - volume.centerAndDensity.xyz;
            float2 axis = volume.axisAndScale.xy;
            float3 filaments = float3(dot(world.xz, axis), world.y, dot(world.xz, float2(-axis.y, axis.x)));
            float grain = valueNoise(filaments * float3(0.026, 0.128, 0.082) + 6.3);
            float clumps = mix(0.36, 1.58, smoothstep(0.20, 0.74, grain));
            float energy = light.colorAndIntensity.w / rangeSquared;
            localScatter += light.colorAndIntensity.rgb * energy * transmission
                * (0.108 * densityScale * clumps * span * dot(rho, falloff));
        }
    }
    if (total <= 0.0) return color;
    float phase = dot(direction, u.sunDir.xyz) * 0.5 + 0.5;
    float3 sunlight = mix(float3(0.70, 0.82, 1.0), u.sunColor.rgb * 1.30, phase * phase);
    float transmission = exp(-total);
    if (u.eclipseMoon.w > 0.0) {
        float3 towardLimb = u.eclipseLight.xyz;
        // Forward scattering from the remaining solar crescent through the dust filaments.
        float3 tangent = normalize(cross(towardLimb, float3(0, 1, 0)));
        float2 radial = float2(dot(direction, tangent), dot(direction, cross(tangent, towardLimb)));
        float angle = atan2(radial.y, radial.x);
        float2 spokes = float2(cos(angle), sin(angle));
        float filament = pow(valueNoise(float3(spokes * 12.0, u.sunDir.w)), 4.0);
        float forward = pow(saturate(dot(direction, towardLimb)), 15.0);
        localScatter += u.sunColor.rgb * u.sunColor.w * u.eclipseLight.w
            * filament * forward * (1.0 - transmission) * 0.70;
        sunlight = mix(sunlight * 0.50, sunlight * u.sunTransmission.rgb, phase * phase);
    }
    float peak = max(localScatter.r, max(localScatter.g, localScatter.b));
    return mix(scatter * sunlight / total, color, transmission) + localScatter / (1.0 + 6.0 * peak);
}

// ---------------------------------------------------------------------------------------------
// Backdrop: starfield, interstellar dust and a distant ice moon on world-space view rays.
// ---------------------------------------------------------------------------------------------

struct BackdropOut {
    float4 position [[position]];
    float2 ndc;
};

vertex BackdropOut backdrop_vertex(uint vid [[vertex_id]]) {
    float2 p = float2((vid << 1) & 2, vid & 2) * 2.0 - 1.0;
    BackdropOut o;
    o.position = float4(p, 1, 1);
    o.ndc = p;
    return o;
}

static float3 starLayer(float3 dir, float scale, float density, float seed) {
    float3 p = dir * scale + seed;
    float3 cell = floor(p);
    float3 local = fract(p);
    float3 rnd = hash33(cell);
    if (rnd.x > density) return 0;
    float3 starPos = 0.2 + 0.6 * hash33(cell + 7.7);
    float d = length(local - starPos);
    float size = 0.10 + 0.12 * rnd.y;
    float intensity = 1.0 - smoothstep(0.0, size, d);
    intensity *= intensity;
    float temp = rnd.z;
    float3 tint = mix(float3(1.0, 0.75, 0.55), float3(0.65, 0.8, 1.0), temp);
    return tint * intensity * (0.6 + 6.0 * pow(rnd.y, 8.0));
}

static float3 iceMoon(float3 sky, float3 dir, constant FrameUniforms& u) {
    // A sky object at infinity. Changing the map seed moves it around the system without
    // introducing a terrain feature or letting camera panning drag it across the stars.
    float longitude = u.sunDir.w * 0.13 - 0.77;
    float3 center = normalize(float3(sin(longitude), -0.28, -cos(longitude)));
    constexpr float radius = 0.229;
    float along = dot(dir, center);
    float altitude = sqrt(max(1.0 - along * along, 0.0)) - radius;
    float edgeWidth = max(fwidth(altitude), 0.0002);
    if (along <= 0.0 || altitude > 0.045) return sky;

    float3 limb = (dir * along - center) / max(radius + altitude, 0.0001);
    float backlight = smoothstep(-0.28, 0.45, dot(limb, u.sunDir.xyz));
    float3 iceBlue = float3(0.075, 0.22, 0.42);
    float outerGlow = exp(-max(altitude, 0.0) * 155.0);
    float3 atmosphere = iceBlue * backlight * outerGlow * 0.42;
    float coverage = 1.0 - smoothstep(-edgeWidth, edgeWidth, altitude);
    if (coverage <= 0.0) return sky + atmosphere;

    float depth = sqrt(max(along * along + radius * radius - 1.0, 0.0));
    float3 normal = normalize(dir * (along - depth) - center);
    float daylight = pow(saturate(dot(normal, u.sunDir.xyz)), 0.69);
    float3 terrain = normal * float3(9.0, 11.0, 8.0) + u.sunDir.w * 1.17;
    float ridges = 1.0 - abs(fbm(terrain) * 2.0 - 1.0);
    float shelves = smoothstep(0.40, 0.54, fbm(terrain * 0.55 + 12.0));
    float grit = valueNoise(terrain * 7.2 + 21.0);
    float3 stone = mix(float3(0.036, 0.046, 0.058), float3(0.19, 0.23, 0.27), shelves);

    // Keep crater centers far enough inside their cells that their rims never meet a cell boundary.
    float3 impacts = normal * 24.0 + u.sunDir.w;
    float3 centerOffset = 0.32 + 0.36 * hash33(floor(impacts));
    float3 fromImpact = fract(impacts) - centerOffset;
    float distance = length(fromImpact);
    float basin = 1.0 - smoothstep(0.095, 0.165, distance);
    float rampart = smoothstep(0.115, 0.17, distance) * (1.0 - smoothstep(0.17, 0.22, distance));
    float material = mix(0.50, 1.02, ridges) + (grit - 0.5) * 0.36;
    material *= 1.0 - basin * 0.44 + rampart * dot(fromImpact, u.sunDir.xyz) * 2.1;
    float3 surface = stone * material * daylight * u.sunColor.rgb * 0.84;
    surface += float3(0.0006, 0.0013, 0.0038);
    // Independent scales for the thin inner rim and diffuse exterior scattering.
    surface += iceBlue * backlight * pow(1.0 - saturate(-dot(normal, dir)), 5.0) * 0.55;
    return mix(sky + atmosphere, surface, coverage);
}

// Spherical atmosphere in units of body radius. The transmittance and isotropic
// higher-order terms follow Hillaire 2020; only the final view integral runs on screen.
constant float atmosphereTop = 1.075;
constant float atmosphereH = 0.39449335; // sqrt(atmosphereTop² - 1)
constant float3 rayleighBeta(0.145, 0.335, 0.79);
constant float mieBeta = 0.32;
constant float mieExtinction = 0.37;
constant float atmospherePi = 3.14159265;

static float2 shellRoots(float radius, float mu, float shell) {
    float b = radius * mu;
    float discriminant = b * b + shell * shell - radius * radius;
    float root = sqrt(max(0.0, discriminant));
    return discriminant >= 0.0 ? float2(-b - root, -b + root) : float2(1e9, -1e9);
}

static float2 atmosphereDensity(float radius) {
    return exp(-max(0.0, radius - 1.0) / float2(0.018, 0.0045));
}

static float3 atmosphereExtinction(float2 density) {
    return rayleighBeta * density.x + mieExtinction * density.y;
}

// The cosine-to-distance mapping gives extra texels to nearly tangent rays.
static float2 transmittanceUV(float radius, float mu) {
    float rho = sqrt(max(0.0, radius * radius - 1.0));
    float d = max(0.0, shellRoots(radius, mu, atmosphereTop).y);
    float low = atmosphereTop - radius;
    return saturate(float2((d - low) / max(1e-5, rho + atmosphereH - low), rho / atmosphereH));
}

static float3 sunThroughAtmosphere(float radius, float mu, float sunRadius,
                                  texture2d<float> trans, sampler linearSampler) {
    float horizon = -sqrt(max(0.0, 1.0 - 1.0 / (radius * radius)));
    float penumbra = smoothstep(horizon - sunRadius, horizon + sunRadius, mu);
    return penumbra * trans.sample(linearSampler, transmittanceUV(radius, max(mu, horizon))).rgb;
}

struct AtmosphereSample {
    float3 light = 0.0;
    float3 transmission = 1.0;
};

static AtmosphereSample atmosphereAlongRay(float3 ray, float3 center, float radius, float stop,
                                           constant FrameUniforms& u, texture2d<float> trans,
                                           texture2d<float> multi, sampler linearSampler) {
    AtmosphereSample result;
    float mu = -dot(ray, center);
    float2 shell = shellRoots(1.0 / radius, mu, atmosphereTop);
    float begin = max(0.0, shell.x);
    float finish = min(stop / radius, shell.y);
    if (finish <= begin) return result;

    float cosTheta = dot(ray, u.sunDir.xyz);
    float rayleighPhase = 0.75 * (1.0 + cosTheta * cosTheta);
    constexpr float g = 0.89;
    float miePhase = (1.0 - g * g) / pow(max(0.0121, 1.0 + g * g - 2.0 * g * cosTheta), 1.5);
    constexpr int steps = 20;
    float stepSize = (finish - begin) / steps;
    for (int i = 0; i < steps; ++i) {
        float3 p = ray * (begin + (float(i) + 0.5) * stepSize) - center / radius;
        float r = max(1.0, length(p));
        float muSun = dot(p, u.sunDir.xyz) / r;
        float2 density = atmosphereDensity(r);
        float3 scattering = rayleighBeta * density.x + mieBeta * density.y;
        float3 direct = (rayleighBeta * density.x * rayleighPhase + mieBeta * density.y * miePhase)
            * sunThroughAtmosphere(r, muSun, u.sunTransmission.w, trans, linearSampler);
        float2 multiUV = saturate(float2(muSun * 0.5 + 0.5, (r - 1.0) / (atmosphereTop - 1.0)));
        float3 source = direct + scattering * multi.sample(linearSampler, multiUV).rgb;
        float3 extinction = atmosphereExtinction(density);
        float3 stepTransmission = exp(-extinction * stepSize);
        result.light += result.transmission * source * (1.0 - stepTransmission) / max(extinction, 1e-5);
        result.transmission *= stepTransmission;
    }
    result.light *= u.sunColor.rgb * u.sunColor.w;
    return result;
}

static float solarSurfaceLight(float cosine, float starRadius) {
    // Disc-averaged Lambert lighting around the terminator, with a finite penumbra.
    float edge = saturate((cosine + starRadius) / max(2.0 * starRadius, 1e-5));
    return max(cosine, 0.0) + starRadius * edge * (1.0 - edge) * 0.5;
}

static float3 eclipseMoon(float3 sky, float3 ray, constant FrameUniforms& u,
                          texture2d<float> trans, texture2d<float> multi, sampler linearSampler) {
    float3 center = u.eclipseMoon.xyz;
    float radius = u.eclipseMoon.w;
    float along = dot(ray, center);
    float impact = length(cross(ray, center));
    float width = max(fwidth(impact), 0.00005);
    if (along <= 0.0 || impact > radius * atmosphereTop + width) return sky;

    float coverage = 1.0 - smoothstep(radius - width * 0.6, radius + width * 0.6, impact);
    float hit = along - sqrt(max(0.0, radius * radius - impact * impact));
    float3 surfaceWithAir = 0.0;
    if (coverage > 0.0) {
        float3 normal = normalize(ray * hit - center);
        float day = solarSurfaceLight(dot(normal, u.sunDir.xyz), u.sunTransmission.w);
        float3 terrain = normal * 17.0 + u.sunDir.w;
        float stone = 0.4 + 0.6 * fbm(terrain);
        float3 albedo = mix(float3(0.075, 0.094, 0.13), float3(0.30, 0.32, 0.35), stone);
        float3 surface = albedo * (0.003 + day * u.sunColor.rgb * u.sunColor.w);
        AtmosphereSample front = atmosphereAlongRay(ray, center, radius, hit, u, trans, multi, linearSampler);
        surfaceWithAir = surface * front.transmission + front.light;
        if (coverage >= 1.0) return surfaceWithAir;
    }
    AtmosphereSample shell = atmosphereAlongRay(ray, center, radius, 2.0, u, trans, multi, linearSampler);
    return mix(sky * shell.transmission + shell.light, surfaceWithAir, coverage);
}

static float3 planetBackdrop(float3 sky, float3 ray, constant FrameUniforms& u,
                             texture2d<float> trans, texture2d<float> multi, sampler linearSampler) {
    float radius = u.planet.w;
    float along = dot(ray, u.planet.xyz);
    float impact = sqrt(max(1.0 - along * along, 0.0));
    float height = impact - radius;
    float pixel = max(fwidth(height), 0.00015);
    if (along <= 0.0 || impact > radius * atmosphereTop + pixel) return sky;

    float coverage = 1.0 - smoothstep(-pixel, pixel, height);
    if (coverage < 1.0) {
        AtmosphereSample shell = atmosphereAlongRay(ray, u.planet.xyz, radius, 2.0, u, trans, multi, linearSampler);
        sky = sky * shell.transmission + shell.light;
    }
    if (coverage <= 0.0) return sky;

    float chord = sqrt(max(radius * radius - impact * impact, 0.0));
    float3 normal = (ray * (along - chord) - u.planet.xyz) / radius;
    float daylight = solarSurfaceLight(dot(normal, u.sunDir.xyz), u.sunTransmission.w);
    float3 terrain = normal * 7.4 + u.sunDir.w * 0.13;
    float shelves = smoothstep(0.48, 0.60, fbm(terrain));
    float3 ocean = float3(0.003, 0.013, 0.031);
    float3 land = float3(0.035, 0.054, 0.063);
    float3 surface = mix(ocean, land, shelves);

    // Advect the cloud field around the globe, then light it separately from the surface.
    float3 cloudsAt = terrain * float3(1.3, 2.6, 1.3);
    float flow = fbm(cloudsAt * 0.48 + 9.4);
    float swirls = fbm(cloudsAt + float3(flow * 4.4, flow * 1.8, 0.0));
    float clouds = smoothstep(0.43, 0.66, swirls);
    surface = mix(surface, float3(0.24, 0.30, 0.38), clouds * 0.75);
    surface *= pow(daylight, 0.80) * u.sunColor.rgb * 0.78;
    surface += mix(ocean, land, shelves) * 0.045 + float3(0.0009, 0.0016, 0.004);

    AtmosphereSample front = atmosphereAlongRay(ray, u.planet.xyz, radius, along - chord, u, trans, multi, linearSampler);
    return mix(sky, surface * front.transmission + front.light, coverage);
}

/// The sky's broad emission clouds and the dust filaments absorbing starlight: rgb is the light, a the share of
/// starlight that gets through. A function of view direction alone, so it's baked once per map into a cubemap.
/// An orthonormal frame around the floor feature's bearing `c`: x runs level across the sky, y up through it.
static void floorBasis(float3 c, thread float3& x, thread float3& y) {
    x = normalize(cross(float3(0, 1, 0), c));
    y = cross(c, x);
}

/// An edge-on galactic disk: bright bulging core, arms fading along the disk, and a dark dust lane through its
/// middle. rgb = light, a = how much starlight gets through.
static float4 skyGalaxy(float3 dir, constant FrameUniforms& u) {
    float3 c = u.skyFloor.xyz, x, y;
    floorBasis(c, x, y);
    float along = dot(dir, c);
    if (along <= 0.0) return float4(0, 0, 0, 1);
    // Tilt the disk a little off level so it doesn't read as a horizon line.
    float a = atan2(dot(dir, x), along), b = atan2(dot(dir, y), along);
    float tilt = 0.18;
    float ax = a * cos(tilt) + b * sin(tilt), ay = -a * sin(tilt) + b * cos(tilt);
    float r = u.skyFloor.w;
    float3 p = float3(ax * 9.0 / r, ay * 30.0 / r, u.sunDir.w * 0.37);
    float clumps = fbm(p * float3(1.0, 0.35, 1.0));
    float thickness = r * (0.055 + 0.05 * exp(-abs(ax) / (r * 0.35)));
    float disk = exp(-abs(ay) / thickness) * exp(-abs(ax) / (r * 0.55));
    float core = exp(-(ax * ax + 3.5 * ay * ay) / (r * r * 0.018));
    float lane = exp(-pow(ay / (thickness * 0.32) - (clumps - 0.5) * 1.2, 2.0)) * smoothstep(0.0, r * 0.08, abs(ax) + r * 0.02);
    float3 arms = u.skyFloorAccent.rgb * disk * (0.35 + 1.1 * smoothstep(0.35, 0.75, clumps));
    float3 bulge = u.skyFloorColor.rgb * (core * 2.2 + disk * 0.25);
    float3 light = (arms + bulge) * (1.0 - 0.85 * lane) * u.skyFloorColor.w * 0.1;
    return float4(light, 1.0 - 0.7 * lane * disk);
}

/// A wall of emission gas filling one side of the lower sky, its rims lit in the accent colour.
static float4 skyNebulaWall(float3 dir, constant FrameUniforms& u) {
    float3 c = u.skyFloor.xyz;
    float angle = acos(clamp(dot(dir, c), -1.0, 1.0));
    float r = u.skyFloor.w;
    float3 p = dir * (4.0 / max(r, 0.2)) + u.sunDir.w * float3(0.31, 0.17, 0.53);
    float warp = fbm(p * 0.7);
    float density = fbm(p + warp * 1.6);
    float reach = 1.0 - smoothstep(r * (0.45 + 0.4 * warp), r * (1.1 + 0.3 * warp), angle);
    float body = smoothstep(0.38, 0.72, density) * reach;
    float rim = smoothstep(0.46, 0.56, density) * (1.0 - smoothstep(0.56, 0.7, density)) * reach;
    // Pillars and knots catch more light on the side toward the star.
    float lit = 0.55 + 0.45 * saturate(dot(dir - c, u.sunDir.xyz) * 2.0 + 0.5);
    float3 light = (u.skyFloorColor.rgb * body * (0.4 + 0.8 * density) + u.skyFloorAccent.rgb * rim * 0.8) * lit;
    return float4(light * u.skyFloorColor.w * 0.09, 1.0 - 0.75 * body);
}

/// A banded gas giant lit by the map's star, with a ring system tilted across it. a = 0 over the disc (opaque).
static float4 skyRingedGiant(float3 dir, constant FrameUniforms& u,
                             texture2d<float> trans, texture2d<float> multi, sampler linearSampler) {
    float3 c = u.skyFloor.xyz, x, y;
    floorBasis(c, x, y);
    float radius = sin(u.skyFloor.w);   // planet at unit distance
    // Spin axis: mostly up through the disc, tipped toward the viewer's side.
    float3 axis = normalize(y * 0.92 + x * 0.25 - c * 0.3);
    float3 sun = u.sunDir.xyz;
    float4 out = float4(0, 0, 0, 1);

    float along = dot(dir, c);
    float impact2 = max(0.0, 1.0 - along * along);
    float hitT = 1e9;
    if (along > 0.0 && impact2 < radius * radius) {
        hitT = along - sqrt(radius * radius - impact2);
        float3 n = normalize(dir * hitT - c);
        float latitude = dot(n, axis);
        float bands = fbm(float3(latitude * 14.0, latitude * 3.0 + u.sunDir.w, 0.5) + n * 1.3);
        float3 cloud = mix(u.skyFloorColor.rgb * 0.55, u.skyFloorColor.rgb * 1.25, smoothstep(0.3, 0.7, bands));
        float day = solarSurfaceLight(dot(n, sun), u.sunTransmission.w);
        float limb = pow(1.0 - saturate(-dot(n, dir)), 3.0);
        float3 lit = cloud * day * u.sunColor.rgb * 0.16 + u.skyFloorAccent.rgb * limb * day * 0.03;
        // The rings' shadow on the disc: a dark band where the sun ray from this point crosses the rings.
        float3 surface = dir * hitT;
        float denom = dot(sun, axis);
        if (abs(denom) > 1e-3) {
            float t = dot(c - surface, axis) / denom;
            float rho = length(surface + sun * t - c) / radius;
            if (t > 0.0 && rho > 1.35 && rho < 2.3) lit *= 0.35;
        }
        out = float4(lit * u.skyFloorColor.w, 0);
    }
    float denom = dot(dir, axis);
    if (abs(denom) > 1e-4) {
        float t = dot(c, axis) / denom;
        float3 hit = dir * t;
        float rho = length(hit - c) / radius;
        if (t > 0.0 && rho > 1.35 && rho < 2.3) {
            float grooves = 0.55 + 0.45 * sin(rho * 61.0) * sin(rho * 17.0 + 1.3);
            float gap = 1.0 - exp(-pow((rho - 1.86) * 28.0, 2.0));
            float density = grooves * gap * smoothstep(1.35, 1.45, rho) * (1.0 - smoothstep(2.15, 2.3, rho));
            // In the planet's shadow behind it (from the star).
            float3 toPlanet = c - hit;
            float behind = dot(toPlanet, -sun);
            float starSpan = max(0.0001, abs(behind) * u.sunTransmission.w);
            float closest = length(toPlanet + sun * behind);
            float shadow = behind < 0.0 ? smoothstep(radius - starSpan, radius + starSpan, closest) : 1.0;
            float3 ring = u.skyFloorAccent.rgb * u.sunColor.rgb * density * shadow * 0.07 * u.skyFloorColor.w;
            float cover = density * 0.8;
            if (t < hitT) out = float4(mix(out.rgb, ring, cover), out.a * (1.0 - cover));
            else if (out.a > 0.5) out = float4(out.rgb + ring, 1.0 - cover);
        }
    }
    if (along > 0.0 && impact2 < radius * radius * atmosphereTop * atmosphereTop) {
        AtmosphereSample shell = atmosphereAlongRay(dir, c, radius, hitT, u, trans, multi, linearSampler);
        out = float4(out.rgb * shell.transmission + shell.light * u.skyFloorColor.w * 0.24,
                     out.a * dot(shell.transmission, float3(0.2126, 0.7152, 0.0722)));
    }
    return out;
}

static float4 skyFloor(float3 dir, constant FrameUniforms& u,
                       texture2d<float> trans, texture2d<float> multi, sampler linearSampler) {
    int kind = int(u.skyBand.w + 0.5);
    if (kind == 1) return skyGalaxy(dir, u);
    if (kind == 2) return skyNebulaWall(dir, u);
    if (kind == 3) return skyRingedGiant(dir, u, trans, multi, linearSampler);
    return float4(0, 0, 0, 1);
}

static float4 skyGas(float3 dir, constant FrameUniforms& u,
                     texture2d<float> trans, texture2d<float> multi, sampler linearSampler) {
    float seed = u.sunDir.w;
    float3 drift = float3(seed, seed * 1.37, -seed * 0.71);
    float3 bandNormal = length_squared(u.skyBand.xyz) > 0.0 ? u.skyBand.xyz : normalize(float3(0.70, 0.65, 0.36));
    float latitude = dot(dir, bandNormal);
    float billow = fbm(dir * 4.4 + drift);
    float band = exp(-pow((latitude + (billow - 0.46) * 0.35) * 5.0, 2.0));
    float3 field = dir * 13.0 + drift + bandNormal * (billow * 2.7);
    float filament = fbm(field);
    float cloud = band * smoothstep(0.32, 0.71, billow);
    float dust = band * smoothstep(0.39, 0.70, filament + (billow - 0.38) * 0.25);
    float3 warmCloud = float3(0.106, 0.043, 0.034);
    float3 coolCloud = float3(0.021, 0.076, 0.108);
    float3 gas = mix(warmCloud, coolCloud, smoothstep(0.35, 0.66, filament));
    float3 col = float3(0.0012, 0.0022, 0.0048) + gas * cloud * (0.55 + 0.55 * filament) * (1.0 - 0.72 * dust);
    float4 floor = skyFloor(dir, u, trans, multi, linearSampler);
    float through = 1.0 - 0.82 * dust;
    return float4(col * floor.a + floor.rgb, through * floor.a);
}

static float3 skyStars(float3 dir, float seed) {
    float3 stars = starLayer(dir, 260.0, 0.12, seed) * 0.58;
    stars += starLayer(dir, 120.0, 0.065, seed + 3.1) * 1.0;
    stars += starLayer(dir, 50.0, 0.022, seed + 9.4) * 1.55;
    return stars;
}

/// The moon or planet over a sky colour; both are lit by the map's star.
static float3 skyBody(float3 sky, float3 dir, constant FrameUniforms& u,
                      texture2d<float> trans, texture2d<float> multi, sampler linearSampler) {
    return u.planet.w > 0.0 ? planetBackdrop(sky, dir, u, trans, multi, linearSampler) : iceMoon(sky, dir, u);
}

/// Debris drifting in two layers below the battle plane (parallax as the camera pans), and slow navigation lights on
/// far traffic lanes beneath them. Returns the debris coverage; `hit` is where the covering layer was struck.
static float lowerLayers(thread float3& col, float3 dir, constant FrameUniforms& u, thread float3& hit) {
    hit = float3(0);
    float debris = u.skyLayers.x, traffic = u.skyLayers.y;
    if (dir.y > -0.02 || (debris <= 0.0 && traffic <= 0.0)) return 0.0;
    float3 eye = u.cameraPos.xyz;
    float time = u.cameraPos.w;
    float cover = 0.0;

    if (traffic > 0.0) {
        float depth = 5200.0;
        float t = (eye.y + depth) / -dir.y;
        float3 p = eye + dir * t;
        float cell = 1400.0;
        // Lanes run along x; each light crawls along its lane, and only some lanes carry traffic.
        float lane = floor(p.z / cell);
        float laneSeed = hash13(float3(lane, 7.1, u.sunDir.w));
        if (laneSeed < traffic * 0.8) {
            float speed = (laneSeed - 0.5) * 60.0;
            float spacing = 900.0 + 900.0 * laneSeed;
            float along = p.x - time * speed;
            float slot = floor(along / spacing);
            float3 h = hash33(float3(slot, lane, 3.3));
            float2 offset = float2(along - (slot + 0.3 + 0.4 * h.x) * spacing, p.z - (lane + 0.5) * cell - (h.y - 0.5) * 300.0);
            float angular = length(offset) / t;
            float blink = h.z > 0.6 ? step(0.85, fract(time * 0.7 + h.x * 3.0)) : 0.65 + 0.35 * sin(time * 1.3 + h.y * 6.3);
            float3 tint = h.z > 0.85 ? float3(1.0, 0.25, 0.15) : (h.z > 0.6 ? float3(1.0, 0.95, 0.85) : float3(1.0, 0.7, 0.35));
            col += tint * exp(-pow(angular / 0.0011, 2.0)) * blink * 0.9;
        }
    }

    if (debris > 0.0) {
        float3 sun = u.sunDir.xyz;
        for (int layer = 0; layer < 2; layer++) {
            float depth = layer == 0 ? 700.0 : 1900.0;
            float cell = layer == 0 ? 120.0 : 300.0;
            float t = (eye.y + depth) / -dir.y;
            float3 p = eye + dir * t;
            // Each rock sits well inside its own cell (centre 0.2–0.8 across, reach under 0.22), so one lookup does.
            float2 cellID = floor(p.xz / cell);
            float fade = exp(-t / 9000.0);
            {
                float3 h = hash33(float3(cellID, float(layer) * 11.0 + u.sunDir.w));
                if (h.z > debris * 0.45) continue;
                float2 center = (cellID + 0.2 + 0.6 * h.xy) * cell;
                float size = cell * (0.05 + 0.13 * h.x * h.x);
                float2 local = (p.xz - center) / size;
                // A lumpy outline, then a fake dome normal for sun shading.
                float lump = 0.8 + 0.25 * sin(atan2(local.y, local.x) * 3.0 + h.y * 6.3) + 0.12 * sin(atan2(local.y, local.x) * 7.0);
                float r = length(local) / lump;
                float pixel = max(fwidth(r), 1e-3);
                float shape = 1.0 - smoothstep(1.0 - pixel, 1.0 + pixel, r);
                if (shape <= 0.0) continue;
                float3 n = normalize(float3(local.x, 1.1 * sqrt(max(0.0, 1.0 - r * r)) + 0.2, local.y));
                float lit = saturate(dot(n, sun));
                float3 rock = float3(0.012, 0.012, 0.014) + u.sunColor.rgb * lit * 0.05 + u.fillColor.rgb * 0.004;
                col = mix(col, mix(col, rock, fade), shape);
                if (shape > cover) { cover = shape; hit = p; }
            }
        }
    }
    return cover;
}

fragment SceneOut backdrop_fragment(BackdropOut in [[stage_in]], constant FrameUniforms& u [[buffer(2)]],
                                  constant ModelPointLight* localLights [[buffer(4)]],
                                  constant BeltHazeVolume* beltVolumes [[buffer(5)]],
                                  constant HazardVolume* hazards [[buffer(7)]],
                                  texturecube<float> skyGasCube [[texture(5)]],
                                  texture2d<float> trans [[texture(6)]],
                                  texture2d<float> multi [[texture(7)]],
                                  texture3d<float> nebula [[texture(9)]],
                                  sampler linearSampler [[sampler(0)]]) {
    float4 far = u.invViewProj * float4(in.ndc, 1, 1);
    float3 dir = normalize(far.xyz / far.w - u.cameraPos.xyz);
    float seed = u.sunDir.w;

    float4 gas = skyGasCube.sample(linearSampler, dir);
    float3 col = gas.rgb + skyStars(dir, seed) * gas.a;
    // Sun glow.
    float s = max(dot(dir, u.sunDir.xyz), 0.0);
    float3 sunGlow = u.sunColor.rgb * (pow(s, 1800.0 * u.fillDir.w) * 36.0 + pow(s, 65.0) * 0.34 + pow(s, 8.0) * 0.025);
    if (u.eclipseMoon.w > 0.0) {
        float solarImpact = length(cross(dir, u.sunDir.xyz)) / u.sunTransmission.w;
        float sunEdge = max(0.003, fwidth(solarImpact));
        float disc = (1.0 - smoothstep(1.0 - sunEdge, 1.0 + sunEdge, solarImpact)) * step(0.0, s - 0.5);
        float limb = sqrt(saturate(1.0 - solarImpact * solarImpact));
        float corona = pow(s, 1600.0) * 0.12 + pow(s, 65.0) * 0.28 + pow(s, 8.0) * 0.019;
        sunGlow = u.sunColor.rgb * (disc * mix(35.0, 75.0, limb) + corona);
    }
    col = u.planet.w > 0.0
        ? planetBackdrop(col + sunGlow, dir, u, trans, multi, linearSampler)
        : iceMoon(col, dir, u) + sunGlow;
    if (u.eclipseMoon.w > 0.0) {
        col = eclipseMoon(col, dir, u, trans, multi, linearSampler);
    }

    float3 layerHit;
    float layerCover = lowerLayers(col, dir, u, layerHit);
    col = beltHaze(col, dir, 20000.0, u, beltVolumes, localLights);
    SceneOut o;
    float4 fog = sampleNebula(in.position.xy, kSkyDepth, u, nebula);
    o.color = float4(hazardHaze(col, dir, 20000.0, u, hazards) * fog.a + fog.rgb, 1);
    // The sky is at infinity: only camera rotation moves it (w = 0 drops translation). Debris below the plane is
    // nearer and moves with it.
    o.motion = layerCover > 0.5
        ? screenMotion(u.motionViewProj * float4(layerHit, 1), u.prevViewProj * float4(layerHit, 1))
        : screenMotion(u.motionViewProj * float4(dir, 0), u.prevViewProj * float4(dir, 0));
    o.reactive = u.eclipseMoon.w > 0.0
        ? smoothstep(cos(asin(u.eclipseMoon.w) + 0.02), cos(asin(u.eclipseMoon.w)), dot(dir, u.eclipseMoon.xyz))
        : 0;
    o.depth = kSkyDepth;
    return o;
}

// ---------------------------------------------------------------------------------------------
// Ships and props.
// ---------------------------------------------------------------------------------------------

struct MeshVertex {
    float4 position; // w = accent mask
    float4 normal;   // w = emissive
    float4 color;    // base colour rgb (linear), w = roughness
    float4 extra;    // uv.xy, z = metallic, w = ambient occlusion
};

struct ShipInstance {
    float4x4 model;
    float4 color;   // faction rgb, a = selection highlight
    float4 accent;  // accent rgb, a = base-colour multiplier (dims construction sites etc.)
    uint4 damage;   // scar offset/count, engine offline, emission multiplier as float bits
    float4 armorPulse; // xyz = local hit, w = age or -1
    float emissionCutoffX;
    float assemblyProgress;
    float2 assemblyInverseExtents;
    float strategicFade;
    float warpCoverage;
    float2 wormholeSlice;
    float hullDissolve;
};

struct HullScar {
    float4 positionAndRadius;
    float4 normalAndStrength;
};

struct ShipOut {
    float4 position [[position]];
    float3 worldPos;
    float3 normal;
    float3 localPos;
    float4 color;
    float4 extra;
    float accentMask;
    float emissive;
    uint instance [[flat]];
    float4 prevClip;
};

vertex ShipOut ship_vertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                           const device MeshVertex* vertices [[buffer(0)]],
                           const device ShipInstance* instances [[buffer(1)]],
                           constant FrameUniforms& u [[buffer(2)]],
                           const device float4x4* prevModels [[buffer(8)]]) {
    MeshVertex v = vertices[vid];
    ShipInstance inst = instances[iid];
    float4 world = inst.model * float4(v.position.xyz, 1);
    ShipOut o;
    o.position = u.viewProj * world;
    o.prevClip = u.prevViewProj * (prevModels[iid] * float4(v.position.xyz, 1));
    o.worldPos = world.xyz;
    o.normal = normalize((inst.model * float4(v.normal.xyz, 0)).xyz);
    o.localPos = v.position.xyz;
    o.color = v.color;
    o.extra = v.extra;
    o.accentMask = v.position.w;
    o.emissive = v.normal.w;
    o.instance = iid;
    return o;
}

vertex float4 sun_shadow_vertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                                const device MeshVertex* vertices [[buffer(0)]],
                                const device ShipInstance* instances [[buffer(1)]],
                                constant FrameUniforms& u [[buffer(2)]]) {
    return u.sunViewProj * (instances[iid].model * float4(vertices[vid].position.xyz, 1));
}

static float sunVisibility(float3 world, float3 normal, constant FrameUniforms& u, depth2d<float> shadow) {
    if (u.sunShadow.x == 0.0) return 1.0;
    float slope = 1.0 - saturate(dot(normal, u.sunDir.xyz));
    // Bias off the mesh surface using the geometric normal, independent of normal-map detail.
    float3 receiver = world + normal * u.sunShadow.z * (0.28 + 0.45 * slope);
    float3 light = (u.sunViewProj * float4(receiver, 1)).xyz;
    float2 uv = light.xy * float2(0.5, -0.5) + 0.5;
    // Each tap compares against the depth of the receiver plane at that tap.
    // A single depth across the filter makes broad, slanted hull plates shadow themselves.
    float2 dx = dfdx(uv), dy = dfdy(uv);
    float zx = dfdx(light.z), zy = dfdy(light.z);
    float det = dx.x * dy.y - dx.y * dy.x;
    float maxGradient = 6.0 * u.sunShadow.w / u.sunShadow.y;
    float2 gradient = abs(det) > 1e-12
        ? clamp(float2(zx * dy.y - zy * dx.y, zy * dx.x - zx * dy.x) / det, -maxGradient, maxGradient)
        : float2(0);
    float edge = max(abs(light.x), abs(light.y));
    if (edge >= 1.0 || light.z <= 0.0 || light.z >= 1.0) return 1.0;
    float bilinearBias = dot(abs(gradient), float2(u.sunShadow.y)) * 0.85;
    float reference = light.z - u.sunShadow.w * 0.55 - bilinearBias;
    constexpr sampler filter(coord::normalized, address::clamp_to_edge, filter::linear,
                             compare_func::less_equal);
    float o = u.sunShadow.y * 1.45;
    float lit = shadow.sample_compare(filter, uv, reference) * 2.0;
    float2 diagonal = float2(o), otherDiagonal = float2(-o, o);
    float along = dot(gradient, diagonal), across = dot(gradient, otherDiagonal);
    lit += shadow.sample_compare(filter, uv + diagonal, reference + along);
    lit += shadow.sample_compare(filter, uv - diagonal, reference - along);
    lit += shadow.sample_compare(filter, uv + otherDiagonal, reference + across);
    lit += shadow.sample_compare(filter, uv - otherDiagonal, reference - across);
    return mix(lit / 6.0, 1.0, smoothstep(0.85, 1.0, edge));
}

constant float PI = 3.14159265;
// The baked sky is dim next to the star; these lift its ambient light to the level hulls were tuned for.
constant float SKY_DIFFUSE_GAIN = 3.0;
constant float SKY_SPECULAR_GAIN = 2.5;
/// Share of each map's fill light that hulls receive (#147): enough to keep a hint of shape in shadow; the
/// sky's own image-based light does the rest, so shadow sides read near-black and cool.
constant float FILL_SHARE = 0.25;
/// Weight of the old fixed sky gradient under the baked sky light (it was 3 and 2.5 before #147, which turned
/// shadows mid-grey).
constant float SKY_FLOOR_DIFFUSE = 0.6;
constant float SKY_FLOOR_SPECULAR = 0.6;

/// The star's mirror highlight on a hull, sharp on smooth finishes and broad on rough ones. The baked sky leaves the
/// sun out, so its reflection stays crisp and follows the map's star.
/// Faint, even light from the rest of the galaxy, brighter overhead: an ambient floor under the baked sky so
/// shadowed hulls stay readable where the sky behind them is empty. #147 revisits how dark shadows should go.
static float3 skyFloor(float3 dir) {
    return mix(float3(0.009, 0.012, 0.022), float3(0.036, 0.047, 0.065), dir.y * 0.5 + 0.5);
}

static float3 sunReflection(float3 dir, float roughness, constant FrameUniforms& u, float sunLit) {
    float s = max(dot(dir, u.sunDir.xyz), 0.0);
    float sharpness = mix(400.0 * u.fillDir.w, 4.0, roughness);
    return sunLit * u.sunColor.rgb * u.sunColor.a * u.sunTransmission.rgb * pow(s, sharpness) * mix(1.5, 0.08, roughness);
}

static float3 fresnelSchlick(float cosTheta, float3 f0) {
    return f0 + (1.0 - f0) * pow(1.0 - cosTheta, 5.0);
}

/// Cook-Torrance GGX for incident light from a single direction.
static float3 directLight(float3 n, float3 v, float3 l, float3 radiance, float3 albedo, float metallic,
                          float roughness) {
    float3 halfway = l + v;
    float3 h = halfway * rsqrt(max(dot(halfway, halfway), 1e-8));
    float ndl = max(dot(n, l), 0.0);
    float ndv = max(dot(n, v), 1e-4);
    float ndh = max(dot(n, h), 0.0);
    float a = roughness * roughness;
    float a2 = a * a;
    float d = ndh * ndh * (a2 - 1.0) + 1.0;
    float D = a2 / (PI * d * d);
    float k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
    float G = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));
    float3 f0 = mix(float3(0.04), albedo, metallic);
    float3 F = fresnelSchlick(max(dot(h, v), 0.0), f0);
    float3 specular = D * G * F / max(4.0 * ndv * ndl, 1e-4);
    float3 diffuse = (1.0 - F) * (1.0 - metallic) * albedo / PI;
    return (diffuse + specular) * radiance * ndl;
}

static float3 mappedNormal(float3 n, float3 position, float2 uv, float3 mapped) {
    float3 right = dfdx(position), down = dfdy(position);
    float2 du = dfdx(uv), dv = dfdy(uv);
    float determinant = du.x * dv.y - du.y * dv.x;
    float3 tangent = (right * dv.y - down * du.y) * sign(determinant);
    tangent -= n * dot(n, tangent);
    float tangentLength = length(tangent);
    if (abs(determinant) < 1e-12 || tangentLength < 1e-10) return n;
    tangent /= tangentLength;
    float3 bitangent = cross(n, tangent);
    float3 increasingV = (down * du.x - right * dv.x) * sign(determinant);
    bitangent *= dot(bitangent, increasingV) < 0.0 ? -1.0 : 1.0;
    float3 result = tangent * mapped.x + bitangent * mapped.y + n * mapped.z;
    return dot(result, result) > 1e-8 ? normalize(result) : n;
}

static float3 rockNormal(float3 normal, float3 worldPosition, float3 localPosition, float height) {
    float3 right = dfdx(worldPosition), down = dfdy(worldPosition);
    float scale = length(right) / max(length(dfdx(localPosition)), 1e-6);
    float3 u = cross(down, normal), v = cross(normal, right);
    float determinant = dot(right, u);
    float3 gradient = scale * (dfdx(height) * u + dfdy(height) * v);
    return normalize(abs(determinant) * normal - sign(determinant) * gradient + 1e-8 * normal);
}

fragment SceneOut ship_fragment(ShipOut in [[stage_in]], bool front [[front_facing]],
                              const device ShipInstance* instances [[buffer(1)]],
                              constant FrameUniforms& u [[buffer(2)]],
                              constant float4& surfaceDetail [[buffer(3)]],
                              constant ModelPointLight* localLights [[buffer(4)]],
                              constant BeltHazeVolume* beltVolumes [[buffer(5)]],
                              const device HullScar* hullScars [[buffer(6)]],
                              constant HazardVolume* hazards [[buffer(7)]],
                              constant LightClusters& clusters [[buffer(10)]],
                              const device uint* clusterCounts [[buffer(11)]],
                              const device ushort* clusterLights [[buffer(12)]],
                              texture2d<float> baseColorMap [[texture(0)]],
                              texture2d<float> normalMap [[texture(1)]],
                              depth2d<float> sunShadowMap [[texture(2)]],
                              texture2d<float> metallicRoughnessMap [[texture(3)]],
                              texture2d<float> occlusionMap [[texture(4)]],
                              texture2d<float> emissiveMap [[texture(5)]],
                              texturecube<float> prefilteredSky [[texture(6)]],
                              texturecube<float> irradianceSky [[texture(7)]],
                              texture2d<float> environmentBRDF [[texture(8)]],
                              texture3d<float> nebula [[texture(9)]],
                              sampler linearSampler [[sampler(0)]]) {
    ShipInstance inst = instances[in.instance];
    if (inst.strategicFade > 0.0) {
        // Ordered screen-door coverage keeps the opaque depth pass intact through the zoom transition.
        const float order[16] = {0,8,2,10, 12,4,14,6, 3,11,1,9, 15,7,13,5};
        uint2 pixel = uint2(in.position.xy) & 3u;
        if ((order[pixel.x + 4 * pixel.y] + 0.5) / 16.0 < inst.strategicFade) discard_fragment();
    }
    float warpHeat = 0.0;
    if (inst.warpCoverage < 1.0) {
        const float3 grid = float3(6.0, 9.0, 6.0);
        float3 cell = floor(in.localPos * grid);
        float order = 0.10 + saturate((cell.x + 6.0) / 12.0) * 0.60 + hash13(cell) * 0.23;
        float age = inst.warpCoverage - order;
        if (age < 0.0) discard_fragment();
        float3 edges = abs(fract(in.localPos * grid) - 0.5);
        float seam = smoothstep(0.32, 0.48, max(edges.x, max(edges.y, edges.z)));
        warpHeat = (1.0 - smoothstep(0.035, 0.17, age)) * (0.23 + seam * 1.45)
            * (1.0 - smoothstep(0.88, 1.0, inst.warpCoverage));
    }
    float dissolveGlow = 0.0;
    if (inst.hullDissolve > 0.0) {
        float3 cell = floor(in.localPos * float3(24.0, 36.0, 24.0));
        float pattern = 0.67 * hash13(cell) + 0.33 * valueNoise(in.localPos * 6.0);
        float edge = pattern - inst.hullDissolve;
        if (edge < 0.0) discard_fragment();
        dissolveGlow = (1.0 - smoothstep(0.02, 0.17, edge)) * smoothstep(0.0, 0.22, inst.hullDissolve);
    }
    float transitEdge = 0.0;
    if (inst.wormholeSlice.x != 0.0) {
        float ripple = sin(in.localPos.y * 29.0 + in.localPos.z * 13.0 + u.cameraPos.w * 14.0) * 0.018;
        float clear = (in.localPos.x - inst.wormholeSlice.y + ripple) * inst.wormholeSlice.x;
        if (clear < 0.0) discard_fragment();
        transitEdge = exp(-clear * 38.0);
    }
    float weldHeat = 0.0;
    if (inst.assemblyProgress < 1.0) {
        // Install contiguous plates from the keel outward, in staggered rows.
        float2 deck = in.localPos.xz * inst.assemblyInverseExtents;
        float row = floor(abs(deck.y) * 4.0);
        float bay = floor((deck.x * 0.5 + 0.5) * 10.0 + fmod(row, 2.0) * 0.5);
        float side = step(0.0, deck.y);
        float plate = hash13(float3(bay, row, side));
        float installed = 0.21 + clamp(bay, 0.0, 10.0) * 0.044 + row * 0.047 + plate * 0.045;
        float age = inst.assemblyProgress - installed;
        if (age < 0.0) discard_fragment();
        float seam = 1.0 - smoothstep(0.0, 0.085, fract((deck.x * 0.5 + 0.5) * 10.0 + fmod(row, 2.0) * 0.5));
        weldHeat = seam * (1.0 - smoothstep(0.0, 0.028, age));
    }
    float3 n = normalize(front ? in.normal : -in.normal);
    float sunLit = sunVisibility(in.worldPos, n, u, sunShadowMap);
    float3 v = normalize(u.cameraPos.xyz - in.worldPos);

    float mask = in.accentMask;
    float4 texel = baseColorMap.sample(linearSampler, in.extra.xy);
    float tone, roughnessVariation;
    if (surfaceDetail.y > 0.0) {
        float3 p = in.localPos;
        float footprint = max(length(dfdx(p)), length(dfdy(p)));
        float fineWeight = 1.0 - smoothstep(0.008, 0.035, footprint);
        float aggregate = valueNoise(p * 11.0);
        float grain = valueNoise(p * 56.0 + 9.7) - 0.5;
        float layers = sin(dot(p, float3(5.5, 27.0, -8.0)) + aggregate * 3.0);
        float surface = smoothstep(0.42, 0.76, in.color.w);
        float height = (aggregate - 0.5) * 0.040 + layers * 0.008 + grain * 0.013 * fineWeight;
        n = rockNormal(n, in.worldPos, p, height * mix(0.23, 1.0, surface));
        tone = 1.0 + (0.40 * (aggregate - 0.5) + 0.15 * layers + 0.44 * grain * fineWeight) * surface;
        roughnessVariation = (aggregate - 0.5) * 0.28 + grain * fineWeight * 0.24;
    } else {
        float panel = valueNoise(in.localPos * 9.0) * 0.6 + valueNoise(in.localPos * 31.0) * 0.4;
        float plate = hash13(floor(in.localPos * float3(6.0, 10.0, 8.0)));
        tone = 0.88 + 0.2 * plate;
        roughnessVariation = (panel - 0.5) * 0.18 + (plate - 0.5) * 0.1;
    }
    if (surfaceDetail.x != 0.0) {
        float3 mapped = normalMap.sample(linearSampler, in.extra.xy).rgb * 2.0 - 1.0;
        mapped.xy *= surfaceDetail.x;
        n = mappedNormal(n, in.worldPos, in.extra.xy, mapped);
    }

    float3 base = in.color.rgb * texel.rgb * inst.accent.a * tone;
    float3 albedo = mix(base, inst.color.rgb * 0.85, mask * 0.85);
    float metalness = in.extra.z;
    float finish = in.color.w;
    if (surfaceDetail.z > 0.0) {
        float2 surface = metallicRoughnessMap.sample(linearSampler, in.extra.xy).gb;
        finish *= surface.x;
        metalness *= surface.y;
        roughnessVariation = 0.0;
    }
    float metallic = mix(metalness, 0.1, mask);
    float roughness = clamp(mix(finish, 0.38, mask) + roughnessVariation, 0.06, 1.0);
    float scorch = 0.0;
    float chipped = 0.0;
    for (uint i = 0; i < inst.damage.y; ++i) {
        HullScar scar = hullScars[inst.damage.x + i];
        float3 rel = (in.localPos - scar.positionAndRadius.xyz) / scar.positionAndRadius.w;
        if (dot(rel, rel) > 1.6) continue;
        float3 normal = scar.normalAndStrength.xyz;
        float3 worldNormal = normalize((inst.model * float4(normal, 0)).xyz);
        float plane = dot(rel, normal);
        float coverage = smoothstep(0.12, 0.62, dot(worldNormal, n))
            * (1.0 - smoothstep(0.20, 0.52, abs(plane)));
        if (coverage <= 0.0) continue;
        float3 p = (in.localPos * 34.0 + scar.positionAndRadius.xyz * 65.0);
        float jagged = valueNoise(p) - 0.5;
        float r = length(rel - normal * plane) + jagged * 0.35;
        float strength = scar.normalAndStrength.w * coverage;
        scorch = max(scorch, (1.0 - smoothstep(0.30, 1.05, r)) * strength);
        chipped = max(chipped, (1.0 - smoothstep(0.15, 0.44, r)) * smoothstep(0.43, 0.74, valueNoise(p * 2.2)) * strength);
    }
    albedo = mix(albedo, albedo * float3(0.14, 0.095, 0.075), scorch);
    albedo = mix(albedo, float3(0.24, 0.18, 0.14), chipped);
    roughness = mix(roughness, 0.88, scorch);
    metallic = mix(metallic, 0.78, chipped);
    float ao = in.extra.w;
    if (surfaceDetail.w > 0.0) {
        ao *= mix(1.0, occlusionMap.sample(linearSampler, in.extra.xy).r, surfaceDetail.w);
    }

    float3 sun = u.sunColor.rgb * u.sunColor.a * u.sunTransmission.rgb * PI * 0.55;
    float3 col = directLight(n, v, u.sunDir.xyz, sun * sunLit, albedo, metallic, roughness);
    // The map's fill, by default cool and from the far side: a quarter of it, a hint of shape in shadow.
    col += directLight(n, v, u.fillDir.xyz, u.fillColor.rgb * FILL_SHARE, albedo, metallic, roughness);
    if (u.bounceDir.w > 0.0) {
        // Five samples integrate one broad, distant disc without adding a clustered light.
        float3 bearing = u.bounceDir.xyz;
        float3 axis = abs(bearing.y) > 0.98 ? float3(1, 0, 0) : float3(0, 1, 0);
        float3 x = normalize(cross(axis, bearing)) * (u.bounceDir.w * 0.72);
        float3 y = cross(bearing, x);
        float3 energy = u.bounceColor.rgb * 0.2;
        float softRoughness = sqrt(saturate(roughness * roughness + u.bounceDir.w * u.bounceDir.w));
        col += directLight(n, v, bearing, energy, albedo, metallic, softRoughness);
        col += directLight(n, v, normalize(bearing + x), energy, albedo, metallic, softRoughness);
        col += directLight(n, v, normalize(bearing - x), energy, albedo, metallic, softRoughness);
        col += directLight(n, v, normalize(bearing + y), energy, albedo, metallic, softRoughness);
        col += directLight(n, v, normalize(bearing - y), energy, albedo, metallic, softRoughness);
    }
    uint cluster = lightCluster(in.position.xy, in.worldPos, clusters);
    uint clusterCount = clusterCounts[cluster];
    for (uint k = 0; k < clusterCount; ++k) {
        ModelPointLight light = localLights[clusterLights[cluster * kMaxLightsPerCluster + k]];
        float3 offset = light.positionAndRange.xyz - in.worldPos;
        float distanceSquared = dot(offset, offset);
        float rangeSquared = light.positionAndRange.w * light.positionAndRange.w;
        if (distanceSquared >= rangeSquared || distanceSquared < 1e-6) continue;
        float ratio = distanceSquared / rangeSquared;
        // Bound the near-field intensity to approximate a fixture with a finite size.
        float falloff = (1.0 - ratio * ratio) / max(distanceSquared, rangeSquared * 0.02);
        float3 radiance = light.colorAndIntensity.rgb * (light.colorAndIntensity.w * falloff);
        // Busy clusters list dozens of lights, most reaching this point only at the faint edge of their range.
        if (max3(radiance.r, radiance.g, radiance.b) < 0.004) continue;
        col += directLight(n, v, offset * rsqrt(distanceSquared), radiance, albedo, metallic, roughness);
    }

    // Ambient: image-based lighting from this map's own sky (split-sum), plus the star's mirror highlight.
    float3 f0 = mix(float3(0.04), albedo, metallic);
    float ndv = max(dot(n, v), 0.0);
    float3 F = f0 + (max(float3(1.0 - roughness), f0) - f0) * pow(1.0 - ndv, 5.0);
    float3 r = reflect(-v, n);
    float skyMips = float(prefilteredSky.get_num_mip_levels() - 1);
    float3 skySpecular = prefilteredSky.sample(linearSampler, r, level(roughness * skyMips)).rgb;
    float2 brdf = environmentBRDF.sample(linearSampler, float2(ndv, 1.0 - roughness)).rg;
    float3 irradiance = irradianceSky.sample(linearSampler, n).rgb;
    // The broad lobe of scattered starlight around the star, as before the sky was baked.
    float3 starGlow = sunReflection(n, 1.0, u, 1.0) * 3.0;
    float3 diffuseAmbient = ((irradiance * SKY_DIFFUSE_GAIN + skyFloor(n) * SKY_FLOOR_DIFFUSE) * u.ambient.rgb + starGlow)
        * albedo * (1.0 - metallic);
    float3 specAmbient = (skySpecular * SKY_SPECULAR_GAIN + skyFloor(r) * SKY_FLOOR_SPECULAR) * u.ambient.rgb * (f0 * brdf.x + brdf.y)
        + sunReflection(r, roughness, u, sunLit) * F * 2.5;
    col += (diffuseAmbient * (1.0 - F) + specAmbient) * ao;

    float fres = pow(1.0 - ndv, 4.0);
    // Back light: edges catch the star when it's behind the hull from the camera's view.
    float behind = saturate(dot(u.sunDir.xyz, -v));
    float3 starRim = u.sunColor.rgb * u.sunColor.a * u.sunTransmission.rgb * fres * behind * behind
        * saturate(dot(n, u.sunDir.xyz) + 0.35) * mix(0.25, 1.0, sunLit) * 0.45;
    col += starRim * albedo * 2.0 + starRim * 0.15;
    // Faction rim only as the camera pulls out to strategic zoom (u.ambient.w), where shapes are tiny.
    col += inst.color.rgb * fres * 0.25 * u.ambient.w;
    col += float3(1.05, 0.46, 0.14) * weldHeat;
    col += float3(0.14, 1.65, 0.72) * warpHeat;
    col += float3(0.36, 1.23, 1.82) * transitEdge;
    float emission = as_type<float>(inst.damage.w);
    if (inst.emissionCutoffX > -2.0) {
        emission *= smoothstep(inst.emissionCutoffX - 0.025, inst.emissionCutoffX + 0.025, in.localPos.x);
    }
    // Emitters glow in their authored colour (the vertex colour's hue, times any emissive texture), or in the
    // owner's faction accent when the material opted in (`armadaTeamEmissive`: an offset of 16 on the value).
    float emissiveCode = abs(in.emissive);
    bool teamEmissive = emissiveCode >= 8.0;
    float emissiveStrength = emissiveCode - (teamEmissive ? 16.0 : 0.0);
    float3 authoredGlow = in.color.rgb / max(max(in.color.r, in.color.g), max(in.color.b, 1e-4));
    if (emissiveStrength > 0.0 && !teamEmissive) {
        authoredGlow *= emissiveMap.sample(linearSampler, in.extra.xy).rgb;
    }
    float3 glowColor = teamEmissive ? inst.accent.rgb : authoredGlow;
    if (in.emissive < 0.0) {
        float radius = length(in.localPos);
        float wave = 0.5 + 0.5 * cos(2.0 * PI * (radius * 1.45 - u.cameraPos.w * 0.8));
        col += glowColor * emissiveStrength * (1.6 + 5.0 * wave * wave * wave) * emission;
    } else {
        float emitter = emissiveStrength;
        bool driveDamaged = inst.damage.z == 1 || (inst.damage.z == 2 && in.localPos.z < -0.04);
        if (driveDamaged && in.localPos.x < -0.65) {
            float phase = u.cameraPos.w * 11.0 + in.localPos.z * 21.0;
            emitter *= 0.07 + 0.34 * pow(saturate(sin(phase)), 6.0);
        }
        col += glowColor * emitter * (1.0 - 0.85 * scorch) * 5.0 * emission; // drives, lamps and windows
    }
    col += float3(0.4, 1.0, 0.5) * fres * inst.color.a * 1.5;  // selection highlight
    col += float3(0.10, 1.0, 0.68) * dissolveGlow * 3.2;
    if (inst.armorPulse.w >= 0.0) {
        bool resonating = inst.armorPulse.w >= 2.0;
        float age = saturate(inst.armorPulse.w - (resonating ? 2.0 : 0.0));
        float cadence = resonating ? 0.72 + 0.28 * cos(age * 0.68 * 6.0 * 2.0 * PI) : 1.0;
        float3 delta = in.localPos - inst.armorPulse.xyz;
        float range = length(delta * float3(1.0, 1.5, 1.0));
        float front = 0.08 + age * 1.25;
        float seam = valueNoise(in.localPos * 11.0);
        float crest = exp(-pow((range - front + (seam - 0.5) * 0.11) * 15.0, 2.0));
        float wake = (1.0 - smoothstep(0.0, 0.42, abs(range - front + 0.13))) * 0.34;
        float facets = 0.28 + 0.72 * smoothstep(0.30, 0.68, seam);
        float junction = (in.emissive < 0.0) ? 0.62 * crest : 0.0;  // pulse emitters
        col += float3(0.08, 1.0, 0.67) * (crest * facets + wake + junction)
            * (1.0 - age) * cadence * (1.05 + 0.45 * fres);
    }
    if (u.sceneCounts.y > 0) {
        col = beltHaze(col, -v, distance(u.cameraPos.xyz, in.worldPos), u, beltVolumes, localLights);
    }
    if (u.sceneCounts.w > 0) {
        col = hazardHaze(col, -v, distance(u.cameraPos.xyz, in.worldPos), u, hazards);
        float4 fog = sampleNebula(in.position.xy, (u.motionViewProj * float4(in.worldPos, 1)).w, u, nebula);
        col = col * fog.a + fog.rgb;
    }
    SceneOut o;
    o.color = float4(col, 1);
    o.motion = fragmentMotion(in.position, in.prevClip, u);
    o.reactive = 0;
    o.depth = distance(u.cameraPos.xyz, in.worldPos);
    return o;
}

// ---------------------------------------------------------------------------------------------
// Decals on the play plane: selection rings, move markers, nebula and deposit fields.
// ---------------------------------------------------------------------------------------------

struct DecalInstance {
    float4 center;  // xyz world, w = radius
    float4 color;   // rgba
    float4 params;  // x = kind (0 ring, 1 soft disc, 2 nebula), y = ring thickness, z = phase
};

struct DecalOut {
    float4 position [[position]];
    float2 uv;      // -1...1 across the quad
    uint instance [[flat]];
};

vertex DecalOut decal_vertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                             const device DecalInstance* decals [[buffer(1)]],
                             constant FrameUniforms& u [[buffer(2)]]) {
    const float2 corners[6] = { {-1,-1}, {1,-1}, {1,1}, {-1,-1}, {1,1}, {-1,1} };
    float2 c = corners[vid];
    DecalInstance d = decals[iid];
    float3 world = d.center.xyz + float3(c.x, 0, c.y) * d.center.w;
    DecalOut o;
    o.position = u.viewProj * float4(world, 1);
    o.uv = c;
    o.instance = iid;
    return o;
}

fragment EffectOut decal_fragment(DecalOut in [[stage_in]],
                               const device DecalInstance* decals [[buffer(1)]],
                               constant FrameUniforms& u [[buffer(2)]]) {
    DecalInstance d = decals[in.instance];
    float r = length(in.uv);
    float kind = d.params.x;
    float alpha;
    if (kind < 0.5) {
        float t = d.params.y;
        float aa = fwidth(r) * 1.5;
        alpha = smoothstep(1.0 - t - aa, 1.0 - t, r) * (1.0 - smoothstep(1.0 - aa, 1.0, r));
        // Rotating dashes for move markers (phase != 0).
        if (d.params.z != 0) {
            float a = atan2(in.uv.y, in.uv.x) + u.cameraPos.w * 2.0 * d.params.z;
            alpha *= step(0.0, sin(a * 6.0));
        }
    } else if (kind < 1.5) {
        alpha = pow(saturate(1.0 - r), 2.0);
    } else {
        // Nebula patch: noisy, soft-edged cloud lying on the plane.
        float3 p = float3(in.uv * 2.2, u.cameraPos.w * 0.03) + d.center.xyz * 0.01;
        float n = fbm(p);
        float edge = smoothstep(1.0, 0.35, r);
        alpha = smoothstep(0.3, 0.8, n) * edge;
    }
    return effect(float4(d.color.rgb * alpha * d.color.a, alpha * d.color.a), 0.5);
}

// ---------------------------------------------------------------------------------------------
// Shield bubbles: fresnel shell, brightest around the impact point, with a rippling hex lattice.
// ---------------------------------------------------------------------------------------------

struct ShieldInstance {
    float4x4 model;
    float4 color;   // rgb, a = strength
    float4 impact;  // world direction from center to the hit
    float4 appearance; // x = style, y = age
};

struct ShieldOut {
    float4 position [[position]];
    float3 worldPos;
    float3 normal;
    float3 local;
    uint instance [[flat]];
};

vertex ShieldOut shield_vertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                               const device MeshVertex* vertices [[buffer(0)]],
                               const device ShieldInstance* shields [[buffer(1)]],
                               constant FrameUniforms& u [[buffer(2)]]) {
    MeshVertex v = vertices[vid];
    ShieldInstance s = shields[iid];
    float4 world = s.model * float4(v.position.xyz, 1);
    ShieldOut o;
    o.position = u.viewProj * world;
    o.worldPos = world.xyz;
    o.normal = normalize((s.model * float4(v.normal.xyz, 0)).xyz);
    o.local = v.position.xyz;
    o.instance = iid;
    return o;
}

fragment EffectOut shield_fragment(ShieldOut in [[stage_in]],
                                const device ShieldInstance* shields [[buffer(1)]],
                                constant FrameUniforms& u [[buffer(2)]],
                                constant HazardVolume* hazards [[buffer(7)]],
                                texture3d<float> nebula [[texture(9)]]) {
    ShieldInstance s = shields[in.instance];
    float3 n = normalize(in.normal);
    float3 v = normalize(u.cameraPos.xyz - in.worldPos);
    float fres = pow(1.0 - abs(dot(n, v)), 2.5);

    // Angular distance from the impact point on the shell.
    float3 dir = normalize(in.worldPos - (s.model * float4(0, 0, 0, 1)).xyz);
    float3 impact = normalize(s.impact.xyz);
    float d = acos(clamp(dot(dir, impact), -1.0, 1.0));
    float strength = s.color.a * hazardTransmission(in.worldPos, in.position.xy, u, hazards, nebula);
    float age = s.appearance.y;
    if (s.appearance.x == 3.0) {
        float3 p = in.local;
        float phase = u.cameraPos.w * 3.5 + age;
        float rough = valueNoise(p * 13.0 + phase * 0.21);
        float ridge = abs(sin(16.0 * p.x + 12.0 * p.y + 8.0 * p.z + rough * 4.9 - phase));
        float arc = pow(1.0 - ridge, 12.0);
        float band = smoothstep(0.13, 0.73, cos(p.z * 5.1 - p.x * 4.3 + phase * 0.62));
        float patches = smoothstep(0.44, 0.76, valueNoise(p * 6.0 - phase * 0.17));
        float interference = arc * band * (0.28 + patches * 1.23);
        return effect(float4(s.color.rgb * strength * (interference * 2.3 + fres * (0.08 + 0.24 * band)), 0.0));
    }
    if (s.appearance.x == 1.0) {
        float radius = 0.10 + age * 2.45;
        float crest = exp(-pow((d - radius) * 16.0, 2.0));
        float wake = exp(-pow((d - radius + 0.23) * 11.0, 2.0));
        float film = (1.0 - smoothstep(0.04, radius + 0.24, d)) * (0.07 + 0.16 * fres);
        float3 p = in.local * 25.0;
        float lattice = smoothstep(0.75, 0.95,
            abs(sin(p.x) + sin(p.x * 0.5 + p.z * 0.866) + sin(p.x * 0.5 - p.z * 0.866)) / 3.0);
        float3 glow = s.color.rgb * (crest * (0.95 + 0.85 * lattice) + wake * (0.33 + 0.46 * lattice) + film)
            + float3(0.64, 0.85, 1.0) * crest * 0.25;
        return effect(float4(glow * strength, 0.0));
    }
    if (s.appearance.x == 2.0) {
        float3 up = abs(impact.y) < 0.9 ? float3(0, 1, 0) : float3(1, 0, 0);
        float3 tangent = normalize(cross(up, impact));
        float angle = atan2(dot(dir, cross(impact, tangent)), dot(dir, tangent) + 1e-5);
        float sector = 2.0 * PI / 5.0;
        float segment = floor((angle + sector * 0.5) / sector);
        float metric = d * cos(angle - segment * sector);
        float wave = 0.19 + age * 1.46;
        float separation = abs(angle - segment * sector) / sector;
        float plating = 1.0 - smoothstep(0.40 - age * 0.11, 0.50, separation);
        float notch = (hash13(float3(segment, 4, 21)) - 0.5) * age * 0.21;
        float edge = exp(-pow((metric - wave + notch) * 21.0, 2.0));
        float shards = exp(-pow((metric - wave - notch - 0.29) * 26.0, 2.0));
        float cracks = exp(-pow((separation - 0.27) * 42.0, 2.0))
            * smoothstep(wave - 0.32, wave, metric) * (1.0 - smoothstep(wave + 0.08, wave + 0.23, metric));
        float flash = exp(-d * d / (0.16 + age * 0.42)) * (0.16 + fres * 0.14);
        float3 glow = s.color.rgb * (flash + edge * plating * 1.26 + shards * plating * 0.46 + cracks * 0.37);
        return effect(float4(glow * strength, 0.0));
    }
    float spread = mix(0.6, 1.6, 1.0 - strength);          // splash widens as it fades
    float splash = exp(-d * d / (spread * spread * 0.18));
    float ripple = 0.5 + 0.5 * sin(d * 18.0 - u.cameraPos.w * 14.0);

    // Cheap hex-ish lattice from three sine waves.
    float3 p = in.local * 22.0;
    float hex = abs(sin(p.x) + sin(p.x * 0.5 + p.z * 0.866) + sin(p.x * 0.5 - p.z * 0.866)) / 3.0;
    float lattice = smoothstep(0.75, 0.95, hex);

    float glow = strength * (splash * (0.9 + 0.6 * ripple) * (0.6 + lattice) + fres * 0.35);
    return effect(float4(s.color.rgb * glow * 2.4, 0.0));
}

// ---------------------------------------------------------------------------------------------
// Beams: camera-facing ribbons for energy weapons and propulsion.
// ---------------------------------------------------------------------------------------------

struct BeamInstance {
    float4 start;  // xyz, w = width (negative for exhaust)
    float4 end;    // xyz, w = intensity
    float4 color;  // rgb, w = seed (negative for sparks)
    float4 appearance; // x = weapon trail style
};

struct BeamOut {
    float4 position [[position]];
    float3 worldPos;
    float2 uv;     // x along 0...1, y across -1...1
    float lengthWorld;
    uint instance [[flat]];
};

vertex BeamOut beam_vertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                           const device BeamInstance* beams [[buffer(1)]],
                           constant FrameUniforms& u [[buffer(2)]]) {
    const float2 corners[6] = { {0,-1}, {1,-1}, {1,1}, {0,-1}, {1,1}, {0,1} };
    float2 c = corners[vid];
    BeamInstance b = beams[iid];
    float3 a = b.start.xyz, e = b.end.xyz;
    float3 axis = e - a;
    float len = max(length(axis), 1e-3);
    float3 mid = mix(a, e, c.x);
    float3 toCam = normalize(u.cameraPos.xyz - mid);
    float3 facing = cross(axis / len, toCam);
    float3 side = dot(facing, facing) > 1e-6 ? normalize(facing) : u.cameraRight.xyz;
    float width = abs(b.start.w) * 2.5; // room for the soft glow around the core
    // Extend the ends slightly so caps are round rather than cut off.
    float3 along = b.start.w < 0.0 ? float3(0.0) : axis / len * width * 0.5 * (c.x * 2.0 - 1.0);
    float3 world = mid + side * c.y * width + along;
    BeamOut o;
    o.position = u.viewProj * float4(world, 1);
    o.worldPos = world;
    o.uv = c;
    o.lengthWorld = len;
    o.instance = iid;
    return o;
}

fragment EffectOut beam_fragment(BeamOut in [[stage_in]],
                              const device BeamInstance* beams [[buffer(1)]],
                              constant FrameUniforms& u [[buffer(2)]],
                              constant HazardVolume* hazards [[buffer(7)]],
                                texture3d<float> nebula [[texture(9)]]) {
    BeamInstance b = beams[in.instance];
    b.end.w *= hazardTransmission(in.worldPos, in.position.xy, u, hazards, nebula);
    float y = in.uv.y;
    if (b.color.w < 0.0) {
        float x = in.uv.x;
        float ends = smoothstep(0.0, 0.32, x) * (1.0 - smoothstep(0.40, 1.0, x));
        float crossSection = y / mix(1.0, 0.38, x);
        float halo = exp(-crossSection * crossSection * 6.0);
        float core = exp(-crossSection * crossSection * 38.0);
        return effect(float4((b.color.rgb * halo * 0.8 + float3(1.0, 0.79, 0.51) * core) * b.end.w * ends, 0.0));
    }
    if (b.start.w < 0.0) {
        // A hot narrow throat and a blue, tapered outer flow. The transparency falls off
        // along the plume, so even overlapping drives don't draw solid lines across the sky.
        float x = in.uv.x;
        float width = mix(0.98, 0.20, smoothstep(0.15, 1.0, x));
        float crossSection = y / width;
        float core = exp(-crossSection * crossSection * 20.0);
        float halo = exp(-crossSection * crossSection * 4.6) * (1.0 - smoothstep(0.7, 1.0, abs(y)));
        float fade = pow(1.0 - x, 2.25);
        float flow = 0.86 + 0.14 * valueNoise(float3(x * 7.0 - u.cameraPos.w * 10.0, b.color.w, 0));
        float3 pale = mix(b.color.rgb, float3(0.92, 0.96, 1.0), exp(-x * 3.1));
        float3 col = (pale * core * 1.55 + b.color.rgb * halo * 0.78) * b.end.w * fade * flow;
        return effect(float4(col, 0.0));
    }
    float x = in.uv.x;
    float style = b.appearance.x;
    if (style == 9.0) {
        float tail = pow(x, 0.74);
        float slug = smoothstep(0.72, 0.97, x);
        float cap = 1.0 - smoothstep(0.968, 1.0, x);
        float3 light = b.color.rgb * exp(-y * y * mix(26.0, 6.0, slug)) * tail;
        light += float3(1.0, 0.83, 0.48) * exp(-y * y * 57.0) * (tail * 0.46 + slug * 3.6);
        return effect(float4(light * cap * b.end.w, 0.0));
    }
    if (style == 8.0) {
        float phase = fract(x * max(2.0, in.lengthWorld / 13.0) - u.cameraPos.w * 2.1);
        float packet = smoothstep(0.0, 0.20, phase) * (1.0 - smoothstep(0.32, 0.65, phase));
        float endFade = smoothstep(0.0, 0.13, x) * (1.0 - smoothstep(0.85, 1.0, x));
        float3 line = b.color.rgb * exp(-y * y * 11.0) * (0.15 + 0.85 * packet)
                    + float3(1.0, 0.93, 0.68) * exp(-y * y * 63.0) * packet * 1.8;
        return effect(float4(line * b.end.w * endFade, 0.0));
    }
    if (style == 7.0) {
        // Discharge spans join at kinks. Round the ends without fading across the junction.
        float width = sqrt(saturate(1.0 - pow((abs(x - 0.5) - 0.5) * 2.0, 2.0)));
        float crossSection = y / max(0.45, width);
        float3 filament = b.color.rgb * exp(-crossSection * crossSection * 8.0) * 0.72;
        filament += mix(b.color.rgb, float3(0.79, 1.0, 0.94), 0.73)
            * exp(-crossSection * crossSection * 63.0) * 3.55;
        return effect(float4(filament * b.end.w, 0.0));
    }
    if (style > 0.0) {
        float edge = smoothstep(0.0, 0.08, x) * (1.0 - smoothstep(0.93, 1.0, x));
        float head = smoothstep(0.35, 0.92, x);
        float3 white = float3(0.91, 0.96, 1.0);
        float3 light;
        if (style == 1.0) {
            // Pulse beam: narrow and even, with a soft blue sheath.
            light = b.color.rgb * exp(-y * y * 12.0) * 0.86
                + mix(b.color.rgb, white, 0.75) * exp(-y * y * 84.0) * 2.9;
        } else if (style == 2.0) {
            float taper = mix(0.28, 0.94, head);
            light = (b.color.rgb * exp(-pow(y / taper, 2.0) * 7.0)
                + white * exp(-pow(y / taper, 2.0) * 34.0) * 2.6) * (0.12 + head);
        } else if (style == 3.0) {
            // A pointed orange bolt with a hot leading edge.
            float taper = mix(0.23, 1.0, head);
            float crossSection = abs(y) / taper;
            light = (b.color.rgb * exp(-crossSection * 4.1) * 1.32
                + float3(1, 0.77, 0.43) * exp(-crossSection * crossSection * 34.0) * 2.2)
                * (0.20 + 0.9 * head);
        } else if (style == 4.0) {
            float motion = x * in.lengthWorld * 0.21 - u.cameraPos.w * 14.0;
            float flicker = 0.75 + 0.25 * valueNoise(float3(motion, b.color.w, 6));
            light = (b.color.rgb * exp(-y * y * 6.0) * 1.65
                + float3(1.0, 0.67, 0.48) * exp(-y * y * 42.0) * 3.3) * flicker;
        } else if (style == 5.0) {
            // Barbs leave separated, tapering fragments in the wake.
            float segment = fract(x * 3.3 + 0.04);
            float shards = smoothstep(0.18, 0.45, segment) * (1.0 - smoothstep(0.78, 1.0, segment));
            float bands = mix(shards, 1.0, smoothstep(0.79, 0.94, x));
            float tip = exp(-abs(y) * (4.0 + 12.0 * (1.0 - head)));
            light = b.color.rgb * tip * bands * (0.36 + 2.25 * head);
        } else {
            // Phase moves from the emitter toward the target, in world-space intervals.
            float phase = x * in.lengthWorld * 0.11 - u.cameraPos.w * 6.3;
            float node = pow(0.5 + 0.5 * cos(phase * 2.0 * PI), 6.0);
            float strand = 0.22 + sin(phase * 2.0 * PI) * 0.15;
            float rails = exp(-pow((abs(y) - strand) * 12.0, 2.0));
            light = b.color.rgb * (rails * 1.12 + exp(-y * y * 19.0) * (0.3 + 2.45 * node))
                + white * exp(-y * y * 75.0) * node * 0.88;
        }
        return effect(float4(light * b.end.w * edge, 0.0));
    }
    float core = exp(-y * y * 60.0);
    float glow = exp(-y * y * 5.0);
    float flicker = 0.85 + 0.15 * valueNoise(float3(in.uv.x * in.lengthWorld * 0.15 - u.cameraPos.w * 30.0, b.color.w, 0));
    float ends = smoothstep(0.0, 0.04, in.uv.x) * smoothstep(1.0, 0.96, in.uv.x);
    float intensity = b.end.w * flicker * ends;
    float3 col = (b.color.rgb * glow * 1.1 + mix(b.color.rgb, float3(1), 0.7) * core * 4.0) * intensity;
    return effect(float4(col, 0.0));
}

// ---------------------------------------------------------------------------------------------
// Sprites: glows, fireballs and health bars.
// ---------------------------------------------------------------------------------------------

struct SpriteInstance {
    float4 position; // xyz, w = size
    float4 color;    // rgb, a = intensity / opacity
    float4 params;   // x kind, y age, z seed/fill, w aspect
};

struct SpriteOut {
    float4 position [[position]];
    float3 worldPos;
    float2 uv;       // -1...1
    uint instance [[flat]];
};

static SpriteOut spriteCorner(uint vid, uint iid, const device SpriteInstance* sprites, constant FrameUniforms& u,
                              float4x4 viewProj) {
    const float2 corners[6] = { {-1,-1}, {1,-1}, {1,1}, {-1,-1}, {1,1}, {-1,1} };
    float2 c = corners[vid];
    SpriteInstance s = sprites[iid];
    if (s.params.x > 4.5 && s.params.x < 5.5) {
        SpriteOut icon;
        icon.position = float4(s.position.xy + c * s.position.zw, 0, 1);
        icon.worldPos = 0;
        icon.uv = c;
        icon.instance = iid;
        return icon;
    }
    float halfSize = s.position.w * 0.5;
    float3 world = s.position.xyz + u.cameraRight.xyz * c.x * halfSize + u.cameraUp.xyz * c.y * halfSize * s.params.w;
    SpriteOut o;
    o.position = viewProj * float4(world, 1);
    o.worldPos = world;
    o.uv = c;
    o.instance = iid;
    return o;
}

vertex SpriteOut sprite_vertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                               const device SpriteInstance* sprites [[buffer(1)]],
                               constant FrameUniforms& u [[buffer(2)]]) {
    return spriteCorner(vid, iid, sprites, u, u.viewProj);
}

/// HUD markers anchored in the world draw after temporal upscaling, so they use the projection without jitter.
vertex SpriteOut hud_sprite_vertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                                   const device SpriteInstance* sprites [[buffer(1)]],
                                   constant FrameUniforms& u [[buffer(2)]]) {
    return spriteCorner(vid, iid, sprites, u, u.motionViewProj);
}

static float4 strategicIcon(float2 p, SpriteInstance s) {
    float2 a = abs(p);
    float role = s.params.y;
    float faction = s.params.z;
    // The surrounding frame carries faction independently of the player's color.
    float badge = length(p) - 0.74;
    if (faction < 0.5) badge = max(a.y, a.x * 0.87 + a.y * 0.50) - 0.68;
    if (faction > 0.5 && faction < 1.5) badge = (a.x + a.y) * 0.78 - 0.66;
    if (faction > 1.5 && faction < 2.5) badge = max(a.x, a.y) + min(a.x, a.y) * 0.27 - 0.66;
    float aa = max(fwidth(badge) * 0.68, 0.025);
    float body = 1.0 - smoothstep(-aa, aa, badge);
    float rim = body * smoothstep(-0.17 - aa, -0.17 + aa, badge);
    float select = max(s.params.w, 0.0) * (1.0 - smoothstep(aa, aa * 2, abs(badge - 0.10)));

    float glyph;
    if (role < 0.5) {                            // fighter / scout chevron
        glyph = max(abs(p.y - (0.23 - 1.13 * a.x)) - 0.075, a.x - 0.33);
    } else if (role < 1.5) {                     // frigate / cruiser arrowhead
        glyph = max(max(a.x * 1.37 + p.y - 0.34, -p.y - 0.27), 0.57 * a.x + 0.02 - p.y - 0.27);
    } else if (role < 2.5) {                     // capital double bar
        glyph = max(a.x + a.y * 0.40 - 0.39, abs(a.y - 0.14) - 0.065);
    } else if (role < 3.5) {                     // support / economy cargo block
        glyph = max(a.x - 0.29, a.y - 0.18);
        glyph = max(glyph, 0.075 - a.x);
    } else {                                    // installation cross
        glyph = min(max(a.x - 0.11, a.y - 0.37), max(a.x - 0.37, a.y - 0.11));
    }
    float ink = 1.0 - smoothstep(-aa, aa, glyph);
    float3 tint = mix(s.color.rgb, float3(0.82, 0.91, 1), 0.24);
    if (s.params.w < 0.0) {                     // last-seen station or builder
        float dash = fract(atan2(p.y, p.x) * 1.27324 + 0.5);
        rim *= 1.0 - smoothstep(0.54, 0.68, dash);
        float alpha = max(max(body * 0.25, rim), ink * 0.80) * s.color.a;
        float3 color = mix(float3(0.009, 0.018, 0.034), tint, max(rim, ink * 0.78));
        return float4(color * alpha, alpha);
    }
    float alpha = max(max(body * 0.90, rim), select) * s.color.a;
    float3 color = mix(float3(0.009, 0.018, 0.034), tint, max(rim * 0.82, ink));
    color = mix(color, float3(0.86, 1.0, 0.87), select);
    return float4(color * alpha, alpha);
}

static float4 healthBar(float2 coords, SpriteInstance s) {
    // Health bar: dark frame, filled portion in color.
    float2 uv = coords * 0.5 + 0.5;
    float fill = s.params.z;
    float2 px = fwidth(uv);
    float2 inner = smoothstep(px * 1.5, px * 2.5, uv) * smoothstep(px * 1.5, px * 2.5, 1.0 - uv);
    float insideFrame = inner.x * inner.y;
    float filled = step(uv.x, fill) * insideFrame;
    float3 col = mix(float3(0.02), s.color.rgb * (0.75 + 0.25 * uv.y), filled);
    float a = 0.85 * s.color.a;
    return float4(col * a, a);
}

fragment float4 hud_sprite_fragment(SpriteOut in [[stage_in]],
                                    const device SpriteInstance* sprites [[buffer(1)]]) {
    SpriteInstance s = sprites[in.instance];
    if (s.params.x > 4.5 && s.params.x < 5.5) return strategicIcon(in.uv, s);
    return healthBar(in.uv, s);
}

static EffectOut spriteShade(SpriteOut in, const device SpriteInstance* sprites, constant FrameUniforms& u,
                             constant HazardVolume* hazards, texture3d<float> nebula);

/// Sprites in the world fade out as they near the surface behind them (soft particles), so smoke meeting a
/// hull thins out instead of cutting a hard line. The scene's depth comes from the attachment the opaque
/// draws wrote, read in-tile. `soft.x` scales the fade distance (0 = off).
fragment EffectOut sprite_fragment(SpriteOut in [[stage_in]],
                                   const device SpriteInstance* sprites [[buffer(1)]],
                                   constant FrameUniforms& u [[buffer(2)]],
                                   constant HazardVolume* hazards [[buffer(7)]],
                                   texture3d<float> nebula [[texture(9)]],
                                   constant float4& soft [[buffer(9)]],
                                   float sceneDepth [[color(3)]]) {
    EffectOut o = spriteShade(in, sprites, u, hazards, nebula);
    float kind = sprites[in.instance].params.x;
    if (soft.x > 0.0 && (kind < 1.5 || kind > 2.5) && !(kind > 4.5 && kind < 5.5)) {
        float size = sprites[in.instance].position.w;
        float gap = sceneDepth - distance(u.cameraPos.xyz, in.worldPos);
        float fade = smoothstep(0.0, 1.0, saturate(gap / max(size * 0.2 * soft.x, 0.5)));
        o.color *= fade;
        o.reactive *= fade;
    }
    return o;
}

static EffectOut spriteShade(SpriteOut in, const device SpriteInstance* sprites, constant FrameUniforms& u,
                             constant HazardVolume* hazards, texture3d<float> nebula) {
    SpriteInstance s = sprites[in.instance];
    float kind = s.params.x;
    if (kind > 4.5 && kind < 5.5) return effect(strategicIcon(in.uv, s));
    float r = length(in.uv);
    if (kind < 1.5 || kind > 2.5) s.color.a *= hazardTransmission(in.worldPos, in.position.xy, u, hazards, nebula);

    if (kind > 7.5) {
        // A folded aperture with iridescent streams, a white throat and a diffuse corona.
        float2 p = in.uv;
        float open = s.params.y;
        float seed = s.params.z;
        float time = u.cameraPos.w * (0.51 + open * 0.64) + seed * 1.72;
        float a = atan2(p.y, p.x);
        float warp = 1.0 + (0.085 + open * 0.115) * sin(a * 3.0 + time + r * 6.0)
                         + 0.055 * cos(a * 5.0 - time * 0.7);
        float d = r * warp;
        float angle = a - d * 4.9 + time;
        float noise = fbm(float3(p * (4.0 + d * 4.0), time * 0.38));
        float fold = 0.5 + 0.5 * sin(angle * 4.0 + noise * 3.6 + 0.5 * sin(a * 3.0 - time));
        float contour = 0.43 + 0.068 * cos(angle * 3.0) + 0.050 * (noise - 0.5);
        float lip = abs(d - contour);
        float threads = 0.5 + 0.5 * sin(d * 87.0 - a * 6.0 + noise * 5.0 + time * 1.8);
        float rim = exp(-lip * (17.0 + fold * 14.0)) * (0.25 + 0.75 * fold);
        float inner = exp(-abs(d - contour * 0.70) * 21.0) * pow(fold, 2.7) * (0.61 + threads * 0.74);
        float streams = pow(fold, 4.0) * exp(-abs(d - contour * 0.95) * 6.8);
        float throat = exp(-d * d * (68.0 - open * 18.0));
        float soft = exp(-d * d * 6.7) * (0.52 + noise * 0.63);
        float crest = exp(-abs(d - contour * 1.19) * 26.0) * pow(fold, 2.5) * (0.28 + threads * 0.94);
        float spoke = 0.5 + 0.5 * sin(a * 5.0 - d * 28.0 + noise * 2.2 + time * 1.68);
        float plume = pow(spoke, 6.0) * exp(-abs(d - contour * 1.45) * 7.3);
        float arcPhase = a * 7.0 - d * 24.0 + time * 1.6;
        float lace = exp(-abs(d - contour * (1.05 + 0.29 * sin(arcPhase))) * 48.0)
                    * pow(0.5 + 0.5 * sin(a * 4.0 + time * 0.96 + noise * 2.8), 2.5);
        float outerVeil = exp(-abs(d - contour * 1.54) * 6.5) * noise * pow(spoke, 2.0);
        float falloff = 1.0 - smoothstep(0.62, 1.0, r);

        float3 copper = float3(1.0, 0.30, 0.11);
        float3 icy = float3(0.13, 0.60, 1.0);
        float3 violet = float3(0.64, 0.24, 1.0);
        float3 turquoise = float3(0.12, 1.0, 0.79);
        float3 hot = mix(icy, copper, s.color.r * 0.82);
        float3 cool = mix(violet, turquoise, 0.50 + 0.50 * sin(angle * 2.0 + d * 3.7));
        float3 spectral = mix(hot, cool, saturate(0.52 + 0.49 * sin(angle * 2.0 + noise * 2.2 + 0.63)));
        float3 white = float3(0.87, 0.93, 1.0);
        float3 ultraviolet = float3(0.32, 0.19, 1.0);
        float3 rose = float3(1.0, 0.27, 0.58);
        float3 corona = mix(ultraviolet, rose, threads) * (0.82 * plume + 0.32 * outerVeil)
                      + mix(turquoise, copper, 0.5 + 0.5 * sin(arcPhase)) * lace * 0.94;
        float3 color = spectral * (rim * 2.75 + inner * 1.45 + streams * 1.45 + soft * 0.48)
                     + white * (rim * fold * 0.85 + throat * (0.55 + open * 3.02))
                     + (corona + copper * crest * 1.32) * open;
        return effect(float4(color * (0.61 + open * 0.81) * falloff * s.color.a, 0.0));
    }

    if (kind > 6.5) {
        // Two rough edges split under pressure, with a hot lip and a dark throat.
        float2 p = in.uv;
        float y = p.y;
        float open = s.params.y;
        float seed = s.params.z;
        float grain = valueNoise(float3(p * 11.0, seed + u.cameraPos.w * 1.15));
        float kink = y * 0.34 + (valueNoise(float3(y * 7.0, seed, 0.3)) - 0.5) * 0.43;
        float taper = pow(saturate(1.0 - abs(y) / 0.89), 0.72);
        float width = (0.018 + open * 0.36) * taper * (0.69 + grain * 0.45);
        float across = abs(p.x - kink);
        float distanceToEdge = abs(across - width);
        float edge = exp(-distanceToEdge * (53.0 + grain * 27.0));
        float glow = exp(-distanceToEdge * 10.0) * (0.62 + grain * 0.38);
        float ends = smoothstep(0.0, 0.36, taper);
        float cavity = (1.0 - smoothstep(width - 0.025, width + 0.016, across)) * open * ends;
        float3 rgb = (s.color.rgb * glow * 1.7 + mix(s.color.rgb, float3(1, 0.84, 0.46), 0.70) * edge * 2.5) * ends;
        return effect(float4(rgb * s.color.a, min(0.62, cavity * s.color.a * 0.52)));
    }

    if (kind > 5.5) {
        float2 p = in.uv;
        float focus = s.params.y;
        float radius = mix(0.52, 0.31, focus);
        float rim = abs(r - radius);
        float fine = max(0.007, fwidth(r) * 0.75);
        float glass = exp(-rim * rim / (fine * fine * 6.0));
        float echoDistance = (r - radius - 0.09) * 37.0;
        float echo = exp(-echoDistance * echoDistance) * (1.0 - focus * 0.6);
        float halo = exp(-r * r * 8.0);
        float seam = exp(-abs(p.y) * 75.0) * pow(saturate(1.0 - abs(p.x)), 2.0);
        float hot = exp(-r * r * 76.0);
        float3 cold = s.color.rgb;
        float3 white = float3(0.82, 0.92, 1.0);
        float glints = 0.38 + 0.62 * abs(p.x) / max(0.001, r);
        float3 light = cold * (glass * glints * 1.35 + echo * 0.45 + halo * 0.42)
            + white * (glass * glints * focus + seam * (0.25 + focus * 1.5) + hot * focus * 1.6);
        return effect(float4(light * s.color.a, 0.0));
    }

    if (kind < 0.5) {
        // Additive glow with a hot center.
        float g = pow(saturate(1.0 - r), 2.2) + exp(-r * r * 40.0) * 2.5;
        float3 col = mix(s.color.rgb, float3(1), exp(-r * r * 30.0) * 0.6) * g * s.color.a * 1.4;
        return effect(float4(col, 0.0));
    }

    if (kind < 1.5) {
        // Fireball: turbulent sphere that expands, cools from white to red, then turns to smoke.
        float age = s.params.y;
        float seed = s.params.z;
        float3 p = float3(in.uv * 2.2, seed + age * 1.5);
        float turb = fbm(p + fbm(p * 1.7 + seed) * 0.8);
        float radius = mix(0.35, 0.95, sqrt(age));
        float shape = radius - r + (turb - 0.5) * 0.55;
        float body = smoothstep(0.0, 0.18, shape);
        if (body <= 0.0) discard_fragment();
        float heat = saturate((1.0 - age * 1.25) * (0.6 + turb) * smoothstep(0.0, 0.5, shape));
        float3 fire = heat > 0.66 ? mix(float3(1.0, 0.75, 0.3), float3(1.0, 0.97, 0.85), (heat - 0.66) * 3.0)
                    : heat > 0.33 ? mix(float3(0.9, 0.25, 0.05), float3(1.0, 0.75, 0.3), (heat - 0.33) * 3.0)
                    : mix(float3(0.25, 0.05, 0.02), float3(0.9, 0.25, 0.05), heat * 3.0);
        float emissive = heat * heat * 7.0 + heat * 0.8;
        float smoke = body * smoothstep(0.2, 0.9, age) * 0.75 * (1.0 - age * 0.6);
        float3 smokeColor = float3(0.06, 0.055, 0.05) * (0.5 + turb);
        // Premultiplied: smoke occludes (alpha), fire adds light.
        float3 col = fire * emissive * body + smokeColor * smoke;
        float fadeOut = 1.0 - smoothstep(0.75, 1.0, age);
        return effect(float4(col * fadeOut, smoke * fadeOut));
    }

    if (kind > 3.5) {
        float age = s.params.y;
        float3 p = float3(in.uv * float2(2.1, 1.8), s.params.z + age * 0.74);
        float n = valueNoise(p);
        float wisps = smoothstep(0.27, 0.81, valueNoise(p * 1.62 + n * 1.83));
        float mask = 1.0 - smoothstep(0.06, 0.99, r + (n - 0.5) * 0.44);
        float opacity = mask * (1.0 - age) * s.color.a * (0.42 + wisps * 0.58);
        return effect(float4(s.color.rgb * (0.52 + 0.73 * wisps) * opacity, opacity));
    }
    if (kind > 2.5) {
        float age = s.params.y;
        float noise = valueNoise(float3(in.uv * 4.0, s.params.z + age * 0.9));
        float opacity = (1.0 - smoothstep(0.12, 1.0, r + noise * 0.2)) * (1.0 - age) * s.color.a;
        return effect(float4(s.color.rgb * opacity, opacity));
    }

    return effect(healthBar(in.uv, s));
}

// ---------------------------------------------------------------------------------------------
// Fog of war: a darkening sheet over the play plane, from a per-cell visibility texture.
// ---------------------------------------------------------------------------------------------

struct FogParams {
    float4 rect;   // sim origin.xy, size.xy
    float4 extra;  // x = plane height, y = margin, z = time, w = scouting coverage
};

struct FogOut {
    float4 position [[position]];
    float2 uv;        // 0...1 across the map (outside the map beyond 0/1)
    float2 simPos;
};

vertex FogOut fog_vertex(uint vid [[vertex_id]], constant FogParams& p [[buffer(3)]],
                         constant FrameUniforms& u [[buffer(2)]]) {
    const float2 corners[6] = { {0,0}, {1,0}, {1,1}, {0,0}, {1,1}, {0,1} };
    float2 c = corners[vid];
    float margin = p.extra.y;
    float2 sim = p.rect.xy - margin + c * (p.rect.zw + 2.0 * margin);
    FogOut o;
    // World = (sim.x, height, -sim.y).
    o.position = u.viewProj * float4(sim.x, p.extra.x, -sim.y, 1);
    o.uv = (sim - p.rect.xy) / p.rect.zw;
    o.simPos = sim;
    return o;
}

fragment EffectOut fog_fragment(FogOut in [[stage_in]], constant FogParams& p [[buffer(3)]],
                             texture2d<float> fog [[texture(0)]], sampler s [[sampler(0)]]) {
    if (p.extra.w > 0.5) {
        if (any(in.uv < 0.0) || any(in.uv > 1.0)) return effect(float4(0.00024, 0.00036, 0.0009, 0.6), 0.0);
        constexpr sampler coverageSampler(address::clamp_to_edge, filter::nearest);
        float level = fog.sample(coverageSampler, in.uv).r;
        // Keep the four states distinct at the edges of a scout's sensor footprint.
        float4 tint;
        if (level > 0.83)       tint = float4(0.025, 0.24, 0.135, 0.48); // in range
        else if (level > 0.50)  tint = float4(0.025, 0.19, 0.32, 0.64);  // recent
        else if (level > 0.17)  tint = float4(0.23, 0.105, 0.022, 0.64); // older or undated
        else                    tint = float4(0.016, 0.010, 0.027, 0.89); // unexplored
        return effect(float4(tint.rgb * tint.a, tint.a), 0.0);
    }
    // Wobble the lookup a little so cell edges read as soft, drifting cloud rather than a grid.
    float t = p.extra.z;
    float2 wobble = float2(valueNoise(float3(in.simPos * 0.03, t * 0.15)), valueNoise(float3(in.simPos * 0.03 + 17.0, t * 0.15))) - 0.5;
    float2 uv = in.uv + wobble * (24.0 / p.rect.zw);
    float v = fog.sample(s, uv).r;   // 0 unexplored, ~0.5 explored, 1 visible
    float darkness = v < 0.5 ? mix(0.9, 0.55, smoothstep(0.0, 0.5, v)) : mix(0.55, 0.0, smoothstep(0.5, 0.95, v));
    // Beyond the map edge: dark, unexplored space.
    if (any(in.uv < 0.0) || any(in.uv > 1.0)) darkness = max(darkness, 0.6);
    float grain = valueNoise(float3(in.simPos * 0.08, t * 0.3)) * 0.06;
    float a = saturate(darkness + grain * darkness);
    // Near-black with a hint of blue. Linear values: 0.02 here would already read as a visible
    // haze after sRGB encoding, so keep the tint tiny.
    return effect(float4(float3(0.0004, 0.0006, 0.0015) * a, a), 0.0);
}

// ---------------------------------------------------------------------------------------------
// Post-processing: bloom and tonemapping.
// ---------------------------------------------------------------------------------------------

struct PostParams {
    float4 texel;     // xy = source texel size
    float4 settings;  // x = exposure, y = bloom strength, z = vignette, w = time
    float4 output;    // x = peak output (1 = SDR white; above 1 = EDR headroom), y = dither (1 for 8-bit output),
                      // z = 1 / bloom levels (the up chain sums one copy of the scene per level)
    float4 lens;      // x = star spikes, y = anamorphic streak, z = halation, w = grain (each 0 = off)
    float4 lens2;     // x = chromatic fringe, y = aspect (width / height)
    float4 star;      // xy = star's screen UV, z = 1 if in front of the camera, w = spike length (screen heights)
    float4 starColor; // rgb = star colour × intensity
    float4 gradeShadow;    // rgb = shadow tint, w = saturation
    float4 gradeHighlight; // rgb = highlight tint, w = warmth
};

struct FullscreenOut {
    float4 position [[position]];
    float2 uv;
};

vertex FullscreenOut fullscreen_vertex(uint vid [[vertex_id]]) {
    float2 p = float2((vid << 1) & 2, vid & 2) * 2.0 - 1.0;
    FullscreenOut o;
    o.position = float4(p, 0, 1);
    o.uv = float2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return o;
}

struct LensPassParams {
    float4 optics;
    float4 sampling;
};

kernel void lens_tile_max(texture2d<float, access::read> motion [[texture(0)]],
                          texture2d<float, access::write> tiles [[texture(1)]],
                          uint2 tile [[thread_position_in_grid]]) {
    uint2 first = tile * 16;
    uint2 size = uint2(motion.get_width(), motion.get_height());
    uint2 end = min(first + 16, size);
    float2 fastest = 0;
    for (uint y = first.y; y < end.y; ++y) {
        for (uint x = first.x; x < end.x; ++x) {
            float2 v = motion.read(uint2(x, y)).xy * float2(size);
            if (dot(v, v) > dot(fastest, fastest)) fastest = v;
        }
    }
    tiles.write(float4(fastest, 0, 0), tile);
}

static float lensDepth(texture2d<float> depth, float2 uv, constant LensPassParams& p) {
    constexpr sampler point(coord::normalized, address::clamp_to_edge, filter::nearest);
    float2 slope = (uv * 2.0 - 1.0) * float2(p.optics.z, 1) * p.optics.y;
    return depth.sample(point, uv + p.sampling.xy).r * rsqrt(1.0 + dot(slope, slope));
}

static float lensRawCoC(float depth, float height, constant LensPassParams& p) {
    float radius = p.optics.w * (1.0 - p.optics.x / max(depth, 2.0)) * height / (2.0 * p.optics.y);
    return radius * p.sampling.w;
}

static float lensCoC(float depth, float height, constant LensPassParams& p) {
    return clamp(lensRawCoC(depth, height, p), -36.0, 36.0);
}

fragment float4 lens_bokeh_fragment(FullscreenOut in [[stage_in]], constant LensPassParams& p [[buffer(0)]],
                                    texture2d<float> scene [[texture(0)]], texture2d<float> depth [[texture(1)]],
                                    sampler linearSampler [[sampler(0)]]) {
    float2 size = float2(scene.get_width(), scene.get_height());
    float centerDepth = lensDepth(depth, in.uv, p);
    float centerRadius = lensCoC(centerDepth, size.y, p);
    float scan = max(abs(centerRadius), 18.0 * p.sampling.w);
    float3 base = scene.sample(linearSampler, in.uv).rgb;
    float3 same = base;
    float3 near = 0;
    float sameWeight = 1;
    float nearWeight = 0;
    // A deterministic disk gather keeps out-of-focus highlights round and allows near bokeh to spill over a far edge.
    constexpr int taps = 24;
    for (int i = 0; i < taps; ++i) {
        float angle = float(i) * 2.39996323;
        float radius = sqrt((float(i) + 0.5) / taps) * scan;
        float2 uv = in.uv + float2(cos(angle), sin(angle)) * radius / size;
        float z = lensDepth(depth, uv, p);
        float c = lensCoC(z, size.y, p);
        float weight = smoothstep(radius - 1.25, radius + 1.25, abs(c));
        if (weight <= 0.0) continue;
        float3 rgb = scene.sample(linearSampler, uv).rgb;
        if (c < -0.75 && z < centerDepth * 0.98) {
            near += rgb * weight;
            nearWeight += weight;
        } else {
            float compatible = 1.0 - smoothstep(1.0, 8.0, abs(c - centerRadius));
            same += rgb * weight * compatible;
            sameWeight += weight * compatible;
        }
    }
    float coverage = saturate(nearWeight / float(taps) * 1.5);
    return float4(mix(same / sameWeight, near / max(nearWeight, 1e-4), coverage), coverage);
}

static float2 screenVelocity(texture2d<float> motion, float2 uv, constant LensPassParams& p) {
    constexpr sampler point(coord::normalized, address::clamp_to_edge, filter::nearest);
    float2 size = float2(motion.get_width(), motion.get_height());
    return motion.sample(point, uv + p.sampling.xy).xy * size * p.sampling.z;
}

fragment float4 lens_resolve_fragment(FullscreenOut in [[stage_in]], constant LensPassParams& p [[buffer(0)]],
                                      texture2d<float> scene [[texture(0)]], texture2d<float> depth [[texture(1)]],
                                      texture2d<float> motion [[texture(2)]], texture2d<float, access::read> tiles [[texture(3)]],
                                      texture2d<float> bokeh [[texture(4)]], sampler linearSampler [[sampler(0)]]) {
    float2 size = float2(motion.get_width(), motion.get_height());
    float3 original = scene.sample(linearSampler, in.uv).rgb;
    float centerDepth = lensDepth(depth, in.uv, p);
    float3 blurred = original;
    if (p.sampling.z > 0.0) {
        int2 tile = int2(clamp((in.uv + p.sampling.xy) * size / 16.0, 0.0, float2(tiles.get_width() - 1, tiles.get_height() - 1)));
        float2 velocity = screenVelocity(motion, in.uv, p);
        float2 fastest = velocity;
        int2 high = int2(tiles.get_width(), tiles.get_height()) - 1;
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                float2 v = tiles.read(uint2(clamp(tile + int2(x, y), int2(0), high))).xy * p.sampling.z;
                if (dot(v, v) > dot(fastest, fastest)) fastest = v;
            }
        }
        float2 guide = length(velocity) > 0.75 ? velocity : fastest;
        float speed = length(guide);
        if (speed > 0.75) {
            float2 axis = guide / speed;
            float radius = min(speed, 24.0);
            float3 sum = original;
            float total = 1;
            for (int i = 0; i < 12; ++i) {
                float offset = ((float(i) + 0.5) / 6.0 - 1.0) * radius;
                float2 uv = in.uv + offset * axis / size;
                float z = lensDepth(depth, uv, p);
                float2 other = screenVelocity(motion, uv, p);
                float reach = max(length(velocity), 0.5);
                if (z < centerDepth * 0.985) reach = max(0.0, abs(dot(other, axis)) - 2.5 * abs(dot(other, float2(-axis.y, axis.x))));
                else if (z > centerDepth * 1.015) reach *= 0.30;
                float weight = (1.0 - smoothstep(reach * 0.65, reach + 0.65, abs(offset))) * 0.70;
                if (weight <= 0.0) continue;
                sum += scene.sample(linearSampler, uv).rgb * weight;
                total += weight;
            }
            blurred = sum / total;
        }
    }
    float c = abs(lensCoC(centerDepth, scene.get_height(), p));
    float4 gathered = bokeh.sample(linearSampler, in.uv);
    return float4(mix(blurred, gathered.rgb, max(smoothstep(0.9, 4.0, c), gathered.a)), 1.0);
}

// Running average in linear HDR: bloom, grading and tone mapping run once after the shutter closes.
kernel void lens_accumulate(constant uint& index [[buffer(0)]],
                            texture2d<float, access::read> sample [[texture(0)]],
                            texture2d<float, access::read_write> exposure [[texture(1)]],
                            uint2 pixel [[thread_position_in_grid]]) {
    float4 color = sample.read(pixel);
    if (index > 0) color = mix(exposure.read(pixel), color, 1.0 / float(index + 1));
    exposure.write(color, pixel);
}

fragment float4 lens_shutter_filter_fragment(FullscreenOut in [[stage_in]], constant LensPassParams& p [[buffer(0)]],
                                             texture2d<float> image [[texture(0)]], texture2d<float> depth [[texture(1)]],
                                             sampler linearSampler [[sampler(0)]]) {
    float2 size = float2(image.get_width(), image.get_height());
    float center = lensRawCoC(lensDepth(depth, in.uv, p), size.y, p);
    float4 color = image.sample(linearSampler, in.uv);
    float sigma = min(7.0, abs(center) * 0.14);
    if (sigma < 0.65) return color;
    float2 direction = p.sampling.z > 0 ? float2(0, 1) : float2(1, 0);
    float total = 1.0;
    for (int i = -10; i <= 10; ++i) {
        if (i == 0) continue;
        float2 uv = in.uv + direction * float(i) / size;
        float neighbor = lensRawCoC(lensDepth(depth, uv, p), size.y, p);
        float compatible = 1.0 - smoothstep(2.0, 8.0, abs(center - neighbor));
        float weight = compatible * exp(-0.5 * float(i * i) / (sigma * sigma));
        color += image.sample(linearSampler, uv) * weight;
        total += weight;
    }
    return color / total;
}

/// 13-tap downsample (Call of Duty: Advanced Warfare), weighted to avoid aliasing and flicker.
static float3 downsample13(texture2d<float> t, sampler s, float2 uv, float2 texel) {
    float3 a = t.sample(s, uv + texel * float2(-2, -2)).rgb;
    float3 b = t.sample(s, uv + texel * float2( 0, -2)).rgb;
    float3 c = t.sample(s, uv + texel * float2( 2, -2)).rgb;
    float3 d = t.sample(s, uv + texel * float2(-2,  0)).rgb;
    float3 e = t.sample(s, uv).rgb;
    float3 f = t.sample(s, uv + texel * float2( 2,  0)).rgb;
    float3 g = t.sample(s, uv + texel * float2(-2,  2)).rgb;
    float3 h = t.sample(s, uv + texel * float2( 0,  2)).rgb;
    float3 i = t.sample(s, uv + texel * float2( 2,  2)).rgb;
    float3 j = t.sample(s, uv + texel * float2(-1, -1)).rgb;
    float3 k = t.sample(s, uv + texel * float2( 1, -1)).rgb;
    float3 l = t.sample(s, uv + texel * float2(-1,  1)).rgb;
    float3 m = t.sample(s, uv + texel * float2( 1,  1)).rgb;
    return e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
}

static float luminance(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }

fragment float4 bloom_prefilter(FullscreenOut in [[stage_in]], constant PostParams& p [[buffer(0)]],
                                texture2d<float> src [[texture(0)]], sampler s [[sampler(0)]]) {
    // No threshold: bloom is a fixed fraction of all the scene's light (lens scatter), so only what's bright
    // enough shows it. A gentle limiter keeps a single very hot pixel from flickering the whole chain.
    float3 c = downsample13(src, s, in.uv, p.texel.xy);
    c /= 1.0 + luminance(c) * 0.02;
    return float4(c, 1);
}

fragment float4 bloom_down(FullscreenOut in [[stage_in]], constant PostParams& p [[buffer(0)]],
                           texture2d<float> src [[texture(0)]], sampler s [[sampler(0)]]) {
    return float4(downsample13(src, s, in.uv, p.texel.xy), 1);
}

/// 9-tap tent upsample, added onto the next-larger mip.
fragment float4 bloom_up(FullscreenOut in [[stage_in]], constant PostParams& p [[buffer(0)]],
                         texture2d<float> src [[texture(0)]], sampler s [[sampler(0)]]) {
    float2 t = p.texel.xy;
    float3 c = src.sample(s, in.uv).rgb * 4.0;
    c += (src.sample(s, in.uv + float2(-t.x, 0)).rgb + src.sample(s, in.uv + float2(t.x, 0)).rgb
        + src.sample(s, in.uv + float2(0, -t.y)).rgb + src.sample(s, in.uv + float2(0, t.y)).rgb) * 2.0;
    c += src.sample(s, in.uv + t).rgb + src.sample(s, in.uv - t).rgb
       + src.sample(s, in.uv + float2(t.x, -t.y)).rgb + src.sample(s, in.uv + float2(-t.x, t.y)).rgb;
    return float4(c / 16.0, 1);
}

/// Khronos PBR Neutral: leaves colours below ~0.8 untouched (UI decals stay true), rolls off
/// highlights smoothly and desaturates them toward white. `white` is the brightest output: 1 for SDR (the
/// Khronos curve exactly), the display's live EDR headroom otherwise, so the shoulder stretches up to it while
/// everything below the knee keeps its SDR tone.
static float3 pbrNeutral(float3 color, float white) {
    const float startCompression = 0.8 - 0.04;
    const float desaturation = 0.15;
    float x = min(color.r, min(color.g, color.b));
    float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
    color -= offset;
    float peak = max(color.r, max(color.g, color.b));
    if (peak < startCompression) return color;
    float d = white - startCompression;
    float newPeak = white - d * d / (peak + d - startCompression);
    color *= newPeak / peak;
    float g = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
    return mix(color, newPeak * float3(1.0), g);
}

/// Six-point diffraction spikes from a hexagonal aperture, fading where something covers the star.
static float3 starSpikes(float2 uv, constant PostParams& p, texture2d<float> scene, sampler s) {
    if (p.lens.x <= 0.0 || p.star.z <= 0.0) return float3(0);
    float2 d = (uv - p.star.xy) * float2(p.lens2.y, 1.0);
    float reach = p.star.w;
    if (dot(d, d) > reach * reach * 4.0) return float3(0);
    // The star's own pixel tells whether a hull or rock is in front of it.
    float2 at = clamp(p.star.xy, 0.0, 1.0);
    float bright = luminance(scene.sample(s, at).rgb);
    float visible = smoothstep(1.5, 6.0, bright) * step(abs(p.star.x - 0.5), 0.6) * step(abs(p.star.y - 0.5), 0.6);
    if (visible <= 0.0) return float3(0);
    float spikes = 0.0;
    for (int k = 0; k < 3; k++) {
        float angle = 0.26 + float(k) * 1.0472;
        float2 v = float2(cos(angle), sin(angle));
        float along = abs(dot(d, v));
        float across = abs(dot(d, float2(-v.y, v.x)));
        spikes += exp(-across / (0.0012 + along * 0.012)) * exp(-along / reach) * (0.5 + 0.5 * exp(-along / (reach * 0.25)));
    }
    return p.starColor.rgb * spikes * visible * p.lens.x * 0.5;
}

/// A horizontal anamorphic streak through very bright light, from a small bloom mip.
static float3 anamorphicStreak(float2 uv, constant PostParams& p, texture2d<float> mip, sampler s) {
    if (p.lens.y <= 0.0) return float3(0);
    float3 sum = float3(0);
    float total = 0.0;
    for (int i = -12; i <= 12; i++) {
        float x = float(i) / 12.0;
        float w = exp(-abs(x) * 3.0);
        float3 c = mip.sample(s, uv + float2(x * 0.32, 0)).rgb * p.output.z;
        sum += max(c - 1.2, 0.0) * w;
        total += w;
    }
    return sum / total * float3(0.45, 0.62, 1.0) * p.lens.y * 0.6;
}

/// The map's grade, before the tone map: tinted darks and brights, saturation, warmth.
static float3 grade(float3 c, constant PostParams& p) {
    float l = luminance(c);
    float highs = smoothstep(0.15, 1.2, l);
    c *= mix(p.gradeShadow.rgb, p.gradeHighlight.rgb, highs);
    c = max(mix(float3(luminance(c)), c, p.gradeShadow.w), 0.0);
    float w = p.gradeHighlight.w * 0.12;
    return c * float3(1.0 + w, 1.0, 1.0 - w);
}

fragment float4 display_copy_fragment(FullscreenOut in [[stage_in]], texture2d<float> source [[texture(0)]]) {
    return source.read(uint2(in.position.xy));
}

fragment float4 composite_fragment(FullscreenOut in [[stage_in]], constant PostParams& p [[buffer(0)]],
                                   texture2d<float> scene [[texture(0)]], texture2d<float> bloom [[texture(1)]],
                                   texture2d<float> streakMip [[texture(2)]], texture2d<float> wideMip [[texture(3)]],
                                   sampler s [[sampler(0)]]) {
    float2 q = in.uv - 0.5;
    float3 c = scene.sample(s, in.uv).rgb;
    if (p.lens2.x > 0.0) {
        // Lateral chromatic aberration: red and blue land a little apart toward the frame edges.
        float2 shift = q * dot(q, q) * p.lens2.x * 0.02;
        c.r = scene.sample(s, in.uv + shift).r;
        c.b = scene.sample(s, in.uv - shift).b;
    }
    c = mix(c, bloom.sample(s, in.uv).rgb * p.output.z, p.settings.y);
    // Halation: the widest scatter, red-tinted, as light bleeds back through film.
    c += wideMip.sample(s, in.uv).rgb * p.output.z * float3(1.0, 0.32, 0.16) * p.lens.z * 0.08;
    c += anamorphicStreak(in.uv, p, streakMip, s);
    c += starSpikes(in.uv, p, scene, s);
    c = grade(c, p);
    c *= p.settings.x;
    c *= 1.0 - p.settings.z * dot(q, q) * 2.0;
    c = pbrNeutral(max(c, 0.0), max(p.output.x, 1.0));
    if (p.lens.w > 0.0) {
        // Film grain, strongest in the mid-tones, about 2% at full strength.
        float n = hash13(float3(in.position.xy * 1.37, fract(p.settings.w * 0.917) * 97.0)) - 0.5;
        float l = saturate(luminance(c));
        c += n * p.lens.w * 0.04 * (l * (1.0 - l) * 2.0 + 0.1);
    }
    // Dither to hide banding in dark gradients (8-bit sRGB output; a float drawable doesn't band).
    float noise = hash13(float3(in.position.xy, fract(p.settings.w) * 61.0)) - 0.5;
    c += noise / 255.0 * p.output.y;
    return float4(c, 1);
}

// ---------------------------------------------------------------------------------------------
// Sky lighting: the gas cubemap, and image-based lighting baked from the sky once per map
// ---------------------------------------------------------------------------------------------

struct SkyBakeParams {
    float4 data;   // x = cube face, y = roughness (prefilter), z = source size (texels per face), w = source mips
};

/// World direction through texel coordinates `uv` (0..1, y down) of a cube face, in Metal's face order and
/// orientation (+X, -X, +Y, -Y, +Z, -Z).
static float3 cubeDirection(uint face, float2 uv) {
    float2 c = uv * 2.0 - 1.0;
    float3 d;
    switch (face) {
        case 0: d = float3(1, -c.y, -c.x); break;
        case 1: d = float3(-1, -c.y, c.x); break;
        case 2: d = float3(c.x, 1, c.y); break;
        case 3: d = float3(c.x, -1, -c.y); break;
        case 4: d = float3(c.x, -c.y, 1); break;
        default: d = float3(-c.x, -c.y, -1); break;
    }
    return normalize(d);
}

fragment float4 atmosphere_transmittance_fragment(FullscreenOut in [[stage_in]]) {
    float rho = atmosphereH * in.uv.y;
    float radius = sqrt(1.0 + rho * rho);
    float distance = mix(atmosphereTop - radius, rho + atmosphereH, in.uv.x);
    float mu = (atmosphereTop * atmosphereTop - radius * radius - distance * distance)
        / max(2.0 * radius * distance, 1e-6);
    constexpr int steps = 48;
    float2 depth = 0;
    for (int i = 0; i < steps; ++i) {
        float t = distance * (float(i) + 0.5) / steps;
        depth += atmosphereDensity(sqrt(max(1.0, radius * radius + t * (2.0 * radius * mu + t))));
    }
    return float4(exp(-atmosphereExtinction(depth * distance / steps)), 1);
}

fragment float4 atmosphere_multiple_scattering_fragment(FullscreenOut in [[stage_in]],
                                                        texture2d<float> trans [[texture(0)]],
                                                        sampler linearSampler [[sampler(0)]]) {
    float r = mix(1.0, atmosphereTop, in.uv.y);
    float muSun = in.uv.x * 2.0 - 1.0;
    float3 sun = float3(sqrt(max(0.0, 1.0 - muSun * muSun)), muSun, 0);
    float3 secondOrder = 0;
    float3 feedback = 0;
    // Uniform solid-angle samples over the sphere, using the isotropic phase for later orders.
    constexpr int directions = 24;
    constexpr int steps = 16;
    for (int i = 0; i < directions; ++i) {
        float mu = (2.0 * float(i) + 1.0) / directions - 1.0;
        float azimuth = float(i) * 2.39996323;
        float sinTheta = sqrt(max(0.0, 1.0 - mu * mu));
        float3 ray = float3(cos(azimuth) * sinTheta, mu, sin(azimuth) * sinTheta);
        float ground = shellRoots(r, mu, 1.0).x;
        float stop = shellRoots(r, mu, atmosphereTop).y;
        if (ground >= 0.0) stop = min(stop, ground);
        float stepSize = stop / steps;
        float3 throughput = 1.0;
        for (int j = 0; j < steps; ++j) {
            float3 p = float3(0, r, 0) + ray * (float(j) + 0.5) * stepSize;
            float radius = max(1.0, length(p));
            float2 density = atmosphereDensity(radius);
            float3 extinction = atmosphereExtinction(density);
            float3 scattering = rayleighBeta * density.x + mieBeta * density.y;
            float3 stepTransmission = exp(-extinction * stepSize);
            float3 weight = throughput * scattering * (1.0 - stepTransmission) / max(extinction, 1e-5);
            secondOrder += weight * sunThroughAtmosphere(radius, dot(p, sun) / radius, 0.004, trans, linearSampler);
            feedback += weight;
            throughput *= stepTransmission;
        }
    }
    return float4((secondOrder / directions) / max(0.05, 1.0 - feedback / directions), 1.0);
}

fragment float4 sky_gas_fragment(FullscreenOut in [[stage_in]], constant FrameUniforms& u [[buffer(2)]],
                                 constant SkyBakeParams& p [[buffer(0)]],
                                 texture2d<float> trans [[texture(1)]], texture2d<float> multi [[texture(2)]],
                                 sampler linearSampler [[sampler(0)]]) {
    return skyGas(cubeDirection(uint(p.data.x), in.uv), u, trans, multi, linearSampler);
}

/// The sky as the hulls see it: gas and the lit moon or planet. Stars are left out (sub-texel points at this
/// resolution) and so is the sun, whose sharp highlight is added analytically.
fragment float4 sky_environment_fragment(FullscreenOut in [[stage_in]], constant FrameUniforms& u [[buffer(2)]],
                                         constant SkyBakeParams& p [[buffer(0)]],
                                         texture2d<float> trans [[texture(1)]], texture2d<float> multi [[texture(2)]],
                                         sampler linearSampler [[sampler(0)]]) {
    float3 dir = cubeDirection(uint(p.data.x), in.uv);
    float3 gas = skyGas(dir, u, trans, multi, linearSampler).rgb;
    return float4(skyBody(gas, dir, u, trans, multi, linearSampler), 1);
}

static float2 hammersley(uint i, uint n) {
    return float2((float(i) + 0.5) / float(n), float(reverse_bits(i)) * 2.3283064365386963e-10);
}

static float3 tangentToWorld(float3 v, float3 n) {
    float3 up = abs(n.y) < 0.999 ? float3(0, 1, 0) : float3(1, 0, 0);
    float3 t = normalize(cross(up, n));
    float3 b = cross(n, t);
    return t * v.x + b * v.y + n * v.z;
}

static float3 importanceGGX(float2 xi, float3 n, float roughness) {
    float a = roughness * roughness;
    float phi = 2.0 * PI * xi.x;
    float cosTheta = sqrt((1.0 - xi.y) / (1.0 + (a * a - 1.0) * xi.y));
    float sinTheta = sqrt(1.0 - cosTheta * cosTheta);
    return tangentToWorld(float3(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta), n);
}

static float ggxD(float ndh, float roughness) {
    float a = roughness * roughness, a2 = a * a;
    float d = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}

/// Split-sum prefilter (Karis 2013) with filtered importance sampling: each sample reads the source mip whose
/// texels match the sample's solid angle, so a few samples stay smooth.
fragment float4 sky_prefilter_fragment(FullscreenOut in [[stage_in]], constant SkyBakeParams& p [[buffer(0)]],
                                       texturecube<float> source [[texture(0)]], sampler s [[sampler(0)]]) {
    float3 n = cubeDirection(uint(p.data.x), in.uv);
    float roughness = p.data.y;
    if (roughness <= 0.0) return float4(source.sample(s, n, level(0.0)).rgb, 1);
    const uint count = 96;
    float texelAngle = 4.0 * PI / (6.0 * p.data.z * p.data.z);
    float3 sum = 0;
    float weight = 0;
    for (uint i = 0; i < count; ++i) {
        float3 h = importanceGGX(hammersley(i, count), n, roughness);
        float3 l = 2.0 * dot(n, h) * h - n;
        float ndl = dot(n, l);
        if (ndl <= 0.0) continue;
        float ndh = max(dot(n, h), 0.0);
        float pdf = ggxD(ndh, roughness) * 0.25 + 1e-4;     // n = v: the half-vector Jacobian is 1/(4 v·h)
        float sampleAngle = 1.0 / (float(count) * pdf);
        float mip = clamp(0.5 * log2(sampleAngle / texelAngle) + 1.0, 0.0, p.data.w - 1.0);
        sum += source.sample(s, l, level(mip)).rgb * ndl;
        weight += ndl;
    }
    return float4(sum / max(weight, 1e-4), 1);
}

/// Cosine-weighted irradiance (divided by pi, so it multiplies albedo directly).
fragment float4 sky_irradiance_fragment(FullscreenOut in [[stage_in]], constant SkyBakeParams& p [[buffer(0)]],
                                        texturecube<float> source [[texture(0)]], sampler s [[sampler(0)]]) {
    float3 n = cubeDirection(uint(p.data.x), in.uv);
    const uint count = 256;
    float3 sum = 0;
    for (uint i = 0; i < count; ++i) {
        float2 xi = hammersley(i, count);
        float phi = 2.0 * PI * xi.x;
        float cosTheta = sqrt(1.0 - xi.y), sinTheta = sqrt(xi.y);
        float3 l = tangentToWorld(float3(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta), n);
        sum += source.sample(s, l, level(max(p.data.w - 4.0, 0.0))).rgb;
    }
    return float4(sum / float(count), 1);
}

/// Split-sum environment BRDF: x scales F0 and y is added (Karis 2013), by n·v (u) and roughness (v).
fragment float4 brdf_lut_fragment(FullscreenOut in [[stage_in]]) {
    float ndv = max(in.uv.x, 1e-3);
    float roughness = max(1.0 - in.uv.y, 0.02);
    float3 v = float3(sqrt(1.0 - ndv * ndv), 0, ndv);
    float k = roughness * roughness / 2.0;
    float2 sum = 0;
    const uint count = 512;
    for (uint i = 0; i < count; ++i) {
        float3 h = importanceGGX(hammersley(i, count), float3(0, 0, 1), roughness);
        float3 l = 2.0 * dot(v, h) * h - v;
        float ndl = saturate(l.z), ndh = saturate(h.z), vdh = saturate(dot(v, h));
        if (ndl <= 0.0) continue;
        float g = (ndl / (ndl * (1.0 - k) + k)) * (ndv / (ndv * (1.0 - k) + k));
        float visibility = g * vdh / (ndh * ndv);
        float fc = pow(1.0 - vdh, 5.0);
        sum += float2(1.0 - fc, fc) * visibility;
    }
    return float4(sum / float(count), 0, 1);
}


// ---------------------------------------------------------------------------------------------
// GPU particles (#157): a fixed ring of particles that lives on the GPU. The CPU sends bursts (where, which way, how
// many); kernels spawn them, move and age them, and list the live ones for one indirect draw.
// ---------------------------------------------------------------------------------------------

struct Particle {
    float4 position;  // xyz, w = age (s; negative = waiting to start)
    float4 velocity;  // xyz, w = life (s; 0 = dead slot)
    float4 hot;       // rgb at birth, a = intensity (opacity for smoke)
    float4 cool;      // rgb at death, a = size growth over life (smoke)
    float4 params;    // x = kind (0 spark, 1 chip, 2 smoke), y = width or size, z = drag (1/s), w = seed
};

struct ParticleBurst {
    float4 origin;    // xyz, w = age of the burst at the end of this frame's step (negative = still delayed)
    float4 direction; // xyz = mean direction (any length), w = weight of a random unit vector added to it
    float4 speed;     // x = speed, y = speed jitter (fraction lost at most), z = life (s), w = life jitter (+/- fraction)
    float4 hot;
    float4 cool;
    float4 params;    // as Particle.params; w = burst seed
};

struct ParticleStep {
    uint head;        // ring slot of this frame's first new particle
    uint capacity;    // power of two
    uint bursts;
    uint spawned;     // new particles this frame
    float dt;
};

static uint pcg(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

static float rand01(thread uint& state) {
    state = pcg(state);
    return float(state) * (1.0 / 4294967296.0);
}

kernel void particle_emit(device Particle* particles [[buffer(0)]],
                          const device ParticleBurst* bursts [[buffer(1)]],
                          const device uint* starts [[buffer(2)]],
                          constant ParticleStep& step [[buffer(3)]],
                          uint gid [[thread_position_in_grid]]) {
    if (gid >= step.spawned) return;
    // The burst this particle belongs to: the last one starting at or before it.
    uint lo = 0, hi = step.bursts - 1;
    while (lo < hi) {
        uint mid = (lo + hi + 1) / 2;
        if (starts[mid] <= gid) lo = mid; else hi = mid - 1;
    }
    ParticleBurst b = bursts[lo];
    uint state = pcg(gid - starts[lo] + pcg(as_type<uint>(b.params.w)));
    float z = rand01(state) * 2.0 - 1.0, a = rand01(state) * 6.2831853;
    float3 scatter = float3(sqrt(1.0 - z * z) * cos(a), z, sqrt(1.0 - z * z) * sin(a));
    float3 dir = b.direction.xyz + scatter * b.direction.w;
    dir = dot(dir, dir) > 1e-8 ? normalize(dir) : float3(0, 1, 0);
    float speed = b.speed.x * (1.0 - b.speed.y * rand01(state));
    float life = max(0.02, b.speed.z * (1.0 + b.speed.w * (rand01(state) * 2.0 - 1.0)));

    // Stored as of the start of this frame's step; the update kernel then advances it by the step. A burst sent
    // late (several ticks at once) starts already moved, so it looks the same as one sent on time.
    float age = b.origin.w - step.dt;
    float drag = b.params.z;
    float3 velocity = dir * speed;
    float3 position = b.origin.xyz;
    float moved = max(0.0, age);
    if (moved > 0.0) {
        position += velocity * (drag > 0.0 ? (1.0 - exp(-drag * moved)) / drag : moved);
        velocity *= exp(-drag * moved);
    }
    Particle p;
    p.position = float4(position, age);
    p.velocity = float4(velocity, age + step.dt >= life ? 0.0 : life);
    p.hot = b.hot;
    p.cool = b.cool;
    p.params = float4(b.params.xyz, rand01(state) * 97.0);
    particles[(step.head + gid) & (step.capacity - 1)] = p;
}

kernel void particle_update(device Particle* particles [[buffer(0)]],
                            device uint* alive [[buffer(1)]],
                            device atomic_uint* counter [[buffer(2)]],
                            constant ParticleStep& step [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
    if (i >= step.capacity) return;
    Particle p = particles[i];
    float life = p.velocity.w;
    if (life <= 0.0) return;
    float age = p.position.w;
    float moving = clamp(age + step.dt, 0.0, step.dt);
    if (moving > 0.0) {
        float drag = p.params.z;
        p.position.xyz += p.velocity.xyz * (drag > 0.0 ? (1.0 - exp(-drag * moving)) / drag : moving);
        p.velocity.xyz *= exp(-drag * moving);
    }
    age += step.dt;
    if (age >= life) {
        particles[i].velocity.w = 0.0;
        return;
    }
    p.position.w = age;
    particles[i] = p;
    if (age >= 0.0) {
        uint slot = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
        alive[slot] = i;
    }
}

/// One thread: the indirect draw's instance count, the count for the CPU's stats, and a fresh counter.
kernel void particle_args(device atomic_uint* counter [[buffer(0)]],
                          device uint* args [[buffer(1)]],
                          device uint* stats [[buffer(2)]]) {
    uint count = atomic_load_explicit(counter, memory_order_relaxed);
    args[0] = 6;      // vertices per particle
    args[1] = count;  // instances
    args[2] = 0;
    args[3] = 0;
    stats[0] = count;
    atomic_store_explicit(counter, 0u, memory_order_relaxed);
}

struct ParticleOut {
    float4 position [[position]];
    float3 worldPos;
    float2 uv;          // streaks: x along 0...1, y across -1...1; smoke: -1...1
    float4 color;       // rgb, a = intensity or opacity
    float kind [[flat]];
    float age [[flat]]; // 0...1 of life
    float seed [[flat]];
    float size [[flat]];
};

vertex ParticleOut particle_vertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                                   const device Particle* particles [[buffer(0)]],
                                   const device uint* alive [[buffer(1)]],
                                   constant FrameUniforms& u [[buffer(2)]]) {
    Particle p = particles[alive[iid]];
    float t = saturate(p.position.w / p.velocity.w);
    float kind = p.params.x;
    ParticleOut o;
    o.kind = kind;
    o.age = t;
    o.seed = p.params.w;
    if (kind > 1.5) {
        // Smoke: a camera-facing puff that grows and thins.
        const float2 corners[6] = { {-1,-1}, {1,-1}, {1,1}, {-1,-1}, {1,1}, {-1,1} };
        float2 c = corners[vid];
        float size = p.params.y * (1.0 + p.cool.a * t);
        float3 world = p.position.xyz + (u.cameraRight.xyz * c.x + u.cameraUp.xyz * c.y) * size * 0.5;
        o.position = u.viewProj * float4(world, 1);
        o.worldPos = world;
        o.uv = c;
        o.color = float4(mix(p.hot.rgb, p.cool.rgb, t), p.hot.a * (1.0 - t));
        o.size = size;
        return o;
    }
    // Sparks and chips: a ribbon from the particle back along its motion, as the CPU streaks drew.
    const float2 corners[6] = { {0,-1}, {1,-1}, {1,1}, {0,-1}, {1,1}, {0,1} };
    float2 c = corners[vid];
    float streak = kind < 0.5 ? 0.035 + 0.03 * (1.0 - t) : 0.03;
    float3 a = p.position.xyz, e = a - p.velocity.xyz * streak;
    float3 axis = e - a;
    float len = max(length(axis), 1e-3);
    float3 mid = mix(a, e, c.x);
    float3 facing = cross(axis / len, normalize(u.cameraPos.xyz - mid));
    float3 side = dot(facing, facing) > 1e-6 ? normalize(facing) : u.cameraRight.xyz;
    float width = p.params.y * 2.5;
    float3 world = mid + side * c.y * width + axis / len * width * 0.5 * (c.x * 2.0 - 1.0);
    o.position = u.viewProj * float4(world, 1);
    o.worldPos = world;
    o.uv = c;
    float fade = kind < 0.5 ? (1.0 - t) * (1.0 - t) : 1.0 - t;
    o.color = float4(mix(p.hot.rgb, p.cool.rgb, t), p.hot.a * fade);
    o.size = width;
    return o;
}

fragment EffectOut particle_fragment(ParticleOut in [[stage_in]],
                                     constant FrameUniforms& u [[buffer(2)]],
                                     constant HazardVolume* hazards [[buffer(7)]],
                                     texture3d<float> nebula [[texture(9)]],
                                     constant float4& soft [[buffer(9)]],
                                     float sceneDepth [[color(3)]]) {
    float strength = in.color.a * hazardTransmission(in.worldPos, in.position.xy, u, hazards, nebula);
    if (in.kind > 1.5) {
        // The smoke sprite's look, with the soft-particle fade against whatever is behind it.
        float r = length(in.uv);
        float noise = valueNoise(float3(in.uv * 4.0, in.seed + in.age * 0.9));
        float opacity = (1.0 - smoothstep(0.12, 1.0, r + noise * 0.2)) * strength;
        if (soft.x > 0.0) {
            float gap = sceneDepth - distance(u.cameraPos.xyz, in.worldPos);
            opacity *= smoothstep(0.0, 1.0, saturate(gap / max(in.size * 0.2 * soft.x, 0.5)));
        }
        return effect(float4(in.color.rgb * opacity, opacity));
    }
    // The spark beam's look: a hot core in a coloured halo, tapering toward the tail.
    float x = in.uv.x, y = in.uv.y;
    float ends = smoothstep(0.0, 0.32, x) * (1.0 - smoothstep(0.40, 1.0, x));
    float crossSection = y / mix(1.0, 0.38, x);
    float halo = exp(-crossSection * crossSection * 6.0);
    float core = exp(-crossSection * crossSection * 38.0);
    return effect(float4((in.color.rgb * halo * 0.8 + float3(1.0, 0.79, 0.51) * core) * strength * ends, 0.0));
}
