// Procedural 3D Neural Core engine: pure capability/state math + zero-asset
// WebGL2 GLSL ES 3.00 volumetric sphere & gyroscopic synapse rings shader.
// Designed for 100% offline/LAN deployment (~3 KB, 0 external dependencies).

export const CORE_PALETTES = {
  light: {
    primary: [0.008, 0.518, 0.780],   // #0284c7 Meiko blue
    secondary: [0.012, 0.412, 0.631], // #0369a1 deep industrial blue
    accent: [0.961, 0.620, 0.043],    // #f59e0b safety amber
    alert: [0.863, 0.149, 0.149],     // #dc2626 alert red
  },
  dark: {
    primary: [0.220, 0.741, 0.973],   // #38bdf8 luminous sky
    secondary: [0.008, 0.518, 0.780], // #0284c7 deep cyan
    accent: [0.984, 0.749, 0.141],    // #fbbf24 warm amber
    alert: [0.973, 0.443, 0.443],     // #f87171 soft coral
  },
};

const STATE_PROFILES = {
  ready:     { speed: 0.48, energy: 0.78, turbulence: 0.42, rim: 0.62, pulse: 0.12, alert: 0 },
  complete:  { speed: 0.62, energy: 0.96, turbulence: 0.48, rim: 0.78, pulse: 0.28, alert: 0 },
  composing: { speed: 0.88, energy: 1.05, turbulence: 0.64, rim: 0.82, pulse: 0.36, alert: 0 },
  asking:    { speed: 0.76, energy: 1.02, turbulence: 0.58, rim: 0.80, pulse: 0.42, alert: 0.35 },
  working:   { speed: 1.65, energy: 1.28, turbulence: 1.05, rim: 0.98, pulse: 0.88, alert: 0 },
  answering: { speed: 1.32, energy: 1.20, turbulence: 0.86, rim: 0.92, pulse: 0.95, alert: 0 },
  stopped:   { speed: 0.24, energy: 0.55, turbulence: 0.25, rim: 0.45, pulse: 0.0,  alert: 0 },
  error:     { speed: 0.58, energy: 1.04, turbulence: 0.74, rim: 0.88, pulse: 0.45, alert: 1 },
};

export function resolveCoreTier({
  motion = true,
  reduced = false,
  webgl2 = false,
  cores,
  saveData = false,
} = {}) {
  if (!motion || reduced) return "static";
  if (!webgl2 || saveData) return "css";
  if (Number.isFinite(cores) && cores > 0 && cores <= 2) return "css";
  return "webgl2";
}

export function stateVisualProfile(state = "ready") {
  return STATE_PROFILES[state] || STATE_PROFILES.ready;
}

export function dampValue(current, target, lambda = 6, dt = 1 / 60) {
  const safeDt = Math.max(0, Math.min(0.05, Number(dt) || 0));
  const factor = 1 - Math.exp(-Math.max(0, lambda) * safeDt);
  return current + (target - current) * factor;
}

export const NEURAL_VERTEX_SHADER = `#version 300 es
precision highp float;
out vec2 vUv;
void main() {
  vec2 pos = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  vUv = pos;
  gl_Position = vec4(pos * 2.0 - 1.0, 0.0, 1.0);
}
`;

export const NEURAL_FRAGMENT_SHADER = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;

uniform vec2 uResolution;
uniform float uTime;
uniform vec2 uPointer;
uniform float uEnergy;
uniform float uTurbulence;
uniform float uRim;
uniform float uPulse;
uniform float uAlert;
uniform float uDark;
uniform vec3 uColPrimary;
uniform vec3 uColSecondary;
uniform vec3 uColAccent;
uniform vec3 uColAlert;

float hash31(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.zyx + 31.32);
  return fract((p.x + p.y) * p.z);
}

float noise3(vec3 p) {
  vec3 i = floor(p);
  vec3 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float n000 = hash31(i + vec3(0,0,0));
  float n100 = hash31(i + vec3(1,0,0));
  float n010 = hash31(i + vec3(0,1,0));
  float n110 = hash31(i + vec3(1,1,0));
  float n001 = hash31(i + vec3(0,0,1));
  float n101 = hash31(i + vec3(1,0,1));
  float n011 = hash31(i + vec3(0,1,1));
  float n111 = hash31(i + vec3(1,1,1));
  float nx00 = mix(n000, n100, f.x);
  float nx10 = mix(n010, n110, f.x);
  float nx01 = mix(n001, n101, f.x);
  float nx11 = mix(n011, n111, f.x);
  float nxy0 = mix(nx00, nx10, f.y);
  float nxy1 = mix(nx01, nx11, f.y);
  return mix(nxy0, nxy1, f.z);
}

float fbm(vec3 p) {
  float v = 0.0;
  float a = 0.52;
  for (int i = 0; i < 4; i++) {
    v += a * noise3(p);
    p = p * 2.03 + vec3(1.7, -1.3, 0.9);
    a *= 0.5;
  }
  return v;
}

mat3 rotY(float a) {
  float c = cos(a), s = sin(a);
  return mat3(c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c);
}

mat3 rotX(float a) {
  float c = cos(a), s = sin(a);
  return mat3(1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c);
}

// Exact 3D tilted orbital ring: intersects screen ray (p.x, p.y, z) with a
// plane of unit normal n = (sin(tilt)*sin(az), sin(tilt)*cos(az), cos(tilt)).
vec2 gyroRing(vec2 p, float radius, float tilt, float az, float phase) {
  float st = sin(tilt), ct = cos(tilt);
  vec3 n = normalize(vec3(st * sin(az), st * cos(az), ct));
  float nz = abs(n.z) < 0.22 ? (n.z < 0.0 ? -0.22 : 0.22) : n.z;
  float z = -(n.x * p.x + n.y * p.y) / nz;
  vec3 pos3 = vec3(p, z);
  float r3 = length(pos3);
  float dScreen = abs(r3 - radius) * abs(nz);
  float ang = atan(pos3.y, pos3.x);
  float spark = 0.45 + 0.55 * pow(0.5 + 0.5 * sin(ang * 2.0 - phase), 2.0);
  float aa = max(0.004, fwidth(r3) * abs(nz));
  float band = smoothstep(0.015 + aa, 0.0015, dScreen) * spark;
  return vec2(band, z);
}

void main() {
  vec2 aspect = vec2(uResolution.x / max(1.0, uResolution.y), 1.0);
  vec2 p = (vUv - 0.5) * 2.0 * aspect;
  float radialEdge = smoothstep(0.98, 0.72, length((vUv - 0.5) * 2.0));
  if (radialEdge <= 0.001) {
    fragColor = vec4(0.0);
    return;
  }

  // Subtle breathing + pointer attraction
  vec2 center = uPointer * 0.045;
  vec2 sp = p - center;
  float r = length(sp);
  float baseRadius = 0.43 + 0.014 * sin(uTime * 1.7) + uPulse * 0.018 * sin(uTime * 5.2);

  vec3 primary = mix(uColPrimary, uColAlert, uAlert * 0.78);
  vec3 accent = mix(uColAccent, uColAlert, uAlert * 0.55);

  vec3 col = vec3(0.0);
  float alpha = 0.0;

  // 3D gyroscopic rings with true depth occlusion against the sphere
  vec2 ring1 = gyroRing(sp, baseRadius * 1.32, 1.06 + uPointer.y * 0.16, 0.42 + uTime * 0.34, uTime * 2.5);
  vec2 ring2 = gyroRing(sp, baseRadius * 1.48, 1.12 - uPointer.y * 0.14, -0.95 - uTime * 0.26, -uTime * 2.0);

  // Soft outer volumetric halo + expanding pulse wave
  float halo = exp(-max(0.0, r - baseRadius * 0.62) * 5.4) * (0.24 + 0.14 * uEnergy);
  float waveR = fract(uTime * 0.42) * 0.36;
  float wave = smoothstep(0.036, 0.0, abs(r - (baseRadius + waveR))) * (1.0 - waveR / 0.36) * uPulse * 0.52;
  vec3 haloCol = mix(primary, accent, 0.25 + 0.25 * sin(uTime + r * 4.0));
  col += haloCol * (halo + wave);
  alpha += clamp(halo * (uDark > 0.5 ? 0.78 : 0.38) + wave * 0.65, 0.0, 0.82);

  // Occlude back-half of rings behind the 3D sphere
  if (r < baseRadius) {
    if (ring1.y < 0.0) ring1.x *= 0.06;
    if (ring2.y < 0.0) ring2.x *= 0.06;
  }

  // Analytic 3D volumetric glass/neural sphere
  float edgeAA = max(0.004, fwidth(r) * 1.35);
  float sphereMask = 1.0 - smoothstep(baseRadius - edgeAA, baseRadius + edgeAA, r);
  if (sphereMask > 0.001) {
    vec2 sn = sp / baseRadius;
    float z = sqrt(max(0.0, 1.0 - dot(sn, sn)));
    vec3 normal = normalize(vec3(sn, z));

    // Rotate internal neural field by time and pointer
    mat3 m = rotY(uTime * 0.38 - uPointer.x * 0.65) * rotX(0.28 + uPointer.y * 0.55);
    vec3 q = m * (normal * (1.85 + 0.45 * uTurbulence));
    vec3 warp = vec3(
      fbm(q + vec3(0.0, uTime * 0.26, 0.0)),
      fbm(q + vec3(3.1, -uTime * 0.22, 1.4)),
      fbm(q + vec3(-2.3, 1.9, uTime * 0.25))
    );
    float field = fbm(q + warp * (1.35 + 0.55 * uTurbulence));
    // Ridged neural synapse filaments
    float ridge = pow(clamp(1.0 - abs(field * 2.0 - 1.0), 0.0, 1.0), 3.2);
    float synapse = ridge * (0.65 + 0.65 * sin(uTime * 3.4 + field * 9.0) * (0.4 + 0.6 * uPulse));

    float fresnel = pow(1.0 - z, 2.5);
    vec3 lightDir = normalize(vec3(-0.42 + uPointer.x * 0.3, 0.58 - uPointer.y * 0.3, 0.72));
    float spec = pow(max(0.0, dot(reflect(-lightDir, normal), vec3(0.0, 0.0, 1.0))), 26.0);

    vec3 bodyBase = mix(uColSecondary, primary, smoothstep(0.22, 0.78, field));
    vec3 surf = bodyBase * (uDark > 0.5 ? 0.58 : 0.30) * uEnergy;
    surf += mix(primary, accent, 0.55) * synapse * (0.85 * uEnergy);
    surf += mix(primary, vec3(1.0), 0.42) * fresnel * uRim;
    surf += vec3(1.0, 0.98, 0.94) * spec * (uDark > 0.5 ? 0.55 : 0.72);

    float sphereAlpha = sphereMask * (uDark > 0.5 ? (0.44 + 0.46 * fresnel + 0.22 * synapse) : (0.18 + 0.40 * fresnel + 0.22 * synapse));
    sphereAlpha = clamp(sphereAlpha, 0.0, 0.92);
    col = mix(col, surf, sphereMask * 0.88);
    alpha = max(alpha, sphereAlpha);
  }

  // Front gyroscopic rings
  vec3 ringCol1 = mix(primary, vec3(1.0), 0.32);
  vec3 ringCol2 = mix(accent, primary, 0.42);
  float ringAlpha = clamp((ring1.x + ring2.x) * (uDark > 0.5 ? 0.88 : 0.68), 0.0, 1.0);
  col += ringCol1 * ring1.x * 0.92 + ringCol2 * ring2.x * 0.82;
  alpha = clamp(max(alpha, ringAlpha) * radialEdge, 0.0, 1.0);

  // Premultiplied alpha output with zero square-edge bleed
  fragColor = vec4(col * alpha, alpha);
}
`;
