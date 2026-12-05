import { Break, Fn, If, Loop, vec2, vec3, vec4, floor, fract, mod, abs, mix, float, fwidth, smoothstep, clamp, max, min } from "three/tsl";
import type { MaterialValue } from "../graph/types";

// Tileable 2D noise via Gustavson's periodic classic Perlin ("pnoise", webgl-noise, MIT). `mod(Pi, rep)`
// wraps the integer lattice, so the noise tiles EXACTLY with period `rep`. Chosen over psrdnoise (simplex)
// because we don't need its analytic gradient here — the offline normal is dFdx/dFdy of the (now tileable)
// height, which tiles for free. This is the native, non-Blender tiling primitive for offline textures.
type V = MaterialValue;

const permute = (x: V): V => mod(x.mul(34).add(1).mul(x), 289) as V;
const fade = (t: V): V => t.mul(t).mul(t).mul(t.mul(t.mul(6).sub(15)).add(10)) as V;
const fadeDerivative = (t: V): V => t.mul(t).mul(t.sub(1)).mul(t.sub(1)).mul(30) as V;

// Periodic Perlin noise at P with integer period `rep` (vec2). Returns ~[-1, 1].
export const pnoise2 = Fn(([P, rep]: V[]): V => {
  // Lattice setup. floor/fract are taken on the vec2 and then broadcast: `floor(P.xyxy)` asks for four
  // lanes when only two are distinct.
  const Pi0 = (floor(P) as V).xyxy.add(vec4(0, 0, 1, 1)) as V;
  const Pf = (fract(P) as V).xyxy.sub(vec4(0, 0, 1, 1)) as V;
  const Pi = mod(mod(Pi0, rep.xyxy), 289) as V; // periodic wrap, then keep the hash in range
  // The outer permute's input is Pi.xzxz — two distinct values in four lanes. Permuting the vec2 and
  // broadcasting afterwards halves that step, and each permute carries a modulo (a division on the GPU).
  const i = permute(permute(Pi.xz).xyxy.add(Pi.yyww));
  const fx = Pf.xzxz;
  const fy = Pf.yyww;
  const gx0 = fract(i.mul(0.0243902439)).mul(2).sub(1) as V; // 1/41
  const gy = abs(gx0).sub(0.5) as V;
  const gx = gx0.sub(floor(gx0.add(0.5))) as V;
  // The four corner gradients stay in vec4 lanes (00,10,01,11) rather than being repacked into four vec2s.
  // Each lane's dot(g,g) is then just gx²+gy², and the Taylor normalisation folds into the gradient dot
  // below instead of scaling both gradient components first — same value, roughly half the shuffling.
  const norm = float(1.79284291400159).sub(
    float(0.85373472095314).mul(gx.mul(gx).add(gy.mul(gy))),
  ) as V;
  const n = gx.mul(fx).add(gy.mul(fy)).mul(norm) as V; // (n00, n10, n01, n11)
  const fadexy = fade(Pf.xy) as V;
  const n_x = mix(vec2(n.x, n.z), vec2(n.y, n.w), fadexy.x) as V;
  return mix(n_x.x, n_x.y, fadexy.y).mul(2.3);
}).setLayout({
  // A LAYOUT, not decoration: without one, TSL inlines this whole body at EVERY call site, and the call
  // sites multiply fast — curlVec2 takes four central differences, so the stone/erosion bases emit five
  // copies each, and Tileable Warp emits two. Pipeline compile tracks emitted WGSL bytes almost linearly,
  // so those copies were the single largest term in any Perlin-based shader. With the layout it is one
  // shared `fn` per shader and a call at each site — byte-identical math (its gradient sibling below has
  // always been declared this way).
  name: "md_periodic_perlin_2d",
  type: "float",
  inputs: [
    { name: "P", type: "vec2" },
    { name: "rep", type: "vec2" },
  ],
});

// The same periodic Perlin value plus its analytic x/y derivatives. xyz = (value, d/dx, d/dy). This is an
// opt-in visual-performance primitive for flow-warp presets: it replaces four finite-difference samples with
// one analytic sample. The default kernels keep their old finite-difference look.
export const pnoise2Gradient = Fn(([P, rep]: V[]): V => {
  // Same lane restructure as pnoise2 above; the derivative terms need the normalised gradient components
  // individually, so `norm` is applied to gx/gy here rather than folded into the dot.
  const Pi0 = (floor(P) as V).xyxy.add(vec4(0, 0, 1, 1)) as V;
  const Pf = (fract(P) as V).xyxy.sub(vec4(0, 0, 1, 1)) as V;
  const Pi = mod(mod(Pi0, rep.xyxy), 289) as V;
  const i = permute(permute(Pi.xz).xyxy.add(Pi.yyww));
  const fx = Pf.xzxz;
  const fy = Pf.yyww;
  const gx0 = fract(i.mul(0.0243902439)).mul(2).sub(1) as V;
  const gy = abs(gx0).sub(0.5) as V;
  const gx = gx0.sub(floor(gx0.add(0.5))) as V;
  const norm = float(1.79284291400159).sub(
    float(0.85373472095314).mul(gx.mul(gx).add(gy.mul(gy))),
  ) as V;
  const gxn = gx.mul(norm) as V; // normalised gradient x per corner (00,10,01,11)
  const gyn = gy.mul(norm) as V;
  const n = gxn.mul(fx).add(gyn.mul(fy)) as V; // (n00, n10, n01, n11)
  const fadeXY = fade(Pf.xy) as V;
  const fadeD = fadeDerivative(Pf.xy) as V;
  const nx0 = mix(n.x, n.y, fadeXY.x) as V;
  const nx1 = mix(n.z, n.w, fadeXY.x) as V;
  const value = mix(nx0, nx1, fadeXY.y).mul(2.3) as V;
  const dx0 = mix(gxn.x, gxn.y, fadeXY.x).add(n.y.sub(n.x).mul(fadeD.x)) as V;
  const dx1 = mix(gxn.z, gxn.w, fadeXY.x).add(n.w.sub(n.z).mul(fadeD.x)) as V;
  const derivativeX = mix(dx0, dx1, fadeXY.y).mul(2.3) as V;
  const dy0 = mix(gyn.x, gyn.y, fadeXY.x) as V;
  const dy1 = mix(gyn.z, gyn.w, fadeXY.x) as V;
  const derivativeY = mix(dy0, dy1, fadeXY.y).add(nx1.sub(nx0).mul(fadeD.y)).mul(2.3) as V;
  return vec3(value, derivativeX, derivativeY);
}).setLayout({
  name: "md_periodic_perlin_2d_gradient",
  type: "vec3",
  inputs: [
    { name: "P", type: "vec2" },
    { name: "rep", type: "vec2" },
  ],
});

// Tileable fBm over uv ∈ [0,1]. Octave i samples at frequency 2^i with period (periodX,periodY)·2^i — all
// integer, so every octave (and their sum) tiles seamlessly over [0,1]. periodX/Y are the base detail per
// axis (anisotropy). `octaves` becomes a compact WGSL loop bound and `gain` is a live uniform.
export function tileableFbm(
  uv2: V, // the 2D coordinate (uv tile)
  periodX: number | V,
  periodY: number | V,
  octaves: number,
  gain: V,
  // Optional anti-alias strength (0..1); see periodicFbm01. Fades octaves finer than the bake texel grid so
  // the sum never carries frequencies the texture can't represent (which alias into speckle). Undefined = off.
  aa?: V,
  // Per-octave period multiplier — MUST be whole (integer octave periods keep the tile seamless). Default 2.
  lacunarity = 2,
): V {
  // Loop is a statement node, so the helper owns a TSL stack even when called directly from graph build().
  return Fn(() => {
    // periodX/Y may be JS numbers (build-time) or uniform nodes (a live `scale` that re-renders without
    // recompiling). Coerce to nodes so the octave scaling is node math either way; numeric periods are
    // rounded/clamped, uniform ones are expected already integer (rounded in-shader by the caller) so it tiles.
    const px: V = typeof periodX === "number" ? float(Math.max(1, Math.round(periodX))) : periodX;
    const py: V = typeof periodY === "number" ? float(Math.max(1, Math.round(periodY))) : periodY;
    const fw: V = fwidth(uv2); // uv change per bake texel (supersampling + any upstream warp)
    const sum = float(0).toVar();
    const ampSum = float(0).toVar();
    const amp = float(1).toVar();
    const frequency = float(1).toVar();
    const lac = Math.max(2, Math.round(lacunarity));
    Loop(Math.max(1, octaves), () => {
      const rep = vec2(px.mul(frequency), py.mul(frequency)) as V;
      // Fade this octave once its cells drop below the texel grid (see periodicFbm01); weight sum + ampSum.
      let w: V = amp;
      if (aa !== undefined) {
        const cpp = max(rep.x.mul(fw.x), rep.y.mul(fw.y)) as V;
        // See periodicFbm01: fade from ~5 texels/cell to gone at ~2 (the sampling limit), so octaves that
        // would alias into per-texel speckle through Normal From Height are removed, coherent ones kept.
        const roll = clamp(float(1).sub(smoothstep(0.2, 0.5, cpp)), 0, 1) as V;
        w = amp.mul(mix(float(1), roll, aa)) as V;
      }
      // Block body: Break() already adds itself to the stack, and three r187+ emits a returned Break() again.
      If(w.lessThanEqual(0), () => {
        Break();
      });
      sum.addAssign(w.mul(pnoise2(uv2.mul(rep), rep)));
      ampSum.addAssign(w);
      amp.mulAssign(gain);
      frequency.mulAssign(lac);
    });
    // Weighted average, converging to the pnoise MEAN (0) as surviving octave weight drops below 1, so a fully
    // band-limited noise fades to flat (→ 0.5 after the caller's ·0.5+0.5) instead of collapsing via the divide.
    // With no rolloff ampSum ≥ 1, so this reduces to the plain average.
    return mix(float(0), sum.div(ampSum.max(1e-4)), min(ampSum, 1)) as V;
  })() as V;
}
