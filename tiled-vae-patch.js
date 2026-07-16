/**
 * Tiled VAE decode — readable version of the code injected by patch-bundle.js.
 *
 * Context (names from the minified bundle, July 2026 build):
 *   D  = latent tensor [C=32, latentH, latentW], f32 on non-f16 adapters
 *   _  = latentH (imageH/8),  v = latentW (imageW/8)
 *   l  = WebGPU runtime, c = current scope
 *   Vt() = create scope, Ei(runtime, tensor) = readback to typed array
 *   l.tensorFromTypedArray(dtype, shape, data) = upload
 *   this.vae.decode(tensor, h, w, {scope}) -> {image:[3,H,W], H, W}
 *
 * Strategy: slice the (tiny) latent on CPU, decode each padded tile in its
 * own scope so buffers are freed between tiles, feather-blend the overlaps.
 * Gate: only when the adapter lacks shader-f16 AND output > ~320px.
 */
let k, A, j;
if (!l.caps().f16 && (_ > 40 || v > 40)) {
  a?.("vae decode (TILED PATCH)");
  const TC = 32;                                   // tile core, latent px (=256 image px)
  const OV = 8;                                    // overlap, latent px (=64 image px)
  const C = this.vaeConfig?.latent_channels ?? 32;
  const lat = await Ei(l, D);                      // latent readback: 32*H/8*W/8*4 B (512 KB @512²)
  k = _ * 8; A = v * 8;
  const acc = new Float32Array(3 * k * A);         // weighted accumulator
  const wac = new Float32Array(k * A);             // weight sum
  for (let ty = 0; ty < _; ty += TC) for (let tx = 0; tx < v; tx += TC) {
    const y0 = Math.max(0, ty - OV), x0 = Math.max(0, tx - OV);
    const y1 = Math.min(_, ty + TC + OV), x1 = Math.min(v, tx + TC + OV);
    const th = y1 - y0, tw = x1 - x0;
    // slice latent tile (CPU)
    const sub = new Float32Array(C * th * tw);
    for (let ch = 0; ch < C; ch++) {
      const so = ch * _ * v, dof = ch * th * tw;
      for (let yy = 0; yy < th; yy++) {
        const sr = so + (y0 + yy) * v + x0, dr = dof + yy * tw;
        for (let xx = 0; xx < tw; xx++) sub[dr + xx] = lat[sr + xx];
      }
    }
    // decode tile in its own scope -> GPU memory freed at destroy()
    const ts = Vt();
    try {
      const subT = ts.track(l.tensorFromTypedArray("float32", [C, th, tw], sub));
      const r2 = await this.vae.decode(subT, th, tw, { scope: ts });
      const ti = await Ei(l, r2.image), tH = r2.H, tW = r2.W;
      const oy = y0 * 8, ox = x0 * 8, ovp = OV * 8;
      // feathered accumulate: linear ramp only on edges that are interior cuts
      for (let yy = 0; yy < tH; yy++) {
        const gy = oy + yy; if (gy >= k) break;
        let wy = 1;
        if (y0 > 0 && yy < ovp) wy = Math.min(wy, (yy + 1) / ovp);
        if (y1 < _ && yy >= tH - ovp) wy = Math.min(wy, (tH - yy) / ovp);
        for (let xx = 0; xx < tW; xx++) {
          const gx = ox + xx; if (gx >= A) break;
          let wx = 1;
          if (x0 > 0 && xx < ovp) wx = Math.min(wx, (xx + 1) / ovp);
          if (x1 < v && xx >= tW - ovp) wx = Math.min(wx, (tW - xx) / ovp);
          const w = wy * wx, gi = gy * A + gx;
          wac[gi] += w;
          for (let ch = 0; ch < 3; ch++)
            acc[ch * k * A + gi] += w * ti[ch * tH * tW + yy * tW + xx];
        }
      }
    } finally {
      ts.destroy();
      l.clearBindGroupCache?.();
    }
    a?.("vae tile " + (ty / TC | 0) + "," + (tx / TC | 0) + " ok");
  }
  j = acc;
  for (let ch = 0; ch < 3; ch++)
    for (let gi = 0; gi < k * A; gi++) j[ch * k * A + gi] /= (wac[gi] || 1);
} else {
  // original path — untouched for f16-capable adapters
  const r0 = await this.vae.decode(D, _, v, { scope: c });
  k = r0.H; A = r0.W;
  j = await Ei(l, r0.image);
}
