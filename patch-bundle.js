#!/usr/bin/env node
/**
 * Applies the tiled-VAE patch to the Bonsai-Image WebGPU bundle.
 * See tiled-vae-patch.js for the readable version of the injected code.
 *
 * Usage:
 *   node patch-bundle.js <input-bundle.js> <output-bundle.js> [--local-mirror]
 *
 * --local-mirror also prepends a fetch interceptor that rewrites
 * https://huggingface.co/* to /hf/* so model weights can be served locally
 * (useful for development; see mirror-models.ps1).
 */
const fs = require('fs');

const [,, SRC, OUT, ...flags] = process.argv;
if (!SRC || !OUT) {
  console.error('Usage: node patch-bundle.js <input-bundle.js> <output-bundle.js> [--local-mirror]');
  process.exit(1);
}

// Unique VAE decode call site in the July 2026 bundle (index-Bf-HmMxp.js).
// If this no longer matches, the bundle was rebuilt: search for ".decode(D,_,v"
// and update NEEDLE — the replacement logic itself is build-independent.
const NEEDLE = 'let{image:O,H:k,W:A}=await this.vae.decode(D,_,v,{scope:c}),j=await Ei(l,O);';

const REPLACEMENT = `let k,A,j;if(!l.caps().f16&&(_>40||v>40)){a?.("vae decode (TILED PATCH)");const TC=32,OV=8,C=(this.vaeConfig?.latent_channels??32);const lat=await Ei(l,D);k=_*8;A=v*8;const acc=new Float32Array(3*k*A),wac=new Float32Array(k*A);for(let ty=0;ty<_;ty+=TC)for(let tx=0;tx<v;tx+=TC){const y0=Math.max(0,ty-OV),x0=Math.max(0,tx-OV);const y1=Math.min(_,ty+TC+OV),x1=Math.min(v,tx+TC+OV);const th=y1-y0,tw=x1-x0;const sub=new Float32Array(C*th*tw);for(let ch=0;ch<C;ch++){const so=ch*_*v,dof=ch*th*tw;for(let yy=0;yy<th;yy++){const sr=so+(y0+yy)*v+x0,dr=dof+yy*tw;for(let xx=0;xx<tw;xx++)sub[dr+xx]=lat[sr+xx];}}const ts=Vt();try{const subT=ts.track(l.tensorFromTypedArray("float32",[C,th,tw],sub));const r2=await this.vae.decode(subT,th,tw,{scope:ts});const ti=await Ei(l,r2.image),tH=r2.H,tW=r2.W;const oy=y0*8,ox=x0*8,ovp=OV*8;for(let yy=0;yy<tH;yy++){const gy=oy+yy;if(gy>=k)break;let wy=1;if(y0>0&&yy<ovp)wy=Math.min(wy,(yy+1)/ovp);if(y1<_&&yy>=tH-ovp)wy=Math.min(wy,(tH-yy)/ovp);for(let xx=0;xx<tW;xx++){const gx=ox+xx;if(gx>=A)break;let wx=1;if(x0>0&&xx<ovp)wx=Math.min(wx,(xx+1)/ovp);if(x1<v&&xx>=tW-ovp)wx=Math.min(wx,(tW-xx)/ovp);const w=wy*wx,gi=gy*A+gx;wac[gi]+=w;for(let ch=0;ch<3;ch++)acc[ch*k*A+gi]+=w*ti[ch*tH*tW+yy*tW+xx];}}}finally{ts.destroy();l.clearBindGroupCache?.();}a?.("vae tile "+(ty/TC|0)+","+(tx/TC|0)+" ok");}j=acc;for(let ch=0;ch<3;ch++)for(let gi=0;gi<k*A;gi++)j[ch*k*A+gi]/=(wac[gi]||1);}else{const r0=await this.vae.decode(D,_,v,{scope:c});k=r0.H;A=r0.W;j=await Ei(l,r0.image);}`;

const INTERCEPTOR = `(()=>{const _f=globalThis.fetch.bind(globalThis);globalThis.fetch=(u,o)=>{let s=typeof u==="string"?u:u.url;if(s&&s.startsWith("https://huggingface.co/")){s="/hf/"+s.slice(23);u=typeof u==="string"?s:new Request(s,u);}return _f(u,o)};})();`;

let js = fs.readFileSync(SRC, 'utf8');
const count = js.split(NEEDLE).length - 1;
if (count !== 1) {
  console.error(`NEEDLE matched ${count} times (expected 1) — bundle build mismatch, see comment above. Aborting.`);
  process.exit(1);
}
js = js.replace(NEEDLE, REPLACEMENT);
if (flags.includes('--local-mirror')) js = INTERCEPTOR + js;

fs.writeFileSync(OUT, js);
console.log(`patched bundle written: ${OUT} (${js.length} bytes, local-mirror: ${flags.includes('--local-mirror')})`);
