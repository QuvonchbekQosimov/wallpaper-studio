export interface EnhanceParams {
  /** 0..100 */
  clarity: number
  /** 0..100 */
  sharpness: number
  /** 0..100 */
  contrast: number
  /** 0..100 */
  vibrance: number
}

export type ImageExportFormat = 'PNG' | 'JPG' | 'WebP'

export interface ExportResult {
  blob: Blob
  width: number
  height: number
  backend: 'webgpu' | 'canvas2d'
}

// Minimal WebGPU types (tashqi @webgpu/types talab qilmaslik uchun)
interface GpuBufferLike {
  mapAsync: (mode: number) => Promise<void>
  getMappedRange: () => ArrayBuffer
  unmap: () => void
  destroy: () => void
}

interface GpuTextureLike {
  createView: () => unknown
  destroy: () => void
}

interface GpuRenderPassEncoderLike {
  setPipeline: (pipeline: unknown) => void
  setBindGroup: (index: number, bindGroup: unknown) => void
  draw: (vertexCount: number) => void
  end: () => void
}

interface GpuCommandEncoderLike {
  beginRenderPass: (descriptor: unknown) => GpuRenderPassEncoderLike
  copyTextureToBuffer: (
    source: { texture: GpuTextureLike },
    destination: { buffer: GpuBufferLike; bytesPerRow: number; rowsPerImage: number },
    copySize: { width: number; height: number; depthOrArrayLayers: number },
  ) => void
  finish: () => unknown
}

interface GpuCanvasContextLike {
  configure: (config: { device: GpuDeviceLike; format: string; alphaMode?: string }) => void
  getCurrentTexture: () => GpuTextureLike
}

interface GpuDeviceLike {
  limits: {
    maxTextureDimension2D?: number
  }
  lost: Promise<{ reason?: string; message?: string }>
  queue: {
    writeBuffer: (buffer: GpuBufferLike, offset: number, data: BufferSource) => void
    copyExternalImageToTexture: (
      source: { source: ImageBitmap; flipY?: boolean },
      destination: { texture: GpuTextureLike },
      copySize: { width: number; height: number },
    ) => void
    submit: (commandBuffers: unknown[]) => void
  }
  createTexture: (descriptor: unknown) => GpuTextureLike
  createSampler: (descriptor: unknown) => unknown
  createBuffer: (descriptor: unknown) => GpuBufferLike
  createShaderModule: (descriptor: { code: string }) => unknown
  createRenderPipeline: (descriptor: unknown) => {
    getBindGroupLayout: (index: number) => unknown
  }
  createBindGroup: (descriptor: unknown) => unknown
  createCommandEncoder: () => GpuCommandEncoderLike
  pushErrorScope: (filter: 'validation' | 'out-of-memory' | 'internal') => void
  popErrorScope: () => Promise<{ message?: string } | null>
  destroy: () => void
}

interface GpuAdapterLike {
  requestDevice: () => Promise<GpuDeviceLike>
}

type GpuNavigator = Navigator & {
  gpu?: {
    requestAdapter: (options?: { powerPreference?: string }) => Promise<GpuAdapterLike | null>
    getPreferredCanvasFormat?: () => string
  }
}

const GPU_TEX_USAGE_COPY_SRC = 0x01
const GPU_TEX_USAGE_COPY_DST = 0x02
const GPU_TEX_USAGE_TEXTURE_BINDING = 0x04
const GPU_TEX_USAGE_RENDER_ATTACHMENT = 0x10
const GPU_BUF_USAGE_COPY_DST = 0x0008
const GPU_BUF_USAGE_UNIFORM = 0x0040
const GPU_BUF_USAGE_MAP_READ = 0x0001
const GPU_MAP_MODE_READ = 0x0001

export const ENHANCE_WGSL = /* wgsl */ `
struct Params {
  clarity: f32,      // 0..1
  sharpness: f32,    // 0..1
  contrast: f32,     // 0..1
  vibrance: f32,     // 0..1
  texSize: vec2f,    // source w, h
  outSize: vec2f,    // output w, h
};

@group(0) @binding(0) var uSampler: sampler;
@group(0) @binding(1) var uTex: texture_2d<f32>;
@group(0) @binding(2) var<uniform> uParams: Params;

struct VsOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
  var positions = array<vec2f, 3>(
    vec2f(-1.0, -1.0),
    vec2f( 3.0, -1.0),
    vec2f(-1.0,  3.0)
  );
  var out: VsOut;
  let p = positions[idx];
  out.pos = vec4f(p, 0.0, 1.0);
  out.uv = vec2f((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
  return out;
}

// A6: Manual sRGB <-> Linear transfer
fn srgbToLinear(c: vec3f) -> vec3f {
  let lo = c / 12.92;
  let hi = pow(max(c + vec3f(0.055), vec3f(0.0)) / 1.055, vec3f(2.4));
  return select(hi, lo, c <= vec3f(0.04045));
}

fn linearToSrgb(c: vec3f) -> vec3f {
  let clamped = clamp(c, vec3f(0.0), vec3f(1.0));
  let lo = clamped * 12.92;
  let hi = 1.055 * pow(clamped, vec3f(1.0 / 2.4)) - vec3f(0.055);
  return select(hi, lo, clamped <= vec3f(0.0031308));
}

fn luma(c: vec3f) -> f32 {
  return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

// Linear sRGB -> OKLab
fn linearSrgbToOklab(c: vec3f) -> vec3f {
  let l = 0.4122214708 * c.r + 0.5363325363 * c.g + 0.0514459929 * c.b;
  let m = 0.2119034982 * c.r + 0.6806995451 * c.g + 0.1073969566 * c.b;
  let s = 0.0883024619 * c.r + 0.2817188376 * c.g + 0.6299787005 * c.b;

  let l_ = pow(max(l, 0.0), 1.0 / 3.0);
  let m_ = pow(max(m, 0.0), 1.0 / 3.0);
  let s_ = pow(max(s, 0.0), 1.0 / 3.0);

  return vec3f(
    0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
    1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
    0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
  );
}

// OKLab -> Linear sRGB
fn oklabToLinearSrgb(lab: vec3f) -> vec3f {
  let l_ = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z;
  let m_ = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z;
  let s_ = lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z;

  let l = l_ * l_ * l_;
  let m = m_ * m_ * m_;
  let s = s_ * s_ * s_;

  return vec3f(
     4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
  );
}

fn sampleLinear(uv: vec2f) -> vec3f {
  let c = textureSampleLevel(uTex, uSampler, clamp(uv, vec2f(0.0), vec2f(1.0)), 0.0).rgb;
  return srgbToLinear(c);
}

// Soft-knee AMOLED black depth & gentle contrast curve in linear space
fn applyDeepBlacksAndContrast(color: vec3f, amount: f32) -> vec3f {
  let lum = luma(color);
  // Soft-knee toe crush for deep blacks without hard clipping
  let knee = 0.08;
  let toeFactor = smoothstep(0.0, knee * 2.2, lum);
  let blackLift = mix(1.0 - amount * 0.42, 1.0, toeFactor);
  let deepened = max(color * blackLift, vec3f(0.0));

  // Gentle midtone contrast around linear 0.18 middle gray
  let pivot = 0.18;
  let gain = 1.0 + amount * 0.38;
  let contrasted = pivot * pow(max(deepened / pivot, vec3f(1e-5)), vec3f(gain));
  return mix(deepened, contrasted, amount * 0.65);
}

// Simple triangular-ish hash dither to prevent 8-bit banding
fn ditherNoise(pos: vec2f) -> f32 {
  let h1 = fract(sin(dot(pos, vec2f(12.9898, 78.233))) * 43758.5453);
  let h2 = fract(sin(dot(pos + vec2f(19.19, 47.73), vec2f(39.3468, 11.135))) * 24634.6345);
  return (h1 + h2 - 1.0) / 255.0;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
  let invTex = 1.0 / max(uParams.texSize, vec2f(1.0));

  // FidelityFX CAS-inspired adaptive sharpening (5-tap cross)
  let c = sampleLinear(in.uv);
  let n = sampleLinear(in.uv + vec2f(0.0, -invTex.y));
  let s = sampleLinear(in.uv + vec2f(0.0,  invTex.y));
  let w = sampleLinear(in.uv + vec2f(-invTex.x, 0.0));
  let e = sampleLinear(in.uv + vec2f( invTex.x, 0.0));

  let minCol = min(min(min(n, s), min(w, e)), c);
  let maxCol = max(max(max(n, s), max(w, e)), c);
  let amp = clamp(min(minCol, 2.0 - maxCol) / max(maxCol, vec3f(1e-4)), vec3f(0.0), vec3f(1.0));
  let peak = -mix(0.0, 0.19, uParams.sharpness);
  let weight = sqrt(amp) * peak;
  let casColor = (c + (n + s + w + e) * weight) / (1.0 + 4.0 * weight);

  var color = mix(c, max(casColor, vec3f(0.0)), uParams.sharpness);

  // Local micro-contrast (AI Clarity / Detail) using wider 4-tap neighborhood
  if (uParams.clarity > 0.001) {
    let r = invTex * 2.5;
    let avgWide = (
      sampleLinear(in.uv + vec2f(-r.x, -r.y)) +
      sampleLinear(in.uv + vec2f( r.x, -r.y)) +
      sampleLinear(in.uv + vec2f(-r.x,  r.y)) +
      sampleLinear(in.uv + vec2f( r.x,  r.y))
    ) * 0.25;
    let detail = color - avgWide;
    // Soft roll-off on extreme halos
    let detailClamped = detail / (vec3f(1.0) + abs(detail) * 2.5);
    color = max(color + detailClamped * (uParams.clarity * 0.72), vec3f(0.0));
  }

  // Deep Blacks / Contrast
  if (uParams.contrast > 0.001) {
    color = applyDeepBlacksAndContrast(color, uParams.contrast);
  }

  // Color Vibrance in OKLab/OKLCH space (with saturation clamp)
  if (uParams.vibrance > 0.001) {
    var lab = linearSrgbToOklab(max(color, vec3f(0.0)));
    let chroma = length(lab.yz);
    // Boost muted colors more than already vivid ones
    let vibMask = 1.0 - smoothstep(0.08, 0.36, chroma);
    let scale = 1.0 + uParams.vibrance * (0.35 + 0.55 * vibMask);
    let maxChroma = 0.40;
    let newChroma = min(chroma * scale, maxChroma);
    let factor = select(1.0, newChroma / max(chroma, 1e-5), chroma > 1e-5);
    lab.y = lab.y * factor;
    lab.z = lab.z * factor;
    color = clamp(oklabToLinearSrgb(lab), vec3f(0.0), vec3f(1.0));
  }

  // Linear -> sRGB + subtle anti-banding dither
  var srgb = linearToSrgb(color);
  srgb = clamp(srgb + vec3f(ditherNoise(in.pos.xy)), vec3f(0.0), vec3f(1.0));

  return vec4f(srgb, 1.0);
}
`

function mimeFromFormat(format: ImageExportFormat): string {
  if (format === 'JPG') return 'image/jpeg'
  if (format === 'WebP') return 'image/webp'
  return 'image/png'
}

function alignTo256(bytes: number): number {
  return Math.ceil(bytes / 256) * 256
}

export async function decodeImageFile(file: File | Blob): Promise<ImageBitmap> {
  return createImageBitmap(file, { imageOrientation: 'from-image' })
}

export async function createFallbackSampleBitmap(
  width = 1280,
  height = 800,
): Promise<ImageBitmap> {
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  const ctx = canvas.getContext('2d')!
  const sky = ctx.createLinearGradient(0, 0, 0, height)
  sky.addColorStop(0, '#0f172a')
  sky.addColorStop(0.45, '#312e81')
  sky.addColorStop(0.75, '#6d28d9')
  sky.addColorStop(1, '#09090b')
  ctx.fillStyle = sky
  ctx.fillRect(0, 0, width, height)

  // Mountain silhouettes
  ctx.fillStyle = '#18182b'
  ctx.beginPath()
  ctx.moveTo(0, height * 0.72)
  ctx.lineTo(width * 0.22, height * 0.48)
  ctx.lineTo(width * 0.42, height * 0.65)
  ctx.lineTo(width * 0.64, height * 0.42)
  ctx.lineTo(width * 0.85, height * 0.6)
  ctx.lineTo(width, height * 0.5)
  ctx.lineTo(width, height)
  ctx.lineTo(0, height)
  ctx.closePath()
  ctx.fill()

  ctx.fillStyle = '#09090f'
  ctx.beginPath()
  ctx.moveTo(0, height * 0.8)
  ctx.lineTo(width * 0.3, height * 0.62)
  ctx.lineTo(width * 0.55, height * 0.78)
  ctx.lineTo(width * 0.78, height * 0.64)
  ctx.lineTo(width, height * 0.76)
  ctx.lineTo(width, height)
  ctx.lineTo(0, height)
  ctx.closePath()
  ctx.fill()

  return createImageBitmap(canvas)
}

export class ImageEnhanceEngine {
  private backend: 'webgpu' | 'canvas2d' = 'canvas2d'
  private device: GpuDeviceLike | null = null
  private pipeline: { getBindGroupLayout: (i: number) => unknown } | null = null
  private exportPipeline: { getBindGroupLayout: (i: number) => unknown } | null = null
  private sampler: unknown = null
  private uniformBuffer: GpuBufferLike | null = null
  private canvasFormat = 'rgba8unorm'
  private sourceTex: GpuTextureLike | null = null
  private sourceBindGroup: unknown = null
  private sourceBitmap: ImageBitmap | null = null
  private proxyBitmap: ImageBitmap | null = null
  private sourceWidth = 0
  private sourceHeight = 0
  private proxyWidth = 0
  private proxyHeight = 0
  private previewCanvas: HTMLCanvasElement | null = null
  private previewContext: GpuCanvasContextLike | null = null
  private maxDim = 4096
  private disposed = false
  private reinitializing = false
  private onBackendChange?: (backend: 'webgpu' | 'canvas2d') => void

  setOnBackendChange(cb: (backend: 'webgpu' | 'canvas2d') => void): void {
    this.onBackendChange = cb
  }

  private fallbackToCanvas2D(reason: unknown): void {
    console.error('WebGPU error, falling back to Canvas 2D:', reason)
    if (this.backend !== 'canvas2d') {
      this.backend = 'canvas2d'
      this.previewContext = null
      this.onBackendChange?.('canvas2d')
    }
    if (this.previewCanvas && this.proxyBitmap) {
      const ctx = this.previewCanvas.getContext('2d')
      if (ctx) {
        this.drawCanvas2D(ctx, this.proxyBitmap, this.proxyWidth, this.proxyHeight, {
          clarity: 0,
          sharpness: 0,
          contrast: 0,
          vibrance: 0,
        })
      }
    }
  }

  getBackend(): 'webgpu' | 'canvas2d' {
    return this.backend
  }

  getSourceBitmap(): ImageBitmap | null {
    return this.sourceBitmap
  }

  getMaxDimension(): number {
    return this.maxDim
  }

  async init(): Promise<'webgpu' | 'canvas2d'> {
    if (this.disposed) return this.backend
    const nav = navigator as GpuNavigator
    if (!nav.gpu) {
      this.backend = 'canvas2d'
      return this.backend
    }

    try {
      const adapter = await nav.gpu.requestAdapter({ powerPreference: 'high-performance' })
      if (!adapter) {
        this.backend = 'canvas2d'
        return this.backend
      }
      const device = await adapter.requestDevice()
      if (this.disposed) {
        device.destroy()
        return this.backend
      }

      this.device = device
      this.maxDim = device.limits?.maxTextureDimension2D ?? 8192
      this.canvasFormat =
        typeof nav.gpu.getPreferredCanvasFormat === 'function'
          ? nav.gpu.getPreferredCanvasFormat()
          : 'rgba8unorm'

      device.pushErrorScope('validation')
      const shaderModule = device.createShaderModule({ code: ENHANCE_WGSL })
      this.pipeline = device.createRenderPipeline({
        layout: 'auto',
        vertex: { module: shaderModule, entryPoint: 'vs_main' },
        fragment: {
          module: shaderModule,
          entryPoint: 'fs_main',
          targets: [{ format: this.canvasFormat }],
        },
        primitive: { topology: 'triangle-list' },
      })

      this.exportPipeline =
        this.canvasFormat === 'rgba8unorm'
          ? this.pipeline
          : device.createRenderPipeline({
              layout: 'auto',
              vertex: { module: shaderModule, entryPoint: 'vs_main' },
              fragment: {
                module: shaderModule,
                entryPoint: 'fs_main',
                targets: [{ format: 'rgba8unorm' }],
              },
              primitive: { topology: 'triangle-list' },
            })

      this.sampler = device.createSampler({
        magFilter: 'linear',
        minFilter: 'linear',
        addressModeU: 'clamp-to-edge',
        addressModeV: 'clamp-to-edge',
      })

      // 8 floats * 4 bytes = 32 bytes (16-byte aligned)
      this.uniformBuffer = device.createBuffer({
        size: 32,
        usage: GPU_BUF_USAGE_UNIFORM | GPU_BUF_USAGE_COPY_DST,
      })

      const initError = await device.popErrorScope()
      if (initError) {
        console.error('WebGPU init validation error:', initError.message || initError)
        device.destroy()
        this.device = null
        this.pipeline = null
        this.exportPipeline = null
        this.backend = 'canvas2d'
        this.onBackendChange?.('canvas2d')
        return this.backend
      }

      this.backend = 'webgpu'
      this.onBackendChange?.('webgpu')

      // device.lost ni ushlab qayta tiklash
      void device.lost.then((info) => {
        if (this.disposed || this.reinitializing) return
        console.warn('WebGPU device lost:', info.reason, info.message)
        this.reinitializing = true
        void this.recoverDevice()
      })

      // Agar avval rasm yuklangan bo'lsa, qayta yuklaymiz
      if (this.proxyBitmap) {
        this.uploadProxyTexture(this.proxyBitmap)
      }
      if (this.previewCanvas) {
        this.attachPreviewCanvas(this.previewCanvas)
      }

      return this.backend
    } catch (err) {
      console.warn('WebGPU init failed, using Canvas 2D fallback:', err)
      this.backend = 'canvas2d'
      return this.backend
    }
  }

  private async recoverDevice(): Promise<void> {
    this.sourceTex = null
    this.sourceBindGroup = null
    this.uniformBuffer = null
    this.pipeline = null
    this.exportPipeline = null
    this.sampler = null
    this.previewContext = null
    this.device = null

    try {
      await this.init()
    } finally {
      this.reinitializing = false
    }
  }

  attachPreviewCanvas(canvas: HTMLCanvasElement | null): void {
    this.previewCanvas = canvas
    if (!canvas) {
      this.previewContext = null
      return
    }
    if (this.backend === 'webgpu' && this.device) {
      try {
        this.device.pushErrorScope('validation')
        const ctx = canvas.getContext('webgpu') as unknown as GpuCanvasContextLike | null
        if (ctx) {
          ctx.configure({
            device: this.device,
            format: this.canvasFormat,
            alphaMode: 'opaque',
          })
          this.previewContext = ctx
          void this.device.popErrorScope().then((err) => {
            if (err && !this.disposed) {
              this.fallbackToCanvas2D(err.message || err)
            }
          })
        } else {
          void this.device.popErrorScope()
          this.backend = 'canvas2d'
          this.previewContext = null
          this.onBackendChange?.('canvas2d')
        }
      } catch (err) {
        this.fallbackToCanvas2D(err)
      }
    }
  }

  async setSourceBitmap(bitmap: ImageBitmap): Promise<{
    width: number
    height: number
    proxyWidth: number
    proxyHeight: number
  }> {
    if (this.sourceBitmap && this.sourceBitmap !== bitmap) {
      this.sourceBitmap.close()
    }
    if (this.proxyBitmap && this.proxyBitmap !== this.sourceBitmap && this.proxyBitmap !== bitmap) {
      this.proxyBitmap.close()
    }

    this.sourceBitmap = bitmap
    this.sourceWidth = bitmap.width
    this.sourceHeight = bitmap.height

    // Preview proxy: uzun tomoni ≤ 1280 px
    const maxProxySide = 1280
    const longest = Math.max(bitmap.width, bitmap.height)
    if (longest > maxProxySide) {
      const scale = maxProxySide / longest
      const pw = Math.max(1, Math.round(bitmap.width * scale))
      const ph = Math.max(1, Math.round(bitmap.height * scale))
      const off = document.createElement('canvas')
      off.width = pw
      off.height = ph
      const ctx = off.getContext('2d')!
      ctx.imageSmoothingEnabled = true
      ctx.imageSmoothingQuality = 'high'
      ctx.drawImage(bitmap, 0, 0, pw, ph)
      this.proxyBitmap = await createImageBitmap(off)
      this.proxyWidth = pw
      this.proxyHeight = ph
    } else {
      this.proxyBitmap = bitmap
      this.proxyWidth = bitmap.width
      this.proxyHeight = bitmap.height
    }

    if (this.backend === 'webgpu' && this.device) {
      this.uploadProxyTexture(this.proxyBitmap)
    }

    return {
      width: this.sourceWidth,
      height: this.sourceHeight,
      proxyWidth: this.proxyWidth,
      proxyHeight: this.proxyHeight,
    }
  }

  private uploadProxyTexture(bitmap: ImageBitmap): void {
    if (!this.device || !this.pipeline || !this.sampler || !this.uniformBuffer) return
    try {
      this.device.pushErrorScope('validation')
      this.sourceTex?.destroy()

      const tex = this.device.createTexture({
        size: { width: bitmap.width, height: bitmap.height, depthOrArrayLayers: 1 },
        format: 'rgba8unorm',
        usage:
          GPU_TEX_USAGE_TEXTURE_BINDING |
          GPU_TEX_USAGE_COPY_DST |
          GPU_TEX_USAGE_RENDER_ATTACHMENT,
      })

      this.device.queue.copyExternalImageToTexture(
        { source: bitmap, flipY: false },
        { texture: tex },
        { width: bitmap.width, height: bitmap.height },
      )

      this.sourceTex = tex
      this.sourceBindGroup = this.device.createBindGroup({
        layout: this.pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: this.sampler },
          { binding: 1, resource: tex.createView() },
          { binding: 2, resource: { buffer: this.uniformBuffer } },
        ],
      })

      void this.device.popErrorScope().then((err) => {
        if (err && !this.disposed) {
          this.fallbackToCanvas2D(err.message || err)
        }
      })
    } catch (err) {
      this.fallbackToCanvas2D(err)
    }
  }

  private writeUniforms(
    params: EnhanceParams,
    texW: number,
    texH: number,
    outW: number,
    outH: number,
  ): void {
    if (!this.device || !this.uniformBuffer) return
    const data = new Float32Array([
      params.clarity / 100,
      params.sharpness / 100,
      params.contrast / 100,
      params.vibrance / 100,
      texW,
      texH,
      outW,
      outH,
    ])
    this.device.queue.writeBuffer(this.uniformBuffer, 0, data)
  }

  renderPreview(params: EnhanceParams): void {
    if (!this.previewCanvas || !this.proxyBitmap) return

    if (this.previewCanvas.width !== this.proxyWidth) {
      this.previewCanvas.width = this.proxyWidth
    }
    if (this.previewCanvas.height !== this.proxyHeight) {
      this.previewCanvas.height = this.proxyHeight
    }

    if (
      this.backend === 'webgpu' &&
      this.device &&
      this.previewContext &&
      this.pipeline &&
      this.sourceBindGroup
    ) {
      try {
        this.device.pushErrorScope('validation')
        this.writeUniforms(
          params,
          this.proxyWidth,
          this.proxyHeight,
          this.proxyWidth,
          this.proxyHeight,
        )
        const encoder = this.device.createCommandEncoder()
        const pass = encoder.beginRenderPass({
          colorAttachments: [
            {
              view: this.previewContext.getCurrentTexture().createView(),
              clearValue: { r: 0, g: 0, b: 0, a: 1 },
              loadOp: 'clear',
              storeOp: 'store',
            },
          ],
        })
        pass.setPipeline(this.pipeline)
        pass.setBindGroup(0, this.sourceBindGroup)
        pass.draw(3)
        pass.end()
        this.device.queue.submit([encoder.finish()])
        void this.device.popErrorScope().then((err) => {
          if (err && !this.disposed) {
            console.error('WebGPU preview validation error:', err.message || err)
            this.backend = 'canvas2d'
            this.previewContext = null
            this.onBackendChange?.('canvas2d')
            if (this.previewCanvas && this.proxyBitmap) {
              const ctx = this.previewCanvas.getContext('2d')
              if (ctx) {
                this.drawCanvas2D(ctx, this.proxyBitmap, this.proxyWidth, this.proxyHeight, params)
              }
            }
          }
        })
        return
      } catch (err) {
        this.fallbackToCanvas2D(err)
      }
    }

    // Canvas 2D fallback
    const ctx = this.previewCanvas.getContext('2d')
    if (!ctx) return
    this.drawCanvas2D(ctx, this.proxyBitmap, this.proxyWidth, this.proxyHeight, params)
  }

  private drawCanvas2D(
    ctx: CanvasRenderingContext2D,
    bitmap: ImageBitmap,
    width: number,
    height: number,
    params: EnhanceParams,
  ): void {
    ctx.clearRect(0, 0, width, height)
    const brightness = (1.0 - params.contrast * 0.001).toFixed(3)
    const contrast = (
      1.0 +
      params.contrast * 0.0025 +
      params.clarity * 0.0015 +
      params.sharpness * 0.001
    ).toFixed(3)
    const saturate = (1.0 + params.vibrance * 0.006).toFixed(3)
    ctx.filter = `brightness(${brightness}) contrast(${contrast}) saturate(${saturate})`
    ctx.imageSmoothingEnabled = true
    ctx.imageSmoothingQuality = 'high'
    ctx.drawImage(bitmap, 0, 0, width, height)
    ctx.filter = 'none'
  }

  async exportImage(
    requestedW: number,
    requestedH: number,
    params: EnhanceParams,
    format: ImageExportFormat,
    onProgress?: (label: string) => void,
  ): Promise<ExportResult> {
    if (!this.sourceBitmap) {
      throw new Error('No image loaded for export')
    }
    return this.exportFromBitmap(this.sourceBitmap, requestedW, requestedH, params, format, onProgress)
  }

  async exportFromBitmap(
    inputBitmap: ImageBitmap,
    requestedW: number,
    requestedH: number,
    params: EnhanceParams,
    format: ImageExportFormat,
    onProgress?: (label: string) => void,
  ): Promise<ExportResult> {
    // maxTextureDimension2D dan oshmasin
    const limit = this.backend === 'webgpu' ? this.maxDim : 8192
    const scaleClamp = Math.min(1, limit / Math.max(requestedW, requestedH))
    const outW = Math.max(1, Math.round(requestedW * scaleClamp))
    const outH = Math.max(1, Math.round(requestedH * scaleClamp))

    const mime = mimeFromFormat(format)
    const quality = format === 'PNG' ? undefined : 0.94

    const exportPipe = this.exportPipeline ?? this.pipeline
    if (
      this.backend === 'webgpu' &&
      this.device &&
      exportPipe &&
      this.sampler &&
      this.uniformBuffer
    ) {
      onProgress?.(`WebGPU render (${outW}×${outH})...`)

      // Agar manba rasm limitdan katta bo'lsa kichraytiramiz
      const srcScale = Math.min(1, limit / Math.max(inputBitmap.width, inputBitmap.height))
      const texW = Math.max(1, Math.round(inputBitmap.width * srcScale))
      const texH = Math.max(1, Math.round(inputBitmap.height * srcScale))

      const srcTex = this.device.createTexture({
        size: { width: texW, height: texH, depthOrArrayLayers: 1 },
        format: 'rgba8unorm',
        usage:
          GPU_TEX_USAGE_TEXTURE_BINDING |
          GPU_TEX_USAGE_COPY_DST |
          GPU_TEX_USAGE_RENDER_ATTACHMENT,
      })

      let uploadBitmap: ImageBitmap = inputBitmap
      let tempBitmap: ImageBitmap | null = null
      if (texW !== inputBitmap.width || texH !== inputBitmap.height) {
        const tmpCanvas = document.createElement('canvas')
        tmpCanvas.width = texW
        tmpCanvas.height = texH
        tmpCanvas.getContext('2d')!.drawImage(inputBitmap, 0, 0, texW, texH)
        tempBitmap = await createImageBitmap(tmpCanvas)
        uploadBitmap = tempBitmap
      }

      const targetTex = this.device.createTexture({
        size: { width: outW, height: outH, depthOrArrayLayers: 1 },
        format: 'rgba8unorm',
        usage: GPU_TEX_USAGE_RENDER_ATTACHMENT | GPU_TEX_USAGE_COPY_SRC,
      })

      const unpaddedBytesPerRow = outW * 4
      const bytesPerRow = alignTo256(unpaddedBytesPerRow)
      const readBuffer = this.device.createBuffer({
        size: bytesPerRow * outH,
        usage: GPU_BUF_USAGE_COPY_DST | GPU_BUF_USAGE_MAP_READ,
      })

      try {
        this.device.queue.copyExternalImageToTexture(
          { source: uploadBitmap, flipY: false },
          { texture: srcTex },
          { width: texW, height: texH },
        )

        const bindGroup = this.device.createBindGroup({
          layout: exportPipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: this.sampler },
            { binding: 1, resource: srcTex.createView() },
            { binding: 2, resource: { buffer: this.uniformBuffer } },
          ],
        })

        this.writeUniforms(params, texW, texH, outW, outH)

        const encoder = this.device.createCommandEncoder()
        const pass = encoder.beginRenderPass({
          colorAttachments: [
            {
              view: targetTex.createView(),
              clearValue: { r: 0, g: 0, b: 0, a: 1 },
              loadOp: 'clear',
              storeOp: 'store',
            },
          ],
        })
        pass.setPipeline(exportPipe)
        pass.setBindGroup(0, bindGroup)
        pass.draw(3)
        pass.end()

        encoder.copyTextureToBuffer(
          { texture: targetTex },
          { buffer: readBuffer, bytesPerRow, rowsPerImage: outH },
          { width: outW, height: outH, depthOrArrayLayers: 1 },
        )

        this.device.queue.submit([encoder.finish()])
        await readBuffer.mapAsync(GPU_MAP_MODE_READ)

        onProgress?.(`Encoding (${format})...`)
        const mapped = new Uint8Array(readBuffer.getMappedRange())
        const rgba = new Uint8ClampedArray(outW * outH * 4)
        for (let y = 0; y < outH; y++) {
          const srcOffset = y * bytesPerRow
          const dstOffset = y * unpaddedBytesPerRow
          rgba.set(mapped.subarray(srcOffset, srcOffset + unpaddedBytesPerRow), dstOffset)
        }
        readBuffer.unmap()

        const outCanvas = document.createElement('canvas')
        outCanvas.width = outW
        outCanvas.height = outH
        const outCtx = outCanvas.getContext('2d')!
        outCtx.putImageData(new ImageData(rgba, outW, outH), 0, 0)

        const blob = await new Promise<Blob>((resolve, reject) => {
          outCanvas.toBlob(
            (b) => (b ? resolve(b) : reject(new Error('Failed to encode image'))),
            mime,
            quality,
          )
        })

        return { blob, width: outW, height: outH, backend: 'webgpu' }
      } finally {
        readBuffer.destroy()
        targetTex.destroy()
        srcTex.destroy()
        tempBitmap?.close()
      }
    }

    // Canvas 2D fallback export
    onProgress?.(`Canvas 2D export (${outW}×${outH})...`)
    const outCanvas = document.createElement('canvas')
    outCanvas.width = outW
    outCanvas.height = outH
    const outCtx = outCanvas.getContext('2d')!
    this.drawCanvas2D(outCtx, inputBitmap, outW, outH, params)

    const blob = await new Promise<Blob>((resolve, reject) => {
      outCanvas.toBlob(
        (b) => (b ? resolve(b) : reject(new Error('Failed to encode image'))),
        mime,
        quality,
      )
    })

    return { blob, width: outW, height: outH, backend: 'canvas2d' }
  }

  dispose(): void {
    this.disposed = true
    this.sourceTex?.destroy()
    this.uniformBuffer?.destroy()
    this.device?.destroy()
    this.proxyBitmap?.close()
    if (this.sourceBitmap && this.sourceBitmap !== this.proxyBitmap) {
      this.sourceBitmap.close()
    }
    this.sourceTex = null
    this.sourceBindGroup = null
    this.uniformBuffer = null
    this.pipeline = null
    this.exportPipeline = null
    this.sampler = null
    this.previewContext = null
    this.device = null
    this.proxyBitmap = null
    this.sourceBitmap = null
  }
}
