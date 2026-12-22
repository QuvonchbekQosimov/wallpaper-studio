export interface GammaTestReport {
  test: 'gamma-test'
  specRef: 'A6'
  timestamp: string
  ok: boolean
  dimensions: { width: number; height: number }
  videoFrameColorSpace: Record<string, string | boolean | null> | null
  stats: {
    maxDiff: number
    meanDiff: number
    mid128: {
      expected: number
      rgba8unorm: number
      externalTexture: number
      diff: number
      doubleGammaLikely: boolean
    }
  } | null
  samplePoints: Array<{
    x: number
    expected: number
    rgba8unorm: number
    externalTexture: number
    diff: number
  }>
  interpretation: string | null
  error?: string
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

interface GpuDeviceLike {
  queue: {
    writeTexture: (
      destination: { texture: GpuTextureLike },
      data: BufferSource,
      dataLayout: { bytesPerRow: number; rowsPerImage: number },
      size: { width: number; height: number; depthOrArrayLayers: number },
    ) => void
    submit: (commandBuffers: unknown[]) => void
  }
  createTexture: (descriptor: unknown) => GpuTextureLike
  createSampler: (descriptor: unknown) => unknown
  createBuffer: (descriptor: unknown) => GpuBufferLike
  createShaderModule: (descriptor: { code: string }) => unknown
  createRenderPipeline: (descriptor: unknown) => unknown
  createBindGroup: (descriptor: unknown) => unknown
  createCommandEncoder: () => GpuCommandEncoderLike
  importExternalTexture: (descriptor: { source: VideoFrame }) => unknown
  destroy: () => void
}

interface GpuAdapterLike {
  requestDevice: () => Promise<GpuDeviceLike>
}

type GpuNavigator = Navigator & {
  gpu?: {
    requestAdapter: (options?: { powerPreference?: string }) => Promise<GpuAdapterLike | null>
  }
}

const WIDTH = 256
const HEIGHT = 64
// 256px * 4 bytes = 1024 (256 ga karrali — copyTextureToBuffer uchun qulay)
const BYTES_PER_ROW = WIDTH * 4

const GPU_USAGE_TEXTURE_BINDING = 0x04
const GPU_USAGE_COPY_SRC = 0x01
const GPU_USAGE_COPY_DST = 0x08
const GPU_USAGE_RENDER_ATTACHMENT = 0x10
const GPU_USAGE_MAP_READ = 0x0001
const GPU_MAP_MODE_READ = 0x0001

const COMMON_WGSL = /* wgsl */ `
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
  // NDC -> UV (y yuqoridan pastga)
  out.uv = vec2f((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
  return out;
}

fn srgbToLinear(c: vec3f) -> vec3f {
  let lo = c / 12.92;
  let hi = pow((c + vec3f(0.055)) / 1.055, vec3f(2.4));
  return select(hi, lo, c <= vec3f(0.04045));
}

fn linearToSrgb(c: vec3f) -> vec3f {
  let clamped = clamp(c, vec3f(0.0), vec3f(1.0));
  let lo = clamped * 12.92;
  let hi = 1.055 * pow(clamped, vec3f(1.0 / 2.4)) - vec3f(0.055);
  return select(hi, lo, clamped <= vec3f(0.0031308));
}
`

const TEXTURE_2D_WGSL = /* wgsl */ `
${COMMON_WGSL}

@group(0) @binding(0) var uSampler: sampler;
@group(0) @binding(1) var uTex: texture_2d<f32>;

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
  let sampled = textureSample(uTex, uSampler, in.uv);
  let linearRgb = srgbToLinear(sampled.rgb);
  let encoded = linearToSrgb(linearRgb);
  return vec4f(encoded, 1.0);
}
`

const EXTERNAL_TEXTURE_WGSL = /* wgsl */ `
${COMMON_WGSL}

@group(0) @binding(0) var uSampler: sampler;
@group(0) @binding(1) var uTex: texture_external;

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
  let sampled = textureSampleBaseClampToEdge(uTex, uSampler, in.uv);
  let linearRgb = srgbToLinear(sampled.rgb);
  let encoded = linearToSrgb(linearRgb);
  return vec4f(encoded, 1.0);
}
`

function createGradientRgba(): Uint8Array<ArrayBuffer> {
  const buffer = new ArrayBuffer(WIDTH * HEIGHT * 4)
  const data = new Uint8Array(buffer)
  for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
      const i = (y * WIDTH + x) * 4
      data[i] = x
      data[i + 1] = x
      data[i + 2] = x
      data[i + 3] = 255
    }
  }
  return data
}

async function readRenderTarget(
  device: GpuDeviceLike,
  pipeline: unknown,
  bindGroup: unknown,
): Promise<Uint8Array> {
  const targetTex = device.createTexture({
    size: { width: WIDTH, height: HEIGHT, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: GPU_USAGE_RENDER_ATTACHMENT | GPU_USAGE_COPY_SRC,
  })

  const readBuffer = device.createBuffer({
    size: BYTES_PER_ROW * HEIGHT,
    usage: GPU_USAGE_COPY_DST | GPU_USAGE_MAP_READ,
  })

  try {
    const encoder = device.createCommandEncoder()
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
    pass.setPipeline(pipeline)
    pass.setBindGroup(0, bindGroup)
    pass.draw(3)
    pass.end()

    encoder.copyTextureToBuffer(
      { texture: targetTex },
      { buffer: readBuffer, bytesPerRow: BYTES_PER_ROW, rowsPerImage: HEIGHT },
      { width: WIDTH, height: HEIGHT, depthOrArrayLayers: 1 },
    )

    device.queue.submit([encoder.finish()])
    await readBuffer.mapAsync(GPU_MAP_MODE_READ)
    const copy = new Uint8Array(readBuffer.getMappedRange()).slice()
    readBuffer.unmap()
    return copy
  } finally {
    readBuffer.destroy()
    targetTex.destroy()
  }
}

export async function runGammaTest(): Promise<GammaTestReport> {
  const base: Omit<GammaTestReport, 'ok' | 'videoFrameColorSpace' | 'stats' | 'samplePoints' | 'interpretation'> = {
    test: 'gamma-test',
    specRef: 'A6',
    timestamp: new Date().toISOString(),
    dimensions: { width: WIDTH, height: HEIGHT },
  }

  const nav = navigator as GpuNavigator
  if (!nav.gpu) {
    return {
      ...base,
      ok: false,
      videoFrameColorSpace: null,
      stats: null,
      samplePoints: [],
      interpretation: null,
      error: 'navigator.gpu mavjud emas',
    }
  }
  if (typeof VideoFrame === 'undefined') {
    return {
      ...base,
      ok: false,
      videoFrameColorSpace: null,
      stats: null,
      samplePoints: [],
      interpretation: null,
      error: 'VideoFrame API mavjud emas',
    }
  }

  let device: GpuDeviceLike | null = null
  let videoFrame: VideoFrame | null = null
  let srcTex: GpuTextureLike | null = null

  try {
    const adapter = await nav.gpu.requestAdapter({ powerPreference: 'high-performance' })
    if (!adapter) {
      throw new Error('WebGPU adapter topilmadi')
    }
    device = await adapter.requestDevice()

    const gradient = createGradientRgba()
    const sampler = device.createSampler({
      magFilter: 'nearest',
      minFilter: 'nearest',
    })

    // a) rgba8unorm rasm teksturasi
    srcTex = device.createTexture({
      size: { width: WIDTH, height: HEIGHT, depthOrArrayLayers: 1 },
      format: 'rgba8unorm',
      usage: GPU_USAGE_TEXTURE_BINDING | GPU_USAGE_COPY_DST,
    })
    device.queue.writeTexture(
      { texture: srcTex },
      gradient,
      { bytesPerRow: BYTES_PER_ROW, rowsPerImage: HEIGHT },
      { width: WIDTH, height: HEIGHT, depthOrArrayLayers: 1 },
    )

    const tex2dModule = device.createShaderModule({ code: TEXTURE_2D_WGSL })
    const tex2dPipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: tex2dModule, entryPoint: 'vs_main' },
      fragment: {
        module: tex2dModule,
        entryPoint: 'fs_main',
        targets: [{ format: 'rgba8unorm' }],
      },
      primitive: { topology: 'triangle-list' },
    }) as { getBindGroupLayout: (i: number) => unknown }

    const tex2dBindGroup = device.createBindGroup({
      layout: tex2dPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: sampler },
        { binding: 1, resource: srcTex.createView() },
      ],
    })

    const outRgba = await readRenderTarget(device, tex2dPipeline, tex2dBindGroup)

    // b) VideoFrame -> importExternalTexture
    videoFrame = new VideoFrame(gradient, {
      format: 'RGBA',
      codedWidth: WIDTH,
      codedHeight: HEIGHT,
      timestamp: 0,
      colorSpace: {
        primaries: 'bt709',
        transfer: 'iec61966-2-1',
        matrix: 'rgb',
        fullRange: true,
      },
    })

    const cs = videoFrame.colorSpace
    const videoFrameColorSpace = {
      primaries: cs.primaries,
      transfer: cs.transfer,
      matrix: cs.matrix,
      fullRange: cs.fullRange,
    }

    const extTex = device.importExternalTexture({ source: videoFrame })
    const extModule = device.createShaderModule({ code: EXTERNAL_TEXTURE_WGSL })
    const extPipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: extModule, entryPoint: 'vs_main' },
      fragment: {
        module: extModule,
        entryPoint: 'fs_main',
        targets: [{ format: 'rgba8unorm' }],
      },
      primitive: { topology: 'triangle-list' },
    }) as { getBindGroupLayout: (i: number) => unknown }

    const extBindGroup = device.createBindGroup({
      layout: extPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: sampler },
        { binding: 1, resource: extTex },
      ],
    })

    const outExt = await readRenderTarget(device, extPipeline, extBindGroup)

    // Farqlarni hisoblash
    let maxDiff = 0
    let sumDiff = 0
    const count = WIDTH * HEIGHT * 3

    for (let y = 0; y < HEIGHT; y++) {
      for (let x = 0; x < WIDTH; x++) {
        const i = (y * WIDTH + x) * 4
        for (let c = 0; c < 3; c++) {
          const diff = Math.abs(outRgba[i + c] - outExt[i + c])
          if (diff > maxDiff) maxDiff = diff
          sumDiff += diff
        }
      }
    }

    const meanDiff = Number((sumDiff / count).toFixed(3))
    const midRow = Math.floor(HEIGHT / 2)
    const sampleXs = [0, 32, 64, 128, 192, 224, 255]
    const samplePoints = sampleXs.map((x) => {
      const i = (midRow * WIDTH + x) * 4
      const rgbaVal = outRgba[i]
      const extVal = outExt[i]
      return {
        x,
        expected: x,
        rgba8unorm: rgbaVal,
        externalTexture: extVal,
        diff: Math.abs(rgbaVal - extVal),
      }
    })

    const mid128Index = (midRow * WIDTH + 128) * 4
    const rgba128 = outRgba[mid128Index]
    const ext128 = outExt[mid128Index]
    const mid128Diff = Math.abs(rgba128 - ext128)
    const doubleGammaLikely = mid128Diff > 10 || Math.abs(ext128 - 128) > 10

    const interpretation = doubleGammaLikely
      ? `Gamma farqi aniqlandi (128 -> rgba8unorm: ${rgba128}, externalTexture: ${ext128}). Double-gamma xavfi bor — ikkala yo‘l uchun shader transfer funksiyasini alohida sozlash kerak.`
      : `Ikkala yo‘l deyarli bir xil (128 -> rgba8unorm: ${rgba128}, externalTexture: ${ext128}, maxDiff: ${maxDiff}).`

    return {
      ...base,
      ok: true,
      videoFrameColorSpace,
      stats: {
        maxDiff,
        meanDiff,
        mid128: {
          expected: 128,
          rgba8unorm: rgba128,
          externalTexture: ext128,
          diff: mid128Diff,
          doubleGammaLikely,
        },
      },
      samplePoints,
      interpretation,
    }
  } catch (err) {
    return {
      ...base,
      ok: false,
      videoFrameColorSpace: null,
      stats: null,
      samplePoints: [],
      interpretation: null,
      error: err instanceof Error ? err.message : String(err),
    }
  } finally {
    videoFrame?.close()
    srcTex?.destroy()
    device?.destroy()
  }
}
