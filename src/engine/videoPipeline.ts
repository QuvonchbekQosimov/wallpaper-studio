import {
  ALL_FORMATS,
  BlobSource,
  BufferTarget,
  Conversion,
  ConversionCanceledError,
  Input,
  Mp4OutputFormat,
  Output,
  QUALITY_HIGH,
  type VideoSample,
} from 'mediabunny'
import { ENHANCE_WGSL, type EnhanceParams } from './imagePipeline.ts'

export interface VideoExportOptions {
  file: File
  outWidth: number
  outHeight: number
  params: EnhanceParams
  muteAudio: boolean
  trimStartSec?: number | null
  trimEndSec?: number | null
  targetSizeMB?: number | null
  signal?: AbortSignal
  onProgress?: (info: VideoExportProgress) => void
}

export interface VideoExportProgress {
  percent: number
  etaSeconds: number | null
  status: string
  backend: 'webgpu' | 'canvas2d'
}

export interface VideoExportResult {
  blob: Blob
  width: number
  height: number
  durationSec: number
  videoBitrateBps: number | null
  backend: 'webgpu' | 'canvas2d'
}

function toEven(value: number): number {
  const n = Math.max(2, Math.round(value))
  return n % 2 === 0 ? n : n - 1
}

export function computeTargetVideoBitrate(
  targetSizeMB: number,
  durationSec: number,
  hasAudio: boolean,
  muteAudio: boolean,
): number {
  const safeDuration = Math.max(0.5, durationSec)
  const audioBitrate = hasAudio && !muteAudio ? 128_000 : 0
  // (MB * 8 / davomiylik - audioBitrate) * 0.93
  const rawTotalBps = (targetSizeMB * 1_000_000 * 8) / safeDuration
  const videoBps = (rawTotalBps - audioBitrate) * 0.93
  return Math.max(250_000, Math.round(videoBps))
}

// WebGPU minimal types (tashqi @webgpu/types siz)
interface GpuTextureLike {
  createView: () => unknown
  destroy: () => void
}
interface GpuBufferLike {
  destroy: () => void
}
interface GpuRenderPassLike {
  setPipeline: (p: unknown) => void
  setBindGroup: (i: number, bg: unknown) => void
  draw: (count: number) => void
  end: () => void
}
interface GpuEncoderLike {
  beginRenderPass: (desc: unknown) => GpuRenderPassLike
  finish: () => unknown
}
interface GpuCanvasCtxLike {
  configure: (cfg: { device: GpuDeviceLike; format: string; alphaMode?: string }) => void
  getCurrentTexture: () => GpuTextureLike
}
interface GpuDeviceLike {
  limits: { maxTextureDimension2D?: number }
  queue: {
    writeBuffer: (buf: GpuBufferLike, offset: number, data: BufferSource) => void
    copyExternalImageToTexture: (
      src: { source: CanvasImageSource; flipY?: boolean },
      dst: { texture: GpuTextureLike },
      size: { width: number; height: number },
    ) => void
    submit: (cmds: unknown[]) => void
  }
  createTexture: (desc: unknown) => GpuTextureLike
  createSampler: (desc: unknown) => unknown
  createBuffer: (desc: unknown) => GpuBufferLike
  createShaderModule: (desc: { code: string }) => unknown
  createRenderPipeline: (desc: unknown) => { getBindGroupLayout: (i: number) => unknown }
  createBindGroup: (desc: unknown) => unknown
  createCommandEncoder: () => GpuEncoderLike
  destroy: () => void
}
type GpuNavigator = Navigator & {
  gpu?: {
    requestAdapter: (opt?: { powerPreference?: string }) => Promise<{
      requestDevice: () => Promise<GpuDeviceLike>
    } | null>
  }
}

interface FrameRenderer {
  backend: 'webgpu' | 'canvas2d'
  outCanvas: HTMLCanvasElement
  maxDim: number
  render: (sample: VideoSample) => HTMLCanvasElement
  dispose: () => void
}

async function createFrameRenderer(
  outW: number,
  outH: number,
  params: EnhanceParams,
): Promise<FrameRenderer> {
  const outCanvas = document.createElement('canvas')
  outCanvas.width = outW
  outCanvas.height = outH

  const workCanvas = document.createElement('canvas')
  workCanvas.width = 1
  workCanvas.height = 1
  const workCtx = workCanvas.getContext('2d')!

  const nav = navigator as GpuNavigator
  if (nav.gpu) {
    try {
      const adapter = await nav.gpu.requestAdapter({ powerPreference: 'high-performance' })
      if (adapter) {
        const device = await adapter.requestDevice()
        const maxDim = device.limits?.maxTextureDimension2D ?? 4096
        const canvasFormat = 'rgba8unorm'
        const gpuCtx = outCanvas.getContext('webgpu') as unknown as GpuCanvasCtxLike | null

        if (gpuCtx) {
          gpuCtx.configure({
            device,
            format: canvasFormat,
            alphaMode: 'opaque',
          })

          const shaderModule = device.createShaderModule({ code: ENHANCE_WGSL })
          const pipeline = device.createRenderPipeline({
            layout: 'auto',
            vertex: { module: shaderModule, entryPoint: 'vs_main' },
            fragment: {
              module: shaderModule,
              entryPoint: 'fs_main',
              targets: [{ format: canvasFormat }],
            },
            primitive: { topology: 'triangle-list' },
          })

          const sampler = device.createSampler({
            magFilter: 'linear',
            minFilter: 'linear',
            addressModeU: 'clamp-to-edge',
            addressModeV: 'clamp-to-edge',
          })

          const uniformBuffer = device.createBuffer({
            size: 32,
            usage: 0x40 | 0x08, // UNIFORM | COPY_DST
          })

          let srcTex: GpuTextureLike | null = null
          let bindGroup: unknown = null
          let texW = 0
          let texH = 0

          return {
            backend: 'webgpu',
            outCanvas,
            maxDim,
            render: (sample: VideoSample) => {
              const sw = Math.max(1, sample.displayWidth)
              const sh = Math.max(1, sample.displayHeight)
              if (workCanvas.width !== sw || workCanvas.height !== sh) {
                workCanvas.width = sw
                workCanvas.height = sh
              }
              sample.draw(workCtx, 0, 0, sw, sh)

              if (!srcTex || texW !== sw || texH !== sh) {
                srcTex?.destroy()
                texW = sw
                texH = sh
                srcTex = device.createTexture({
                  size: { width: texW, height: texH, depthOrArrayLayers: 1 },
                  format: 'rgba8unorm',
                  usage: 0x04 | 0x08 | 0x10, // TEXTURE_BINDING | COPY_DST | RENDER_ATTACHMENT
                })
                bindGroup = device.createBindGroup({
                  layout: pipeline.getBindGroupLayout(0),
                  entries: [
                    { binding: 0, resource: sampler },
                    { binding: 1, resource: srcTex.createView() },
                    { binding: 2, resource: { buffer: uniformBuffer } },
                  ],
                })
              }

              device.queue.copyExternalImageToTexture(
                { source: workCanvas, flipY: false },
                { texture: srcTex },
                { width: texW, height: texH },
              )

              device.queue.writeBuffer(
                uniformBuffer,
                0,
                new Float32Array([
                  params.clarity / 100,
                  params.sharpness / 100,
                  params.contrast / 100,
                  params.vibrance / 100,
                  texW,
                  texH,
                  outW,
                  outH,
                ]),
              )

              const encoder = device.createCommandEncoder()
              const pass = encoder.beginRenderPass({
                colorAttachments: [
                  {
                    view: gpuCtx.getCurrentTexture().createView(),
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
              device.queue.submit([encoder.finish()])

              return outCanvas
            },
            dispose: () => {
              srcTex?.destroy()
              uniformBuffer.destroy()
              device.destroy()
            },
          }
        }
        device.destroy()
      }
    } catch (err) {
      console.warn('Video WebGPU renderer ishlamadi, Canvas 2D ga o‘tilmoqda:', err)
    }
  }

  // Canvas 2D fallback
  const outCtx = outCanvas.getContext('2d')!
  const brightness = (1.0 - params.contrast * 0.001).toFixed(3)
  const contrastVal = (
    1.0 +
    params.contrast * 0.0025 +
    params.clarity * 0.0015 +
    params.sharpness * 0.001
  ).toFixed(3)
  const saturate = (1.0 + params.vibrance * 0.006).toFixed(3)
  const cssFilter = `brightness(${brightness}) contrast(${contrastVal}) saturate(${saturate})`

  return {
    backend: 'canvas2d',
    outCanvas,
    maxDim: 4096,
    render: (sample: VideoSample) => {
      outCtx.filter = cssFilter
      outCtx.imageSmoothingEnabled = true
      outCtx.imageSmoothingQuality = 'high'
      sample.draw(outCtx, 0, 0, outW, outH)
      outCtx.filter = 'none'
      return outCanvas
    },
    dispose: () => {
      // tozalash shart emas
    },
  }
}

export async function exportVideoWithPipeline(
  options: VideoExportOptions,
): Promise<VideoExportResult> {
  if (typeof VideoEncoder === 'undefined' || typeof VideoDecoder === 'undefined') {
    throw new Error(
      'Bu brauzerda WebCodecs (VideoEncoder/VideoDecoder) qo‘llab-quvvatlanmaydi. Chrome yoki Edge ishlating.',
    )
  }

  const {
    file,
    outWidth,
    outHeight,
    params,
    muteAudio,
    trimStartSec,
    trimEndSec,
    targetSizeMB,
    signal,
    onProgress,
  } = options

  // Wake Lock API
  let wakeLock: { release: () => Promise<void> } | null = null
  try {
    const navWithLock = navigator as Navigator & {
      wakeLock?: { request: (type: 'screen') => Promise<{ release: () => Promise<void> }> }
    }
    if (navWithLock.wakeLock) {
      wakeLock = await navWithLock.wakeLock.request('screen')
    }
  } catch {
    wakeLock = null
  }

  const input = new Input({
    source: new BlobSource(file),
    formats: ALL_FORMATS,
  })

  let renderer: FrameRenderer | null = null
  let conversion: Conversion | null = null

  const onAbort = () => {
    void conversion?.cancel()
  }
  signal?.addEventListener('abort', onAbort)

  try {
    if (signal?.aborted) {
      throw new DOMException('Video eksport bekor qilindi', 'AbortError')
    }

    const videoTrack = await input.getPrimaryVideoTrack()
    if (!videoTrack) {
      throw new Error('Videoda asosiy video trek topilmadi')
    }
    const audioTrack = await input.getPrimaryAudioTrack()
    const totalDuration = await input.computeDuration().catch(() => 0)

    const start =
      typeof trimStartSec === 'number' && Number.isFinite(trimStartSec) && trimStartSec > 0
        ? Math.min(trimStartSec, Math.max(0, totalDuration - 0.1))
        : undefined
    const end =
      typeof trimEndSec === 'number' && Number.isFinite(trimEndSec) && trimEndSec > 0
        ? Math.min(trimEndSec, totalDuration || trimEndSec)
        : undefined

    const effectiveDuration =
      Math.max(0.5, (end ?? totalDuration) - (start ?? 0))

    // Juft o'lchamlar va H.264/GPU limit
    const safeLimit = 3840
    const clampScale = Math.min(1, safeLimit / Math.max(outWidth, outHeight))
    const targetW = toEven(outWidth * clampScale)
    const targetH = toEven(outHeight * clampScale)

    renderer = await createFrameRenderer(targetW, targetH, params)

    const videoBitrateBps =
      typeof targetSizeMB === 'number' && Number.isFinite(targetSizeMB) && targetSizeMB > 0
        ? computeTargetVideoBitrate(targetSizeMB, effectiveDuration, Boolean(audioTrack), muteAudio)
        : null

    const target = new BufferTarget()
    const output = new Output({
      format: new Mp4OutputFormat({ fastStart: 'in-memory' }),
      target,
    })

    const activeRenderer = renderer
    conversion = await Conversion.init({
      input,
      output,
      copy: false,
      showWarnings: false,
      ...(start !== undefined || end !== undefined ? { trim: { start, end } } : {}),
      video: {
        codec: 'avc',
        width: targetW,
        height: targetH,
        processedWidth: targetW,
        processedHeight: targetH,
        ...(videoBitrateBps !== null ? { bitrate: videoBitrateBps } : { quality: QUALITY_HIGH }),
        process: (sample) => activeRenderer.render(sample),
      },
      audio: muteAudio ? { discard: true } : undefined,
    })

    if (!conversion.isValid) {
      const reasons = conversion.discardedTracks
        .map((t) => `${t.track.type}: ${t.reason}`)
        .join(', ')
      throw new Error(`Video konversiya yaroqsiz: ${reasons || 'noma’lum sabab'}`)
    }

    const startTimeMs = performance.now()
    conversion.onProgress = (progress) => {
      const clamped = Math.max(0, Math.min(1, progress))
      const percent = Math.round(clamped * 100)
      const elapsedSec = (performance.now() - startTimeMs) / 1000
      const etaSeconds =
        clamped > 0.02 && clamped < 1
          ? Number((((elapsedSec / clamped) * (1 - clamped))).toFixed(1))
          : null
      onProgress?.({
        percent,
        etaSeconds,
        status: `Encoding ${percent}%`,
        backend: activeRenderer.backend,
      })
    }

    onProgress?.({
      percent: 0,
      etaSeconds: null,
      status: 'Video konvertatsiya boshlandi...',
      backend: activeRenderer.backend,
    })

    await conversion.execute()

    const buffer = target.buffer
    if (!buffer) {
      throw new Error('MP4 chiqish buferi bo‘sh')
    }

    return {
      blob: new Blob([buffer], { type: 'video/mp4' }),
      width: targetW,
      height: targetH,
      durationSec: Number(effectiveDuration.toFixed(2)),
      videoBitrateBps,
      backend: activeRenderer.backend,
    }
  } catch (err) {
    if (err instanceof ConversionCanceledError || signal?.aborted) {
      throw new DOMException('Video eksport bekor qilindi', 'AbortError')
    }
    throw err
  } finally {
    signal?.removeEventListener('abort', onAbort)
    renderer?.dispose()
    input.dispose()
    await wakeLock?.release().catch(() => {})
  }
}
