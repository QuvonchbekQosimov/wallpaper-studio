import * as ort from 'onnxruntime-web'

ort.env.wasm.wasmPaths = '/ort/'

export const ONNX_CACHE_NAME = 'wallpaper-studio-onnx-models-v1'
export const ONNX_TILE_SIZE = 256
export const ONNX_TILE_OVERLAP = 16
export const ONNX_AI_MIN_SCALE = 1.5
export const DEFAULT_ONNX_MODEL_NAME = 'realesr-general-x4v3.onnx'
export const DEFAULT_ONNX_MODEL_URL =
  'https://huggingface.co/CoderViking/realesr-general-x4v3-onnx/resolve/main/realesr-general-x4v3.onnx'

export function hasWebGpuSupport(): boolean {
  return typeof navigator !== 'undefined' && 'gpu' in navigator && Boolean((navigator as { gpu?: unknown }).gpu)
}

export interface OnnxUpscaleProgress {
  completedTiles: number
  totalTiles: number
  percent: number
  etaSeconds: number | null
  ep: 'webgpu' | 'wasm'
}

export interface OnnxUpscaleResult {
  bitmap: ImageBitmap
  ep: 'webgpu' | 'wasm'
  scaleFactor: number
  durationMs: number
}

export interface StoredModelInfo {
  name: string
  sizeBytes: number
  source: 'url' | 'file'
  url?: string
}

/**
 * A8 qoidasi: agar masshtab <= 1.5x bo'lsa AI chaqirilmaydi.
 */
export function shouldUseOnnxUpscale(
  sourceW: number,
  sourceH: number,
  outW: number,
  outH: number,
): boolean {
  const scaleX = sourceW > 0 ? outW / sourceW : 1
  const scaleY = sourceH > 0 ? outH / sourceH : 1
  const effectiveScale = Math.max(scaleX, scaleY)
  return effectiveScale > ONNX_AI_MIN_SCALE
}

async function requestPersistentStorage(): Promise<void> {
  try {
    if (navigator.storage && typeof navigator.storage.persist === 'function') {
      await navigator.storage.persist()
    }
  } catch {
    // persist ixtiyoriy
  }
}

export interface ModelDownloadProgress {
  percent: number
  loadedBytes: number
  totalBytes: number
}

export async function loadModelWithCache(
  url: string,
  onStatus?: (msg: string) => void,
  onProgress?: (progress: ModelDownloadProgress) => void,
): Promise<{ bytes: Uint8Array; info: StoredModelInfo }> {
  const trimmed = url.trim()
  if (!trimmed) {
    throw new Error('Model URL is empty')
  }

  await requestPersistentStorage()

  const name = trimmed.split('/').pop()?.split('?')[0] || 'model.onnx'
  const cacheSupported = typeof caches !== 'undefined'
  if (cacheSupported) {
    try {
      const cache = await caches.open(ONNX_CACHE_NAME)
      const cached = await cache.match(trimmed)
      if (cached) {
        onStatus?.('Loading model from cache...')
        const buf = await cached.arrayBuffer()
        onProgress?.({ percent: 100, loadedBytes: buf.byteLength, totalBytes: buf.byteLength })
        return {
          bytes: new Uint8Array(buf),
          info: { name, sizeBytes: buf.byteLength, source: 'url', url: trimmed },
        }
      }
    } catch {
      // Cache xatosi bo'lsa tarmoqdan yuklaymiz
    }
  }

  onStatus?.('Downloading AI model...')
  const response = await fetch(trimmed)
  if (!response.ok) {
    throw new Error(`Failed to download model: HTTP ${response.status} ${response.statusText}`)
  }

  const contentLength = Number(response.headers.get('content-length') || 0)
  let bytes: Uint8Array

  if (response.body && typeof response.body.getReader === 'function') {
    const reader = response.body.getReader()
    const chunks: Uint8Array[] = []
    let loaded = 0

    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      if (value) {
        chunks.push(value)
        loaded += value.byteLength
        const total = contentLength > 0 ? contentLength : loaded
        const percent = contentLength > 0 ? Math.min(99, Math.round((loaded / contentLength) * 100)) : 0
        onProgress?.({ percent, loadedBytes: loaded, totalBytes: total })
      }
    }

    bytes = new Uint8Array(loaded)
    let offset = 0
    for (const chunk of chunks) {
      bytes.set(chunk, offset)
      offset += chunk.byteLength
    }
    onProgress?.({ percent: 100, loadedBytes: loaded, totalBytes: loaded })
  } else {
    const buf = await response.arrayBuffer()
    bytes = new Uint8Array(buf)
    onProgress?.({ percent: 100, loadedBytes: bytes.byteLength, totalBytes: bytes.byteLength })
  }

  if (cacheSupported) {
    try {
      const cache = await caches.open(ONNX_CACHE_NAME)
      await cache.put(
        trimmed,
        new Response(bytes.slice().buffer, {
          headers: { 'Content-Type': 'application/octet-stream' },
        }),
      )
    } catch {
      // Cache quota to'lsa e'tiborsiz qoldiramiz
    }
  }

  return {
    bytes,
    info: { name, sizeBytes: bytes.byteLength, source: 'url', url: trimmed },
  }
}

export async function saveFileModelToCache(file: File): Promise<{
  bytes: Uint8Array
  info: StoredModelInfo
}> {
  await requestPersistentStorage()
  const buf = await file.arrayBuffer()
  const bytes = new Uint8Array(buf)

  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(ONNX_CACHE_NAME)
      const key = `https://local-model.internal/${encodeURIComponent(file.name)}`
      await cache.put(
        key,
        new Response(bytes.slice().buffer, {
          headers: { 'Content-Type': 'application/octet-stream' },
        }),
      )
    } catch {
      // Cache ixtiyoriy
    }
  }

  return {
    bytes,
    info: { name: file.name, sizeBytes: buf.byteLength, source: 'file' },
  }
}

async function createSessionWithFallback(
  modelBytes: Uint8Array,
): Promise<{ session: ort.InferenceSession; ep: 'webgpu' | 'wasm' }> {
  ort.env.wasm.wasmPaths = '/ort/'

  // Avval WebGPU EP
  try {
    const session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ['webgpu'],
    })
    return { session, ep: 'webgpu' }
  } catch (webgpuErr) {
    console.warn('ONNX WebGPU EP ishlamadi, WASM (numThreads=1) ga o‘tilmoqda:', webgpuErr)
  }

  // Fallback: WASM (numThreads = 1)
  ort.env.wasm.numThreads = 1
  const session = await ort.InferenceSession.create(modelBytes, {
    executionProviders: ['wasm'],
  })
  return { session, ep: 'wasm' }
}

function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw new DOMException('ONNX upscale canceled', 'AbortError')
  }
}

function extractRgbTileTensor(
  srcData: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  startX: number,
  startY: number,
  tileSize: number,
): ort.Tensor {
  const plane = tileSize * tileSize
  const tensorData = new Float32Array(3 * plane)

  for (let y = 0; y < tileSize; y++) {
    const sy = Math.min(srcH - 1, Math.max(0, startY + y))
    for (let x = 0; x < tileSize; x++) {
      const sx = Math.min(srcW - 1, Math.max(0, startX + x))
      const srcIdx = (sy * srcW + sx) * 4
      const dstIdx = y * tileSize + x
      tensorData[dstIdx] = srcData[srcIdx] / 255
      tensorData[plane + dstIdx] = srcData[srcIdx + 1] / 255
      tensorData[2 * plane + dstIdx] = srcData[srcIdx + 2] / 255
    }
  }

  return new ort.Tensor('float32', tensorData, [1, 3, tileSize, tileSize])
}

/**
 * 1D feathering og'irligi (overlap chetlarida choksiz silliq o'tish)
 */
function featherWeight(pos: number, length: number, featherLeft: number, featherRight: number): number {
  let w = 1.0
  if (featherLeft > 0 && pos < featherLeft) {
    w = Math.min(w, (pos + 0.5) / featherLeft)
  }
  if (featherRight > 0 && pos >= length - featherRight) {
    w = Math.min(w, (length - pos - 0.5) / featherRight)
  }
  return Math.max(0.001, Math.min(1.0, w))
}

export async function upscaleBitmapWithOnnx(
  sourceBitmap: ImageBitmap,
  modelBytes: Uint8Array,
  options: {
    tileSize?: number
    overlap?: number
    signal?: AbortSignal
    onProgress?: (progress: OnnxUpscaleProgress) => void
  } = {},
): Promise<OnnxUpscaleResult> {
  const tileSize = options.tileSize ?? ONNX_TILE_SIZE
  const overlap = options.overlap ?? ONNX_TILE_OVERLAP
  const stride = tileSize - overlap * 2
  const signal = options.signal

  if (stride <= 0) {
    throw new Error('Tile overlap juda katta')
  }

  throwIfAborted(signal)

  const tStart = performance.now()
  const { session, ep } = await createSessionWithFallback(modelBytes)

  try {
    const inputName = session.inputNames[0]
    const outputName = session.outputNames[0]
    if (!inputName || !outputName) {
      throw new Error('ONNX model input/output nomlari topilmadi')
    }

    const srcW = sourceBitmap.width
    const srcH = sourceBitmap.height

    // Manba piksellarini o'qish
    const srcCanvas = document.createElement('canvas')
    srcCanvas.width = srcW
    srcCanvas.height = srcH
    const srcCtx = srcCanvas.getContext('2d')!
    srcCtx.drawImage(sourceBitmap, 0, 0)
    const srcData = srcCtx.getImageData(0, 0, srcW, srcH).data

    // Tile koordinatalari (256x256, 16 px overlap)
    const xStarts: number[] = []
    for (let x = 0; x < srcW; x += stride) {
      xStarts.push(x)
      if (x + tileSize >= srcW) break
    }
    const yStarts: number[] = []
    for (let y = 0; y < srcH; y += stride) {
      yStarts.push(y)
      if (y + tileSize >= srcH) break
    }

    const totalTiles = xStarts.length * yStarts.length
    let completedTiles = 0
    let scaleFactor = 4
    let dstW = srcW * scaleFactor
    let dstH = srcH * scaleFactor
    let accumRgb: Float32Array | null = null
    let accumWeight: Float32Array | null = null

    const tileTimesStart = performance.now()

    for (let yi = 0; yi < yStarts.length; yi++) {
      for (let xi = 0; xi < xStarts.length; xi++) {
        throwIfAborted(signal)

        const startX = xStarts[xi]
        const startY = yStarts[yi]

        const inputTensor = extractRgbTileTensor(srcData, srcW, srcH, startX, startY, tileSize)
        const outputs = await session.run({ [inputName]: inputTensor })
        const outTensor = outputs[outputName]
        const outDims = outTensor.dims.map(Number)
        const outData = outTensor.data as Float32Array

        const outTileH = outDims[2] ?? tileSize * 4
        const outTileW = outDims[3] ?? tileSize * 4
        const outPlane = outTileW * outTileH

        if (!accumRgb || !accumWeight) {
          scaleFactor = Math.max(1, Math.round(outTileW / tileSize))
          dstW = srcW * scaleFactor
          dstH = srcH * scaleFactor
          accumRgb = new Float32Array(dstW * dstH * 3)
          accumWeight = new Float32Array(dstW * dstH)
        }

        const outOverlap = overlap * scaleFactor
        const featherLeft = xi === 0 ? 0 : outOverlap
        const featherRight = xi === xStarts.length - 1 ? 0 : outOverlap
        const featherTop = yi === 0 ? 0 : outOverlap
        const featherBottom = yi === yStarts.length - 1 ? 0 : outOverlap

        const dstBaseX = startX * scaleFactor
        const dstBaseY = startY * scaleFactor

        const copyW = Math.min(outTileW, dstW - dstBaseX)
        const copyH = Math.min(outTileH, dstH - dstBaseY)

        for (let ty = 0; ty < copyH; ty++) {
          const wy = featherWeight(ty, outTileH, featherTop, featherBottom)
          const dy = dstBaseY + ty
          for (let tx = 0; tx < copyW; tx++) {
            const wx = featherWeight(tx, outTileW, featherLeft, featherRight)
            const w = wx * wy
            const dx = dstBaseX + tx

            const srcTileIdx = ty * outTileW + tx
            const r = Math.min(1, Math.max(0, outData[srcTileIdx]))
            const g = Math.min(1, Math.max(0, outData[outPlane + srcTileIdx]))
            const b = Math.min(1, Math.max(0, outData[2 * outPlane + srcTileIdx]))

            const pIdx = dy * dstW + dx
            const rgbIdx = pIdx * 3
            accumRgb[rgbIdx] += r * w
            accumRgb[rgbIdx + 1] += g * w
            accumRgb[rgbIdx + 2] += b * w
            accumWeight[pIdx] += w
          }
        }

        completedTiles += 1
        const elapsedMs = performance.now() - tileTimesStart
        const avgMsPerTile = elapsedMs / completedTiles
        const remainingTiles = totalTiles - completedTiles
        const etaSeconds =
          remainingTiles > 0 ? Number(((remainingTiles * avgMsPerTile) / 1000).toFixed(1)) : 0

        options.onProgress?.({
          completedTiles,
          totalTiles,
          percent: Math.round((completedTiles / totalTiles) * 100),
          etaSeconds,
          ep,
        })

        // UI responsive bo'lishi uchun event loop'ga nafas beramiz
        await new Promise((r) => window.setTimeout(r, 0))
      }
    }

    throwIfAborted(signal)

    if (!accumRgb || !accumWeight) {
      throw new Error('ONNX tile natijasi bo‘sh')
    }

    // Normalizatsiya -> ImageData -> ImageBitmap
    const outRgba = new Uint8ClampedArray(dstW * dstH * 4)
    for (let i = 0; i < dstW * dstH; i++) {
      const w = accumWeight[i] > 0 ? accumWeight[i] : 1
      const rgbIdx = i * 3
      const rgbaIdx = i * 4
      outRgba[rgbaIdx] = Math.round((accumRgb[rgbIdx] / w) * 255)
      outRgba[rgbaIdx + 1] = Math.round((accumRgb[rgbIdx + 1] / w) * 255)
      outRgba[rgbaIdx + 2] = Math.round((accumRgb[rgbIdx + 2] / w) * 255)
      outRgba[rgbaIdx + 3] = 255
    }

    const outCanvas = document.createElement('canvas')
    outCanvas.width = dstW
    outCanvas.height = dstH
    outCanvas.getContext('2d')!.putImageData(new ImageData(outRgba, dstW, dstH), 0, 0)
    const bitmap = await createImageBitmap(outCanvas)

    return {
      bitmap,
      ep,
      scaleFactor,
      durationMs: Math.round(performance.now() - tStart),
    }
  } finally {
    try {
      await session.release()
    } catch {
      // e'tiborsiz qoldiramiz
    }
  }
}
