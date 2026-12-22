import * as ort from 'onnxruntime-web'

ort.env.wasm.wasmPaths = '/ort/'

export type OnnxEpMode = 'webgpu' | 'wasm'

export type Q4RecommendationTag =
  | 'animevideov3 AI'
  | 'faqat kichik rasmlar'
  | 'faqat shader rejimi'

export interface OnnxModelPreset {
  id: 'realesr-animevideov3' | 'realesr-general-x4v3'
  label: string
  defaultUrl: string
}

export const DEFAULT_ONNX_MODELS: OnnxModelPreset[] = [
  {
    id: 'realesr-animevideov3',
    label: 'realesr-animevideov3',
    defaultUrl:
      'https://huggingface.co/datasets/local-models/placeholder/resolve/main/realesr-animevideov3.onnx',
  },
  {
    id: 'realesr-general-x4v3',
    label: 'realesr-general-x4v3',
    defaultUrl:
      'https://huggingface.co/datasets/local-models/placeholder/resolve/main/realesr-general-x4v3.onnx',
  },
]

export interface OnnxEpBenchResult {
  ep: OnnxEpMode
  ok: boolean
  loadMs: number | null
  warmupMs: number | null
  runsMs: number[]
  medianMs: number | null
  outputDims: number[] | null
  error?: string
}

export interface OnnxBenchReport {
  test: 'onnx-benchmark'
  stage: '2-4'
  timestamp: string
  modelSource: 'file' | 'url'
  modelName: string
  modelSizeMB: number
  inputShape: [number, number, number, number]
  results: {
    webgpu: OnnxEpBenchResult
    wasm: OnnxEpBenchResult
  }
  q4Tag: Q4RecommendationTag | null
  q4Rule: {
    wasmMedianMs: number | null
    thresholdsMs: { fast: 3000; medium: 10000 }
  }
}

export function classifyQ4(wasmMedianMs: number): Q4RecommendationTag {
  if (wasmMedianMs <= 3000) return 'animevideov3 AI'
  if (wasmMedianMs <= 10000) return 'faqat kichik rasmlar'
  return 'faqat shader rejimi'
}

function roundMs(value: number): number {
  return Number(value.toFixed(2))
}

function computeMedian(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b)
  const mid = Math.floor(sorted.length / 2)
  if (sorted.length % 2 === 1) {
    return roundMs(sorted[mid])
  }
  return roundMs((sorted[mid - 1] + sorted[mid]) / 2)
}

function createSyntheticRgbTensor(width = 256, height = 256): ort.Tensor {
  const channelSize = width * height
  const data = new Float32Array(3 * channelSize)

  for (let y = 0; y < height; y++) {
    const ny = y / (height - 1)
    for (let x = 0; x < width; x++) {
      const nx = x / (width - 1)
      const idx = y * width + x
      data[idx] = nx // R
      data[channelSize + idx] = ny // G
      data[2 * channelSize + idx] = 0.5 * (nx + ny) // B
    }
  }

  return new ort.Tensor('float32', data, [1, 3, height, width])
}

async function runSingleEpBenchmark(
  modelBytes: Uint8Array,
  ep: OnnxEpMode,
  inputTensor: ort.Tensor,
): Promise<OnnxEpBenchResult> {
  let session: ort.InferenceSession | null = null

  try {
    ort.env.wasm.wasmPaths = '/ort/'
    if (ep === 'wasm') {
      ort.env.wasm.numThreads = 1
    }

    const loadStart = performance.now()
    session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: [ep],
    })
    const loadMs = roundMs(performance.now() - loadStart)

    const inputName = session.inputNames[0]
    if (!inputName) {
      throw new Error('Modelda kirish tensori (inputNames[0]) topilmadi')
    }
    const feeds: Record<string, ort.Tensor> = { [inputName]: inputTensor }

    // 1 warm-up (alohida vaqt)
    const warmupStart = performance.now()
    const warmupOutputs = await session.run(feeds)
    const warmupMs = roundMs(performance.now() - warmupStart)

    const outputName = session.outputNames[0]
    const outputDims =
      outputName && warmupOutputs[outputName]
        ? [...warmupOutputs[outputName].dims].map(Number)
        : null

    // 3 ta o'lchov
    const runsMs: number[] = []
    for (let i = 0; i < 3; i++) {
      const runStart = performance.now()
      await session.run(feeds)
      runsMs.push(roundMs(performance.now() - runStart))
    }

    return {
      ep,
      ok: true,
      loadMs,
      warmupMs,
      runsMs,
      medianMs: computeMedian(runsMs),
      outputDims,
    }
  } catch (err) {
    return {
      ep,
      ok: false,
      loadMs: null,
      warmupMs: null,
      runsMs: [],
      medianMs: null,
      outputDims: null,
      error: err instanceof Error ? err.message : String(err),
    }
  } finally {
    if (session) {
      try {
        await session.release()
      } catch {
        // release xatosini e'tiborsiz qoldiramiz
      }
    }
  }
}

export interface RunOnnxBenchOptions {
  modelSource: 'file' | 'url'
  modelName: string
  modelBytes: Uint8Array
  onProgress?: (stage: string) => void
}

export async function runOnnxBenchmark({
  modelSource,
  modelName,
  modelBytes,
  onProgress,
}: RunOnnxBenchOptions): Promise<OnnxBenchReport> {
  const inputShape: [number, number, number, number] = [1, 3, 256, 256]
  const inputTensor = createSyntheticRgbTensor(256, 256)

  onProgress?.('WebGPU EP ishlamoqda (warm-up + 3 o‘lchov)...')
  const webgpu = await runSingleEpBenchmark(modelBytes, 'webgpu', inputTensor)

  onProgress?.('WASM EP (numThreads=1) ishlamoqda (warm-up + 3 o‘lchov)...')
  const wasm = await runSingleEpBenchmark(modelBytes, 'wasm', inputTensor)

  const q4Tag = wasm.medianMs !== null ? classifyQ4(wasm.medianMs) : null

  return {
    test: 'onnx-benchmark',
    stage: '2-4',
    timestamp: new Date().toISOString(),
    modelSource,
    modelName,
    modelSizeMB: Number((modelBytes.byteLength / (1024 * 1024)).toFixed(2)),
    inputShape,
    results: { webgpu, wasm },
    q4Tag,
    q4Rule: {
      wasmMedianMs: wasm.medianMs,
      thresholdsMs: { fast: 3000, medium: 10000 },
    },
  }
}

export async function loadModelBytesFromUrl(url: string): Promise<Uint8Array> {
  const trimmed = url.trim()
  if (!trimmed) {
    throw new Error('Model URL kiritilmagan')
  }
  const response = await fetch(trimmed)
  if (!response.ok) {
    throw new Error(`Model yuklab bo‘lmadi: HTTP ${response.status} ${response.statusText}`)
  }
  const buffer = await response.arrayBuffer()
  return new Uint8Array(buffer)
}

export async function loadModelBytesFromFile(file: File): Promise<Uint8Array> {
  const buffer = await file.arrayBuffer()
  return new Uint8Array(buffer)
}
