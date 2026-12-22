export interface WebGpuDiagnostics {
  apiAvailable: boolean
  adapterFound: boolean
  info: Record<string, string | number | boolean | null> | null
  shaderF16: boolean | null
  features: string[]
  limits: Record<string, number> | null
  error?: string
}

export interface CodecCheckResult {
  codec: string
  width: number
  height: number
  label: string
  hardwareAcceleration: HardwareAcceleration
  supported: boolean
  error?: string
}

export interface AudioCodecCheckResult {
  codec: string
  label: string
  sampleRate: number
  numberOfChannels: number
  bitrate: number
  supported: boolean
  error?: string
}

export interface OpfsDiagnostics {
  supported: boolean
  readWriteOk: boolean
  error?: string
}

export interface StorageEstimateDiagnostics {
  supported: boolean
  quota: number | null
  usage: number | null
  usageMB: number | null
  quotaGB: number | null
  usageDetails?: Record<string, number>
  error?: string
}

export interface CapabilityMapReport {
  test: 'capability-map'
  stage: 1
  timestamp: string
  environment: {
    userAgent: string
    platform: string
    secureContext: boolean
    crossOriginIsolated: boolean
    hardwareConcurrency: number | null
  }
  webgpu: WebGpuDiagnostics
  video: {
    decoderApiAvailable: boolean
    encoderApiAvailable: boolean
    decoder: CodecCheckResult[]
    encoder: CodecCheckResult[]
  }
  audioEncoder: {
    apiAvailable: boolean
    checks: AudioCodecCheckResult[]
  }
  opfs: OpfsDiagnostics
  storageEstimate: StorageEstimateDiagnostics
}

type GpuAdapterLike = {
  info?: {
    vendor?: string
    architecture?: string
    device?: string
    description?: string
    subgroupMinSize?: number
    subgroupMaxSize?: number
  }
  features?: Set<string>
  limits?: Record<string, unknown>
}

type GpuNavigator = Navigator & {
  gpu?: {
    requestAdapter: (options?: { powerPreference?: string }) => Promise<GpuAdapterLike | null>
  }
}

const VIDEO_PROFILES: Array<{
  family: string
  label: string
  codec: string
  width: number
  height: number
  bitrate: number
}> = [
  // H.264 (AVC)
  { family: 'H.264', label: 'H.264 1080p', codec: 'avc1.640028', width: 1920, height: 1080, bitrate: 8_000_000 },
  { family: 'H.264', label: 'H.264 1440p', codec: 'avc1.640032', width: 2560, height: 1440, bitrate: 16_000_000 },
  { family: 'H.264', label: 'H.264 2160p', codec: 'avc1.640033', width: 3840, height: 2160, bitrate: 35_000_000 },
  // HEVC (H.265)
  { family: 'HEVC', label: 'HEVC 1080p', codec: 'hvc1.1.6.L120.90', width: 1920, height: 1080, bitrate: 6_000_000 },
  { family: 'HEVC', label: 'HEVC 1440p', codec: 'hvc1.1.6.L150.90', width: 2560, height: 1440, bitrate: 12_000_000 },
  { family: 'HEVC', label: 'HEVC 2160p', codec: 'hvc1.1.6.L153.90', width: 3840, height: 2160, bitrate: 25_000_000 },
  // VP9
  { family: 'VP9', label: 'VP9 1080p', codec: 'vp09.00.40.08', width: 1920, height: 1080, bitrate: 6_000_000 },
  { family: 'VP9', label: 'VP9 1440p', codec: 'vp09.00.50.08', width: 2560, height: 1440, bitrate: 12_000_000 },
  { family: 'VP9', label: 'VP9 2160p', codec: 'vp09.00.51.08', width: 3840, height: 2160, bitrate: 24_000_000 },
  // AV1
  { family: 'AV1', label: 'AV1 1080p', codec: 'av01.0.08M.08', width: 1920, height: 1080, bitrate: 5_000_000 },
  { family: 'AV1', label: 'AV1 1440p', codec: 'av01.0.12M.08', width: 2560, height: 1440, bitrate: 10_000_000 },
  { family: 'AV1', label: 'AV1 2160p', codec: 'av01.0.13M.08', width: 3840, height: 2160, bitrate: 20_000_000 },
]

const AUDIO_PROFILES = [
  { label: 'AAC-LC', codec: 'mp4a.40.2', sampleRate: 48000, numberOfChannels: 2, bitrate: 128_000 },
  { label: 'Opus', codec: 'opus', sampleRate: 48000, numberOfChannels: 2, bitrate: 128_000 },
]

const ACCEL_MODES: HardwareAcceleration[] = ['no-preference', 'prefer-hardware']

function extractLimits(limitsObj: unknown): Record<string, number> | null {
  if (!limitsObj || typeof limitsObj !== 'object') return null
  const out: Record<string, number> = {}
  const proto = Object.getPrototypeOf(limitsObj) as object | null
  const keys = new Set<string>([
    ...Object.getOwnPropertyNames(limitsObj),
    ...(proto ? Object.getOwnPropertyNames(proto) : []),
  ])
  for (const key of Array.from(keys).sort()) {
    if (key === 'constructor') continue
    const val = (limitsObj as Record<string, unknown>)[key]
    if (typeof val === 'number') {
      out[key] = val
    }
  }
  return out
}

async function checkWebGpu(): Promise<WebGpuDiagnostics> {
  const nav = navigator as GpuNavigator
  if (!nav.gpu) {
    return {
      apiAvailable: false,
      adapterFound: false,
      info: null,
      shaderF16: null,
      features: [],
      limits: null,
    }
  }

  try {
    const adapter = await nav.gpu.requestAdapter({ powerPreference: 'high-performance' })
    if (!adapter) {
      return {
        apiAvailable: true,
        adapterFound: false,
        info: null,
        shaderF16: null,
        features: [],
        limits: null,
        error: 'Adapter topilmadi (null)',
      }
    }

    const rawInfo = adapter.info
    const info: Record<string, string | number | boolean | null> | null = rawInfo
      ? {
          vendor: rawInfo.vendor ?? null,
          architecture: rawInfo.architecture ?? null,
          device: rawInfo.device ?? null,
          description: rawInfo.description ?? null,
          ...(typeof rawInfo.subgroupMinSize === 'number'
            ? { subgroupMinSize: rawInfo.subgroupMinSize }
            : {}),
          ...(typeof rawInfo.subgroupMaxSize === 'number'
            ? { subgroupMaxSize: rawInfo.subgroupMaxSize }
            : {}),
        }
      : null

    const features = adapter.features ? Array.from(adapter.features).sort() : []
    const shaderF16 = adapter.features ? adapter.features.has('shader-f16') : false

    return {
      apiAvailable: true,
      adapterFound: true,
      info,
      shaderF16,
      features,
      limits: extractLimits(adapter.limits),
    }
  } catch (err) {
    return {
      apiAvailable: true,
      adapterFound: false,
      info: null,
      shaderF16: null,
      features: [],
      limits: null,
      error: err instanceof Error ? err.message : String(err),
    }
  }
}

async function checkVideoDecoders(): Promise<CodecCheckResult[]> {
  if (typeof VideoDecoder === 'undefined') return []
  const results: CodecCheckResult[] = []

  for (const profile of VIDEO_PROFILES) {
    for (const hardwareAcceleration of ACCEL_MODES) {
      try {
        const res = await VideoDecoder.isConfigSupported({
          codec: profile.codec,
          codedWidth: profile.width,
          codedHeight: profile.height,
          hardwareAcceleration,
        })
        results.push({
          codec: profile.codec,
          width: profile.width,
          height: profile.height,
          label: profile.label,
          hardwareAcceleration,
          supported: Boolean(res.supported),
        })
      } catch (err) {
        results.push({
          codec: profile.codec,
          width: profile.width,
          height: profile.height,
          label: profile.label,
          hardwareAcceleration,
          supported: false,
          error: err instanceof Error ? err.message : String(err),
        })
      }
    }
  }

  return results
}

async function checkVideoEncoders(): Promise<CodecCheckResult[]> {
  if (typeof VideoEncoder === 'undefined') return []
  const results: CodecCheckResult[] = []

  for (const profile of VIDEO_PROFILES) {
    for (const hardwareAcceleration of ACCEL_MODES) {
      try {
        const res = await VideoEncoder.isConfigSupported({
          codec: profile.codec,
          width: profile.width,
          height: profile.height,
          bitrate: profile.bitrate,
          framerate: 30,
          hardwareAcceleration,
        })
        results.push({
          codec: profile.codec,
          width: profile.width,
          height: profile.height,
          label: profile.label,
          hardwareAcceleration,
          supported: Boolean(res.supported),
        })
      } catch (err) {
        results.push({
          codec: profile.codec,
          width: profile.width,
          height: profile.height,
          label: profile.label,
          hardwareAcceleration,
          supported: false,
          error: err instanceof Error ? err.message : String(err),
        })
      }
    }
  }

  return results
}

async function checkAudioEncoders(): Promise<AudioCodecCheckResult[]> {
  if (typeof AudioEncoder === 'undefined') return []
  const results: AudioCodecCheckResult[] = []

  for (const profile of AUDIO_PROFILES) {
    try {
      const res = await AudioEncoder.isConfigSupported({
        codec: profile.codec,
        sampleRate: profile.sampleRate,
        numberOfChannels: profile.numberOfChannels,
        bitrate: profile.bitrate,
      })
      results.push({
        codec: profile.codec,
        label: profile.label,
        sampleRate: profile.sampleRate,
        numberOfChannels: profile.numberOfChannels,
        bitrate: profile.bitrate,
        supported: Boolean(res.supported),
      })
    } catch (err) {
      results.push({
        codec: profile.codec,
        label: profile.label,
        sampleRate: profile.sampleRate,
        numberOfChannels: profile.numberOfChannels,
        bitrate: profile.bitrate,
        supported: false,
        error: err instanceof Error ? err.message : String(err),
      })
    }
  }

  return results
}

async function checkOpfs(): Promise<OpfsDiagnostics> {
  if (!navigator.storage || typeof navigator.storage.getDirectory !== 'function') {
    return { supported: false, readWriteOk: false }
  }

  const probeName = `__probe_${Date.now()}.tmp`
  try {
    const root = await navigator.storage.getDirectory()
    const handle = await root.getFileHandle(probeName, { create: true })
    const writable = await handle.createWritable()
    await writable.write(new Uint8Array([1, 2, 3, 4]))
    await writable.close()
    const file = await handle.getFile()
    const size = file.size
    await root.removeEntry(probeName)
    return {
      supported: true,
      readWriteOk: size === 4,
    }
  } catch (err) {
    return {
      supported: true,
      readWriteOk: false,
      error: err instanceof Error ? err.message : String(err),
    }
  }
}

async function checkStorageEstimate(): Promise<StorageEstimateDiagnostics> {
  if (!navigator.storage || typeof navigator.storage.estimate !== 'function') {
    return { supported: false, quota: null, usage: null, usageMB: null, quotaGB: null }
  }

  try {
    const est = await navigator.storage.estimate()
    const quota = typeof est.quota === 'number' ? est.quota : null
    const usage = typeof est.usage === 'number' ? est.usage : null
    const usageDetails = (est as StorageEstimate & { usageDetails?: Record<string, number> })
      .usageDetails
    return {
      supported: true,
      quota,
      usage,
      usageMB: usage !== null ? Number((usage / (1024 * 1024)).toFixed(2)) : null,
      quotaGB: quota !== null ? Number((quota / (1024 * 1024 * 1024)).toFixed(2)) : null,
      ...(usageDetails ? { usageDetails } : {}),
    }
  } catch (err) {
    return {
      supported: true,
      quota: null,
      usage: null,
      usageMB: null,
      quotaGB: null,
      error: err instanceof Error ? err.message : String(err),
    }
  }
}

export async function runCapabilityMap(): Promise<CapabilityMapReport> {
  const [webgpu, decoder, encoder, audioChecks, opfs, storageEstimate] = await Promise.all([
    checkWebGpu(),
    checkVideoDecoders(),
    checkVideoEncoders(),
    checkAudioEncoders(),
    checkOpfs(),
    checkStorageEstimate(),
  ])

  return {
    test: 'capability-map',
    stage: 1,
    timestamp: new Date().toISOString(),
    environment: {
      userAgent: navigator.userAgent,
      platform: navigator.platform,
      secureContext: window.isSecureContext,
      crossOriginIsolated: window.crossOriginIsolated,
      hardwareConcurrency:
        typeof navigator.hardwareConcurrency === 'number'
          ? navigator.hardwareConcurrency
          : null,
    },
    webgpu,
    video: {
      decoderApiAvailable: typeof VideoDecoder !== 'undefined',
      encoderApiAvailable: typeof VideoEncoder !== 'undefined',
      decoder,
      encoder,
    },
    audioEncoder: {
      apiAvailable: typeof AudioEncoder !== 'undefined',
      checks: audioChecks,
    },
    opfs,
    storageEstimate,
  }
}
