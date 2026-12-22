import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type DragEvent,
  type KeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from 'react'
import {
  createFallbackSampleBitmap,
  decodeImageFile,
  ImageEnhanceEngine,
  type EnhanceParams,
  type ImageExportFormat,
} from '../engine/imagePipeline.ts'
import {
  DEFAULT_ONNX_MODEL_URL,
  hasWebGpuSupport,
  loadModelWithCache,
  shouldUseOnnxUpscale,
  upscaleBitmapWithOnnx,
  type ModelDownloadProgress,
  type OnnxUpscaleProgress,
  type StoredModelInfo,
} from '../engine/onnxUpscaler.ts'
import {
  exportVideoWithPipeline,
  type VideoExportProgress,
} from '../engine/videoPipeline.ts'

type MediaTab = 'photo' | 'video'
type ScaleMode = '1' | '2' | '4' | 'custom'
type ZoomMode = 'fit' | '100' | '200'
type AiMode = 'off' | 'fast' | 'ultra'

const DEFAULT_SAMPLE_IMAGE = '/sample-alpine.jpg'

const PHOTO_FORMATS = ['PNG', 'JPG', 'WebP'] as const
const VIDEO_FORMATS = ['MP4', 'MOV'] as const

const DEFAULT_SLIDERS: EnhanceParams = {
  clarity: 60,
  sharpness: 35,
  contrast: 40,
  vibrance: 25,
}

function sliderTrackStyle(value: number) {
  return {
    background: `linear-gradient(to right, #7C5CFF ${value}%, #1C1C24 ${value}%)`,
  }
}

function stripExt(name: string): string {
  const dot = name.lastIndexOf('.')
  return dot > 0 ? name.slice(0, dot) : name
}

function extFromFormat(format: ImageExportFormat): string {
  if (format === 'JPG') return 'jpg'
  if (format === 'WebP') return 'webp'
  return 'png'
}

export default function HomePage() {
  const [mediaTab, setMediaTab] = useState<MediaTab>('photo')
  const [format, setFormat] = useState<string>('PNG')
  const [exportStatus, setExportStatus] = useState<string | null>(null)
  const [exporting, setExporting] = useState(false)
  const [backend, setBackend] = useState<'webgpu' | 'canvas2d'>('canvas2d')

  // Media holati
  const [mediaUrl, setMediaUrl] = useState<string>(DEFAULT_SAMPLE_IMAGE)
  const [mediaKind, setMediaKind] = useState<'image' | 'video'>('image')
  const [fileName, setFileName] = useState<string>('alpine_twilight.jpg')
  const [sourceWidth, setSourceWidth] = useState<number>(1344)
  const [sourceHeight, setSourceHeight] = useState<number>(756)
  const [hasCustomFile, setHasCustomFile] = useState(false)
  const [isDragOver, setIsDragOver] = useState(false)
  const [fileError, setFileError] = useState<string | null>(null)
  const [maxOutputDim, setMaxOutputDim] = useState<number>(8192)
  const objectUrlRef = useRef<string | null>(null)

  // WebGPU engine + rAF scheduling
  const engineRef = useRef<ImageEnhanceEngine | null>(null)
  const afterCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const paramsRef = useRef<EnhanceParams>({ ...DEFAULT_SLIDERS })
  const rafIdRef = useRef<number | null>(null)
  const renderPendingRef = useRef(false)

  // Video sinxronizatsiya ref'lari & Video Options
  const videoFileRef = useRef<File | null>(null)
  const videoAfterRef = useRef<HTMLVideoElement | null>(null)
  const videoBeforeRef = useRef<HTMLVideoElement | null>(null)
  const [videoDurationSec, setVideoDurationSec] = useState<number>(0)
  const [trimStart, setTrimStart] = useState<string>('')
  const [trimEnd, setTrimEnd] = useState<string>('')
  const [muteAudio, setMuteAudio] = useState<boolean>(false)
  const [targetSizeMB, setTargetSizeMB] = useState<string>('')
  const [videoProgress, setVideoProgress] = useState<VideoExportProgress | null>(null)

  // Scale
  const [scaleMode, setScaleMode] = useState<ScaleMode>('2')
  const [customW, setCustomW] = useState<number>(2688)
  const [customH, setCustomH] = useState<number>(1512)

  // Sliders
  const [clarity, setClarity] = useState<number>(DEFAULT_SLIDERS.clarity)
  const [sharpness, setSharpness] = useState<number>(DEFAULT_SLIDERS.sharpness)
  const [contrast, setContrast] = useState<number>(DEFAULT_SLIDERS.contrast)
  const [vibrance, setVibrance] = useState<number>(DEFAULT_SLIDERS.vibrance)

  // AI mode & ONNX Ultra AI holati
  const [webGpuAvailable, setWebGpuAvailable] = useState<boolean>(() => hasWebGpuSupport())
  const [aiMode, setAiMode] = useState<AiMode>(() => (hasWebGpuSupport() ? 'ultra' : 'fast'))
  const [modelInfo, setModelInfo] = useState<StoredModelInfo | null>(null)
  const onnxModelBytesRef = useRef<Uint8Array | null>(null)
  const modelLoadPromiseRef = useRef<Promise<Uint8Array | null> | null>(null)
  const [modelLoading, setModelLoading] = useState(false)
  const [modelDownloadProgress, setModelDownloadProgress] = useState<ModelDownloadProgress | null>(null)
  const [modelError, setModelError] = useState<string | null>(null)
  const [onnxProgress, setOnnxProgress] = useState<OnnxUpscaleProgress | null>(null)
  const abortControllerRef = useRef<AbortController | null>(null)

  // Split & Zoom
  const [splitPct, setSplitPct] = useState<number>(50)
  const [zoomMode, setZoomMode] = useState<ZoomMode>('fit')
  const stageRef = useRef<HTMLDivElement | null>(null)
  const draggingSplitRef = useRef(false)
  const dragDepthRef = useRef(0)

  // Oxirgi qiymat yutadi: bir vaqtda faqat 1 ta rAF render
  const scheduleRender = useCallback(() => {
    renderPendingRef.current = true
    if (rafIdRef.current !== null) return
    rafIdRef.current = window.requestAnimationFrame(() => {
      rafIdRef.current = null
      if (!renderPendingRef.current) return
      renderPendingRef.current = false
      engineRef.current?.renderPreview(paramsRef.current)
    })
  }, [])

  // Re-attach preview canvas cleanly whenever mediaKind or backend switches (fresh canvas for 2D fallback)
  useEffect(() => {
    const engine = engineRef.current
    if (!engine) return
    if (mediaKind === 'image' && afterCanvasRef.current) {
      engine.attachPreviewCanvas(afterCanvasRef.current)
      scheduleRender()
    }
  }, [mediaKind, backend, scheduleRender])
  useEffect(() => {
    const engine = new ImageEnhanceEngine()
    engine.setOnBackendChange((nextBackend) => {
      if (cancelled) return
      setBackend(nextBackend)
      if (nextBackend !== 'webgpu') {
        setWebGpuAvailable(false)
        setAiMode((prev) => (prev === 'ultra' ? 'fast' : prev))
      }
    })
    engineRef.current = engine
    let cancelled = false

    void (async () => {
      const chosenBackend = await engine.init()
      if (cancelled) return
      setBackend(chosenBackend)
      if (chosenBackend !== 'webgpu') {
        setWebGpuAvailable(false)
        setAiMode((prev) => (prev === 'ultra' ? 'fast' : prev))
      } else {
        setWebGpuAvailable(true)
        setMaxOutputDim(Math.min(8192, engine.getMaxDimension()))
      }

      if (afterCanvasRef.current) {
        engine.attachPreviewCanvas(afterCanvasRef.current)
      }

      // Load bundled local sample image (no CORS); fall back to procedural canvas if missing
      let sampleBitmap: ImageBitmap
      try {
        const res = await fetch(DEFAULT_SAMPLE_IMAGE)
        if (!res.ok) throw new Error(`HTTP ${res.status}`)
        const blob = await res.blob()
        sampleBitmap = await decodeImageFile(blob)
      } catch {
        sampleBitmap = await createFallbackSampleBitmap(1280, 800)
        const fallbackCanvas = document.createElement('canvas')
        fallbackCanvas.width = sampleBitmap.width
        fallbackCanvas.height = sampleBitmap.height
        fallbackCanvas.getContext('2d')?.drawImage(sampleBitmap, 0, 0)
        if (!cancelled) {
          setMediaUrl(fallbackCanvas.toDataURL('image/png'))
        }
      }

      if (cancelled) {
        sampleBitmap.close()
        return
      }

      const info = await engine.setSourceBitmap(sampleBitmap)
      if (cancelled) return
      setSourceWidth(info.width)
      setSourceHeight(info.height)
      setCustomW(info.width * 2)
      setCustomH(info.height * 2)
      scheduleRender()
    })()

    return () => {
      cancelled = true
      if (rafIdRef.current !== null) {
        window.cancelAnimationFrame(rafIdRef.current)
      }
      engine.dispose()
      engineRef.current = null
      if (objectUrlRef.current) {
        URL.revokeObjectURL(objectUrlRef.current)
      }
    }
  }, [scheduleRender])

  // Canvas qayta mount bo'lganda (masalan Video -> Photo qaytishda) qayta ulash
  useEffect(() => {
    if (mediaKind !== 'image') return
    const engine = engineRef.current
    const canvas = afterCanvasRef.current
    if (!engine || !canvas) return
    engine.attachPreviewCanvas(canvas)
    scheduleRender()
  }, [mediaKind, scheduleRender])

  // Slayder o'zgarganda paramsRef + rAF
  useEffect(() => {
    paramsRef.current = { clarity, sharpness, contrast, vibrance }
    if (mediaKind === 'image') {
      scheduleRender()
    }
  }, [clarity, sharpness, contrast, vibrance, mediaKind, scheduleRender])

  // Output dimension validation (64..maxOutputDim)
  const customWInvalid =
    scaleMode === 'custom' &&
    (!Number.isFinite(customW) || customW < 64 || customW > maxOutputDim)
  const customHInvalid =
    scaleMode === 'custom' &&
    (!Number.isFinite(customH) || customH < 64 || customH > maxOutputDim)
  const customDimsError =
    customWInvalid || customHInvalid
      ? `Width and height must be between 64 and ${maxOutputDim} px.`
      : null

  const outWidth =
    scaleMode === 'custom'
      ? Math.min(maxOutputDim, Math.max(64, Number.isFinite(customW) ? Math.round(customW) : sourceWidth))
      : Math.min(maxOutputDim, sourceWidth * Number(scaleMode))
  const outHeight =
    scaleMode === 'custom'
      ? Math.min(maxOutputDim, Math.max(64, Number.isFinite(customH) ? Math.round(customH) : sourceHeight))
      : Math.min(maxOutputDim, sourceHeight * Number(scaleMode))

  // Video option validation
  const trimStartNum = trimStart.trim() === '' ? null : Number(trimStart)
  const trimEndNum = trimEnd.trim() === '' ? null : Number(trimEnd)
  const trimError =
    mediaTab === 'video'
      ? (trimStartNum !== null && (!Number.isFinite(trimStartNum) || trimStartNum < 0)) ||
        (trimEndNum !== null && (!Number.isFinite(trimEndNum) || trimEndNum < 0))
        ? 'Trim times must be 0 or greater.'
        : trimStartNum !== null && trimEndNum !== null && trimStartNum >= trimEndNum
          ? 'Trim Start must be less than Trim End.'
          : null
      : null

  const targetSizeNum = targetSizeMB.trim() === '' ? null : Number(targetSizeMB)
  const targetSizeError =
    mediaTab === 'video' &&
    targetSizeNum !== null &&
    (!Number.isFinite(targetSizeNum) || targetSizeNum <= 0)
      ? 'Target size must be greater than 0 MB.'
      : null

  const hasValidationError = Boolean(customDimsError || trimError || targetSizeError)

  // Video uchun hozircha CSS filter (keyingi bosqichda WebGPU ulanadi)
  const videoAfterFilter = `brightness(${(1.0 - contrast * 0.001).toFixed(2)}) contrast(${(
    1.0 +
    contrast * 0.0025 +
    clarity * 0.0015 +
    sharpness * 0.001
  ).toFixed(2)}) saturate(${(1.0 + vibrance * 0.006).toFixed(2)})`

  // Tab almashish
  const handleTabChange = (next: MediaTab) => {
    setMediaTab(next)
    if (next === 'video') {
      setFormat('MP4')
      if (!hasCustomFile) {
        setFileName('alpine_clip.mp4')
      }
    } else {
      setFormat('PNG')
      if (!hasCustomFile) {
        setFileName('alpine_twilight.jpg')
      }
    }
  }

  // Fayl yuklash (rasm yoki video)
  const loadMediaFile = useCallback(
    async (file: File) => {
      const isVideo = file.type.startsWith('video/')
      const isImage = file.type.startsWith('image/')
      if (!isVideo && !isImage) {
        setFileError(`Unsupported file "${file.name}". Please choose an image or video file.`)
        window.setTimeout(() => setFileError(null), 4500)
        return
      }
      setFileError(null)

      if (objectUrlRef.current) {
        URL.revokeObjectURL(objectUrlRef.current)
      }
      const url = URL.createObjectURL(file)
      objectUrlRef.current = url

      setHasCustomFile(true)
      setFileName(file.name)
      setMediaUrl(url)

      if (isImage) {
        videoFileRef.current = null
        setVideoDurationSec(0)
        setMediaKind('image')
        setMediaTab('photo')
        setFormat('PNG')
        try {
          const bitmap = await decodeImageFile(file)
          const engine = engineRef.current
          if (engine) {
            const info = await engine.setSourceBitmap(bitmap)
            setSourceWidth(info.width)
            setSourceHeight(info.height)
            setCustomW(info.width * 2)
            setCustomH(info.height * 2)
            if (afterCanvasRef.current) {
              engine.attachPreviewCanvas(afterCanvasRef.current)
            }
            scheduleRender()
          }
        } catch (err) {
          console.error('Image decode failed:', err)
          setFileError(`Could not open "${file.name}". The file may be corrupted or unsupported.`)
          window.setTimeout(() => setFileError(null), 4500)
        }
      } else {
        videoFileRef.current = file
        setMediaKind('video')
        setMediaTab('video')
        setFormat('MP4')
        setTrimStart('')
        setTrimEnd('')
        const probe = document.createElement('video')
        probe.preload = 'metadata'
        probe.onloadedmetadata = () => {
          const w = probe.videoWidth || 1920
          const h = probe.videoHeight || 1080
          setSourceWidth(w)
          setSourceHeight(h)
          setCustomW(w * 2)
          setCustomH(h * 2)
          setVideoDurationSec(Number.isFinite(probe.duration) ? Number(probe.duration.toFixed(1)) : 0)
        }
        probe.src = url
      }
    },
    [scheduleRender],
  )

  // Video before/after play sinxronizatsiyasi
  useEffect(() => {
    if (mediaKind !== 'video') return
    const vAfter = videoAfterRef.current
    const vBefore = videoBeforeRef.current
    if (!vAfter || !vBefore) return

    const syncTime = () => {
      if (Math.abs(vBefore.currentTime - vAfter.currentTime) > 0.08) {
        vBefore.currentTime = vAfter.currentTime
      }
    }

    vAfter.addEventListener('timeupdate', syncTime)
    vAfter.addEventListener('seeked', syncTime)
    return () => {
      vAfter.removeEventListener('timeupdate', syncTime)
      vAfter.removeEventListener('seeked', syncTime)
    }
  }, [mediaKind, mediaUrl])

  // Split divider drag
  const updateSplitFromClientX = useCallback((clientX: number) => {
    const stage = stageRef.current
    if (!stage) return
    const rect = stage.getBoundingClientRect()
    if (rect.width <= 0) return
    const pct = ((clientX - rect.left) / rect.width) * 100
    setSplitPct(Math.max(5, Math.min(95, pct)))
  }, [])

  useEffect(() => {
    const handleMove = (e: PointerEvent) => {
      if (!draggingSplitRef.current) return
      updateSplitFromClientX(e.clientX)
    }
    const handleUp = () => {
      draggingSplitRef.current = false
    }
    window.addEventListener('pointermove', handleMove)
    window.addEventListener('pointerup', handleUp)
    return () => {
      window.removeEventListener('pointermove', handleMove)
      window.removeEventListener('pointerup', handleUp)
    }
  }, [updateSplitFromClientX])

  const handleDividerPointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    e.preventDefault()
    draggingSplitRef.current = true
    e.currentTarget.setPointerCapture(e.pointerId)
    updateSplitFromClientX(e.clientX)
  }

  const handleDividerPointerMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (!draggingSplitRef.current) return
    e.preventDefault()
    updateSplitFromClientX(e.clientX)
  }

  const handleDividerPointerUp = (e: ReactPointerEvent<HTMLDivElement>) => {
    draggingSplitRef.current = false
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId)
    }
  }

  const handleDividerKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key === 'ArrowLeft') {
      e.preventDefault()
      setSplitPct((prev) => Math.max(5, prev - 4))
    }
    if (e.key === 'ArrowRight') {
      e.preventDefault()
      setSplitPct((prev) => Math.min(95, prev + 4))
    }
  }

  // Drag & drop (canvas)
  const handleDragEnter = (e: DragEvent<HTMLElement>) => {
    e.preventDefault()
    dragDepthRef.current += 1
    setIsDragOver(true)
  }

  const handleDragOver = (e: DragEvent<HTMLElement>) => {
    e.preventDefault()
  }

  const handleDragLeave = (e: DragEvent<HTMLElement>) => {
    e.preventDefault()
    dragDepthRef.current = Math.max(0, dragDepthRef.current - 1)
    if (dragDepthRef.current === 0) {
      setIsDragOver(false)
    }
  }

  const handleDrop = (e: DragEvent<HTMLElement>) => {
    e.preventDefault()
    dragDepthRef.current = 0
    setIsDragOver(false)
    const file = e.dataTransfer.files?.[0]
    if (file) void loadMediaFile(file)
  }

  // Reset all settings
  const handleReset = () => {
    setClarity(DEFAULT_SLIDERS.clarity)
    setSharpness(DEFAULT_SLIDERS.sharpness)
    setContrast(DEFAULT_SLIDERS.contrast)
    setVibrance(DEFAULT_SLIDERS.vibrance)
    setScaleMode('2')
    setCustomW(sourceWidth * 2)
    setCustomH(sourceHeight * 2)
    setTrimStart('')
    setTrimEnd('')
    setTargetSizeMB('')
    setMuteAudio(false)
    setSplitPct(50)
    setZoomMode('fit')
  }

  const downloadBlob = (blob: Blob, width: number, height: number, imgFormat: ImageExportFormat) => {
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `${stripExt(fileName)}_enhanced_${width}x${height}.${extFromFormat(imgFormat)}`
    document.body.appendChild(a)
    a.click()
    document.body.removeChild(a)
    window.setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  const runDirectGpuExport = async (imgFormat: ImageExportFormat) => {
    const engine = engineRef.current
    if (!engine) return
    setExporting(true)
    setExportStatus('Preparing...')
    try {
      const result = await engine.exportImage(
        outWidth,
        outHeight,
        paramsRef.current,
        imgFormat,
        setExportStatus,
      )
      downloadBlob(result.blob, result.width, result.height, imgFormat)
      setExportStatus(`Saved (${result.width}×${result.height})`)
      window.setTimeout(() => setExportStatus(null), 2600)
    } catch (err) {
      setExportStatus(err instanceof Error ? err.message : 'Export failed')
      window.setTimeout(() => setExportStatus(null), 3200)
    } finally {
      setExporting(false)
    }
  }

  const runUltraAiExport = async (modelBytes: Uint8Array, imgFormat: ImageExportFormat) => {
    const engine = engineRef.current
    const srcBitmap = engine?.getSourceBitmap()
    if (!engine || !srcBitmap) return

    const controller = new AbortController()
    abortControllerRef.current = controller
    setExporting(true)
    setOnnxProgress(null)
    setExportStatus('Starting AI 4× upscale...')

    let upscaledBitmap: ImageBitmap | null = null
    try {
      const upscaled = await upscaleBitmapWithOnnx(srcBitmap, modelBytes, {
        signal: controller.signal,
        onProgress: (p) => {
          setOnnxProgress(p)
          setExportStatus(`AI ${p.percent}%`)
        },
      })
      upscaledBitmap = upscaled.bitmap

      const result = await engine.exportFromBitmap(
        upscaledBitmap,
        outWidth,
        outHeight,
        paramsRef.current,
        imgFormat,
        setExportStatus,
      )

      downloadBlob(result.blob, result.width, result.height, imgFormat)
      setExportStatus(`Saved • AI ${upscaled.ep.toUpperCase()} (${result.width}×${result.height})`)
      window.setTimeout(() => setExportStatus(null), 3200)
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        setExportStatus('Canceled')
      } else {
        setExportStatus(err instanceof Error ? err.message : 'AI export failed')
      }
      window.setTimeout(() => setExportStatus(null), 3200)
    } finally {
      upscaledBitmap?.close()
      abortControllerRef.current = null
      setOnnxProgress(null)
      setExporting(false)
    }
  }

  const runVideoExport = async () => {
    const file = videoFileRef.current
    if (!file) {
      setExportStatus('Please upload a video file first')
      window.setTimeout(() => setExportStatus(null), 2600)
      return
    }

    const controller = new AbortController()
    abortControllerRef.current = controller
    setExporting(true)
    setVideoProgress({
      percent: 0,
      etaSeconds: null,
      status: 'Preparing...',
      backend: 'webgpu',
    })
    setExportStatus('Preparing video...')

    try {
      const startNum = trimStart.trim() ? Number(trimStart) : null
      const endNum = trimEnd.trim() ? Number(trimEnd) : null
      const mbNum = targetSizeMB.trim() ? Number(targetSizeMB) : null

      const result = await exportVideoWithPipeline({
        file,
        outWidth,
        outHeight,
        params: paramsRef.current,
        muteAudio,
        trimStartSec: startNum !== null && Number.isFinite(startNum) ? startNum : null,
        trimEndSec: endNum !== null && Number.isFinite(endNum) ? endNum : null,
        targetSizeMB: mbNum !== null && Number.isFinite(mbNum) && mbNum > 0 ? mbNum : null,
        signal: controller.signal,
        onProgress: (p) => {
          setVideoProgress(p)
          setExportStatus(`${p.status}`)
        },
      })

      const url = URL.createObjectURL(result.blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `${stripExt(fileName)}_enhanced_${result.width}x${result.height}.mp4`
      document.body.appendChild(a)
      a.click()
      document.body.removeChild(a)
      window.setTimeout(() => URL.revokeObjectURL(url), 1000)

      setExportStatus(`Saved (${result.width}×${result.height})`)
      window.setTimeout(() => setExportStatus(null), 3200)
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        setExportStatus('Canceled')
      } else {
        setExportStatus(err instanceof Error ? err.message : 'Video export failed')
      }
      window.setTimeout(() => setExportStatus(null), 3600)
    } finally {
      abortControllerRef.current = null
      setVideoProgress(null)
      setExporting(false)
    }
  }

  const ensureDefaultModelLoaded = useCallback(async (): Promise<Uint8Array | null> => {
    if (onnxModelBytesRef.current) return onnxModelBytesRef.current
    if (modelLoadPromiseRef.current) return modelLoadPromiseRef.current

    setModelError(null)
    setModelLoading(true)
    setModelDownloadProgress({ percent: 0, loadedBytes: 0, totalBytes: 0 })

    const promise = (async () => {
      try {
        const { bytes, info } = await loadModelWithCache(
          DEFAULT_ONNX_MODEL_URL,
          (msg) => setExportStatus(msg),
          (p) => setModelDownloadProgress(p),
        )
        onnxModelBytesRef.current = bytes
        setModelInfo(info)
        setExportStatus(null)
        return bytes
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err)
        setModelError(message)
        setExportStatus(null)
        return null
      } finally {
        modelLoadPromiseRef.current = null
        setModelLoading(false)
        setModelDownloadProgress(null)
      }
    })()

    modelLoadPromiseRef.current = promise
    return promise
  }, [])

  // Real Photo & Video Export
  const handleExport = async () => {
    if (exporting || hasValidationError) return
    if (mediaTab === 'video' || mediaKind === 'video') {
      await runVideoExport()
      return
    }
    const imgFormat: ImageExportFormat =
      format === 'JPG' || format === 'WebP' ? format : 'PNG'

    const useAi =
      webGpuAvailable &&
      aiMode === 'ultra' &&
      shouldUseOnnxUpscale(sourceWidth, sourceHeight, outWidth, outHeight)

    if (useAi) {
      let bytes = onnxModelBytesRef.current
      if (!bytes) {
        bytes = await ensureDefaultModelLoaded()
        if (!bytes) {
          setExportStatus('AI model failed to load')
          window.setTimeout(() => setExportStatus(null), 3200)
          return
        }
      }
      await runUltraAiExport(bytes, imgFormat)
      return
    }

    await runDirectGpuExport(imgFormat)
  }

  const handleCancelExport = () => {
    abortControllerRef.current?.abort()
  }

  const handleAiModeSelect = (mode: AiMode) => {
    setAiMode(mode)
    if (mode === 'ultra' && webGpuAvailable && !onnxModelBytesRef.current && !modelLoading) {
      void ensureDefaultModelLoaded()
    }
  }

  const zoomWidth =
    zoomMode === '200'
      ? `calc(min(100%, calc(min(68vh, 640px) * ${sourceWidth / sourceHeight})) * 2)`
      : zoomMode === '100'
        ? `calc(min(100%, calc(min(68vh, 640px) * ${sourceWidth / sourceHeight})) * 1.4)`
        : `min(100%, calc(min(68vh, 640px) * ${sourceWidth / sourceHeight}))`

  const formatOptions = mediaTab === 'video' ? VIDEO_FORMATS : PHOTO_FORMATS

  return (
    <div className="min-h-screen lg:h-screen lg:overflow-hidden overflow-x-hidden flex flex-col bg-surface text-on-surface font-body">
      {/* 1. Minimal Top Bar */}
      <header className="min-h-14 shrink-0 bg-surface-container border-b border-outline-variant px-3 py-2 sm:px-6 sm:py-0 sm:h-14 flex flex-wrap items-center justify-between gap-2 sm:gap-4 z-20">
        {/* Left: Minimal sparkle icon + "Media Studio" logo */}
        <div className="flex items-center gap-2 sm:gap-3 min-w-0">
          <div className="w-8 h-8 rounded-[8px] bg-surface-container-high border border-outline-variant flex items-center justify-center text-electric-violet shrink-0">
            <span className="material-symbols-outlined text-[18px]" aria-hidden="true">
              auto_awesome
            </span>
          </div>
          <span className="font-headline text-[15px] sm:text-[16px] leading-[22px] tracking-[-0.2px] font-semibold text-on-surface truncate">
            Media Studio
          </span>
        </div>

        {/* Center: Clean segmented toggle ("Photo" / "Video") */}
        <nav
          aria-label="Media type"
          className="order-3 sm:order-2 w-full sm:w-auto flex sm:inline-flex items-center justify-center p-1 rounded-full bg-surface-container-high border border-outline-variant gap-1"
        >
          <button
            type="button"
            disabled={exporting}
            aria-pressed={mediaTab === 'photo'}
            onClick={() => handleTabChange('photo')}
            className={`flex-1 sm:flex-none px-4 py-1 rounded-full text-[12px] leading-[16px] font-medium transition-colors duration-150 ease-out disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline focus-visible:outline-2 focus-visible:outline-electric-violet ${
              mediaTab === 'photo'
                ? 'bg-surface-container-highest text-on-surface'
                : 'text-on-surface-variant hover:text-on-surface'
            }`}
          >
            Photo
          </button>
          <button
            type="button"
            disabled={exporting}
            aria-pressed={mediaTab === 'video'}
            onClick={() => handleTabChange('video')}
            className={`flex-1 sm:flex-none px-4 py-1 rounded-full text-[12px] leading-[16px] font-medium transition-colors duration-150 ease-out disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline focus-visible:outline-2 focus-visible:outline-electric-violet ${
              mediaTab === 'video'
                ? 'bg-surface-container-highest text-on-surface'
                : 'text-on-surface-variant hover:text-on-surface'
            }`}
          >
            Video
          </button>
        </nav>

        {/* Right: Format dropdown pill + white "Export" primary button */}
        <div className="order-2 sm:order-3 flex items-center gap-2 shrink-0">
          {exportStatus && (
            <span className="hidden md:inline text-[12px] leading-[14px] font-medium text-success tabular-nums truncate max-w-[180px]">
              {exportStatus}
            </span>
          )}

          <div className="relative">
            <select
              aria-label="Export format"
              disabled={exporting}
              value={format}
              onChange={(e) => setFormat(e.target.value)}
              className="rounded-[12px] bg-surface-container-high border border-outline-variant hover:border-outline text-on-surface text-[12px] leading-[16px] font-medium pl-3 pr-2 py-2 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline focus-visible:outline-2 focus-visible:outline-electric-violet"
            >
              {formatOptions.map((opt) => (
                <option key={opt} value={opt}>
                  {opt}
                </option>
              ))}
            </select>
          </div>

          <button
            type="button"
            disabled={exporting || hasValidationError}
            onClick={() => void handleExport()}
            className="inline-flex items-center justify-center gap-1 px-3 sm:px-4 py-2 rounded-[12px] bg-primary text-on-primary text-[13px] leading-[18px] font-medium hover:opacity-90 active:scale-[0.98] disabled:opacity-60 disabled:cursor-not-allowed transition-opacity duration-150 ease-out focus-visible:outline focus-visible:outline-2 focus-visible:outline-electric-violet"
          >
            {exporting ? 'Exporting...' : 'Export'}
          </button>
        </div>
      </header>

      {/* Main 2-Column Universal Editor (70% Canvas / 30% Sidebar) */}
      <div className="flex-1 min-h-0 grid grid-cols-1 lg:grid-cols-[1fr_360px]">
        {/* 2. Center Universal Preview Canvas (7 of 10 cols) */}
        <main
          onDragEnter={handleDragEnter}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          className="bg-surface relative flex flex-col items-center justify-center p-4 sm:p-6 min-h-[50vh] lg:min-h-0 overflow-hidden"
        >
          {/* Drag & drop overlay */}
          {isDragOver && (
            <div className="absolute inset-4 z-30 rounded-[16px] border-2 border-dashed border-electric-violet bg-electric-violet-muted/40 backdrop-blur-sm flex items-center justify-center pointer-events-none">
              <div className="flex flex-col items-center gap-2 text-on-electric-violet-muted">
                <span className="material-symbols-outlined text-[32px]" aria-hidden="true">
                  upload
                </span>
                <span className="text-[14px] font-medium">
                  Drop image or video here
                </span>
              </div>
            </div>
          )}

          {/* File error toast/banner */}
          {fileError && (
            <div
              role="alert"
              className="mb-3 w-full max-w-xl flex items-center justify-between gap-3 rounded-[12px] border border-red-900/70 bg-red-950/60 px-3.5 py-2 text-[12px] text-red-200 z-30"
            >
              <span>{fileError}</span>
              <button
                type="button"
                onClick={() => setFileError(null)}
                className="shrink-0 text-red-200/80 hover:text-white"
                aria-label="Dismiss error"
              >
                <span className="material-symbols-outlined text-[16px]" aria-hidden="true">
                  close
                </span>
              </button>
            </div>
          )}

          {/* Adaptive Preview Frame (badges fixed outside zoomable scroll container) */}
          <div className="relative w-full max-h-[68vh] flex items-center justify-center">
            <span className="absolute top-3 left-3 sm:left-6 z-30 px-2 py-1 rounded-full bg-surface/75 backdrop-blur-md border border-outline-variant text-[12px] leading-[14px] font-medium text-on-surface pointer-events-none">
              Before
            </span>
            <span className="absolute top-3 right-3 sm:right-6 z-30 px-2 py-1 rounded-full bg-surface/75 backdrop-blur-md border border-outline-variant text-[12px] leading-[14px] font-medium text-on-surface pointer-events-none">
              After
            </span>

            <div className="w-full max-h-[68vh] overflow-auto flex items-center justify-center rounded-[16px]">
              <div
                ref={stageRef}
                style={{
                  aspectRatio: `${sourceWidth} / ${sourceHeight}`,
                  width: zoomWidth,
                  height: 'auto',
                }}
                className="relative shrink-0 rounded-[16px] overflow-hidden border border-outline-variant bg-surface-container-low select-none"
              >
                {/* AFTER layer: real WebGPU canvas (Photo) or video */}
                {mediaKind === 'video' ? (
                  <video
                    ref={videoAfterRef}
                    src={mediaUrl}
                    muted
                    loop
                    autoPlay
                    playsInline
                    className="absolute inset-0 w-full h-full object-cover pointer-events-none"
                    style={{ filter: videoAfterFilter }}
                  />
                ) : (
                  <canvas
                    key={backend}
                    ref={afterCanvasRef}
                    aria-label="Enhanced preview"
                    className="absolute inset-0 w-full h-full object-cover pointer-events-none"
                  />
                )}

                {/* BEFORE layer (original, clipped left of split handle) */}
                <div
                  className="absolute inset-0 overflow-hidden pointer-events-none"
                  style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
                >
                  {mediaKind === 'video' ? (
                    <video
                      ref={videoBeforeRef}
                      src={mediaUrl}
                      muted
                      loop
                      autoPlay
                      playsInline
                      className="absolute inset-0 w-full h-full object-cover"
                    />
                  ) : (
                    <img
                      src={mediaUrl}
                      alt="Original preview"
                      className="absolute inset-0 w-full h-full object-cover"
                    />
                  )}
                </div>

                {/* Interactive Vertical Split Slider Handle */}
                <div
                  role="slider"
                  tabIndex={0}
                  aria-label="Before and after comparison split"
                  aria-valuemin={5}
                  aria-valuemax={95}
                  aria-valuenow={Math.round(splitPct)}
                  onPointerDown={handleDividerPointerDown}
                  onPointerMove={handleDividerPointerMove}
                  onPointerUp={handleDividerPointerUp}
                  onPointerCancel={handleDividerPointerUp}
                  onKeyDown={handleDividerKeyDown}
                  style={{ left: `${splitPct}%` }}
                  className="absolute inset-y-0 z-20 w-8 -ml-4 flex items-center justify-center cursor-ew-resize select-none touch-none group focus-visible:outline-none"
                >
                  <div className="w-px h-full bg-primary/75 group-hover:bg-primary transition-colors duration-150" />
                  <div className="absolute w-7 h-7 rounded-full bg-surface-container/90 backdrop-blur-md border border-outline flex items-center justify-center text-on-surface group-hover:border-electric-violet group-focus-visible:border-electric-violet transition-colors duration-150">
                    <span className="material-symbols-outlined text-[16px]" aria-hidden="true">
                      drag_indicator
                    </span>
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Floating Glassmorphic Bottom Pill Bar */}
          <div className="mt-4 sm:mt-6 max-w-full inline-flex flex-wrap items-center justify-center gap-2 px-3 py-1.5 sm:py-1 rounded-2xl sm:rounded-full bg-surface-container/80 backdrop-blur-md border border-outline-variant z-20">
            <div role="group" aria-label="Canvas zoom" className="inline-flex items-center gap-1">
              {(
                [
                  { id: 'fit', label: 'Fit' },
                  { id: '100', label: '100%' },
                  { id: '200', label: '200%' },
                ] as const
              ).map((z) => {
                const active = zoomMode === z.id
                return (
                  <button
                    key={z.id}
                    type="button"
                    aria-pressed={active}
                    onClick={() => setZoomMode(z.id)}
                    className={`px-3 py-1 rounded-full text-[12px] leading-[16px] font-medium tabular-nums transition-colors duration-150 ease-out focus-visible:outline focus-visible:outline-2 focus-visible:outline-electric-violet ${
                      active
                        ? 'bg-electric-violet-muted text-on-electric-violet-muted'
                        : 'text-on-surface-variant hover:text-on-surface'
                    }`}
                  >
                    {z.label}
                  </button>
                )
              })}
            </div>

            <div className="hidden sm:block w-px h-4 bg-outline-variant" aria-hidden="true" />

            <button
              type="button"
              disabled={exporting}
              onClick={handleReset}
              className="inline-flex items-center gap-1 px-3 py-1 rounded-full text-on-surface-variant hover:text-on-surface hover:bg-surface-container-highest disabled:opacity-50 disabled:cursor-not-allowed text-[12px] leading-[16px] font-medium transition-colors duration-150 ease-out focus-visible:outline focus-visible:outline-2 focus-visible:outline-electric-violet"
            >
              <span className="material-symbols-outlined text-[15px]" aria-hidden="true">
                restart_alt
              </span>
              <span>Reset</span>
            </button>

            <div className="hidden sm:block w-px h-4 bg-outline-variant" aria-hidden="true" />

            <div className="inline-flex items-center gap-1 px-3 py-1 rounded-full bg-surface-container-high border border-outline-variant">
              <span className="text-[12px] leading-[16px] font-medium text-on-surface tabular-nums">
                {sourceWidth} × {sourceHeight} → {outWidth} × {outHeight}
              </span>
            </div>
          </div>
        </main>

        {/* 3. Right Control Sidebar (3 of 10 cols) */}
        <aside className="lg:overflow-y-auto bg-surface-container border-t lg:border-t-0 lg:border-l border-outline-variant p-4 pb-24 sm:p-6 sm:pb-24 flex flex-col gap-5 sm:gap-6">
          {/* Compact Upload / Replace File card */}
          <article className="rounded-[16px] bg-surface-container-high border border-outline-variant p-3 flex flex-col gap-1.5">
            <div className="flex items-center justify-between gap-3">
              <div className="flex items-center gap-3 min-w-0">
                {mediaKind === 'video' ? (
                  <div className="w-12 h-10 rounded-[8px] border border-outline-variant bg-surface-container-highest flex items-center justify-center text-on-surface-variant shrink-0">
                    <span className="material-symbols-outlined text-[20px]" aria-hidden="true">
                      movie
                    </span>
                  </div>
                ) : (
                  <img
                    src={mediaUrl}
                    alt="Current media thumbnail"
                    className="w-12 h-10 rounded-[8px] object-cover border border-outline-variant shrink-0"
                  />
                )}
                <div className="min-w-0">
                  <h2 className="text-[13px] leading-[18px] font-medium text-on-surface truncate">
                    {fileName}
                  </h2>
                  <p className="text-[12px] leading-[16px] text-on-surface-variant tabular-nums">
                    {sourceWidth} × {sourceHeight}
                  </p>
                </div>
              </div>
              <label
                className={`inline-flex items-center gap-1 px-3 py-1 rounded-[8px] bg-surface-container-highest border border-outline-variant text-on-surface transition-colors duration-150 shrink-0 ${
                  exporting
                    ? 'opacity-50 cursor-not-allowed pointer-events-none'
                    : 'hover:border-outline cursor-pointer'
                }`}
              >
                <span className="text-[12px] leading-[16px] font-medium">Replace</span>
                <input
                  type="file"
                  accept="image/*,video/*"
                  disabled={exporting}
                  onChange={(e) => {
                    const file = e.target.files?.[0]
                    if (file) void loadMediaFile(file)
                    e.target.value = ''
                  }}
                  className="sr-only"
                />
              </label>
            </div>
            <p className="text-[11px] leading-[14px] text-on-surface-variant">
              or drop file here
            </p>
          </article>

          {/* Output Scale */}
          <section aria-labelledby="output-scale-heading" className="flex flex-col gap-3">
            <h2
              id="output-scale-heading"
              className="text-[12px] leading-[16px] font-medium text-on-surface-variant"
            >
              Output Scale
            </h2>

            <div
              role="group"
              aria-label="Output scale factor"
              className="grid grid-cols-4 gap-1 p-1 rounded-[16px] bg-surface-container-high border border-outline-variant"
            >
              {(
                [
                  { id: '1', label: '1×' },
                  { id: '2', label: '2×' },
                  { id: '4', label: '4×' },
                  { id: 'custom', label: 'Custom' },
                ] as const
              ).map((s) => {
                const active = scaleMode === s.id
                return (
                  <button
                    key={s.id}
                    type="button"
                    disabled={exporting}
                    aria-pressed={active}
                    onClick={() => setScaleMode(s.id)}
                    className={`py-2 rounded-[12px] text-[12px] leading-[16px] font-medium tabular-nums transition-colors duration-150 ease-out disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline focus-visible:outline-2 focus-visible:outline-electric-violet ${
                      active
                        ? 'bg-electric-violet-muted border border-electric-violet text-on-surface'
                        : 'text-on-surface-variant hover:text-on-surface'
                    }`}
                  >
                    {s.label}
                  </button>
                )
              })}
            </div>

            {scaleMode === 'custom' && (
              <div className="flex flex-col gap-2">
                <div className="grid grid-cols-2 gap-2">
                  <label className="flex flex-col gap-1">
                    <span className="text-[12px] leading-[14px] font-medium text-on-surface-variant">
                      Width
                    </span>
                    <input
                      type="number"
                      min={64}
                      max={maxOutputDim}
                      disabled={exporting}
                      value={customW}
                      onChange={(e) => setCustomW(Number(e.target.value))}
                      className={`w-full rounded-[12px] bg-surface-container-high border text-on-surface text-[13px] tabular-nums px-3 py-1.5 outline-none disabled:opacity-50 ${
                        customWInvalid
                          ? 'border-red-500 focus:border-red-400'
                          : 'border-outline-variant focus:border-electric-violet'
                      }`}
                    />
                  </label>
                  <label className="flex flex-col gap-1">
                    <span className="text-[12px] leading-[14px] font-medium text-on-surface-variant">
                      Height
                    </span>
                    <input
                      type="number"
                      min={64}
                      max={maxOutputDim}
                      disabled={exporting}
                      value={customH}
                      onChange={(e) => setCustomH(Number(e.target.value))}
                      className={`w-full rounded-[12px] bg-surface-container-high border text-on-surface text-[13px] tabular-nums px-3 py-1.5 outline-none disabled:opacity-50 ${
                        customHInvalid
                          ? 'border-red-500 focus:border-red-400'
                          : 'border-outline-variant focus:border-electric-violet'
                      }`}
                    />
                  </label>
                </div>
                {customDimsError && (
                  <p role="alert" className="text-[11px] leading-[15px] text-red-400">
                    {customDimsError}
                  </p>
                )}
              </div>
            )}
          </section>

          {/* Quality & Color Sliders */}
          <section aria-labelledby="quality-heading" className="flex flex-col gap-4">
            <h2
              id="quality-heading"
              className="text-[12px] leading-[16px] font-medium text-on-surface-variant"
            >
              Quality &amp; Color
            </h2>

            <SliderField
              label="AI Clarity / Detail"
              value={clarity}
              disabled={exporting}
              onChange={setClarity}
            />
            <SliderField
              label="Sharpness"
              value={sharpness}
              disabled={exporting}
              onChange={setSharpness}
            />
            <SliderField
              label="Deep Blacks / Contrast"
              value={contrast}
              disabled={exporting}
              onChange={setContrast}
            />
            <SliderField
              label="Color Vibrance"
              value={vibrance}
              disabled={exporting}
              onChange={setVibrance}
            />
          </section>

          {/* Video Options (faqat Video tabida) */}
          {mediaTab === 'video' && (
            <section
              aria-labelledby="video-options-heading"
              className="rounded-[16px] bg-surface-container-high border border-outline-variant p-4 flex flex-col gap-3"
            >
              <div className="flex items-center justify-between">
                <h2
                  id="video-options-heading"
                  className="text-[12px] leading-[16px] font-medium text-on-surface-variant"
                >
                  Video Options
                </h2>
                {videoDurationSec > 0 && (
                  <span className="text-[11px] text-on-surface-variant tabular-nums">
                    {videoDurationSec}s
                  </span>
                )}
              </div>

              <div className="flex flex-col gap-1.5">
                <div className="grid grid-cols-2 gap-2">
                  <label className="flex flex-col gap-1">
                    <span className="text-[11px] text-on-surface-variant">Trim Start (s)</span>
                    <input
                      type="number"
                      min={0}
                      step="0.1"
                      disabled={exporting}
                      value={trimStart}
                      onChange={(e) => setTrimStart(e.target.value)}
                      placeholder="0"
                      className={`w-full rounded-[10px] bg-surface-container border text-on-surface text-[12px] tabular-nums px-2.5 py-1.5 outline-none disabled:opacity-50 ${
                        trimError
                          ? 'border-red-500 focus:border-red-400'
                          : 'border-outline-variant focus:border-electric-violet'
                      }`}
                    />
                  </label>
                  <label className="flex flex-col gap-1">
                    <span className="text-[11px] text-on-surface-variant">Trim End (s)</span>
                    <input
                      type="number"
                      min={0}
                      step="0.1"
                      disabled={exporting}
                      value={trimEnd}
                      onChange={(e) => setTrimEnd(e.target.value)}
                      placeholder={videoDurationSec > 0 ? String(videoDurationSec) : 'End'}
                      className={`w-full rounded-[10px] bg-surface-container border text-on-surface text-[12px] tabular-nums px-2.5 py-1.5 outline-none disabled:opacity-50 ${
                        trimError
                          ? 'border-red-500 focus:border-red-400'
                          : 'border-outline-variant focus:border-electric-violet'
                      }`}
                    />
                  </label>
                </div>
                {trimError && (
                  <p role="alert" className="text-[11px] leading-[15px] text-red-400">
                    {trimError}
                  </p>
                )}
              </div>

              <label className="flex flex-col gap-1">
                <span className="text-[11px] text-on-surface-variant">
                  Target Size (MB, optional)
                </span>
                <input
                  type="number"
                  min={1}
                  step="1"
                  disabled={exporting}
                  value={targetSizeMB}
                  onChange={(e) => setTargetSizeMB(e.target.value)}
                  placeholder="Auto quality"
                  className={`w-full rounded-[10px] bg-surface-container border text-on-surface text-[12px] tabular-nums px-2.5 py-1.5 outline-none disabled:opacity-50 ${
                    targetSizeError
                      ? 'border-red-500 focus:border-red-400'
                      : 'border-outline-variant focus:border-electric-violet'
                  }`}
                />
                {targetSizeError && (
                  <p role="alert" className="text-[11px] leading-[15px] text-red-400">
                    {targetSizeError}
                  </p>
                )}
              </label>

              <label className="flex items-center justify-between gap-3 pt-0.5 cursor-pointer">
                <span className="text-[12px] font-medium text-on-surface">Mute Audio</span>
                <button
                  type="button"
                  disabled={exporting}
                  role="switch"
                  aria-checked={muteAudio}
                  onClick={() => setMuteAudio((v) => !v)}
                  className={`relative h-5 w-9 rounded-full transition-colors duration-150 disabled:opacity-50 disabled:cursor-not-allowed ${
                    muteAudio ? 'bg-electric-violet' : 'bg-surface-container-highest border border-outline-variant'
                  }`}
                >
                  <span
                    className={`absolute top-0.5 left-0.5 h-4 w-4 rounded-full bg-white transition-transform duration-150 ${
                      muteAudio ? 'translate-x-4' : 'translate-x-0'
                    }`}
                  />
                </button>
              </label>

              {videoProgress && (
                <div className="space-y-2 rounded-[12px] bg-surface-container border border-outline-variant p-2.5">
                  <div className="flex items-center justify-between text-[11px] text-on-surface-variant tabular-nums">
                    <span>
                      {videoProgress.backend.toUpperCase()} • {videoProgress.status}
                    </span>
                    <span>
                      {videoProgress.percent}%
                      {videoProgress.etaSeconds !== null && videoProgress.etaSeconds > 0
                        ? ` • ~${videoProgress.etaSeconds}s`
                        : ''}
                    </span>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-surface-container-highest">
                    <div
                      className="h-full bg-electric-violet transition-all duration-150"
                      style={{ width: `${videoProgress.percent}%` }}
                    />
                  </div>
                  <button
                    type="button"
                    onClick={handleCancelExport}
                    className="w-full rounded-[8px] border border-outline-variant bg-surface-container-high py-1 text-[12px] font-medium text-on-surface hover:border-outline"
                  >
                    Cancel
                  </button>
                </div>
              )}
            </section>
          )}

          {/* AI Enhance mode selector */}
          <div className="mt-auto pt-4">
            <section
              aria-labelledby="ai-enhance-heading"
              className="rounded-[16px] bg-surface-container-high border border-outline-variant p-4 flex flex-col gap-3"
            >
              <div className="flex items-start gap-3">
                <div className="w-8 h-8 rounded-[8px] bg-electric-violet-muted text-on-electric-violet-muted flex items-center justify-center shrink-0">
                  <span className="material-symbols-outlined text-[18px]" aria-hidden="true">
                    auto_awesome
                  </span>
                </div>
                <div className="flex flex-col gap-1 min-w-0">
                  <h2
                    id="ai-enhance-heading"
                    className="text-[13px] leading-[18px] font-medium text-on-surface"
                  >
                    AI Enhance
                  </h2>
                  <p className="text-[12px] leading-[16px] text-on-surface-variant text-balance">
                    Best detail recovery for low-res photos &amp; videos
                  </p>
                </div>
              </div>

              <div
                role="group"
                aria-label="AI Enhance mode"
                className={`grid ${webGpuAvailable ? 'grid-cols-3' : 'grid-cols-2'} gap-1 p-1 rounded-[12px] bg-surface-container border border-outline-variant`}
              >
                {(webGpuAvailable
                  ? ([
                      { id: 'off', label: 'Off' },
                      { id: 'fast', label: 'Fast' },
                      { id: 'ultra', label: 'Ultra AI' },
                    ] as const)
                  : ([
                      { id: 'off', label: 'Off' },
                      { id: 'fast', label: 'Fast' },
                    ] as const)
                ).map((mode) => {
                  const active = aiMode === mode.id
                  return (
                    <button
                      key={mode.id}
                      type="button"
                      disabled={exporting}
                      aria-pressed={active}
                      onClick={() => handleAiModeSelect(mode.id)}
                      className={`py-1 rounded-[8px] text-[12px] leading-[16px] font-medium transition-colors duration-150 ease-out disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline focus-visible:outline-2 focus-visible:outline-electric-violet ${
                        active
                          ? 'bg-electric-violet-muted border border-electric-violet text-on-surface'
                          : 'text-on-surface-variant hover:text-on-surface'
                      }`}
                    >
                      {mode.label}
                    </button>
                  )
                })}
              </div>

              {!webGpuAvailable && (
                <div className="rounded-[12px] border border-outline-variant bg-surface-container p-2.5 text-[11px] leading-[16px] text-on-surface-variant">
                  WebGPU is not supported on this device — Ultra AI is unavailable. Fast mode will be used.
                </div>
              )}

              {webGpuAvailable && modelLoading && modelDownloadProgress && (
                <div className="space-y-1.5 rounded-[12px] bg-surface-container border border-outline-variant p-2.5">
                  <div className="flex items-center justify-between text-[11px] text-on-surface-variant tabular-nums">
                    <span>Downloading AI model...</span>
                    <span>
                      {modelDownloadProgress.percent > 0
                        ? `${modelDownloadProgress.percent}%`
                        : `${(modelDownloadProgress.loadedBytes / (1024 * 1024)).toFixed(1)} MB`}
                    </span>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-surface-container-highest">
                    <div
                      className="h-full bg-electric-violet transition-all duration-150"
                      style={{
                        width: `${modelDownloadProgress.percent > 0 ? modelDownloadProgress.percent : 25}%`,
                      }}
                    />
                  </div>
                </div>
              )}

              {webGpuAvailable && modelError && !modelLoading && (
                <div className="flex items-center justify-between gap-2 rounded-[12px] border border-outline-variant bg-surface-container p-2.5 text-[11px] text-on-surface-variant">
                  <span className="truncate">Model error: {modelError}</span>
                  <button
                    type="button"
                    onClick={() => void ensureDefaultModelLoaded()}
                    className="shrink-0 text-on-electric-violet-muted hover:underline"
                  >
                    Retry
                  </button>
                </div>
              )}

              {onnxProgress && (
                <div className="space-y-2 rounded-[12px] bg-surface-container border border-outline-variant p-2.5">
                  <div className="flex items-center justify-between text-[11px] text-on-surface-variant tabular-nums">
                    <span>
                      Tile {onnxProgress.completedTiles}/{onnxProgress.totalTiles} •{' '}
                      {onnxProgress.ep.toUpperCase()}
                    </span>
                    <span>
                      {onnxProgress.percent}%
                      {onnxProgress.etaSeconds !== null && onnxProgress.etaSeconds > 0
                        ? ` • ~${onnxProgress.etaSeconds}s`
                        : ''}
                    </span>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-surface-container-highest">
                    <div
                      className="h-full bg-electric-violet transition-all duration-150"
                      style={{ width: `${onnxProgress.percent}%` }}
                    />
                  </div>
                  <button
                    type="button"
                    onClick={handleCancelExport}
                    className="w-full rounded-[8px] border border-outline-variant bg-surface-container-high py-1 text-[12px] font-medium text-on-surface hover:border-outline"
                  >
                    Cancel
                  </button>
                </div>
              )}

              {webGpuAvailable && aiMode === 'ultra' && !onnxProgress && !modelLoading && !modelError && (
                <div className="flex items-center justify-between gap-2 text-[11px] text-on-surface-variant">
                  <span className="truncate">
                    {modelInfo
                      ? `AI model ready (${(modelInfo.sizeBytes / (1024 * 1024)).toFixed(1)} MB cached)`
                      : 'Auto-downloads AI model once'}
                  </span>
                </div>
              )}
            </section>
          </div>
        </aside>
      </div>
    </div>
  )
}

function SliderField({
  label,
  value,
  disabled,
  onChange,
}: {
  label: string
  value: number
  disabled?: boolean
  onChange: (next: number) => void
}) {
  return (
    <label className={`w-full flex flex-col gap-2 ${disabled ? 'opacity-50' : ''}`}>
      <div className="flex items-center justify-between">
        <span className="text-[13px] leading-[18px] font-medium text-on-surface">
          {label}
        </span>
        <span className="text-[12px] leading-[16px] font-medium text-on-surface-variant tabular-nums">
          {value}%
        </span>
      </div>
      <input
        type="range"
        min={0}
        max={100}
        step={1}
        disabled={disabled}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="studio-slider w-full cursor-pointer disabled:cursor-not-allowed"
        style={sliderTrackStyle(value)}
      />
    </label>
  )
}

