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
  loadModelWithCache,
  saveFileModelToCache,
  shouldUseOnnxUpscale,
  upscaleBitmapWithOnnx,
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

const DEFAULT_SAMPLE_IMAGE =
  'https://lh3.googleusercontent.com/aida/ALJJyrCnL4H1-yTBZPSNjneT_Mqp4SN_r0pESV_147vrMoUi21AY07dO4riLTUz6NKMkmn9Q3fjqmHJvHSF3hT8qdGTtjhnMrauVqduxfxXjgle97cQO4h6O9J_SnyD0yV1i83CBpWcoKJ-Q2nM5GXnlJLoyGnTEZZ_aNUW2BlLaSQ3JKTuqzXQC41Awj39qu7LgEt3bsYwfOXFLYtqhh_U2v7DgcuFXO6NDTAHbz0SwdQ4lUXFvUMH8pzMAlcYaYNGMBdvgLTg'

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
  const [sourceWidth, setSourceWidth] = useState<number>(1920)
  const [sourceHeight, setSourceHeight] = useState<number>(1080)
  const [hasCustomFile, setHasCustomFile] = useState(false)
  const [isDragOver, setIsDragOver] = useState(false)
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
  const [customW, setCustomW] = useState<number>(3840)
  const [customH, setCustomH] = useState<number>(2160)

  // Sliders
  const [clarity, setClarity] = useState<number>(DEFAULT_SLIDERS.clarity)
  const [sharpness, setSharpness] = useState<number>(DEFAULT_SLIDERS.sharpness)
  const [contrast, setContrast] = useState<number>(DEFAULT_SLIDERS.contrast)
  const [vibrance, setVibrance] = useState<number>(DEFAULT_SLIDERS.vibrance)

  // AI mode & ONNX Ultra AI holati
  const [aiMode, setAiMode] = useState<AiMode>('ultra')
  const [modelInfo, setModelInfo] = useState<StoredModelInfo | null>(null)
  const onnxModelBytesRef = useRef<Uint8Array | null>(null)
  const [showModelModal, setShowModelModal] = useState(false)
  const [modelUrlInput, setModelUrlInput] = useState('')
  const [modelLoading, setModelLoading] = useState(false)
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

  // Engine init + default sample bitmap
  useEffect(() => {
    const engine = new ImageEnhanceEngine()
    engineRef.current = engine
    let cancelled = false

    void (async () => {
      const chosenBackend = await engine.init()
      if (cancelled) return
      setBackend(chosenBackend)

      if (afterCanvasRef.current) {
        engine.attachPreviewCanvas(afterCanvasRef.current)
      }

      // Default sample rasmni CORS bilan yuklash; bo'lmasa procedural alpine fallback
      let sampleBitmap: ImageBitmap
      try {
        const res = await fetch(DEFAULT_SAMPLE_IMAGE, { mode: 'cors' })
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

  // Chiqish o'lchami
  const outWidth =
    scaleMode === 'custom'
      ? Math.max(64, Number(customW) || sourceWidth)
      : sourceWidth * Number(scaleMode)
  const outHeight =
    scaleMode === 'custom'
      ? Math.max(64, Number(customH) || sourceHeight)
      : sourceHeight * Number(scaleMode)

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
      if (!isVideo && !isImage) return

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
    draggingSplitRef.current = true
    e.currentTarget.setPointerCapture(e.pointerId)
    updateSplitFromClientX(e.clientX)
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

  // Reset
  const handleReset = () => {
    setClarity(DEFAULT_SLIDERS.clarity)
    setSharpness(DEFAULT_SLIDERS.sharpness)
    setContrast(DEFAULT_SLIDERS.contrast)
    setVibrance(DEFAULT_SLIDERS.vibrance)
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
    setExportStatus('Tayyorlanmoqda...')
    try {
      const result = await engine.exportImage(
        outWidth,
        outHeight,
        paramsRef.current,
        imgFormat,
        setExportStatus,
      )
      downloadBlob(result.blob, result.width, result.height, imgFormat)
      setExportStatus(`Saqlandi (${result.width}×${result.height})`)
      window.setTimeout(() => setExportStatus(null), 2600)
    } catch (err) {
      setExportStatus(err instanceof Error ? err.message : 'Export xatosi')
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
    setExportStatus('AI 4× upscale boshlanmoqda...')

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
      setExportStatus(`Saqlandi • AI ${upscaled.ep.toUpperCase()} (${result.width}×${result.height})`)
      window.setTimeout(() => setExportStatus(null), 3200)
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        setExportStatus('Bekor qilindi')
      } else {
        setExportStatus(err instanceof Error ? err.message : 'AI Export xatosi')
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
      setExportStatus('Avval video fayl yuklang')
      window.setTimeout(() => setExportStatus(null), 2600)
      return
    }

    const controller = new AbortController()
    abortControllerRef.current = controller
    setExporting(true)
    setVideoProgress({
      percent: 0,
      etaSeconds: null,
      status: 'Tayyorlanmoqda...',
      backend: 'webgpu',
    })
    setExportStatus('Video tayyorlanmoqda...')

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

      setExportStatus(`Saqlandi (${result.width}×${result.height})`)
      window.setTimeout(() => setExportStatus(null), 3200)
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        setExportStatus('Bekor qilindi')
      } else {
        setExportStatus(err instanceof Error ? err.message : 'Video export xatosi')
      }
      window.setTimeout(() => setExportStatus(null), 3600)
    } finally {
      abortControllerRef.current = null
      setVideoProgress(null)
      setExporting(false)
    }
  }

  // Real Photo & Video Export — A8 qoidasi bilan
  const handleExport = async () => {
    if (exporting) return
    if (mediaTab === 'video' || mediaKind === 'video') {
      await runVideoExport()
      return
    }
    const imgFormat: ImageExportFormat =
      format === 'JPG' || format === 'WebP' ? format : 'PNG'

    const useAi =
      aiMode === 'ultra' && shouldUseOnnxUpscale(sourceWidth, sourceHeight, outWidth, outHeight)

    if (useAi) {
      if (!onnxModelBytesRef.current) {
        setModelError(null)
        setShowModelModal(true)
        return
      }
      await runUltraAiExport(onnxModelBytesRef.current, imgFormat)
      return
    }

    await runDirectGpuExport(imgFormat)
  }

  const handleCancelExport = () => {
    abortControllerRef.current?.abort()
  }

  const handleModelFileSelect = async (file: File) => {
    setModelError(null)
    setModelLoading(true)
    try {
      const { bytes, info } = await saveFileModelToCache(file)
      onnxModelBytesRef.current = bytes
      setModelInfo(info)
      setShowModelModal(false)
    } catch (err) {
      setModelError(err instanceof Error ? err.message : String(err))
    } finally {
      setModelLoading(false)
    }
  }

  const handleModelUrlLoad = async () => {
    setModelError(null)
    setModelLoading(true)
    try {
      const { bytes, info } = await loadModelWithCache(modelUrlInput, setExportStatus)
      onnxModelBytesRef.current = bytes
      setModelInfo(info)
      setExportStatus(null)
      setShowModelModal(false)
    } catch (err) {
      setModelError(err instanceof Error ? err.message : String(err))
    } finally {
      setModelLoading(false)
    }
  }

  const zoomClass =
    zoomMode === '100' ? 'scale-110' : zoomMode === '200' ? 'scale-125' : 'scale-100'

  const formatOptions = mediaTab === 'video' ? VIDEO_FORMATS : PHOTO_FORMATS

  return (
    <div className="min-h-screen lg:h-screen lg:overflow-hidden overflow-x-hidden flex flex-col bg-surface text-on-surface font-body">
      {/* 1. Minimal Top Bar */}
      <header className="h-14 shrink-0 bg-surface-container border-b border-outline-variant px-6 flex items-center justify-between gap-4 z-20">
        {/* Left: Minimal sparkle icon + "Media Studio" logo */}
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-[8px] bg-surface-container-high border border-outline-variant flex items-center justify-center text-electric-violet">
            <span className="material-symbols-outlined text-[18px]" aria-hidden="true">
              auto_awesome
            </span>
          </div>
          <span className="font-headline text-[16px] leading-[22px] tracking-[-0.2px] font-semibold text-on-surface">
            Media Studio
          </span>
        </div>

        {/* Center: Clean segmented toggle ("Photo" / "Video") */}
        <nav
          aria-label="Media type"
          className="inline-flex items-center p-1 rounded-full bg-surface-container-high border border-outline-variant gap-1"
        >
          <button
            type="button"
            aria-pressed={mediaTab === 'photo'}
            onClick={() => handleTabChange('photo')}
            className={`px-4 py-1 rounded-full text-[12px] leading-[16px] font-medium transition-colors duration-150 ease-out focus-visible:outline focus-visible:outline-2 focus-visible:outline-electric-violet ${
              mediaTab === 'photo'
                ? 'bg-surface-container-highest text-on-surface'
                : 'text-on-surface-variant hover:text-on-surface'
            }`}
          >
            Photo
          </button>
          <button
            type="button"
            aria-pressed={mediaTab === 'video'}
            onClick={() => handleTabChange('video')}
            className={`px-4 py-1 rounded-full text-[12px] leading-[16px] font-medium transition-colors duration-150 ease-out focus-visible:outline focus-visible:outline-2 focus-visible:outline-electric-violet ${
              mediaTab === 'video'
                ? 'bg-surface-container-highest text-on-surface'
                : 'text-on-surface-variant hover:text-on-surface'
            }`}
          >
            Video
          </button>
        </nav>

        {/* Right: Format dropdown pill + white "Export" primary button */}
        <div className="flex items-center gap-2">
          {exportStatus && (
            <span className="text-[12px] leading-[14px] font-medium text-success tabular-nums">
              {exportStatus}
            </span>
          )}

          <div className="relative">
            <select
              aria-label="Export format"
              value={format}
              onChange={(e) => setFormat(e.target.value)}
              className="appearance-none rounded-[12px] bg-surface-container-high border border-outline-variant hover:border-outline text-on-surface text-[12px] leading-[16px] font-medium pl-3 pr-7 py-2 cursor-pointer focus-visible:outline focus-visible:outline-2 focus-visible:outline-electric-violet"
            >
              {formatOptions.map((opt) => (
                <option key={opt} value={opt}>
                  {opt}
                </option>
              ))}
            </select>
            <span
              className="material-symbols-outlined text-[15px] text-on-surface-variant pointer-events-none absolute right-2 top-1/2 -translate-y-1/2"
              aria-hidden="true"
            >
              expand_more
            </span>
          </div>

          <button
            type="button"
            disabled={exporting}
            onClick={() => void handleExport()}
            className="inline-flex items-center justify-center gap-1 px-4 py-2 rounded-[12px] bg-primary text-on-primary text-[13px] leading-[18px] font-medium hover:opacity-90 active:scale-[0.98] disabled:opacity-60 disabled:cursor-not-allowed transition-opacity duration-150 ease-out focus-visible:outline focus-visible:outline-2 focus-visible:outline-electric-violet"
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

          {/* Adaptive Preview Stage (max-h-[72vh] so vertical media fits) */}
          <div className="w-full flex items-center justify-center overflow-hidden">
            <div
              ref={stageRef}
              style={{
                aspectRatio: `${sourceWidth} / ${sourceHeight}`,
                width: `min(100%, calc(min(68vh, 640px) * ${sourceWidth / sourceHeight}))`,
                height: 'auto',
              }}
              className={`relative rounded-[16px] overflow-hidden border border-outline-variant bg-surface-container-low select-none transition-transform duration-200 ${zoomClass}`}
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
                  ref={afterCanvasRef}
                  aria-label="Enhanced WebGPU preview"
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

              {/* Subtle Before & After Badges */}
              <span className="absolute top-4 left-4 z-10 px-2 py-1 rounded-full bg-surface/75 backdrop-blur-md border border-outline-variant text-[12px] leading-[14px] font-medium text-on-surface pointer-events-none">
                Before
              </span>
              <span className="absolute top-4 right-4 z-10 px-2 py-1 rounded-full bg-surface/75 backdrop-blur-md border border-outline-variant text-[12px] leading-[14px] font-medium text-on-surface pointer-events-none">
                After {mediaKind === 'image' ? (backend === 'webgpu' ? '• GPU' : '• 2D') : ''}
              </span>

              {/* Interactive Vertical Split Slider Handle */}
              <div
                role="slider"
                tabIndex={0}
                aria-label="Before and after comparison split"
                aria-valuemin={5}
                aria-valuemax={95}
                aria-valuenow={Math.round(splitPct)}
                onPointerDown={handleDividerPointerDown}
                onKeyDown={handleDividerKeyDown}
                style={{ left: `${splitPct}%` }}
                className="absolute inset-y-0 z-20 w-8 -ml-4 flex items-center justify-center cursor-ew-resize group focus-visible:outline-none"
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

          {/* Floating Glassmorphic Bottom Pill Bar */}
          <div className="mt-6 inline-flex flex-wrap items-center justify-center gap-2 px-3 py-1 rounded-full bg-surface-container/80 backdrop-blur-md border border-outline-variant z-20">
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

            <div className="w-px h-4 bg-outline-variant" aria-hidden="true" />

            <button
              type="button"
              onClick={handleReset}
              className="inline-flex items-center gap-1 px-3 py-1 rounded-full text-on-surface-variant hover:text-on-surface hover:bg-surface-container-highest text-[12px] leading-[16px] font-medium transition-colors duration-150 ease-out focus-visible:outline focus-visible:outline-2 focus-visible:outline-electric-violet"
            >
              <span className="material-symbols-outlined text-[15px]" aria-hidden="true">
                restart_alt
              </span>
              <span>Reset</span>
            </button>

            <div className="w-px h-4 bg-outline-variant" aria-hidden="true" />

            <div className="inline-flex items-center gap-1 px-3 py-1 rounded-full bg-surface-container-high border border-outline-variant">
              <span className="text-[12px] leading-[16px] font-medium text-on-surface tabular-nums">
                {sourceWidth} × {sourceHeight} → {outWidth} × {outHeight}
              </span>
            </div>
          </div>
        </main>

        {/* 3. Right Control Sidebar (3 of 10 cols) */}
        <aside className="lg:overflow-y-auto bg-surface-container border-t lg:border-t-0 lg:border-l border-outline-variant p-6 flex flex-col gap-6">
          {/* Compact Upload / Replace File card */}
          <article className="rounded-[16px] bg-surface-container-high border border-outline-variant p-3 flex items-center justify-between gap-3">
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
            <label className="inline-flex items-center gap-1 px-3 py-1 rounded-[8px] bg-surface-container-highest border border-outline-variant text-on-surface hover:border-outline cursor-pointer transition-colors duration-150 shrink-0">
              <span className="text-[12px] leading-[16px] font-medium">Replace</span>
              <input
                type="file"
                accept="image/*,video/*"
                onChange={(e) => {
                  const file = e.target.files?.[0]
                  if (file) void loadMediaFile(file)
                }}
                className="sr-only"
              />
            </label>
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
                    aria-pressed={active}
                    onClick={() => setScaleMode(s.id)}
                    className={`py-2 rounded-[12px] text-[12px] leading-[16px] font-medium tabular-nums transition-colors duration-150 ease-out focus-visible:outline focus-visible:outline-2 focus-visible:outline-electric-violet ${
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
              <div className="grid grid-cols-2 gap-2">
                <label className="flex flex-col gap-1">
                  <span className="text-[12px] leading-[14px] font-medium text-on-surface-variant">
                    Width
                  </span>
                  <input
                    type="number"
                    min={64}
                    max={16384}
                    value={customW}
                    onChange={(e) => setCustomW(Number(e.target.value))}
                    className="w-full rounded-[12px] bg-surface-container-high border border-outline-variant text-on-surface text-[13px] tabular-nums px-3 py-1.5 outline-none focus:border-electric-violet"
                  />
                </label>
                <label className="flex flex-col gap-1">
                  <span className="text-[12px] leading-[14px] font-medium text-on-surface-variant">
                    Height
                  </span>
                  <input
                    type="number"
                    min={64}
                    max={16384}
                    value={customH}
                    onChange={(e) => setCustomH(Number(e.target.value))}
                    className="w-full rounded-[12px] bg-surface-container-high border border-outline-variant text-on-surface text-[13px] tabular-nums px-3 py-1.5 outline-none focus:border-electric-violet"
                  />
                </label>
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
              onChange={setClarity}
            />
            <SliderField
              label="Sharpness"
              value={sharpness}
              onChange={setSharpness}
            />
            <SliderField
              label="Deep Blacks / Contrast"
              value={contrast}
              onChange={setContrast}
            />
            <SliderField
              label="Color Vibrance"
              value={vibrance}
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

              <div className="grid grid-cols-2 gap-2">
                <label className="flex flex-col gap-1">
                  <span className="text-[11px] text-on-surface-variant">Trim Start (s)</span>
                  <input
                    type="number"
                    min={0}
                    step="0.1"
                    value={trimStart}
                    onChange={(e) => setTrimStart(e.target.value)}
                    placeholder="0"
                    className="w-full rounded-[10px] bg-surface-container border border-outline-variant text-on-surface text-[12px] tabular-nums px-2.5 py-1.5 outline-none focus:border-electric-violet"
                  />
                </label>
                <label className="flex flex-col gap-1">
                  <span className="text-[11px] text-on-surface-variant">Trim End (s)</span>
                  <input
                    type="number"
                    min={0}
                    step="0.1"
                    value={trimEnd}
                    onChange={(e) => setTrimEnd(e.target.value)}
                    placeholder={videoDurationSec > 0 ? String(videoDurationSec) : 'End'}
                    className="w-full rounded-[10px] bg-surface-container border border-outline-variant text-on-surface text-[12px] tabular-nums px-2.5 py-1.5 outline-none focus:border-electric-violet"
                  />
                </label>
              </div>

              <label className="flex flex-col gap-1">
                <span className="text-[11px] text-on-surface-variant">
                  Target Size (MB, ixtiyoriy)
                </span>
                <input
                  type="number"
                  min={1}
                  step="1"
                  value={targetSizeMB}
                  onChange={(e) => setTargetSizeMB(e.target.value)}
                  placeholder="Auto quality"
                  className="w-full rounded-[10px] bg-surface-container border border-outline-variant text-on-surface text-[12px] tabular-nums px-2.5 py-1.5 outline-none focus:border-electric-violet"
                />
              </label>

              <label className="flex items-center justify-between gap-3 pt-0.5 cursor-pointer">
                <span className="text-[12px] font-medium text-on-surface">Mute Audio</span>
                <button
                  type="button"
                  role="switch"
                  aria-checked={muteAudio}
                  onClick={() => setMuteAudio((v) => !v)}
                  className={`relative h-5 w-9 rounded-full transition-colors duration-150 ${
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
                className="grid grid-cols-3 gap-1 p-1 rounded-[12px] bg-surface-container border border-outline-variant"
              >
                {(
                  [
                    { id: 'off', label: 'Off' },
                    { id: 'fast', label: 'Fast' },
                    { id: 'ultra', label: 'Ultra AI' },
                  ] as const
                ).map((mode) => {
                  const active = aiMode === mode.id
                  return (
                    <button
                      key={mode.id}
                      type="button"
                      aria-pressed={active}
                      onClick={() => setAiMode(mode.id)}
                      className={`py-1 rounded-[8px] text-[12px] leading-[16px] font-medium transition-colors duration-150 ease-out focus-visible:outline focus-visible:outline-2 focus-visible:outline-electric-violet ${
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

              {aiMode === 'ultra' && !onnxProgress && (
                <div className="flex items-center justify-between gap-2 text-[11px] text-on-surface-variant">
                  <span className="truncate">
                    {modelInfo
                      ? `Model: ${modelInfo.name} (${(modelInfo.sizeBytes / (1024 * 1024)).toFixed(1)} MB)`
                      : 'ONNX model tanlanmagan'}
                  </span>
                  <button
                    type="button"
                    onClick={() => {
                      setModelError(null)
                      setShowModelModal(true)
                    }}
                    className="shrink-0 text-on-electric-violet-muted hover:underline"
                  >
                    {modelInfo ? 'Change' : 'Select'}
                  </button>
                </div>
              )}
            </section>
          </div>
        </aside>
      </div>

      {/* ONNX Model Modal (Ultra AI uchun) */}
      {showModelModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm p-4">
          <div className="w-full max-w-md rounded-[16px] border border-outline-variant bg-surface-container p-5 space-y-4 shadow-2xl">
            <div className="flex items-start justify-between gap-3">
              <div>
                <h2 className="text-[15px] font-semibold text-on-surface">
                  Ultra AI ONNX Model
                </h2>
                <p className="mt-1 text-[12px] text-on-surface-variant">
                  4× tile upscale uchun `.onnx` fayl yuklang yoki URL kiriting. Model brauzer Cache API da saqlanadi.
                </p>
              </div>
              <button
                type="button"
                onClick={() => setShowModelModal(false)}
                className="text-on-surface-variant hover:text-on-surface"
                aria-label="Close"
              >
                <span className="material-symbols-outlined text-[20px]">close</span>
              </button>
            </div>

            <div className="space-y-3">
              <label className="block space-y-1.5">
                <span className="text-[12px] font-medium text-on-surface-variant">
                  Lokal .onnx fayl
                </span>
                <input
                  type="file"
                  accept=".onnx"
                  disabled={modelLoading}
                  onChange={(e) => {
                    const f = e.target.files?.[0]
                    if (f) void handleModelFileSelect(f)
                  }}
                  className="block w-full rounded-[12px] border border-outline-variant bg-surface-container-high px-3 py-2 text-[12px] text-on-surface file:mr-3 file:rounded-[8px] file:border-0 file:bg-surface-container-highest file:px-2.5 file:py-1 file:text-[12px] file:font-medium file:text-on-surface"
                />
              </label>

              <div className="space-y-1.5">
                <span className="text-[12px] font-medium text-on-surface-variant">
                  Yoki model URL
                </span>
                <div className="flex gap-2">
                  <input
                    type="url"
                    value={modelUrlInput}
                    onChange={(e) => setModelUrlInput(e.target.value)}
                    placeholder="https://.../realesr-animevideov3.onnx"
                    className="flex-1 rounded-[12px] border border-outline-variant bg-surface-container-high px-3 py-1.5 font-mono text-[12px] text-on-surface outline-none focus:border-electric-violet"
                  />
                  <button
                    type="button"
                    disabled={modelLoading || !modelUrlInput.trim()}
                    onClick={() => void handleModelUrlLoad()}
                    className="rounded-[12px] bg-electric-violet px-3.5 py-1.5 text-[12px] font-medium text-white disabled:opacity-50"
                  >
                    {modelLoading ? '...' : 'Load'}
                  </button>
                </div>
              </div>
            </div>

            {modelError && (
              <div className="rounded-[10px] border border-red-900/60 bg-red-950/40 px-3 py-2 text-[12px] text-red-300">
                {modelError}
              </div>
            )}

            <div className="flex items-center justify-end gap-2 pt-1">
              <button
                type="button"
                onClick={() => setShowModelModal(false)}
                className="rounded-[10px] border border-outline-variant px-3 py-1.5 text-[12px] font-medium text-on-surface-variant hover:text-on-surface"
              >
                Bekor qilish
              </button>
              <button
                type="button"
                onClick={() => {
                  setShowModelModal(false)
                  setAiMode('fast')
                  const imgFormat: ImageExportFormat =
                    format === 'JPG' || format === 'WebP' ? format : 'PNG'
                  void runDirectGpuExport(imgFormat)
                }}
                className="rounded-[10px] bg-primary px-3.5 py-1.5 text-[12px] font-medium text-on-primary hover:opacity-90"
              >
                Fast GPU’da davom etish
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

function SliderField({
  label,
  value,
  onChange,
}: {
  label: string
  value: number
  onChange: (next: number) => void
}) {
  return (
    <label className="w-full flex flex-col gap-2">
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
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="studio-slider w-full cursor-pointer"
        style={sliderTrackStyle(value)}
      />
    </label>
  )
}

