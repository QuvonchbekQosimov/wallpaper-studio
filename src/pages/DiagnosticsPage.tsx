import { useCallback, useEffect, useMemo, useState } from 'react'
import { runCapabilityMap, type CapabilityMapReport } from '../lib/diagnostics.ts'
import {
  DEFAULT_ONNX_MODELS,
  loadModelBytesFromFile,
  loadModelBytesFromUrl,
  runOnnxBenchmark,
  type OnnxBenchReport,
} from '../lib/onnxBench.ts'
import { runVideoBenchmark, type VideoBenchReport } from '../lib/videoBench.ts'
import { runGammaTest, type GammaTestReport } from '../lib/gammaTest.ts'

export default function DiagnosticsPage() {
  const [report, setReport] = useState<CapabilityMapReport | null>(null)
  const [loading, setLoading] = useState(true)
  const [copied, setCopied] = useState(false)

  // ONNX benchmark (2-4-testlar) holati
  const [modelSource, setModelSource] = useState<'url' | 'file'>('url')
  const [selectedPresetId, setSelectedPresetId] = useState<string>(DEFAULT_ONNX_MODELS[0].id)
  const [modelUrls, setModelUrls] = useState<Record<string, string>>(() => ({
    'realesr-animevideov3': DEFAULT_ONNX_MODELS[0].defaultUrl,
    'realesr-general-x4v3': DEFAULT_ONNX_MODELS[1].defaultUrl,
  }))
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [onnxReport, setOnnxReport] = useState<OnnxBenchReport | null>(null)
  const [onnxRunning, setOnnxRunning] = useState(false)
  const [onnxProgress, setOnnxProgress] = useState('')
  const [onnxError, setOnnxError] = useState<string | null>(null)

  // Video benchmark (Mediabunny + WebCodecs) holati
  const [videoFile, setVideoFile] = useState<File | null>(null)
  const [videoReport, setVideoReport] = useState<VideoBenchReport | null>(null)
  const [videoRunning, setVideoRunning] = useState(false)
  const [videoProgress, setVideoProgress] = useState('')
  const [videoError, setVideoError] = useState<string | null>(null)

  // Gamma test (A6) holati
  const [gammaReport, setGammaReport] = useState<GammaTestReport | null>(null)
  const [gammaRunning, setGammaRunning] = useState(false)
  const [gammaError, setGammaError] = useState<string | null>(null)

  const runTest = useCallback(async () => {
    setLoading(true)
    setCopied(false)
    try {
      const result = await runCapabilityMap()
      setReport(result)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void runTest()
  }, [runTest])

  const handleRunOnnx = async () => {
    setOnnxError(null)
    setOnnxRunning(true)
    setCopied(false)
    try {
      let modelBytes: Uint8Array
      let modelName: string

      if (modelSource === 'file') {
        if (!selectedFile) {
          throw new Error('Avval .onnx faylni tanlang')
        }
        setOnnxProgress(`${selectedFile.name} o‘qilmoqda...`)
        modelBytes = await loadModelBytesFromFile(selectedFile)
        modelName = selectedFile.name
      } else {
        const url = modelUrls[selectedPresetId] ?? ''
        setOnnxProgress('Model URL’dan yuklanmoqda...')
        modelBytes = await loadModelBytesFromUrl(url)
        modelName = selectedPresetId
      }

      const benchResult = await runOnnxBenchmark({
        modelSource,
        modelName,
        modelBytes,
        onProgress: setOnnxProgress,
      })
      setOnnxReport(benchResult)
      setOnnxProgress('')
    } catch (err) {
      setOnnxError(err instanceof Error ? err.message : String(err))
      setOnnxProgress('')
    } finally {
      setOnnxRunning(false)
    }
  }

  const handleRunVideoBench = async () => {
    setVideoError(null)
    if (!videoFile) {
      setVideoError('Avval MP4 video faylni tanlang')
      return
    }
    setVideoRunning(true)
    setCopied(false)
    try {
      const result = await runVideoBenchmark(videoFile, setVideoProgress)
      setVideoReport(result)
      setVideoProgress('')
    } catch (err) {
      setVideoError(err instanceof Error ? err.message : String(err))
      setVideoProgress('')
    } finally {
      setVideoRunning(false)
    }
  }

  const handleRunGammaTest = async () => {
    setGammaError(null)
    setGammaRunning(true)
    setCopied(false)
    try {
      const result = await runGammaTest()
      setGammaReport(result)
      if (!result.ok && result.error) {
        setGammaError(result.error)
      }
    } catch (err) {
      setGammaError(err instanceof Error ? err.message : String(err))
    } finally {
      setGammaRunning(false)
    }
  }

  const combinedReport = useMemo(() => {
    if (!report) return null
    return {
      ...report,
      ...(onnxReport ? { onnxBenchmark: onnxReport } : {}),
      ...(videoReport ? { videoBench: videoReport } : {}),
      ...(gammaReport ? { gammaTest: gammaReport } : {}),
    }
  }, [report, onnxReport, videoReport, gammaReport])

  const jsonText = combinedReport ? JSON.stringify(combinedReport, null, 2) : ''

  const handleCopy = async () => {
    if (!jsonText) return
    try {
      await navigator.clipboard.writeText(jsonText)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1800)
    } catch {
      const textarea = document.createElement('textarea')
      textarea.value = jsonText
      document.body.appendChild(textarea)
      textarea.select()
      document.execCommand('copy')
      document.body.removeChild(textarea)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1800)
    }
  }

  return (
    <section className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-zinc-100">
            Diagnostics
          </h1>
          <p className="mt-1 text-sm text-zinc-400">
            Qo&apos;llov xaritasi, ONNX benchmark (2–4), Video transcode (Mediabunny) va Gamma testi (A6).
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => void runTest()}
            disabled={loading}
            className="rounded-md border border-zinc-700 bg-zinc-900 px-3.5 py-2 text-sm font-medium text-zinc-200 transition-colors hover:bg-zinc-800 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? 'Tekshirilmoqda...' : 'Qayta tekshirish'}
          </button>
          <button
            type="button"
            onClick={() => void handleCopy()}
            disabled={!combinedReport || loading}
            className="rounded-md bg-emerald-600 px-3.5 py-2 text-sm font-medium text-white transition-colors hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {copied ? 'Nusxalandi' : 'Copy JSON'}
          </button>
        </div>
      </div>

      {report && (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <SummaryCard
            label="WebGPU"
            value={report.webgpu.adapterFound ? 'Mavjud' : 'Yo‘q'}
            ok={report.webgpu.adapterFound}
          />
          <SummaryCard
            label="shader-f16"
            value={
              report.webgpu.shaderF16 === null
                ? 'N/A'
                : report.webgpu.shaderF16
                  ? 'Ha'
                  : 'Yo‘q'
            }
            ok={Boolean(report.webgpu.shaderF16)}
          />
          <SummaryCard
            label="OPFS"
            value={report.opfs.readWriteOk ? 'Ishlayapti' : 'Yo‘q'}
            ok={report.opfs.readWriteOk}
          />
          <SummaryCard
            label="CPU yadrolar"
            value={String(report.environment.hardwareConcurrency ?? 'N/A')}
            ok={report.environment.hardwareConcurrency !== null}
          />
        </div>
      )}

      {/* ONNX Benchmark (2-4-testlar) */}
      <div className="space-y-4 rounded-lg border border-zinc-800 bg-zinc-900/60 p-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-zinc-100">
              ONNX Benchmark (2–4-testlar)
            </h2>
            <p className="text-xs text-zinc-400">
              256×256 sintetik RGB tensor • 1 warm-up + 3 o‘lchov medianasi • WebGPU vs WASM (numThreads=1)
            </p>
          </div>
          <div className="flex items-center gap-2 text-xs">
            <button
              type="button"
              onClick={() => setModelSource('url')}
              className={`rounded-md px-2.5 py-1.5 font-medium transition-colors ${
                modelSource === 'url'
                  ? 'bg-zinc-700 text-white'
                  : 'bg-zinc-900 text-zinc-400 hover:text-zinc-200'
              }`}
            >
              URL
            </button>
            <button
              type="button"
              onClick={() => setModelSource('file')}
              className={`rounded-md px-2.5 py-1.5 font-medium transition-colors ${
                modelSource === 'file'
                  ? 'bg-zinc-700 text-white'
                  : 'bg-zinc-900 text-zinc-400 hover:text-zinc-200'
              }`}
            >
              Lokal fayl
            </button>
          </div>
        </div>

        {modelSource === 'url' ? (
          <div className="space-y-2.5">
            {DEFAULT_ONNX_MODELS.map((preset) => {
              const active = selectedPresetId === preset.id
              return (
                <div key={preset.id} className="space-y-1">
                  <label className="flex items-center gap-2 text-xs font-medium text-zinc-300">
                    <input
                      type="radio"
                      name="onnx-preset"
                      checked={active}
                      onChange={() => setSelectedPresetId(preset.id)}
                      className="accent-emerald-500"
                    />
                    {preset.label}
                  </label>
                  <input
                    type="url"
                    value={modelUrls[preset.id] ?? ''}
                    onChange={(e) => {
                      const next = e.target.value
                      setModelUrls((prev) => ({ ...prev, [preset.id]: next }))
                    }}
                    placeholder="https://.../model.onnx"
                    className={`w-full rounded-md border bg-zinc-950 px-3 py-1.5 font-mono text-xs text-zinc-200 outline-none focus:border-emerald-500 ${
                      active ? 'border-zinc-600' : 'border-zinc-800 text-zinc-500'
                    }`}
                  />
                </div>
              )
            })}
          </div>
        ) : (
          <div>
            <input
              type="file"
              accept=".onnx"
              onChange={(e) => setSelectedFile(e.target.files?.[0] ?? null)}
              className="block w-full rounded-md border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-zinc-300 file:mr-3 file:rounded file:border-0 file:bg-zinc-800 file:px-2.5 file:py-1 file:text-xs file:font-medium file:text-zinc-100 hover:file:bg-zinc-700"
            />
            {selectedFile && (
              <p className="mt-1.5 text-xs text-zinc-400">
                Tanlandi: <span className="font-mono text-zinc-200">{selectedFile.name}</span> (
                {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB)
              </p>
            )}
          </div>
        )}

        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={() => void handleRunOnnx()}
            disabled={onnxRunning}
            className="rounded-md bg-sky-600 px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-sky-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {onnxRunning ? 'O‘lchanmoqda...' : 'ONNX Testni boshlash'}
          </button>
          {onnxProgress && <span className="text-xs text-zinc-400">{onnxProgress}</span>}
        </div>

        {onnxError && (
          <div className="rounded-md border border-red-900/60 bg-red-950/40 px-3 py-2 text-xs text-red-300">
            {onnxError}
          </div>
        )}

        {onnxReport && (
          <div className="space-y-3 pt-1">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xs text-zinc-400">Q4 natija tegi:</span>
              {onnxReport.q4Tag ? (
                <span
                  className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                    onnxReport.q4Tag === 'animevideov3 AI'
                      ? 'bg-emerald-500/15 text-emerald-400 ring-1 ring-emerald-500/30'
                      : onnxReport.q4Tag === 'faqat kichik rasmlar'
                        ? 'bg-amber-500/15 text-amber-300 ring-1 ring-amber-500/30'
                        : 'bg-rose-500/15 text-rose-300 ring-1 ring-rose-500/30'
                  }`}
                >
                  {onnxReport.q4Tag}
                </span>
              ) : (
                <span className="text-xs text-zinc-500">WASM o‘lchanmadi</span>
              )}
              <span className="text-xs text-zinc-500">
                ({onnxReport.modelName}, {onnxReport.modelSizeMB} MB)
              </span>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <EpCard title="WebGPU EP" result={onnxReport.results.webgpu} />
              <EpCard title="WASM EP (numThreads=1)" result={onnxReport.results.wasm} />
            </div>
          </div>
        )}
      </div>

      {/* Video benchmark (Mediabunny + WebCodecs) */}
      <div className="space-y-4 rounded-lg border border-zinc-800 bg-zinc-900/60 p-4">
        <div>
          <h2 className="text-base font-semibold text-zinc-100">
            Video Benchmark (Mediabunny + WebCodecs)
          </h2>
          <p className="text-xs text-zinc-400">
            Decode → H.264 encode → MP4 • encodeFps, durationMs, o‘lcham, rotation saqlanishi va hajm.
          </p>
        </div>

        <div>
          <input
            type="file"
            accept="video/mp4,.mp4,video/quicktime,.mov"
            onChange={(e) => setVideoFile(e.target.files?.[0] ?? null)}
            className="block w-full rounded-md border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-zinc-300 file:mr-3 file:rounded file:border-0 file:bg-zinc-800 file:px-2.5 file:py-1 file:text-xs file:font-medium file:text-zinc-100 hover:file:bg-zinc-700"
          />
          {videoFile && (
            <p className="mt-1.5 text-xs text-zinc-400">
              Tanlandi: <span className="font-mono text-zinc-200">{videoFile.name}</span> (
              {(videoFile.size / (1024 * 1024)).toFixed(2)} MB)
            </p>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={() => void handleRunVideoBench()}
            disabled={videoRunning}
            className="rounded-md bg-violet-600 px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-violet-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {videoRunning ? 'Transcode qilinmoqda...' : 'Video Testni boshlash'}
          </button>
          {videoProgress && <span className="text-xs text-zinc-400">{videoProgress}</span>}
        </div>

        {videoError && (
          <div className="rounded-md border border-red-900/60 bg-red-950/40 px-3 py-2 text-xs text-red-300">
            {videoError}
          </div>
        )}

        {videoReport && (
          <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
            <div className="rounded-md border border-zinc-800 bg-zinc-950/60 p-3">
              <div className="text-zinc-400">Encode tezligi</div>
              <div className="mt-1 font-mono text-sm font-semibold text-zinc-100">
                {videoReport.encodeFps ?? 'N/A'} fps
              </div>
              <div className="mt-0.5 text-zinc-500">{videoReport.durationMs} ms</div>
            </div>
            <div className="rounded-md border border-zinc-800 bg-zinc-950/60 p-3">
              <div className="text-zinc-400">O‘lcham (coded)</div>
              <div className="mt-1 font-mono text-sm font-semibold text-zinc-100">
                {videoReport.widthXHeight.input} → {videoReport.widthXHeight.output}
              </div>
              <div className="mt-0.5 text-zinc-500">
                display: {videoReport.widthXHeight.outputDisplay}
              </div>
            </div>
            <div className="rounded-md border border-zinc-800 bg-zinc-950/60 p-3">
              <div className="text-zinc-400">Rotation</div>
              <div className="mt-1 font-mono text-sm font-semibold text-zinc-100">
                {videoReport.rotation.inputDegrees}° → {videoReport.rotation.outputDegrees}°
              </div>
              <div className="mt-0.5 text-zinc-500">{videoReport.rotation.handling}</div>
            </div>
            <div className="rounded-md border border-zinc-800 bg-zinc-950/60 p-3">
              <div className="text-zinc-400">Chiqish hajmi</div>
              <div className="mt-1 font-mono text-sm font-semibold text-zinc-100">
                {(videoReport.outputBytes / (1024 * 1024)).toFixed(2)} MB
              </div>
              <div className="mt-0.5 text-zinc-500">{videoReport.frameCount} kadr</div>
            </div>
          </div>
        )}
      </div>

      {/* Gamma test (A6) */}
      <div className="space-y-4 rounded-lg border border-zinc-800 bg-zinc-900/60 p-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-zinc-100">
              Gamma Testi (A6 tekshiruvi)
            </h2>
            <p className="text-xs text-zinc-400">
              256×64 gradient: rgba8unorm teksturasi vs VideoFrame importExternalTexture bir xil WGSL shader’dan o‘tkaziladi.
            </p>
          </div>
          <button
            type="button"
            onClick={() => void handleRunGammaTest()}
            disabled={gammaRunning}
            className="rounded-md bg-amber-600 px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-amber-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {gammaRunning ? 'Tekshirilmoqda...' : 'Gamma Testni boshlash'}
          </button>
        </div>

        {gammaError && (
          <div className="rounded-md border border-red-900/60 bg-red-950/40 px-3 py-2 text-xs text-red-300">
            {gammaError}
          </div>
        )}

        {gammaReport && gammaReport.ok && gammaReport.stats && (
          <div className="space-y-3">
            <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
              <div className="rounded-md border border-zinc-800 bg-zinc-950/60 p-3">
                <div className="text-zinc-400">maxDiff</div>
                <div className="mt-1 font-mono text-sm font-semibold text-zinc-100">
                  {gammaReport.stats.maxDiff}
                </div>
              </div>
              <div className="rounded-md border border-zinc-800 bg-zinc-950/60 p-3">
                <div className="text-zinc-400">meanDiff</div>
                <div className="mt-1 font-mono text-sm font-semibold text-zinc-100">
                  {gammaReport.stats.meanDiff}
                </div>
              </div>
              <div className="rounded-md border border-zinc-800 bg-zinc-950/60 p-3">
                <div className="text-zinc-400">128 → rgba8unorm</div>
                <div className="mt-1 font-mono text-sm font-semibold text-zinc-100">
                  {gammaReport.stats.mid128.rgba8unorm}
                </div>
              </div>
              <div className="rounded-md border border-zinc-800 bg-zinc-950/60 p-3">
                <div className="text-zinc-400">128 → externalTexture</div>
                <div
                  className={`mt-1 font-mono text-sm font-semibold ${
                    gammaReport.stats.mid128.doubleGammaLikely
                      ? 'text-amber-300'
                      : 'text-emerald-400'
                  }`}
                >
                  {gammaReport.stats.mid128.externalTexture}
                </div>
              </div>
            </div>

            {gammaReport.interpretation && (
              <p className="text-xs text-zinc-300">{gammaReport.interpretation}</p>
            )}
          </div>
        )}
      </div>

      <div className="overflow-hidden rounded-lg border border-zinc-800 bg-zinc-900/70">
        <div className="flex items-center justify-between border-b border-zinc-800 px-4 py-2 text-xs text-zinc-400">
          <span>diagnostics-report.json</span>
          {report && <span>{report.timestamp}</span>}
        </div>
        <pre className="max-h-[65vh] overflow-auto p-4 font-mono text-xs leading-relaxed text-zinc-200">
          {loading ? 'Brauzer imkoniyatlari o‘lchanmoqda...' : jsonText}
        </pre>
      </div>
    </section>
  )
}

function SummaryCard({
  label,
  value,
  ok,
}: {
  label: string
  value: string
  ok: boolean
}) {
  return (
    <div className="rounded-lg border border-zinc-800 bg-zinc-900/60 px-3.5 py-3">
      <div className="text-xs text-zinc-400">{label}</div>
      <div
        className={`mt-1 text-sm font-semibold ${
          ok ? 'text-emerald-400' : 'text-zinc-300'
        }`}
      >
        {value}
      </div>
    </div>
  )
}

function EpCard({
  title,
  result,
}: {
  title: string
  result: OnnxBenchReport['results']['webgpu']
}) {
  return (
    <div className="rounded-md border border-zinc-800 bg-zinc-950/60 p-3 text-xs">
      <div className="flex items-center justify-between">
        <span className="font-semibold text-zinc-200">{title}</span>
        <span className={result.ok ? 'text-emerald-400' : 'text-rose-400'}>
          {result.ok ? 'OK' : 'Xato'}
        </span>
      </div>
      {result.ok ? (
        <dl className="mt-2 grid grid-cols-2 gap-x-3 gap-y-1 text-zinc-400">
          <div>
            Mediana: <span className="font-mono text-zinc-100">{result.medianMs} ms</span>
          </div>
          <div>
            Warm-up: <span className="font-mono text-zinc-100">{result.warmupMs} ms</span>
          </div>
          <div>
            Load: <span className="font-mono text-zinc-300">{result.loadMs} ms</span>
          </div>
          <div>
            3 run:{' '}
            <span className="font-mono text-zinc-300">{result.runsMs.join(', ')}</span>
          </div>
        </dl>
      ) : (
        <p className="mt-2 break-words font-mono text-rose-300/90">{result.error}</p>
      )}
    </div>
  )
}
