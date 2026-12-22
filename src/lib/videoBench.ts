import {
  ALL_FORMATS,
  BlobSource,
  BufferSource,
  BufferTarget,
  Conversion,
  EncodedPacketSink,
  Input,
  type InputVideoTrack,
  Mp4OutputFormat,
  Output,
} from 'mediabunny'

export type RotationHandling =
  | 'none'
  | 'preserved-metadata'
  | 'baked-into-pixels'
  | 'changed'
  | 'unknown'

export interface VideoTrackSnapshot {
  codedWidth: number
  codedHeight: number
  displayWidth: number
  displayHeight: number
  rotation: number
  codec: string | null
  durationSec: number | null
}

export interface VideoBenchReport {
  test: 'video-bench'
  timestamp: string
  fileName: string
  inputBytes: number
  outputBytes: number
  durationMs: number
  frameCount: number
  encodeFps: number | null
  input: VideoTrackSnapshot
  output: VideoTrackSnapshot
  rotation: {
    inputDegrees: number
    outputDegrees: number
    handling: RotationHandling
  }
  widthXHeight: {
    input: string
    output: string
    inputDisplay: string
    outputDisplay: string
  }
  error?: string
}

function round(val: number, digits = 2): number {
  return Number(val.toFixed(digits))
}

function classifyRotationHandling(
  input: VideoTrackSnapshot,
  output: VideoTrackSnapshot,
): RotationHandling {
  if (input.rotation === 0 && output.rotation === 0) {
    return 'none'
  }
  if (input.rotation === output.rotation) {
    return 'preserved-metadata'
  }
  const inputIsRotated90 = Math.abs(input.rotation % 180) === 90
  const dimensionsSwapped =
    input.codedWidth === output.codedHeight && input.codedHeight === output.codedWidth
  if (inputIsRotated90 && output.rotation === 0 && dimensionsSwapped) {
    return 'baked-into-pixels'
  }
  if (inputIsRotated90 && output.rotation === 0) {
    const displayMatches =
      input.displayWidth === output.displayWidth &&
      input.displayHeight === output.displayHeight
    if (displayMatches) return 'baked-into-pixels'
  }
  return 'changed'
}

async function countVideoPackets(track: InputVideoTrack): Promise<number> {
  const sink = new EncodedPacketSink(track)
  let count = 0
  for await (const _pkt of sink.packets()) {
    count++
  }
  return count
}

export async function runVideoBenchmark(
  file: File,
  onProgress?: (msg: string) => void,
): Promise<VideoBenchReport> {
  onProgress?.('Kirish videosi tahlil qilinmoqda...')

  const input = new Input({
    source: new BlobSource(file),
    formats: ALL_FORMATS,
  })

  try {
    const videoTrack = await input.getPrimaryVideoTrack()
    if (!videoTrack) {
      throw new Error('Tanlangan faylda video trek topilmadi')
    }

    const inputDuration = await input.computeDuration().catch(() => null)
    const inputSnap: VideoTrackSnapshot = {
      codedWidth: videoTrack.codedWidth,
      codedHeight: videoTrack.codedHeight,
      displayWidth: videoTrack.displayWidth,
      displayHeight: videoTrack.displayHeight,
      rotation: videoTrack.rotation,
      codec: videoTrack.codec,
      durationSec: inputDuration !== null ? round(inputDuration, 3) : null,
    }

    onProgress?.('Decode → H.264 encode → MP4 bajarilmoqda...')

    const target = new BufferTarget()
    const output = new Output({
      format: new Mp4OutputFormat({ fastStart: 'in-memory' }),
      target,
    })

    const conversion = await Conversion.init({
      input,
      output,
      copy: false,
      showWarnings: false,
      video: {
        codec: 'avc',
      },
      audio: {
        discard: true,
      },
    })

    if (!conversion.isValid) {
      const reasons = conversion.discardedTracks
        .map((t) => `${t.track.type}: ${t.reason}`)
        .join(', ')
      throw new Error(`Konversiya yaroqsiz: ${reasons || 'noma’lum sabab'}`)
    }

    conversion.onProgress = (progress) => {
      onProgress?.(`Transcode: ${Math.round(progress * 100)}%`)
    }

    const startMs = performance.now()
    await conversion.execute()
    const durationMs = round(performance.now() - startMs, 2)

    const outputBuffer = target.buffer
    if (!outputBuffer) {
      throw new Error('MP4 chiqish buferi bo‘sh')
    }

    onProgress?.('Chiqish MP4 metama’lumotlari tekshirilmoqda...')

    const outInput = new Input({
      source: new BufferSource(outputBuffer),
      formats: ALL_FORMATS,
    })

    try {
      const outTrack = await outInput.getPrimaryVideoTrack()
      if (!outTrack) {
        throw new Error('Chiqish MP4 da video trek topilmadi')
      }

      const [outDuration, frameCount] = await Promise.all([
        outInput.computeDuration().catch(() => null),
        countVideoPackets(outTrack),
      ])

      const outputSnap: VideoTrackSnapshot = {
        codedWidth: outTrack.codedWidth,
        codedHeight: outTrack.codedHeight,
        displayWidth: outTrack.displayWidth,
        displayHeight: outTrack.displayHeight,
        rotation: outTrack.rotation,
        codec: outTrack.codec,
        durationSec: outDuration !== null ? round(outDuration, 3) : null,
      }

      const durationSec = durationMs / 1000
      const encodeFps = durationSec > 0 ? round(frameCount / durationSec, 2) : null

      return {
        test: 'video-bench',
        timestamp: new Date().toISOString(),
        fileName: file.name,
        inputBytes: file.size,
        outputBytes: outputBuffer.byteLength,
        durationMs,
        frameCount,
        encodeFps,
        input: inputSnap,
        output: outputSnap,
        rotation: {
          inputDegrees: inputSnap.rotation,
          outputDegrees: outputSnap.rotation,
          handling: classifyRotationHandling(inputSnap, outputSnap),
        },
        widthXHeight: {
          input: `${inputSnap.codedWidth}x${inputSnap.codedHeight}`,
          output: `${outputSnap.codedWidth}x${outputSnap.codedHeight}`,
          inputDisplay: `${inputSnap.displayWidth}x${inputSnap.displayHeight}`,
          outputDisplay: `${outputSnap.displayWidth}x${outputSnap.displayHeight}`,
        },
      }
    } finally {
      outInput.dispose()
    }
  } finally {
    input.dispose()
  }
}
