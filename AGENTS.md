# AGENTS.md

## Loyiha
Media Studio — universal AI Photo & Video Quality Enhancer (Vite + React + TS + Tailwind v4).

## Fayllar xaritasi
- `HomePage.tsx` — asosiy sahifa: fayl yuklash, sozlamalar, natijani ko'rsatish.
- `imagePipeline.ts` — rasm qayta ishlash pipeline'i (WebGPU shader, gamma, upscale chaqiruvi).
- `onnxUpscaler.ts` — `onnxruntime-web` orqali ONNX upscale modelini yuklash va ishga tushirish.
- `videoPipeline.ts` — video kadrlarini ajratish, qayta ishlash va qayta yig'ish.
- `DiagnosticsPage.tsx` — yashirin diagnostika sahifasi (`/diagnostics`).
- `public/ort/` — onnxruntime-web WASM/JSON fayllari (statik).
- `public/_redirects` — SPA yo'naltirish qoidasi (hosting uchun).

## Qat'iy texnik qoidalar (A1–A9)
- A1. Tailwind v4: faqat standart klasslar (`p-6`, `gap-4`, `text-sm`).
- A2. Stitch'ning `p-2xl` / `gap-lg` / `text-label-md` klasslari taqiqlangan.
- A3. Ranglar faqat: `#000000`, `#0D0D10`, `#141419`, `#1F1F26`, `#7C5CFF`.
- A4. `SharedArrayBuffer` va COOP/COEP header'lari ishlatilmaydi.
- A5. `onnxruntime-web`: WebGPU EP + 1-thread WASM fallback.
- A6. `ort.env.wasm.wasmPaths = '/ort/'`.
- A7. Gamma: texture `rgba8unorm`; shaderda qo'lda `srgbToLinear()` → `linearToSrgb()`.
- A8. `/diagnostics` yashirin: menyu/havolalarda yo'q, faqat URL orqali.
- A9. Boshqa qoidalar yo'q — yuqoridagilarni buzma, yangi bog'liqlik qo'shma.

## Token tejash
- Hech qachon o'qima: `stitch_media_studio.html`, `dist/`, `public/ort/`, `node_modules/`.
- Faqat so'ralgan faylni tahrirla.
- Har o'zgarishdan keyin faqat `npm run build` bilan tekshir.
