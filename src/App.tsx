import { Route, Routes } from 'react-router-dom'
import HomePage from './pages/HomePage.tsx'
import DiagnosticsPage from './pages/DiagnosticsPage.tsx'

export default function App() {
  return (
    <Routes>
      <Route path="/" element={<HomePage />} />
      <Route
        path="/diagnostics"
        element={
          <div className="min-h-screen bg-surface text-on-surface">
            <main className="mx-auto max-w-5xl px-4 py-8">
              <DiagnosticsPage />
            </main>
          </div>
        }
      />
    </Routes>
  )
}
