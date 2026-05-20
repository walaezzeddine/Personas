import { useEffect, useState } from 'react'
import Editor from '@monaco-editor/react'
import LoadingIndicator from '../components/LoadingIndicator'
import SkeletonScript from '../components/SkeletonScript'

type Props = {
  script: string
  setScript: (value: string) => void
  canRun: boolean
  saving: boolean
  running: boolean
  generating?: boolean
  onSave: (script: string) => Promise<void>
  onRun: () => Promise<void>
  feedback?: string
  error?: string
}

export default function ScriptScreen({
  script,
  setScript,
  canRun,
  saving,
  running,
  generating = false,
  onSave,
  onRun,
  feedback,
  error,
}: Props) {
  const [code, setCode] = useState(script || `// Le script généré apparaîtra ici`)
  const [localFeedback, setLocalFeedback] = useState('')

  useEffect(() => {
    setCode(script || `// Le script généré apparaîtra ici`)
  }, [script])

  if (generating && !script) {
    return (
      <section className="panel full">
        <h2>Script généré (éditable)</h2>
        <SkeletonScript />
      </section>
    )
  }

  const handleSave = async () => {
    setLocalFeedback('')
    try {
      await onSave(code)
      setScript(code)
      setLocalFeedback('Script sauvegardé sur le backend.')
    } catch (err) {
      setLocalFeedback(err instanceof Error ? err.message : 'Erreur de sauvegarde')
    }
  }

  const handleRun = async () => {
    setLocalFeedback('')
    try {
      await onRun()
      setLocalFeedback('Exécution demandée au backend.')
    } catch (err) {
      setLocalFeedback(err instanceof Error ? err.message : 'Erreur de lancement')
    }
  }

  return (
    <section className="panel full">
      <h2>Script généré (éditable)</h2>
      <div className="editor-toolbar">
        <div className="toolbar-left">
          <button onClick={handleSave} disabled={saving || running || !canRun}>{saving ? 'Saving…' : 'Save'}</button>
          <button onClick={handleRun} disabled={running || saving || !canRun}>{running ? 'Running…' : 'Save & Run'}</button>
        </div>
        <div className="toolbar-right">JavaScript — Playwright</div>
      </div>
      <div className="editor-wrap">
        <Editor
          height="420px"
          defaultLanguage="javascript"
          value={code}
          onChange={(v) => setCode(v || '')}
          theme="vs-light"
        />
      </div>
      {running && <LoadingIndicator phase="running" isActive={running} />}
      {feedback && <p className="status">{feedback}</p>}
      {localFeedback && <p className="status">{localFeedback}</p>}
      {!canRun && <p className="status status-error">Aucune exécution active. Génère d'abord un scénario.</p>}
      {error && <p className="status status-error">{error}</p>}
    </section>
  )
}
