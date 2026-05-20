import { useState } from 'react'
import type { FormEvent } from 'react'
import LoadingIndicator from '../components/LoadingIndicator'

type Props = {
  busy: boolean
  onSubmit: (url: string, prompt: string) => Promise<void>
  feedback?: string
  error?: string
}

export default function FormScreen({ busy, onSubmit, feedback, error }: Props) {
  const [url, setUrl] = useState('https://example.com')
  const [prompt, setPrompt] = useState('Check that the booking flow works')
  const [message, setMessage] = useState('')

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault()
    setMessage('')
    try {
      await onSubmit(url, prompt)
      setMessage('Scénario envoyé. Script généré avec succès.')
    } catch {
      setMessage('La génération a échoué. Consulte l\'état d\'erreur.')
    }
  }

  return (
    <section className="panel center">
      <h2>Formulaire principal</h2>
      <form className="mini-form" onSubmit={handleSubmit}>
        <label>
          URL cible
          <input value={url} onChange={(e) => setUrl(e.target.value)} required />
        </label>
        <label>
          Scénario (langage naturel)
          <textarea value={prompt} onChange={(e) => setPrompt(e.target.value)} rows={4} />
        </label>
        <div className="form-actions">
          <button type="submit" disabled={busy}>{busy ? 'Envoi…' : 'Lancer le test'}</button>
        </div>
        {busy && <LoadingIndicator phase="generating" isActive={busy} />}
        {message && <p className="status">{message}</p>}
        {feedback && <p className="status">{feedback}</p>}
        {error && <p className="status status-error">{error}</p>}
      </form>
    </section>
  )
}
