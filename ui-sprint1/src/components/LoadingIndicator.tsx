import { useEffect, useState } from 'react'

type LoadingStep = {
  label: string
  duration: number
}

type Props = {
  phase: 'generating' | 'running'
  isActive: boolean
}

const GENERATE_STEPS: LoadingStep[] = [
  { label: 'Analyse du site web...', duration: 1000 },
  { label: 'Compréhension du scénario...', duration: 800 },
  { label: 'Génération du script de test...', duration: 1200 },
  { label: 'Préparation de l\'environnement...', duration: 600 },
]

const RUNNING_STEPS: LoadingStep[] = [
  { label: 'Lancement du navigateur...', duration: 1200 },
  { label: 'Navigation vers le site...', duration: 1000 },
  { label: 'Exécution des assertions...', duration: 1500 },
  { label: 'Collecte des résultats...', duration: 800 },
]

export default function LoadingIndicator({ phase, isActive }: Props) {
  const [currentStep, setCurrentStep] = useState(0)
  const steps = phase === 'generating' ? GENERATE_STEPS : RUNNING_STEPS
  const totalSteps = steps.length

  useEffect(() => {
    if (!isActive) {
      setCurrentStep(0)
      return
    }

    let elapsed = 0
    let stepIndex = 0

    const timer = setInterval(() => {
      if (stepIndex < totalSteps) {
        const currentDuration = steps[stepIndex].duration
        elapsed += 200

        if (elapsed >= currentDuration) {
          elapsed = 0
          stepIndex += 1
          setCurrentStep(stepIndex)
        }
      }
    }, 200)

    return () => clearInterval(timer)
  }, [isActive, totalSteps, steps])

  if (!isActive) return null

  return (
    <div className="loading-indicator">
      <div className="loading-steps">
        {steps.map((step, idx) => (
          <div
            key={idx}
            className={`loading-step ${
              idx < currentStep ? 'done' : idx === currentStep ? 'active' : 'pending'
            }`}
          >
            <span className="step-icon">
              {idx < currentStep ? '✓' : idx === currentStep ? '⟳' : '○'}
            </span>
            <span className="step-label">{step.label}</span>
          </div>
        ))}
      </div>
      <div className="loading-bar">
        <div
          className="loading-bar-fill"
          style={{ width: `${(currentStep / totalSteps) * 100}%` }}
        />
      </div>
    </div>
  )
}
