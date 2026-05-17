import { X, AlertCircle } from 'lucide-react'

export function StatusBanner({ error, onDismiss, serverHealthy }) {
  if (!error && serverHealthy !== false) return null

  const message = error || 'Agent offline — start the FastAPI server to use the recommender.'
  const isError = !!error

  return (
    <div className={`flex items-center justify-between px-4 py-2 text-sm border-b
      ${isError ? 'bg-red-50 border-red-200 text-red-800' : 'bg-amber-50 border-amber-200 text-amber-800'}`}>
      <div className="flex items-center gap-2">
        <AlertCircle size={14} />
        <span>{message}</span>
      </div>
      {error && (
        <button onClick={onDismiss} className="ml-4 hover:opacity-70 transition-opacity">
          <X size={14} />
        </button>
      )}
    </div>
  )
}
