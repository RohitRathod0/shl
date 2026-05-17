import { ClipboardList } from 'lucide-react'
import { AssessmentCard } from './AssessmentCard'

export function RecommendationPanel({ recommendations, isEnded }) {
  return (
    <div className="bg-white border-l border-shl-gray-border flex flex-col h-full w-80 shrink-0">
      {/* Header */}
      <div className="px-5 py-4 border-b border-shl-gray-border">
        <div className="flex items-center justify-between">
          <h2 className="font-semibold text-shl-navy text-sm">Assessment Shortlist</h2>
          {isEnded && recommendations.length > 0 && (
            <span className="text-xs font-medium px-2 py-0.5 rounded-full bg-shl-green-light text-shl-green-dark border border-shl-green">
              ✓ Confirmed
            </span>
          )}
        </div>
        {recommendations.length > 0 && (
          <p className="text-xs text-shl-gray-text mt-0.5">
            {recommendations.length} assessment{recommendations.length !== 1 ? 's' : ''} selected
          </p>
        )}
      </div>

      {/* Card list or empty state */}
      <div className="flex-1 overflow-y-auto px-4 py-3">
        {recommendations.length === 0 ? (
          <div className="flex flex-col items-center justify-center h-full text-center px-4">
            <div className="w-12 h-12 rounded-full bg-shl-green-light flex items-center justify-center mb-3">
              <ClipboardList size={22} className="text-shl-green" />
            </div>
            <p className="font-medium text-shl-navy text-sm">Your shortlist will appear here</p>
            <p className="text-xs text-shl-gray-text mt-1 leading-relaxed">
              The agent will recommend assessments once it has enough context about your role.
            </p>
          </div>
        ) : (
          <div className="space-y-3">
            {recommendations.map((rec, i) => (
              <AssessmentCard key={rec.url || i} rec={rec} isConfirmed={isEnded} />
            ))}
          </div>
        )}
      </div>

      {/* Footer count */}
      {recommendations.length > 0 && (
        <div className="px-5 py-3 border-t border-shl-gray-border">
          <p className="text-xs text-shl-gray-text">
            {recommendations.length} assessment{recommendations.length !== 1 ? 's' : ''} in shortlist
          </p>
        </div>
      )}
    </div>
  )
}
