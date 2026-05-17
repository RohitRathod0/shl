import { ExternalLink } from 'lucide-react'
import { TestTypeBadge } from './TestTypeBadge'

export function AssessmentCard({ rec, isConfirmed }) {
  const codes = (rec.test_type || rec.test_type_codes || '')
    .split(',')
    .map(c => c.trim())
    .filter(Boolean)

  return (
    <div className={`bg-white border rounded-xl p-4 shadow-sm hover:shadow-md transition-all duration-200 animate-card-in ${isConfirmed ? 'border-shl-green' : 'border-shl-gray-border'}`}>
      <div className="flex justify-between items-start gap-2">
        <h3 className="font-medium text-shl-navy text-sm leading-snug flex-1">{rec.name}</h3>
        {isConfirmed && (
          <span className="text-shl-green shrink-0">
            <svg width="16" height="16" fill="currentColor" viewBox="0 0 20 20">
              <path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.707-9.293a1 1 0 00-1.414-1.414L9 10.586 7.707 9.293a1 1 0 00-1.414 1.414l2 2a1 1 0 001.414 0l4-4z" clipRule="evenodd"/>
            </svg>
          </span>
        )}
      </div>

      {codes.length > 0 && (
        <div className="flex flex-wrap gap-1 mt-2">
          {codes.map(code => <TestTypeBadge key={code} code={code} />)}
        </div>
      )}

      <div className="flex justify-between items-center mt-3">
        <a
          href={rec.url}
          target="_blank"
          rel="noopener noreferrer"
          className="text-shl-green hover:text-shl-green-dark text-xs font-medium flex items-center gap-1 transition-colors"
        >
          View on SHL.com <ExternalLink size={11} />
        </a>
        {rec.duration && (
          <span className="text-xs text-shl-gray-text">{rec.duration}</span>
        )}
      </div>
    </div>
  )
}
