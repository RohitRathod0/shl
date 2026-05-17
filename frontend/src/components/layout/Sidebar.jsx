import { FlaskConical } from 'lucide-react'
import { EDGE_CASES } from '../../constants/edgeCases'

export function Sidebar({ onLoadScenario, activeScenarioId }) {
  return (
    <aside className="w-72 bg-white border-r border-shl-gray-border flex flex-col h-full shrink-0">
      {/* Header */}
      <div className="px-4 py-4 border-b border-shl-gray-border">
        <div className="flex items-center gap-2">
          <FlaskConical size={16} className="text-shl-green" />
          <h2 className="font-semibold text-shl-navy text-sm">Test Scenarios</h2>
        </div>
        <p className="text-xs text-shl-gray-text mt-1">Click to load a scenario instantly</p>
      </div>

      {/* Scenario list */}
      <div className="flex-1 overflow-y-auto py-2 px-2">
        {EDGE_CASES.map(ec => {
          const isActive = activeScenarioId === ec.id
          return (
            <button
              key={ec.id}
              onClick={() => onLoadScenario(ec)}
              className={`w-full text-left px-3 py-2.5 rounded-lg mb-1 transition-all duration-150 border
                ${isActive
                  ? 'bg-shl-green-light border-shl-green'
                  : 'bg-white border-transparent hover:bg-shl-gray-bg hover:border-shl-gray-border'
                }`}
            >
              <p className={`font-medium text-xs leading-snug ${isActive ? 'text-shl-green-dark' : 'text-shl-navy'}`}>
                {ec.label}
              </p>
              <p className="text-xs text-shl-gray-text mt-0.5 leading-snug">{ec.tests}</p>
            </button>
          )
        })}
      </div>

      {/* Footer */}
      <div className="px-4 py-3 border-t border-shl-gray-border">
        <p className="text-xs text-shl-gray-text">Phase 2 — SHL Labs AI Intern</p>
      </div>
    </aside>
  )
}
