import { RotateCcw } from 'lucide-react'

export function Header({ serverHealthy, turnCount, maxTurns, isEnded, onReset }) {
  const turnColor =
    turnCount >= maxTurns ? 'bg-red-500/20 text-red-300'
    : turnCount >= maxTurns - 2 ? 'bg-yellow-500/20 text-yellow-300'
    : 'bg-white/10 text-white/80'

  return (
    <header className="bg-shl-navy h-14 flex items-center px-5 gap-4 shrink-0">
      {/* Logo */}
      <div className="flex items-center gap-2">
        <span className="text-white font-bold text-lg tracking-tight">SHL.</span>
        <span className="text-shl-green font-semibold text-sm">Assessment Recommender</span>
      </div>

      <div className="flex-1" />

      {/* Turn counter */}
      {turnCount > 0 && (
        <span className={`text-xs font-medium px-2.5 py-1 rounded-full ${turnColor}`}>
          Turn {turnCount} / {maxTurns}
        </span>
      )}

      {/* Server health */}
      <div className="flex items-center gap-1.5">
        <span className={`w-2 h-2 rounded-full ${serverHealthy ? 'bg-shl-green' : 'bg-red-400'}`} />
        <span className="text-xs text-white/70">{serverHealthy ? 'Agent online' : 'Offline'}</span>
      </div>

      {/* New conversation */}
      <button
        onClick={onReset}
        className="flex items-center gap-1.5 text-xs font-medium text-white/80 hover:text-white border border-white/20 hover:border-white/50 px-3 py-1.5 rounded-lg transition-all"
      >
        <RotateCcw size={13} />
        New Conversation
      </button>
    </header>
  )
}
