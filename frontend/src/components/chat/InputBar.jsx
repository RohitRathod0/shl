import { useState, useRef } from 'react'
import { Send } from 'lucide-react'

export function InputBar({ onSend, isLoading, isEnded, turnCount, maxTurns }) {
  const [text, setText] = useState('')
  const textareaRef = useRef(null)

  const isDisabled = isLoading || isEnded || turnCount >= maxTurns

  const handleSend = () => {
    if (!text.trim() || isDisabled) return
    onSend(text.trim())
    setText('')
    textareaRef.current?.focus()
  }

  const handleKey = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSend()
    }
  }

  const getPlaceholder = () => {
    if (isEnded) return 'Conversation complete. Click New Conversation to start again.'
    if (turnCount >= maxTurns) return 'Turn limit reached. Start a new conversation.'
    if (isLoading) return 'Agent is thinking…'
    return 'Describe the role or refine your shortlist… (Shift+Enter for new line)'
  }

  return (
    <div className="bg-white border-t border-shl-gray-border px-4 py-3">
      {/* Warning at turn 7 */}
      {turnCount === maxTurns - 1 && !isEnded && (
        <p className="text-xs text-amber-600 mb-2 font-medium">⚠ 1 turn remaining (max {maxTurns})</p>
      )}

      <div className="flex items-end gap-3">
        <textarea
          ref={textareaRef}
          rows={2}
          value={text}
          onChange={e => setText(e.target.value)}
          onKeyDown={handleKey}
          disabled={isDisabled}
          placeholder={getPlaceholder()}
          className="flex-1 resize-none rounded-xl border border-shl-gray-border px-4 py-3 text-sm text-shl-navy placeholder-shl-gray-text focus:outline-none focus:ring-2 focus:ring-shl-green disabled:bg-shl-gray-bg disabled:cursor-not-allowed transition-all"
        />
        <button
          onClick={handleSend}
          disabled={isDisabled || !text.trim()}
          className="bg-shl-green hover:bg-shl-green-dark text-white rounded-xl px-4 py-3 font-medium text-sm disabled:opacity-40 disabled:cursor-not-allowed transition-colors flex items-center gap-2 shrink-0 h-[52px]"
        >
          <Send size={16} />
        </button>
      </div>
    </div>
  )
}
