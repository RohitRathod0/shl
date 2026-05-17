import { useEffect, useRef } from 'react'
import { MessageBubble } from './MessageBubble'
import { TypingIndicator } from './TypingIndicator'
import { BotMessageSquare } from 'lucide-react'

const SUGGESTIONS = [
  'Hiring a mid-level Java developer',
  'Graduate management trainees — full battery',
  'Entry-level contact centre agents',
]

export function ChatWindow({ messages, isLoading, onSend }) {
  const bottomRef = useRef(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, isLoading])

  if (messages.length === 0) {
    return (
      <div className="flex-1 overflow-y-auto bg-shl-gray-bg flex flex-col items-center justify-center px-6 text-center">
        <div className="w-16 h-16 rounded-2xl bg-shl-green-light flex items-center justify-center mb-4">
          <BotMessageSquare size={28} className="text-shl-green" />
        </div>
        <h2 className="text-lg font-semibold text-shl-navy mb-1">SHL Assessment Recommender</h2>
        <p className="text-sm text-shl-gray-text mb-6 max-w-md">
          Describe the role you're hiring for and I'll recommend the right SHL assessments from the product catalog.
        </p>
        <div className="flex flex-col gap-2 w-full max-w-sm">
          {SUGGESTIONS.map(s => (
            <button
              key={s}
              onClick={() => onSend(s)}
              className="text-left px-4 py-3 rounded-xl border border-shl-gray-border bg-white hover:border-shl-green hover:bg-shl-green-light text-sm text-shl-navy transition-all duration-150"
            >
              {s}
            </button>
          ))}
        </div>
      </div>
    )
  }

  return (
    <div className="flex-1 overflow-y-auto bg-shl-gray-bg py-4 space-y-4">
      {messages.map(msg => <MessageBubble key={msg.id} message={msg} />)}
      {isLoading && <TypingIndicator />}
      <div ref={bottomRef} />
    </div>
  )
}
