function formatTime(date) {
  return new Date(date).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
}

export function MessageBubble({ message }) {
  const isUser = message.role === 'user'
  const isRefusal = !isUser && message.content?.toLowerCase().includes("i can only help")

  if (isUser) {
    return (
      <div className="flex justify-end px-4">
        <div className="max-w-lg">
          <div className="bg-shl-navy text-white rounded-2xl rounded-br-sm px-4 py-3 text-sm whitespace-pre-wrap">
            {message.content}
          </div>
          <p className="text-xs text-shl-gray-text mt-1 text-right">{formatTime(message.timestamp)}</p>
        </div>
      </div>
    )
  }

  return (
    <div className="flex items-end gap-3 px-4">
      {/* Avatar */}
      <div className="w-8 h-8 rounded-full bg-shl-green flex items-center justify-center shrink-0 mb-5">
        <span className="text-white font-bold text-xs">S</span>
      </div>

      <div className="max-w-lg flex-1">
        <div className={`border rounded-2xl rounded-bl-sm px-4 py-3 text-sm shadow-sm whitespace-pre-wrap leading-relaxed
          ${isRefusal
            ? 'bg-red-50 border-red-200 text-red-800'
            : 'bg-white border-shl-gray-border text-shl-navy'
          }`}>
          {message.content}
        </div>

        {/* Confirmed badge */}
        {message.end_of_conversation && (
          <div className="mt-2 inline-flex items-center gap-1 px-3 py-1 rounded-full bg-shl-green-light border border-shl-green text-shl-green-dark text-xs font-medium">
            <svg width="12" height="12" fill="currentColor" viewBox="0 0 20 20">
              <path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.707-9.293a1 1 0 00-1.414-1.414L9 10.586 7.707 9.293a1 1 0 00-1.414 1.414l2 2a1 1 0 001.414 0l4-4z" clipRule="evenodd"/>
            </svg>
            Shortlist confirmed
          </div>
        )}

        <p className="text-xs text-shl-gray-text mt-1 ml-0">{formatTime(message.timestamp)}</p>
      </div>
    </div>
  )
}
