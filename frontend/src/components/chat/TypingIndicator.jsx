export function TypingIndicator() {
  return (
    <div className="flex items-end gap-3 px-4">
      {/* Avatar */}
      <div className="w-8 h-8 rounded-full bg-shl-green flex items-center justify-center shrink-0">
        <span className="text-white font-bold text-xs">S</span>
      </div>
      {/* Bubble */}
      <div className="bg-white border border-shl-gray-border rounded-2xl rounded-bl-sm px-4 py-3 shadow-sm">
        <div className="flex gap-1.5 items-center h-4">
          <span className="dot" />
          <span className="dot" />
          <span className="dot" />
        </div>
      </div>
    </div>
  )
}
