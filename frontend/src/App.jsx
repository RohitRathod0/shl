import { useEffect, useState } from 'react'
import { Header } from './components/layout/Header'
import { Sidebar } from './components/layout/Sidebar'
import { ChatWindow } from './components/chat/ChatWindow'
import { InputBar } from './components/chat/InputBar'
import { RecommendationPanel } from './components/recommendations/RecommendationPanel'
import { StatusBanner } from './components/shared/StatusBanner'
import { useChat } from './hooks/useChat'
import { checkHealth } from './api/chat'

export default function App() {
  const [serverHealthy, setServerHealthy] = useState(null)

  const {
    messages, isLoading, isEnded, error, turnCount,
    currentRecommendations, activeScenarioId, MAX_TURNS,
    sendUserMessage, loadScenario, resetConversation, clearError,
  } = useChat()

  // Health polling
  useEffect(() => {
    const poll = async () => setServerHealthy(await checkHealth())
    poll()
    const id = setInterval(poll, 30000)
    return () => clearInterval(id)
  }, [])

  return (
    <div className="flex flex-col h-screen">
      <Header
        serverHealthy={serverHealthy}
        turnCount={turnCount}
        maxTurns={MAX_TURNS}
        isEnded={isEnded}
        onReset={resetConversation}
      />

      <div className="flex flex-1 overflow-hidden">
        {/* Left: Scenario sidebar */}
        <Sidebar onLoadScenario={loadScenario} activeScenarioId={activeScenarioId} />

        {/* Center: Chat */}
        <div className="flex flex-col flex-1 overflow-hidden">
          <StatusBanner
            error={error}
            onDismiss={clearError}
            serverHealthy={serverHealthy}
          />
          <ChatWindow
            messages={messages}
            isLoading={isLoading}
            onSend={sendUserMessage}
          />
          <InputBar
            onSend={sendUserMessage}
            isLoading={isLoading}
            isEnded={isEnded}
            turnCount={turnCount}
            maxTurns={MAX_TURNS}
          />
        </div>

        {/* Right: Recommendations */}
        <RecommendationPanel
          recommendations={currentRecommendations}
          isEnded={isEnded}
        />
      </div>
    </div>
  )
}
