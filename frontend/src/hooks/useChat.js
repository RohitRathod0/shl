import { useState, useCallback } from 'react'
import { sendMessage } from '../api/chat'

const MAX_TURNS = 8

function makeId() {
  return Math.random().toString(36).slice(2, 10)
}

export function useChat() {
  const [messages, setMessages] = useState([])
  const [isLoading, setIsLoading] = useState(false)
  const [isEnded, setIsEnded] = useState(false)
  const [error, setError] = useState(null)
  const [turnCount, setTurnCount] = useState(0)
  const [currentRecommendations, setCurrentRecommendations] = useState([])
  const [activeScenarioId, setActiveScenarioId] = useState(null)

  const resetConversation = useCallback(() => {
    setMessages([])
    setIsLoading(false)
    setIsEnded(false)
    setError(null)
    setTurnCount(0)
    setCurrentRecommendations([])
    setActiveScenarioId(null)
  }, [])

  const sendUserMessage = useCallback(async (content) => {
    if (isEnded || turnCount >= MAX_TURNS || isLoading || !content.trim()) return

    const userMsg = { id: makeId(), role: 'user', content: content.trim(), timestamp: new Date() }

    setMessages(prev => [...prev, userMsg])
    setTurnCount(prev => prev + 1)
    setIsLoading(true)
    setError(null)

    try {
      const apiMessages = [...messages, userMsg].map(m => ({ role: m.role, content: m.content }))
      const data = await sendMessage(apiMessages)

      const assistantMsg = {
        id: makeId(),
        role: 'assistant',
        content: data.reply,
        recommendations: data.recommendations || [],
        end_of_conversation: data.end_of_conversation || false,
        timestamp: new Date(),
      }

      setMessages(prev => [...prev, assistantMsg])

      // Only update card panel when agent returns non-empty recommendations
      if (data.recommendations && data.recommendations.length > 0) {
        setCurrentRecommendations(data.recommendations)
      }

      if (data.end_of_conversation) setIsEnded(true)
    } catch (err) {
      setError(err.message)
    } finally {
      setIsLoading(false)
    }
  }, [messages, isEnded, turnCount, isLoading])

  const loadScenario = useCallback(async (scenario) => {
    resetConversation()
    setActiveScenarioId(scenario.id)
    // tiny timeout so reset state flushes before send
    await new Promise(r => setTimeout(r, 80))
    const userMsg = { id: makeId(), role: 'user', content: scenario.opening, timestamp: new Date() }
    setMessages([userMsg])
    setTurnCount(1)
    setIsLoading(true)
    setError(null)
    try {
      const data = await sendMessage([{ role: 'user', content: scenario.opening }])
      const assistantMsg = {
        id: makeId(), role: 'assistant', content: data.reply,
        recommendations: data.recommendations || [],
        end_of_conversation: data.end_of_conversation || false,
        timestamp: new Date(),
      }
      setMessages([userMsg, assistantMsg])
      if (data.recommendations && data.recommendations.length > 0) {
        setCurrentRecommendations(data.recommendations)
      }
      if (data.end_of_conversation) setIsEnded(true)
    } catch (err) {
      setError(err.message)
    } finally {
      setIsLoading(false)
    }
  }, [resetConversation])

  return {
    messages, isLoading, isEnded, error, turnCount, currentRecommendations,
    activeScenarioId, MAX_TURNS, sendUserMessage, loadScenario, resetConversation,
    clearError: () => setError(null),
  }
}
