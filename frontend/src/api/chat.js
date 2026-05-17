const API_BASE = import.meta.env.VITE_API_URL || ''

export async function sendMessage(messages) {
  try {
    const res = await fetch(`${API_BASE}/api/v1/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ messages }),
    })
    if (res.status === 422) throw new Error('Invalid request format.')
    if (!res.ok) throw new Error(`Server error ${res.status} — check FastAPI logs.`)
    return await res.json()
  } catch (err) {
    if (err.name === 'TypeError') throw new Error('Cannot reach the server — is FastAPI running?')
    throw err
  }
}

export async function checkHealth() {
  try {
    const res = await fetch(`${API_BASE}/api/v1/health`)
    const data = await res.json()
    return res.ok && data.status === 'ok'
  } catch {
    return false
  }
}
