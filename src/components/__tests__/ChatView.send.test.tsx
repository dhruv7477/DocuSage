/**
 * Sending a question never takes the conversation off the screen. The demo
 * blanked it when an answer finished: the streamed answer was cleared
 * before the saved messages were fetched, and a chat whose only cached row
 * was the optimistic question counted as empty, so the start screen showed
 * until the refetch landed. Here the stream is driven by hand, the refetch
 * is held open, and every DOM change is watched.
 */

import { describe, it, expect, vi, beforeAll, beforeEach } from 'vitest'
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { ChatView } from '@/components/ChatView'
import { useApp } from '@/store/app'
import { chat as chatApi, type Message } from '@/api'

const stream = vi.hoisted(() => {
  const idle = {
    streaming: false,
    stage: null as string | null,
    intent: null,
    startedAt: null as number | null,
    content: '',
    sources: [],
    warnings: [],
    error: null,
    notice: null,
  }
  const ctl = {
    idle,
    state: { ...idle },
    listeners: new Set<() => void>(),
    onDone: undefined as undefined | ((answer: unknown) => void),
    set(patch: Partial<typeof idle>) {
      ctl.state = { ...ctl.state, ...patch }
      ctl.listeners.forEach((listener) => listener())
    },
  }
  return ctl
})

vi.mock('@/hooks/useSSE', async () => {
  const React = await import('react')
  return {
    useSSE: () => {
      const [, rerender] = React.useReducer((n: number) => n + 1, 0)
      React.useEffect(() => {
        const listener = () => rerender()
        stream.listeners.add(listener)
        return () => {
          stream.listeners.delete(listener)
        }
      }, [])
      return {
        ...stream.state,
        start: (_url: string, onDone: (answer: unknown) => void) => {
          stream.onDone = onDone
          stream.set({ ...stream.idle, streaming: true, stage: 'analyzing', startedAt: Date.now() })
        },
        reset: () => stream.set(stream.idle),
        dismissError: vi.fn(),
        dismissNotice: vi.fn(),
      }
    },
  }
})
vi.mock('@/hooks/usePageImage', () => ({
  usePageImage: () => ({ data: undefined, isLoading: false, isError: false }),
}))

const server = vi.hoisted(() => ({
  rows: [] as Message[],
  hold: null as null | { release: () => void },
}))

vi.mock('@/api', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/api')>()
  return {
    ...actual,
    chat: {
      ...actual.chat,
      // The first fetch answers at once; a refetch waits until released.
      messages: vi.fn(() => {
        const rows = [...server.rows]
        if (!server.hold) return Promise.resolve({ data: rows })
        return new Promise((resolve) => {
          server.hold = { release: () => resolve({ data: [...server.rows] }) }
        })
      }),
    },
    documents: {
      ...actual.documents,
      list: vi.fn().mockResolvedValue({
        data: { documents: [{ id: 'doc-1', filename: 'petition.pdf', status: 'completed' }] },
      }),
    },
  }
})

function row(id: string, role: 'user' | 'assistant', content: string): Message {
  return { id, chat_id: 'chat-1', role, content, token_count: null, sources: [], created_at: '2026-12-28T10:00:00Z' }
}

const EARLIER = [
  row('m1', 'user', 'Which documents are in the file?'),
  row('m2', 'assistant', 'A passport page, an offer letter and a petition summary.'),
]
const QUESTION = 'Does the job title on the petition match the offer letter?'
const ANSWER = 'No. The petition lists Data Engineer II, while the offer letter lists Senior Data Engineer.'

beforeAll(() => {
  Element.prototype.scrollTo = vi.fn()
})

beforeEach(() => {
  stream.set(stream.idle)
  server.hold = null
  useApp.setState({ activeChatId: 'chat-1', activeWorkspaceId: 'ws-1' })
})

/** Watch for the conversation leaving the screen, or the start screen once armed. */
function watch(tracked: Element[]) {
  const problems: string[] = []
  const state = { armed: false }
  const observer = new MutationObserver((records) => {
    for (const record of records) {
      for (const node of record.removedNodes) {
        for (const el of tracked) {
          if (node === el || node.contains(el)) problems.push(`removed: ${el.textContent?.slice(0, 40)}`)
        }
      }
    }
    if (state.armed && document.body.textContent?.includes('Query your documents')) {
      problems.push('start screen shown')
    }
  })
  observer.observe(document.body, { childList: true, subtree: true, characterData: true })
  return { problems, state, stop: () => observer.disconnect() }
}

async function askAndFinish(earlier: Message[]) {
  server.rows = [...earlier]
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <ChatView />
    </QueryClientProvider>,
  )
  const textarea = await screen.findByRole('textbox')
  await waitFor(() => expect(textarea).not.toBeDisabled())
  const tracked = earlier.length ? [await screen.findByText(earlier[1].content)] : []
  const watcher = watch(tracked)

  fireEvent.change(textarea, { target: { value: QUESTION } })
  fireEvent.keyDown(textarea, { key: 'Enter' })
  const questionNode = await screen.findByText(QUESTION)
  tracked.push(questionNode)
  watcher.state.armed = true

  act(() => stream.set({ stage: 'generating', content: 'No. The petition lists' }))
  act(() => stream.set({ content: ANSWER }))

  // Done: the saved rows come back only when the held refetch is released.
  server.rows = [...earlier, row('m3', 'user', QUESTION), row('m4', 'assistant', ANSWER)]
  server.hold = { release: () => {} }
  act(() =>
    stream.onDone?.({ messageId: 'm4', content: ANSWER, sources: [], label: null }),
  )
  expect(screen.getByText(ANSWER)).toBeInTheDocument()
  expect(screen.getByText(QUESTION)).toBe(questionNode)

  await act(async () => server.hold?.release())
  await waitFor(() => expect(chatApi.messages).toHaveBeenCalledTimes(2))
  expect(screen.getByText(ANSWER)).toBeInTheDocument()
  watcher.stop()
  return { problems: watcher.problems, questionNode }
}

describe('sending a question', () => {
  beforeEach(() => {
    vi.mocked(chatApi.messages).mockClear()
  })

  it('keeps an existing conversation on screen until the answer is saved', async () => {
    const { problems, questionNode } = await askAndFinish(EARLIER)
    expect(problems).toEqual([])
    expect(screen.getByText(QUESTION)).toBe(questionNode)
    expect(screen.getByText(EARLIER[1].content)).toBeInTheDocument()
  })

  it('never shows the start screen after the first question of a new conversation', async () => {
    const { problems, questionNode } = await askAndFinish([])
    expect(problems).toEqual([])
    expect(screen.getByText(QUESTION)).toBe(questionNode)
  })
})
