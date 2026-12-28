import { useCallback, useRef, useState } from 'react'
import { fetchEventSource } from '@microsoft/fetch-event-source'
import type { AnswerLabel, CitedSource } from '@/api'

export type WarningCode =
  | 'low_confidence'
  | 'no_documents'
  | 'abstention_mismatch'
  | 'summary_truncated'
  | string

export interface StreamWarning {
  code: WarningCode
  message: string
}

export type ThinkingStage =
  | 'analyzing'
  | 'routing'
  | 'retrieving'
  | 'reranking'
  | 'generating'
  | 'summarizing'
  | 'validating'
  | null

interface StreamState {
  streaming: boolean
  stage: ThinkingStage
  intent: string | null
  startedAt: number | null
  content: string
  sources: CitedSource[]
  warnings: StreamWarning[]
  error: string | null
  /** A limit that is not a failure (the demo's daily budget), shown as a notice. */
  notice: string | null
}

/** What a finished stream saved: the answer as shown, and its message id. */
export interface FinishedAnswer {
  messageId: string
  content: string
  sources: CitedSource[]
  label: AnswerLabel | null
}

interface UseSSEReturn extends StreamState {
  start: (url: string, onDone?: (answer: FinishedAnswer) => void) => void
  reset: () => void
  dismissError: () => void
  dismissNotice: () => void
}

/** The server refused the stream before it started (quota, rate limit, access). */
class StreamRefusedError extends Error {}

/** Refusal codes shown as a notice rather than an error. */
const NOTICE_CODES = new Set(['DEMO_DAILY_LIMIT'])

export interface Refusal {
  message: string
  notice: boolean
}

/** User-facing refusal for a non-stream response, preferring the server's own message. */
export async function readRefusal(response: Response): Promise<Refusal> {
  let body: { message?: unknown; error_code?: unknown } | null = null
  try {
    body = await response.json()
  } catch {
    // not JSON: fall through to a message based on the status
  }
  const notice = typeof body?.error_code === 'string' && NOTICE_CODES.has(body.error_code)
  if (typeof body?.message === 'string' && body.message) return { message: body.message, notice }
  return { message: statusMessage(response.status), notice }
}

function statusMessage(status: number): string {
  if (status === 429) return 'Too many requests. Please wait a moment and try again.'
  if (status === 401) return 'Your session has expired. Please sign in again.'
  return `The assistant could not respond (HTTP ${status}).`
}

const initialState: StreamState = {
  streaming: false,
  stage: null,
  intent: null,
  startedAt: null,
  content: '',
  sources: [],
  warnings: [],
  error: null,
  notice: null,
}

export function useSSE(): UseSSEReturn {
  const [state, setState] = useState<StreamState>(initialState)
  const abortRef = useRef<AbortController | null>(null)

  const reset = useCallback(() => {
    abortRef.current?.abort()
    setState(initialState)
  }, [])

  const dismissError = useCallback(() => {
    setState((s) => ({ ...s, error: null }))
  }, [])

  const dismissNotice = useCallback(() => {
    setState((s) => ({ ...s, notice: null }))
  }, [])

  const start = useCallback((url: string, onDone?: (answer: FinishedAnswer) => void) => {
    abortRef.current?.abort()
    const ctrl = new AbortController()
    abortRef.current = ctrl
    // The answer as it stands, for `onDone`: the caller puts it in the
    // message cache before clearing this stream, so it never leaves the screen.
    const answer = { content: '', sources: [] as CitedSource[], label: null as AnswerLabel | null }

    setState({ ...initialState, streaming: true, startedAt: Date.now() })

    const token = localStorage.getItem('access_token')

    fetchEventSource(url, {
      signal: ctrl.signal,
      headers: token ? { Authorization: `Bearer ${token}` } : {},
      // Default is false, which ABORTS the stream when the tab is hidden
      // and silently retries on return — every retry re-sends the GET,
      // which re-saves the user message and restarts the whole pipeline.
      openWhenHidden: true,
      // A closed connection must surface as an error, never auto-retry:
      // retrying this GET has side effects (duplicate user messages).
      // Throwing stops the library's built-in retry loop.
      onclose() {
        setState((s) => {
          if (!s.streaming) return s  // closed after done/error — normal
          return {
            ...s,
            streaming: false,
            stage: null,
            error: s.error ?? 'The connection closed before the answer finished. Please try again.',
          }
        })
        throw new Error('SSE connection closed by server')
      },
      // Errors raised before streaming starts (quota, rate limit, access)
      // arrive as a JSON response. Show the server's message.
      async onopen(response) {
        const type = response.headers.get('content-type') ?? ''
        if (response.ok && type.startsWith('text/event-stream')) return
        const refusal = await readRefusal(response)
        setState((s) => ({
          ...s,
          streaming: false,
          stage: null,
          ...(refusal.notice ? { notice: refusal.message } : { error: refusal.message }),
        }))
        throw new StreamRefusedError(refusal.message)
      },
      onmessage(e) {
        try {
          const event = JSON.parse(e.data)
          switch (event.type) {
            case 'thinking':
              // The server owns stage transitions — trust them verbatim.
              setState((s) => ({ ...s, stage: event.stage ?? null }))
              break
            case 'route':
              setState((s) => ({ ...s, intent: event.intent ?? null }))
              break
            case 'token':
              answer.content += event.content
              setState((s) => ({ ...s, content: s.content + event.content }))
              break
            case 'answer_final':
              // Validator corrected the answer — replace wholesale.
              answer.content = event.content ?? answer.content
              setState((s) => ({ ...s, content: event.content ?? s.content }))
              break
            case 'sources':
              answer.sources = event.sources ?? []
              answer.label = event.label ?? null
              setState((s) => ({ ...s, sources: event.sources }))
              break
            case 'warning':
              setState((s) => ({
                ...s,
                warnings: [
                  ...s.warnings,
                  { code: event.code ?? 'unknown', message: event.message ?? '' },
                ],
              }))
              break
            case 'done':
              setState((s) => ({ ...s, streaming: false, stage: null }))
              ctrl.abort()
              onDone?.({ messageId: event.message_id, ...answer })
              break
            case 'error':
              setState((s) => ({
                ...s,
                streaming: false,
                stage: null,
                error: event.message ?? 'The assistant could not respond.',
              }))
              ctrl.abort()
              break
          }
        } catch {
          // ignore parse errors
        }
      },
      onerror(err) {
        if ((err as Error).name !== 'AbortError' && !(err instanceof StreamRefusedError)) {
          setState((s) => ({
            ...s,
            streaming: false,
            error: 'Stream connection lost. Check that the backend is running and try again.',
          }))
        }
        throw err  // rethrow to stop fetchEventSource retrying
      },
    }).catch(() => {
      // fetchEventSource rejects on abort or onerror — safe to ignore
    })
  }, [])

  return { ...state, start, reset, dismissError, dismissNotice }
}
