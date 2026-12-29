/**
 * An answer rendered as markdown, safely. Answers can quote text from
 * uploaded documents, so raw HTML in them is never rendered (react-markdown
 * escapes it), and the output passes rehype-sanitize's allowlist: no
 * scripts, no event handlers, no images (a document could pull in a remote
 * image), and links only to http, https or mailto addresses. Citation
 * markers [n] become `renderCitation(n)`, so a chip sits where the marker
 * was, inside bold text, lists and tables too.
 */

import type { ReactNode } from 'react'
import ReactMarkdown, { type Components } from 'react-markdown'
import rehypeSanitize, { defaultSchema } from 'rehype-sanitize'
import remarkBreaks from 'remark-breaks'
import remarkGfm from 'remark-gfm'
import { closeOpenBold, normalizeSpaces } from './answerText'
import { normalizeCitations } from './citations'

interface MdNode {
  type: string
  value?: string
  children?: MdNode[]
  data?: Record<string, unknown>
}

const MARKER = /\[(\d+)\]/g

const SCHEMA = {
  ...defaultSchema,
  tagNames: (defaultSchema.tagNames ?? []).filter((tag) => tag !== 'img'),
  attributes: {
    ...defaultSchema.attributes,
    span: [...(defaultSchema.attributes?.span ?? []), 'dataCitation'],
  },
}

/** Split a text node's [n] markers (1 <= n <= count) into citation elements. */
function splitMarkers(text: string, count: number): MdNode[] {
  const out: MdNode[] = []
  let last = 0
  for (const match of text.matchAll(MARKER)) {
    const n = Number(match[1])
    const at = match.index ?? 0
    if (n < 1 || n > count) continue
    if (at > last) out.push({ type: 'text', value: text.slice(last, at) })
    out.push({
      type: 'citation',
      data: { hName: 'span', hProperties: { dataCitation: String(n) } },
      children: [{ type: 'text', value: `[${n}]` }],
    })
    last = at + match[0].length
  }
  if (last < text.length) out.push({ type: 'text', value: text.slice(last) })
  return out
}

/** A remark plugin: citation markers in text (not in code) become elements. */
function remarkCitations(count: number) {
  const walk = (node: MdNode): void => {
    if (!node.children) return
    node.children = node.children.flatMap((child) => {
      if (child.type === 'text' && child.value) return splitMarkers(child.value, count)
      walk(child)
      return [child]
    })
  }
  return () => walk
}

const STYLED: Components = {
  p: ({ node: _node, ...props }) => <p className="mb-2 last:mb-0" {...props} />,
  ul: ({ node: _node, ...props }) => <ul className="mb-2 last:mb-0 list-disc pl-5 space-y-1" {...props} />,
  ol: ({ node: _node, ...props }) => <ol className="mb-2 last:mb-0 list-decimal pl-5 space-y-1" {...props} />,
  strong: ({ node: _node, ...props }) => <strong className="font-semibold text-bright" {...props} />,
  h1: ({ node: _node, ...props }) => <h3 className="mb-2 font-semibold text-bright" {...props} />,
  h2: ({ node: _node, ...props }) => <h3 className="mb-2 font-semibold text-bright" {...props} />,
  h3: ({ node: _node, ...props }) => <h4 className="mb-1.5 font-semibold text-bright" {...props} />,
  code: ({ node: _node, ...props }) => <code className="px-1 rounded bg-void/60 font-mono text-xs" {...props} />,
  pre: ({ node: _node, ...props }) => <pre className="mb-2 p-2 rounded bg-void/60 overflow-x-auto" {...props} />,
  blockquote: ({ node: _node, ...props }) => <blockquote className="mb-2 pl-3 border-l-2 border-border text-subtle" {...props} />,
  table: ({ node: _node, ...props }) => (
    <div className="mb-2 overflow-x-auto">
      <table className="text-xs border-collapse" {...props} />
    </div>
  ),
  th: ({ node: _node, ...props }) => <th className="px-2 py-1 border border-border text-left font-semibold" {...props} />,
  td: ({ node: _node, ...props }) => <td className="px-2 py-1 border border-border align-top" {...props} />,
  a: ({ node: _node, ...props }) => (
    <a className="text-teal underline" target="_blank" rel="noopener noreferrer nofollow" {...props} />
  ),
}

export function AnswerMarkdown({
  content,
  sourceCount = 0,
  renderCitation,
  streaming = false,
}: {
  content: string
  sourceCount?: number
  renderCitation?: (n: number) => ReactNode
  /** A partial answer, still arriving: an unclosed ** is closed. */
  streaming?: boolean
}) {
  const text = normalizeSpaces(normalizeCitations(content))
  const components: Components = {
    ...STYLED,
    span: ({ node: _node, ...props }) => {
      const n = Number((props as Record<string, unknown>)['data-citation'])
      return n && renderCitation ? <>{renderCitation(n)}</> : <span {...props} />
    },
  }
  return (
    <ReactMarkdown
      remarkPlugins={[remarkGfm, remarkBreaks, remarkCitations(sourceCount)]}
      rehypePlugins={[[rehypeSanitize, SCHEMA]]}
      components={components}
    >
      {streaming ? closeOpenBold(text) : text}
    </ReactMarkdown>
  )
}
