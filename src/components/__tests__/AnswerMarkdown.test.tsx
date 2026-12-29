/**
 * Answers are markdown: bold, lists and tables render as such, with each
 * citation marker a chip. Answers can quote uploaded documents, so raw HTML,
 * images and unsafe links in them never reach the page.
 */

import { describe, expect, it } from 'vitest'
import { render, screen } from '@testing-library/react'
import { AnswerMarkdown } from '@/components/AnswerMarkdown'

function renderAnswer(content: string, sourceCount = 3) {
  return render(
    <AnswerMarkdown
      content={content}
      sourceCount={sourceCount}
      renderCitation={(n) => <button aria-label={`Source ${n}`}>[{n}]</button>}
    />,
  )
}

describe('AnswerMarkdown', () => {
  it('renders bold text without the asterisks', () => {
    const { container } = renderAnswer(
      'No. The petition lists **Data Engineer II** [1], while the offer letter lists **Senior Data Engineer** [2].',
    )
    expect(container.textContent).not.toContain('**')
    expect([...container.querySelectorAll('strong')].map((s) => s.textContent)).toEqual([
      'Data Engineer II',
      'Senior Data Engineer',
    ])
  })

  it('shows ordinary spaces where the model wrote narrow ones', () => {
    const { container } = renderAnswer('The petition lists **Data Engineer\u202fII** [1].')
    expect(container.querySelector('strong')?.textContent).toBe('Data Engineer II')
  })

  it('shows bold that is still streaming as bold, never as asterisks', () => {
    const { container } = render(<AnswerMarkdown content="No. The petition lists **Data Engi" streaming />)
    expect(container.textContent).not.toContain('*')
    expect(container.querySelector('strong')?.textContent).toBe('Data Engi')
  })

  it('puts a chip where each marker was, also inside bold text and lists', () => {
    renderAnswer('- Petition: **03/14/1995 [1]**\n- Passport: 14/03/1994 【3】')
    expect(screen.getByRole('button', { name: 'Source 1' }).closest('strong')).not.toBeNull()
    expect(screen.getByRole('button', { name: 'Source 3' }).closest('li')).not.toBeNull()
    expect(screen.getAllByRole('listitem')).toHaveLength(2)
  })

  it('leaves a marker without a source as text', () => {
    const { container } = renderAnswer('A claim [9].', 3)
    expect(screen.queryByRole('button')).toBeNull()
    expect(container.textContent).toContain('[9]')
  })

  it('renders a table', () => {
    const { container } = renderAnswer('| Field | Petition |\n| --- | --- |\n| Job title | Data Engineer II [1] |')
    expect(container.querySelectorAll('table td')[1]?.textContent).toContain('Data Engineer II')
    expect(screen.getByRole('button', { name: 'Source 1' })).toBeInTheDocument()
  })

  it('never renders raw HTML, images or event handlers from the answer', () => {
    const { container } = renderAnswer(
      'Text <script>alert(1)</script> and <img src="x" onerror="alert(2)"> and <b onclick="alert(3)">bold</b>\n\n![pixel](https://tracker.example/p.png)',
    )
    expect(container.querySelector('script, img, b, [onerror], [onclick]')).toBeNull()
  })

  it('keeps only safe links, opened in a new tab', () => {
    const { container } = renderAnswer('[bad](javascript:alert(1)) and [good](https://example.com/page)')
    const links = [...container.querySelectorAll('a')]
    expect(links.some((a) => (a.getAttribute('href') ?? '').startsWith('javascript'))).toBe(false)
    const good = links.find((a) => a.textContent === 'good')
    expect(good?.getAttribute('href')).toBe('https://example.com/page')
    expect(good?.getAttribute('rel')).toContain('noopener')
  })
})
