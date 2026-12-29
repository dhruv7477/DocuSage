/**
 * The text fixes applied before an answer is rendered: ordinary spaces in
 * place of narrow ones, and bold that is still arriving shown as bold.
 */

import { describe, expect, it } from 'vitest'
import { closeOpenBold, normalizeSpaces } from '@/components/answerText'

describe('normalizeSpaces', () => {
  it('replaces the narrow no-break space gpt-oss writes inside values', () => {
    expect(normalizeSpaces('Data Engineer\u202fII on 14\u202fMarch\u202f1994')).toBe(
      'Data Engineer II on 14 March 1994',
    )
  })

  it('replaces thin, hair and figure spaces, and keeps other text as it is', () => {
    expect(normalizeSpaces('a\u2009b\u200Ac\u2007d\u2008e')).toBe('a b c d e')
    expect(normalizeSpaces('no\u00a0break, tab\tand\nnewline')).toBe('no\u00a0break, tab\tand\nnewline')
  })
})

describe('closeOpenBold', () => {
  it('closes bold text that is still arriving', () => {
    expect(closeOpenBold('The title is **Data Engi')).toBe('The title is **Data Engi**')
  })

  it('puts the closer before trailing spaces, where markdown accepts it', () => {
    expect(closeOpenBold('The title is **Data Engineer ')).toBe('The title is **Data Engineer** ')
  })

  it('drops an opener with nothing after it yet, and a lone first star', () => {
    expect(closeOpenBold('The title is **')).toBe('The title is ')
    expect(closeOpenBold('The title is *')).toBe('The title is ')
  })

  it('completes a closer of which one star has arrived', () => {
    expect(closeOpenBold('The title is **Data Engineer II*')).toBe('The title is **Data Engineer II**')
  })

  it('leaves balanced bold, italics and code alone', () => {
    const done = 'No. **Data Engineer II** [6], while *the letter* says `a ** b`.'
    expect(closeOpenBold(done)).toBe(done)
    expect(closeOpenBold('Run `x ** 2` now')).toBe('Run `x ** 2` now')
  })
})
