/**
 * Text fixes applied before an answer is rendered as markdown.
 */

// gpt-oss writes a narrow no-break space inside values ("Engineer\u202fII",
// "14\u202fMarch\u202f1994"), which many fonts draw so thin that the words
// look joined. Thin, hair and figure spaces do the same.
const NARROW_SPACES = /[\u2007\u2008\u2009\u200A\u202F]/g

/** Replace narrow and thin spaces with ordinary ones. */
export function normalizeSpaces(text: string): string {
  return text.replace(NARROW_SPACES, ' ')
}

/** Text outside code spans and fences, where ** is not markup. */
function prose(text: string): string {
  return text.replace(/```[\s\S]*?(?:```|$)/g, '').replace(/`[^`\n]*`/g, '')
}

/**
 * A streamed answer cut off inside bold text: "the title is **Data Engi".
 * Markdown shows an unclosed ** as two asterisks until the closer arrives,
 * so close it, or drop it while nothing follows it yet.
 */
export function closeOpenBold(text: string): string {
  // The first star of a "**" that has not fully arrived.
  const t = /(^|\s)\*$/.test(text) ? text.slice(0, -1) : text
  const open = (prose(t).match(/\*\*/g) ?? []).length % 2 === 1
  if (!open) return t
  const bare = /\*\*(\s*)$/.exec(t)
  if (bare) return t.slice(0, bare.index) + bare[1]
  // Half of the closer has arrived: "**Data Engineer II*".
  if (/[^*\s]\*$/.test(t)) return `${t}*`
  // A closer must touch the text, so it goes before trailing spaces.
  return t.replace(/(\s*)$/, '**$1')
}
