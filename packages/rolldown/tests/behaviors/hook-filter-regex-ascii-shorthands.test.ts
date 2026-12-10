import type { Plugin } from 'rolldown';
import { rolldown, RolldownMagicString } from 'rolldown';
import { describe, expect, test } from 'vitest';

async function transformFilterCalled(re: RegExp, code: string): Promise<boolean> {
  let called = false;
  const virtual: Plugin = {
    name: 'virtual',
    resolveId(id) {
      if (id === 'entry') return id;
    },
    load(id) {
      if (id === 'entry') return code;
    },
  };
  const filtered: Plugin = {
    name: 'filtered',
    transform: {
      filter: { code: re },
      handler(_code, id) {
        if (id === 'entry') {
          called = true;
        }
        return null;
      },
    },
  };
  const bundle = await rolldown({ input: 'entry', plugins: [virtual, filtered] });
  try {
    await bundle.generate({});
  } finally {
    await bundle.close();
  }
  return called;
}

describe('hook filter regex matches JS semantics for ASCII shorthands (#12240)', () => {
  // Each case checks the filter verdict directly against JS `re.test(code)` so
  // both the bug reproductions and their neighboring controls are pinned to V8.
  const cases: Array<[string, RegExp, string, boolean]> = [
    // Reported mismatches from #12240
    ['\\d skips Arabic-Indic digits', /\d{3}/, 'const x = "١٢٣";', false],
    ['\\d matches ASCII digits', /\d{3}/, 'const x = "123";', true],
    ['\\w skips accented letters', /\wa/, 'const x = "éa";', false],
    ['\\w matches ASCII word chars', /\wa/, 'const x = "aa";', true],
    ['\\b treats accented letters as non-word', /\bé/, 'const x = "éa";', false],
    ['\\b sees boundary between ASCII word and accented letter', /\bé/, 'const x = "aé";', true],
    [
      '\\b sees boundary between accented letter and ASCII word',
      /\bnew\s+URL\b/,
      '/* énew URL */',
      true,
    ],

    // Negated forms and character classes
    ['\\D matches Arabic-Indic digits', /"\D+"/, 'const x = "١٢٣";', true],
    ['\\D skips ASCII digits', /"\D+"/, 'const x = "123";', false],
    ['\\W matches accented letters', /"\W"/, 'const x = "é";', true],
    ['\\W skips ASCII word chars', /"\W"/, 'const x = "a";', false],
    ['\\B matches before accented letter at non-word boundary', /"\Bé/, 'const x = "éa";', true],
    ['[\\d] skips Arabic-Indic digits', /[\d]{3}/, 'const x = "١٢٣";', false],
    ['[\\w] skips accented letters', /[\w]a/, 'const x = "éa";', false],
    ['[^\\w] matches accented letters', /"[^\w]"/, 'const x = "é";', true],

    // Escapes and flags
    ['escaped \\\\b matches literal backslash-b', /\\b/, 'const x = "\\\\b";', true],
    ['[\\b] still matches backspace inside character class', /[\b]/, 'const x = "\x08";', true],
    ['[\\b] does not match letter b', /[\b]/, 'const x = "b";', false],
    ['\\w/i without u skips long s', /"\w"/i, 'const x = "\u017f";', false],
    ['\\w/iu includes long s', /"\w"/iu, 'const x = "\u017f";', true],
    ['\\b/iu treats long s as word char', /\b\u017f/iu, 'const x = "\u017fa";', true],
    ['\\b/i without u treats long s as non-word char', /\b\u017f/i, 'const x = "\u017fa";', false],
    ['scoped (?-i:\\w+) under iu skips long s', /"(?-i:\w+)"/iu, 'const x = "\u017f";', false],
    [
      'scoped (?-i:\\w+) under iu matches ASCII words',
      /"(?-i:\w+)"/iu,
      'const x = "abc_123";',
      true,
    ],
    [
      'shorthand after (?-i:...) closes still sees outer iu',
      /"(?-i:\w+)\w"/iu,
      'const x = "a\u017f";',
      true,
    ],
    ['\\s stays Unicode-aware', /\s/, 'const\u00a0x=1;', true],
  ];

  test.each(cases)('%s', async (_label, re, code, expected) => {
    expect(re.test(code)).toBe(expected);
    expect(await transformFilterCalled(re, code)).toBe(expected);
  });
});

test('RolldownMagicString.replace shares ASCII shorthand semantics', () => {
  expect(new RolldownMagicString('١٢٣').replace(/\d{3}/, 'X').toString()).toBe('١٢٣');
  expect(new RolldownMagicString('123').replace(/\d{3}/, 'X').toString()).toBe('X');
  expect(new RolldownMagicString('éa').replace(/\wa/, 'X').toString()).toBe('éa');
  expect(new RolldownMagicString('éfoo-42!').replace(/\b(\w+)-(\d+)\b/i, '$2:$1').toString()).toBe(
    'é42:foo!',
  );
  expect(new RolldownMagicString('éa').replace(/\Bé/, 'X').toString()).toBe('Xa');
  expect(new RolldownMagicString('aé').replace(/\Bé/, 'X').toString()).toBe('aé');
});
