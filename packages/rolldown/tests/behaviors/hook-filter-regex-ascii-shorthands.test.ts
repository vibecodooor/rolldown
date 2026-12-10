import type { Plugin } from 'rolldown';
import { rolldown, RolldownMagicString } from 'rolldown';
import { esmExternalRequirePlugin } from 'rolldown/plugins';
import { describe, expect, test } from 'vitest';

const supportsRegExpModifiers = (() => {
  try {
    new RegExp('(?-i:a)', 'i');
    return true;
  } catch {
    return false;
  }
})();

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

    // `\W` inside character classes under `iu` must not pull `s`/`k` into `\W`,
    // both on the fast path and when `\b` sends the pattern to `regress`.
    ['[^\\W_]+/iu matches ASCII words with s/k', /"[^\W_]+"/iu, 'const x = "desk";', true],
    [
      '[^\\W_]+/iu matches long s and Kelvin sign',
      /"[^\W_]+"/iu,
      'const x = "\u017f\u212a";',
      true,
    ],
    ['[^\\W_]+/iu rejects underscore', /"[^\W_]+"/iu, 'const x = "_";', false],
    ['[\\W_]/iu rejects s and kit', /"[\W_]"/iu, 'const x = "s"; const y = "kit";', false],
    ['[\\W_]/iu matches underscore', /"[\W_]"/iu, 'const x = "_";', true],
    ['\\b[\\W_]/iu rejects s', /"\b[\W_]"/iu, 'const x = "s";', false],
    ['\\b[\\W_]/iu matches underscore', /"\b[\W_]"/iu, 'const x = "_";', true],
    ['\\b[^\\W_]+\\b/iu matches desk', /"\b[^\W_]+\b"/iu, 'const x = "desk";', true],
    ['\\b[^\\W_]+\\b/iu rejects underscore', /"\b[^\W_]+\b"/iu, 'const x = "_";', false],

    // Non-`u` `i` literals, ASCII escapes, and pure-ASCII classes must not fold `s`/`k` onto `ſ`/`K`
    ['\\bstyle\\b/i rejects long s', /\bstyle\b/i, 'const x = "x\u017ftyle";', false],
    ['\\bstyle\\b/i matches Style', /\bstyle\b/i, 'const x = "Style";', true],
    ['\\b[\\x73]tyle\\b/i rejects long s', /\b[\x73]tyle\b/i, 'const x = "x\u017ftyle";', false],
    ['\\b[\\x73]tyle\\b/i matches Style', /\b[\x73]tyle\b/i, 'const x = "Style";', true],
    [
      '\\b[\\u0073]tyle\\b/i rejects long s',
      /\b[\u0073]tyle\b/i,
      'const x = "x\u017ftyle";',
      false,
    ],
    ['\\b[\\u0073]tyle\\b/i matches Style', /\b[\u0073]tyle\b/i, 'const x = "Style";', true],
    ['\\bkey/i rejects Kelvin sign', /\bkey/i, 'const x = "a\u212aey";', false],
    ['\\bkey/i matches Key', /\bkey/i, 'const x = "Key";', true],
    [
      '\\b[sk]ey/i rejects long s and Kelvin sign',
      /\b[sk]ey/i,
      'const x = "x\u017fey a\u212aey";',
      false,
    ],
    [
      'named capture (?<style>style)/i rejects long s',
      /(?<style>style)/i,
      'const x = "\u017ftyle";',
      false,
    ],
    [
      'named capture (?<style>style)/i matches Style',
      /(?<style>style)/i,
      'const x = "Style";',
      true,
    ],

    ['\\s stays Unicode-aware', /\s/, 'const\u00a0x=1;', true],
  ];

  test.each(cases)('%s', async (_label, re, code, expected) => {
    expect(re.test(code)).toBe(expected);
    expect(await transformFilterCalled(re, code)).toBe(expected);
  });

  // RegExp modifiers (`(?-i:...)`) require Node 23+; construct dynamically so
  // loading this file does not fail with a parse error on Node 20 / 22.
  describe.skipIf(!supportsRegExpModifiers)('RegExp modifiers (Node 23+)', () => {
    const modifierCases: Array<[string, string, string, string, boolean]> = [
      [
        'scoped (?-i:\\w+) under iu skips long s',
        '"(?-i:\\w+)"',
        'iu',
        'const x = "\u017f";',
        false,
      ],
      [
        'scoped (?-i:\\w+) under iu matches ASCII words',
        '"(?-i:\\w+)"',
        'iu',
        'const x = "abc_123";',
        true,
      ],
      [
        'shorthand after (?-i:...) closes still sees outer iu',
        '"(?-i:\\w+)\\w"',
        'iu',
        'const x = "a\u017f";',
        true,
      ],
    ];

    test.each(modifierCases)('%s', async (_label, source, flags, code, expected) => {
      const re = new RegExp(source, flags);
      expect(re.test(code)).toBe(expected);
      expect(await transformFilterCalled(re, code)).toBe(expected);
    });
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
  expect(new RolldownMagicString('x\u017ftyle').replace(/\bstyle\b/i, 'X').toString()).toBe(
    'x\u017ftyle',
  );
});

test('esmExternalRequirePlugin duplicate warning uses original regex source and ignores g/d in equality', async () => {
  const logs: string[] = [];
  const bundle = await rolldown({
    input: 'entry',
    external: [/\bfoo\w/, /\bbar\b/iu, /^node:fs$/, /^node:path$/, /^node:url$/],
    plugins: [
      {
        name: 'virtual',
        resolveId(id) {
          if (id === 'entry') return id;
        },
        load(id) {
          if (id === 'entry') return 'export const x = 1;';
        },
      },
      esmExternalRequirePlugin({
        external: [/\bfoo\w/, /\bbar\b/iu, /^node:fs$/g, /^node:path$/d, /^node:url$/i],
      }),
    ],
    onLog(level, log) {
      logs.push(`${level}:${log.message}`);
    },
  });
  try {
    await bundle.generate({});
  } finally {
    await bundle.close();
  }
  expect(logs).toHaveLength(1);
  expect(logs[0]).toContain(
    'Found 4 duplicate external: `/\\bfoo\\w/`, `/\\bbar\\b/iu`, `/^node:fs$/g`, `/^node:path$/d`.',
  );
  expect(logs[0]).not.toContain('/^node:url$/i');
});
