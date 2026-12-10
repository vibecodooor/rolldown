use std::{borrow::Cow, fmt, ops::Range};

use crate::concat_string;

/// Uses `regex` for common JavaScript patterns (rewriting `\b`, `\B`, `\w`,
/// `\W`, `\d`, `\D`, and non-`u` `i` `s`/`k` folding to ECMAScript semantics)
/// and falls back to `regress` for unsupported syntax or flags — such as
/// backreferences, lookaround assertions, `y`/`v` flags, `iu` word boundaries
/// (`\b`/`\B`), and JS-specific character-class constructs (`[\b]`, `[]`/`[^]`,
/// or shorthand ranges).
#[derive(Clone)]
pub struct HybridRegex {
  inner: HybridRegexInner,
  source: Box<str>,
  flags: Box<str>,
}

#[derive(Clone)]
enum HybridRegexInner {
  Optimized(regex::Regex),
  /// `sticky` holds the `y` flag, which `regress` ignores. Only `matches` honors it.
  Ecma {
    regex: regress::Regex,
    sticky: bool,
  },
}

impl fmt::Debug for HybridRegex {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match &self.inner {
      HybridRegexInner::Optimized(regex) => {
        f.debug_tuple("Optimized").field(&regex.as_str()).finish()
      }
      // `regress::Regex`'s derived formatter walks its compiled instruction program. Apart from
      // producing noisy output, calling it retains every instruction's formatter in release builds.
      HybridRegexInner::Ecma { .. } => f.write_str("Ecma(..)"),
    }
  }
}

/// An iterator over matches from the ECMAScript fallback engine.
#[derive(Debug)]
pub struct HybridMatches<'regex, 'text>(regress::Matches<'regex, 'text>);

/// A match from the ECMAScript fallback engine.
#[derive(Debug, Clone)]
pub struct HybridMatch(regress::Match);

impl Iterator for HybridMatches<'_, '_> {
  type Item = HybridMatch;

  #[inline(never)]
  fn next(&mut self) -> Option<Self::Item> {
    self.0.next().map(HybridMatch)
  }
}

impl HybridMatch {
  pub fn range(&self) -> &Range<usize> {
    &self.0.range
  }

  pub fn group_count(&self) -> usize {
    1 + self.0.captures.len()
  }

  pub fn group(&self, index: usize) -> Option<Range<usize>> {
    self.0.group(index)
  }
}

// Convenience conversion for tests.
impl From<&str> for HybridRegex {
  fn from(pattern: &str) -> Self {
    HybridRegex::new(pattern).unwrap_or_else(|err| {
      panic!("failed to create HybridRegex from {pattern}, error details: {err}")
    })
  }
}
impl HybridRegex {
  #[inline(never)]
  pub fn new(pattern: &str) -> anyhow::Result<Self> {
    Self::with_flags(pattern, "")
  }

  pub fn from_optimized(regex: regex::Regex) -> Self {
    let source = regex.as_str().into();
    Self { inner: HybridRegexInner::Optimized(regex), source, flags: "".into() }
  }

  #[inline(never)]
  pub fn new_ecma(pattern: &str) -> anyhow::Result<Self> {
    let regex = regress::Regex::new(pattern)?;
    Ok(Self {
      inner: HybridRegexInner::Ecma { regex, sticky: false },
      source: pattern.into(),
      flags: "".into(),
    })
  }

  #[inline(never)]
  pub fn with_flags(pattern: &str, flags: &str) -> anyhow::Result<Self> {
    // `g` and `d` do not change what `matches` / `replace` / `replace_all` return
    // (`regress` ignores them too), but they make `regex::Regex::new` fail. Drop
    // them so that patterns such as Vite's `/…/dg` code filters use the `regex`
    // crate. `y`, `v` and unknown flags stay on `regress`.
    if let Some(engine_flags) = flags_for_regex_crate(flags)
      && let Some(regex_pattern) = build_regex_crate_pattern(pattern, &engine_flags)
      && let Ok(reg) = regex::Regex::new(&regex_pattern)
    {
      return Ok(Self {
        inner: HybridRegexInner::Optimized(reg),
        source: pattern.into(),
        flags: flags.into(),
      });
    }
    let ecma_pattern = rewrite_ecma_pattern_for_regress(pattern, flags);
    let regex = regress::Regex::with_flags(&ecma_pattern, flags)?;
    Ok(Self {
      inner: HybridRegexInner::Ecma { regex, sticky: flags.contains('y') },
      source: pattern.into(),
      flags: flags.into(),
    })
  }

  pub fn as_optimized(&self) -> Option<&regex::Regex> {
    match &self.inner {
      HybridRegexInner::Optimized(regex) => Some(regex),
      HybridRegexInner::Ecma { .. } => None,
    }
  }

  /// Returns matches from the ECMAScript fallback, or `None` when this regex
  /// uses the optimized engine.
  // Keep every call into regress behind an out-of-line boundary. Its public
  // matching entry points are inline and would otherwise copy the executor
  // into each crate using HybridRegex.
  #[inline(never)]
  pub fn find_from<'regex, 'text>(
    &'regex self,
    text: &'text str,
    start: usize,
  ) -> Option<HybridMatches<'regex, 'text>> {
    match &self.inner {
      HybridRegexInner::Optimized(_) => None,
      HybridRegexInner::Ecma { regex, .. } => Some(HybridMatches(regex.find_from(text, start))),
    }
  }

  pub fn regex_pattern(&self) -> Option<&str> {
    match &self.inner {
      HybridRegexInner::Optimized(regex) => Some(regex.as_str()),
      HybridRegexInner::Ecma { .. } => None,
    }
  }

  /// Returns the original `(source, flags)` used to construct this regex.
  pub fn source_and_flags(&self) -> (&str, &str) {
    (&self.source, &self.flags)
  }

  pub fn matches(&self, text: &str) -> bool {
    match &self.inner {
      HybridRegexInner::Optimized(regex) => regex.is_match(text),
      HybridRegexInner::Ecma { .. } => self.matches_ecma(text),
    }
  }

  pub fn replace<'a>(&self, haystack: &'a str, replacement: &str) -> Cow<'a, str> {
    match &self.inner {
      HybridRegexInner::Optimized(regex) => regex.replace(haystack, replacement),
      HybridRegexInner::Ecma { .. } => {
        // `regress` uses regex-crate-style replacement tokens, not full
        // `String.prototype.replace` semantics. Numbered captures match JS and
        // are what Vite aliases rely on.
        self.replace_ecma(haystack, replacement)
      }
    }
  }

  pub fn replace_all<'a>(&self, haystack: &'a str, replacement: &str) -> Cow<'a, str> {
    match &self.inner {
      HybridRegexInner::Optimized(regex) => regex.replace_all(haystack, replacement),
      HybridRegexInner::Ecma { .. } => self.replace_all_ecma(haystack, replacement),
    }
  }

  #[inline(never)]
  fn matches_ecma(&self, text: &str) -> bool {
    let HybridRegexInner::Ecma { sticky, .. } = self.inner else { unreachable!() };
    self
      .find_from(text, 0)
      .and_then(|mut matches| matches.next())
      .is_some_and(|m| !sticky || m.range().start == 0)
  }

  #[inline(never)]
  fn replace_ecma<'a>(&self, haystack: &'a str, replacement: &str) -> Cow<'a, str> {
    let HybridRegexInner::Ecma { regex, .. } = &self.inner else { unreachable!() };
    let Some(mut matches) = self.find_from(haystack, 0) else { unreachable!() };
    if matches.next().is_none() {
      return Cow::Borrowed(haystack);
    }
    Cow::Owned(regex.replace(haystack, replacement))
  }

  #[inline(never)]
  fn replace_all_ecma<'a>(&self, haystack: &'a str, replacement: &str) -> Cow<'a, str> {
    let HybridRegexInner::Ecma { regex, .. } = &self.inner else { unreachable!() };
    let Some(mut matches) = self.find_from(haystack, 0) else { unreachable!() };
    if matches.next().is_none() {
      return Cow::Borrowed(haystack);
    }
    Cow::Owned(regex.replace_all(haystack, replacement))
  }

  #[cfg(test)]
  fn uses_ecma(&self) -> bool {
    matches!(self.inner, HybridRegexInner::Ecma { .. })
  }
}

/// Flags to hand to the `regex` crate, or `None` when the ECMAScript engine
/// is required. See [`HybridRegex::with_flags`].
fn flags_for_regex_crate(flags: &str) -> Option<String> {
  let mut out = String::with_capacity(flags.len());
  for c in flags.chars() {
    match c {
      'g' | 'd' => {}
      'i' | 'm' | 's' | 'u' => out.push(c),
      _ => return None,
    }
  }
  Some(out)
}

/// Builds a `regex`-crate pattern with ECMAScript semantics for CRLF, the
/// ASCII-only shorthands (`\b`, `\B`, `\w`, `\W`, `\d`, `\D`), and non-`u` `i`
/// folding of `s`/`k`, or returns `None` to fall back to `regress`.
///
/// With `unicode-perl` enabled, `regex` makes `\b`, `\w`, and `\d` Unicode-aware.
/// In JS: `\d`/`\D` are ASCII; `\w`/`\W` are ASCII except under active `iu`
/// (which adds `ſ`/`K` and stays on `regex` wrapped in `(?-i:...)` so `regex`
/// skips case-folding the negated set); `\b`/`\B` are ASCII except under active
/// `iu` (which falls back to `regress`); and non-`u` `i` does not fold `s`/`k`
/// onto `ſ`/`K`. Effective `i` is tracked per group for ES2025 modifiers.
fn build_regex_crate_pattern(pattern: &str, engine_flags: &str) -> Option<String> {
  let has_u = engine_flags.contains('u');
  let mut current_i = engine_flags.contains('i');

  // ECMAScript treats CRLF as a line break like LF (`(?R)`).
  if !pattern.contains('\\')
    && !pattern.contains('[')
    && (has_u || (!current_i && !pattern.contains("(?")))
  {
    return Some(concat_string!("(?R", engine_flags, ")", pattern));
  }

  let mut i_stack = Vec::new();
  let mut out = String::with_capacity(4 + engine_flags.len() + pattern.len());
  out.push_str("(?R");
  out.push_str(engine_flags);
  out.push(')');

  let bytes = pattern.as_bytes();
  let mut i = 0;
  let mut last_copied = 0;

  while i < bytes.len() {
    match bytes[i] {
      b'\\' => {
        if i + 1 >= bytes.len() {
          break;
        }
        let iu = has_u && current_i;
        let replacement = match bytes[i + 1] {
          b'b' if !iu => Some(("(?-u:\\b)", 2)),
          b'B' if !iu => Some(("(?-u:\\B)", 2)),
          b'b' | b'B' => return None,
          b'w' => Some((
            if iu {
              "(?-i:[0-9A-Za-z_\\u{17F}\\u{212A}])"
            } else if current_i {
              "(?-i:[0-9A-Za-z_])"
            } else {
              "[0-9A-Za-z_]"
            },
            2,
          )),
          b'W' => Some((
            if iu {
              "(?-i:[^0-9A-Za-z_\\u{17F}\\u{212A}])"
            } else if current_i {
              "(?-i:[^0-9A-Za-z_])"
            } else {
              "[^0-9A-Za-z_]"
            },
            2,
          )),
          b'd' => Some(("[0-9]", 2)),
          b'D' => Some((if current_i { "(?-i:[^0-9])" } else { "[^0-9]" }, 2)),
          b'x' | b'u' if !has_u && current_i => parse_hex_sk_escape(bytes, i),
          _ => None,
        };
        if let Some((repl, len)) = replacement {
          out.push_str(&pattern[last_copied..i]);
          out.push_str(repl);
          i += len;
          last_copied = i;
        } else {
          i = skip_escape(pattern, i, false);
        }
      }
      b'[' => {
        out.push_str(&pattern[last_copied..i]);
        i = rewrite_char_class(pattern, i, has_u, current_i, &mut out)?;
        last_copied = i;
      }
      b'(' => i = step_group(bytes, i, &mut current_i, &mut i_stack)?,
      b')' => {
        if let Some(prev_i) = i_stack.pop() {
          current_i = prev_i;
        }
        i += 1;
      }
      b's' | b'S' | b'k' | b'K' if !has_u && current_i => {
        out.push_str(&pattern[last_copied..i]);
        out.push_str(if matches!(bytes[i], b's' | b'S') { "(?-i:[sS])" } else { "(?-i:[kK])" });
        i += 1;
        last_copied = i;
      }
      _ => i += 1,
    }
  }

  out.push_str(&pattern[last_copied..]);
  Some(out)
}

fn hex_digit(b: u8) -> Option<u8> {
  match b {
    b'0'..=b'9' => Some(b - b'0'),
    b'a'..=b'f' => Some(b - b'a' + 10),
    b'A'..=b'F' => Some(b - b'A' + 10),
    _ => None,
  }
}

fn parse_hex_byte(bytes: &[u8], pos: usize) -> Option<u8> {
  Some((hex_digit(*bytes.get(pos)?)? << 4) | hex_digit(*bytes.get(pos + 1)?)?)
}

fn scan_braced(bytes: &[u8], pos: usize, pred: fn(&u8) -> bool) -> Option<usize> {
  if bytes.get(pos) != Some(&b'{') {
    return None;
  }
  let mut j = pos + 1;
  while j < bytes.len() && pred(&bytes[j]) {
    j += 1;
  }
  (j > pos + 1 && bytes.get(j) == Some(&b'}')).then_some(j + 1)
}

fn parse_hex_sk_escape(bytes: &[u8], pos: usize) -> Option<(&'static str, usize)> {
  let (val, len) = match bytes[pos + 1] {
    b'x' => (parse_hex_byte(bytes, pos + 2)?, 4),
    b'u' if bytes.get(pos + 2) == Some(&b'0') && bytes.get(pos + 3) == Some(&b'0') => {
      (parse_hex_byte(bytes, pos + 4)?, 6)
    }
    _ => return None,
  };
  let repl = match val {
    b's' | b'S' => "(?-i:[sS])",
    b'k' | b'K' => "(?-i:[kK])",
    _ => return None,
  };
  Some((repl, len))
}

fn skip_escape(pattern: &str, pos: usize, in_class: bool) -> usize {
  let bytes = pattern.as_bytes();
  let Some(&next) = bytes.get(pos + 1) else {
    return bytes.len();
  };
  match next {
    b'x' if parse_hex_byte(bytes, pos + 2).is_some() => pos + 4,
    b'u' => scan_braced(bytes, pos + 2, u8::is_ascii_hexdigit).unwrap_or_else(|| {
      if parse_hex_byte(bytes, pos + 2).is_some() && parse_hex_byte(bytes, pos + 4).is_some() {
        pos + 6
      } else {
        pos + 2
      }
    }),
    b'p' | b'P' => {
      scan_braced(bytes, pos + 2, |&b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'='))
        .unwrap_or(pos + 2)
    }
    b'k' if !in_class && bytes.get(pos + 2) == Some(&b'<') => {
      pattern[pos + 3..].find('>').map_or(pos + 2, |rel| pos + 3 + rel + 1)
    }
    b'c' if bytes.get(pos + 2).is_some_and(u8::is_ascii_alphabetic) => pos + 3,
    _ => pos + 1 + pattern[pos + 1..].chars().next().map_or(1, char::len_utf8),
  }
}

/// Tracks `i` across `(` groups (named captures, scoped modifiers, and inline
/// toggles). Returns `None` on invalid modifier syntax so `regress` reports it.
fn step_group(
  bytes: &[u8],
  open_pos: usize,
  current_i: &mut bool,
  i_stack: &mut Vec<bool>,
) -> Option<usize> {
  if bytes.get(open_pos + 1) != Some(&b'?') {
    i_stack.push(*current_i);
    return Some(open_pos + 1);
  }
  let name_start = if bytes.get(open_pos + 2) == Some(&b'<')
    && !matches!(bytes.get(open_pos + 3), Some(b'=' | b'!'))
  {
    Some(open_pos + 3)
  } else if bytes.get(open_pos + 2) == Some(&b'P') && bytes.get(open_pos + 3) == Some(&b'<') {
    Some(open_pos + 4)
  } else {
    None
  };
  if let Some(start) = name_start {
    i_stack.push(*current_i);
    return Some(
      bytes[start..].iter().position(|&b| b == b'>').map_or(open_pos + 1, |rel| start + rel + 1),
    );
  }

  let (mut j, mut saw_dash, mut saw_flag, mut i_override) = (open_pos + 2, false, false, None);
  while j < bytes.len() {
    match bytes[j] {
      b'i' => {
        if i_override.is_some() {
          return None;
        }
        i_override = Some(!saw_dash);
        saw_flag = true;
        j += 1;
      }
      b'm' | b's' | b'u' | b'R' | b'U' | b'x' => {
        saw_flag = true;
        j += 1;
      }
      b'-' => {
        if saw_dash {
          return None;
        }
        saw_dash = true;
        j += 1;
      }
      b':' => {
        i_stack.push(*current_i);
        if let Some(v) = i_override {
          *current_i = v;
        }
        return Some(j + 1);
      }
      b')' if saw_flag => {
        if let Some(v) = i_override {
          *current_i = v;
        }
        return Some(j + 1);
      }
      _ => break,
    }
  }
  i_stack.push(*current_i);
  Some(open_pos + 1)
}

/// Complement of `[0-9A-Za-z_\u{17F}\u{212A}]` for `regress` under `iu`,
/// avoiding `regress` 0.12's bug where case-folding `[\W]` pulls in `s`/`k`.
const REGRESS_IU_NON_WORD_RANGES: &str =
  r"\x00-\x2F\x3A-\x40\x5B-\x5E\x60\x7B-\u017E\u0180-\u2129\u212B-\u{10FFFF}";

fn rewrite_ecma_pattern_for_regress<'a>(pattern: &'a str, flags: &str) -> Cow<'a, str> {
  if !flags.contains('u')
    || flags.contains('v')
    || !pattern.contains("\\W")
    || !pattern.contains('[')
    || (!flags.contains('i') && !pattern.contains("(?"))
  {
    return Cow::Borrowed(pattern);
  }

  let bytes = pattern.as_bytes();
  let mut current_i = flags.contains('i');
  let mut i_stack = Vec::new();
  let mut out: Option<String> = None;
  let (mut last_copied, mut i) = (0, 0);

  while i < bytes.len() {
    match bytes[i] {
      b'\\' => i = skip_escape(pattern, i, false),
      b'(' => {
        let Some(next) = step_group(bytes, i, &mut current_i, &mut i_stack) else {
          return Cow::Borrowed(pattern);
        };
        i = next;
      }
      b')' => {
        if let Some(prev_i) = i_stack.pop() {
          current_i = prev_i;
        }
        i += 1;
      }
      b'[' => {
        let mut pos = i + 1 + usize::from(bytes.get(i + 1) == Some(&b'^'));
        let scan_atom = |p: usize| {
          if bytes[p] == b'\\' {
            skip_escape(pattern, p, true)
          } else {
            p + pattern[p..].chars().next().map_or(1, char::len_utf8)
          }
        };
        while pos < bytes.len() && bytes[pos] != b']' {
          let atom_start = pos;
          let is_non_word = bytes[pos] == b'\\' && bytes.get(pos + 1) == Some(&b'W');
          let atom_end = scan_atom(pos);
          // Leave `lhs-rhs` ranges untouched so `[\W-a]/iu` still errors in `regress`.
          if bytes.get(atom_end) == Some(&b'-')
            && bytes.get(atom_end + 1).is_some_and(|&b| b != b']')
          {
            pos = scan_atom(atom_end + 1);
          } else {
            if is_non_word && current_i {
              let buf = out.get_or_insert_with(|| String::with_capacity(pattern.len() + 64));
              buf.push_str(&pattern[last_copied..atom_start]);
              buf.push_str(REGRESS_IU_NON_WORD_RANGES);
              last_copied = atom_end;
            }
            pos = atom_end;
          }
        }
        i = (pos + 1).min(bytes.len());
      }
      _ => i += 1,
    }
  }

  match out {
    Some(mut buf) => {
      buf.push_str(&pattern[last_copied..]);
      Cow::Owned(buf)
    }
    None => Cow::Borrowed(pattern),
  }
}

#[derive(Clone, Copy)]
enum ClassAtom {
  Word,
  NonWord,
  Digit,
  NonDigit,
  Ascii(u8),
  CaseInvariant,
  Other,
}

impl ClassAtom {
  fn is_shorthand(self) -> bool {
    matches!(self, Self::Word | Self::NonWord | Self::Digit | Self::NonDigit)
  }
}

fn range_touches_s_or_k(lo: u8, hi: u8) -> bool {
  b"KSks".iter().any(|&c| lo <= c && c <= hi)
}

/// Appends the opposite-case ASCII letter ranges for `lo..=hi` (plus `ſ`/`K`
/// under `iu`) inside a nested `[...]` class so a single folded letter cannot
/// start a range with a following `-`.
fn push_folded_ascii_range(lo: u8, hi: u8, iu: bool, out: &mut String) {
  let mut opened = false;
  for (start, end) in [(b'A', b'Z'), (b'a', b'z')] {
    if lo <= end && hi >= start {
      if !opened {
        out.push('[');
        opened = true;
      }
      let f_lo = lo.max(start) ^ 0x20;
      let f_hi = hi.min(end) ^ 0x20;
      out.push(f_lo as char);
      if f_lo < f_hi {
        out.push('-');
        out.push(f_hi as char);
      }
    }
  }
  if opened && iu {
    if (lo <= b'S' && hi >= b'S') || (lo <= b's' && hi >= b's') {
      out.push_str("\\u{17F}");
    }
    if (lo <= b'K' && hi >= b'K') || (lo <= b'k' && hi >= b'k') {
      out.push_str("\\u{212A}");
    }
  }
  if opened {
    out.push(']');
  }
}

/// Parses one ECMAScript `ClassAtom` inside `[...]`, or returns `None` to fall
/// back to `regress` (unescaped `[`, `[\b]`/`[\B]`, or incomplete/JS-specific escapes).
fn parse_class_atom(pattern: &str, pos: usize, has_u: bool) -> Option<(ClassAtom, usize)> {
  let bytes = pattern.as_bytes();
  match bytes[pos] {
    b'[' => None,
    b'\\' => match *bytes.get(pos + 1)? {
      b'w' => Some((ClassAtom::Word, pos + 2)),
      b'W' => Some((ClassAtom::NonWord, pos + 2)),
      b'd' => Some((ClassAtom::Digit, pos + 2)),
      b'D' => Some((ClassAtom::NonDigit, pos + 2)),
      b'b' | b'B' | b'U' | b'c' => None,
      b's' | b'S' | b'n' | b'r' | b't' | b'f' | b'v' => Some((ClassAtom::CaseInvariant, pos + 2)),
      b'x' => {
        let val = parse_hex_byte(bytes, pos + 2)?;
        Some((if val.is_ascii() { ClassAtom::Ascii(val) } else { ClassAtom::Other }, pos + 4))
      }
      b'u' => {
        if has_u && let Some(end) = scan_braced(bytes, pos + 2, u8::is_ascii_hexdigit) {
          let kind = u32::from_str_radix(&pattern[pos + 3..end - 1], 16)
            .ok()
            .and_then(|cp| u8::try_from(cp).ok())
            .filter(u8::is_ascii)
            .map_or(ClassAtom::Other, ClassAtom::Ascii);
          return Some((kind, end));
        }
        let hi = parse_hex_byte(bytes, pos + 2)?;
        let lo = parse_hex_byte(bytes, pos + 4)?;
        let kind = if hi == 0 && lo.is_ascii() { ClassAtom::Ascii(lo) } else { ClassAtom::Other };
        Some((kind, pos + 6))
      }
      b'p' | b'P' => {
        if !has_u {
          return None;
        }
        let end = scan_braced(bytes, pos + 2, |&b| {
          b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'=')
        })?;
        Some((ClassAtom::Other, end))
      }
      c if c.is_ascii() && !c.is_ascii_alphanumeric() => Some((ClassAtom::Ascii(c), pos + 2)),
      _ => {
        let len = pattern[pos + 1..].chars().next().map_or(1, char::len_utf8);
        Some((ClassAtom::Other, pos + 1 + len))
      }
    },
    b if b.is_ascii() => Some((ClassAtom::Ascii(b), pos + 1)),
    _ => {
      let len = pattern[pos..].chars().next().map_or(1, char::len_utf8);
      Some((ClassAtom::Other, pos + len))
    }
  }
}

/// Rewrites an ECMAScript character class starting at `class_start` (`'['`)
/// into `out`, returning the byte offset after `']'`, or `None` for `regress`.
fn rewrite_char_class(
  pattern: &str,
  class_start: usize,
  has_u: bool,
  i_active: bool,
  out: &mut String,
) -> Option<usize> {
  let bytes = pattern.as_bytes();
  let mut pos = class_start + 1;
  let out_class_start = out.len();
  out.push('[');
  if bytes.get(pos) == Some(&b'^') {
    out.push('^');
    pos += 1;
  }
  // Unclosed `[` or JS empty (`[]`) / any-char (`[^]`) class.
  if pos >= bytes.len() || bytes[pos] == b']' {
    return None;
  }

  let iu = has_u && i_active;
  let non_u_i = !has_u && i_active;
  let mut needs_no_icase = false;
  let mut all_ascii_foldable = true;

  while pos < bytes.len() && bytes[pos] != b']' {
    // Rust `regex` treats `--`, `&&`, and `~~` inside `[...]` as set operators.
    if matches!(bytes[pos], b'&' | b'~' | b'-') && bytes.get(pos + 1) == Some(&bytes[pos]) {
      return None;
    }

    let atom_start = pos;
    let (atom, atom_end) = parse_class_atom(pattern, pos, has_u)?;

    if bytes.get(atom_end) == Some(&b'-') && bytes.get(atom_end + 1).is_some_and(|&b| b != b']') {
      if bytes[atom_start] == b'-' || bytes[atom_end + 1] == b'-' {
        return None;
      }
      let (rhs, rhs_end) = parse_class_atom(pattern, atom_end + 1, has_u)?;
      if atom.is_shorthand() || rhs.is_shorthand() {
        return None;
      }
      out.push_str(&pattern[atom_start..rhs_end]);
      if i_active {
        match (atom, rhs) {
          (ClassAtom::Ascii(lo), ClassAtom::Ascii(hi)) if lo <= hi => {
            needs_no_icase |= non_u_i && range_touches_s_or_k(lo, hi);
            push_folded_ascii_range(lo, hi, iu, out);
          }
          _ => all_ascii_foldable = false,
        }
      }
      pos = rhs_end;
    } else {
      match atom {
        ClassAtom::Word => {
          out.push_str(if iu { "[0-9A-Za-z_\\u{17F}\\u{212A}]" } else { "[0-9A-Za-z_]" });
          needs_no_icase |= non_u_i;
        }
        ClassAtom::NonWord => {
          out.push_str(if iu { "[^0-9A-Za-z_\\u{17F}\\u{212A}]" } else { "[^0-9A-Za-z_]" });
          needs_no_icase |= i_active;
        }
        ClassAtom::Digit => out.push_str("[0-9]"),
        ClassAtom::NonDigit => {
          out.push_str("[^0-9]");
          needs_no_icase |= i_active;
        }
        ClassAtom::Ascii(b) => {
          out.push_str(&pattern[atom_start..atom_end]);
          if i_active && b.is_ascii_alphabetic() {
            needs_no_icase |= non_u_i && matches!(b, b's' | b'S' | b'k' | b'K');
            push_folded_ascii_range(b, b, iu, out);
          }
        }
        ClassAtom::CaseInvariant => out.push_str(&pattern[atom_start..atom_end]),
        ClassAtom::Other => {
          all_ascii_foldable = false;
          out.push_str(&pattern[atom_start..atom_end]);
        }
      }
      pos = atom_end;
    }
  }

  if pos >= bytes.len() {
    return None;
  }
  out.push(']');

  // Disable `i` around pure-ASCII classes when every item has been explicitly
  // case-folded above: under non-`u` `i` this prevents `s`/`k` -> `ſ`/`K`;
  // under `iu` this avoids `regex` case-folding the large `\W`/`\D` negated set.
  if needs_no_icase && all_ascii_foldable {
    out.insert_str(out_class_start, "(?-i:");
    out.push(')');
  }

  Some(pos + 1)
}

#[cfg(test)]
mod test {
  use crate::js_regex::HybridRegex;

  #[test]
  fn with_flags() {
    let reg = HybridRegex::with_flags("a", "i").unwrap();
    assert!(reg.matches("A"));

    let reg = HybridRegex::new("a").unwrap();
    assert!(!reg.matches("A"));
  }

  #[test]
  fn sticky_matches_only_at_start() {
    let reg = HybridRegex::with_flags("external-", "y").unwrap();
    assert!(reg.uses_ecma());
    assert!(reg.matches("external-first"));
    assert!(!reg.matches("prefix-external-fourth"));
  }

  #[test]
  fn regress_replace_all() {
    let reg = HybridRegex::new(r"\d+(?!\d)").unwrap();
    assert!(reg.uses_ecma());
    assert_eq!(reg.replace_all("111aa111", "1"), "1aa1");
  }

  #[test]
  fn ecma_replace_expands_replacement_tokens() {
    let reg = HybridRegex::new(r"^@app(?!/(?:excluded))(/.*)?$").unwrap();
    assert!(reg.uses_ecma());
    assert_eq!(reg.replace("@app/utils", "/abs/src/app$1"), "/abs/src/app/utils");

    let reg = HybridRegex::new(r"(foo)(?!bar)").unwrap();
    assert!(reg.uses_ecma());
    assert_eq!(reg.replace("foo baz", "$0:$$:$1:$2"), "foo:$:foo: baz");
  }

  #[test]
  fn ecma_replace_all_expands_replacement_tokens() {
    let reg = HybridRegex::new(r"(\d+)(?=px)").unwrap();
    assert!(reg.uses_ecma());
    assert_eq!(reg.replace_all("10px 20px", "$1rem"), "10rempx 20rempx");
  }

  #[test]
  fn source_and_flags_tell_flags_apart() {
    let plain = HybridRegex::with_flags("a", "").unwrap();
    let insensitive = HybridRegex::with_flags("a", "i").unwrap();
    assert_eq!(plain.source_and_flags(), ("a", ""));
    assert_eq!(insensitive.source_and_flags(), ("a", "i"));
    assert_ne!(plain.source_and_flags(), insensitive.source_and_flags());

    // Rewritten optimized patterns keep the original user source and flags.
    let rewritten = HybridRegex::with_flags(r"\bfoo\w", "i").unwrap();
    assert!(!rewritten.uses_ecma());
    assert_eq!(rewritten.source_and_flags(), (r"\bfoo\w", "i"));

    let ecma = HybridRegex::with_flags("a(?=b)", "i").unwrap();
    assert!(ecma.uses_ecma());
    assert_eq!(ecma.source_and_flags(), ("a(?=b)", "i"));
    let ecma_global = HybridRegex::with_flags("a(?=b)", "ig").unwrap();
    assert_ne!(ecma.source_and_flags(), ecma_global.source_and_flags());
  }

  #[test]
  fn js_regex_compat_dot() {
    let dot_reg = HybridRegex::new(".").unwrap();
    assert!(!dot_reg.matches("\n"));
    assert!(!dot_reg.matches("\r\n"));
    // assert!(!dot_reg.matches("\u{2028}")); // FIXME: LINE SEPARATOR should not match
    // assert!(!dot_reg.matches("\u{2029}")); // FIXME: PARAGRAPH SEPARATOR should not match
    let dots_reg = HybridRegex::with_flags(".", "s").unwrap();
    assert!(dots_reg.matches("\n"));
    assert!(dots_reg.matches("\r\n"));
    assert!(dots_reg.matches("\u{2028}"));
    assert!(dots_reg.matches("\u{2029}"));
  }

  #[test]
  fn js_regex_compat_multiline() {
    let reg = HybridRegex::with_flags("a$", "m").unwrap();
    assert!(reg.matches("a\n"));
    assert!(reg.matches("a\r\n"));
  }

  #[test]
  fn global_and_has_indices_flags_use_the_fast_engine() {
    // Vite's build-import-analysis / worker filters are `/…/dg`. `g` and `d`
    // must not push an otherwise-supported pattern onto `regress`.
    let reg = HybridRegex::with_flags("import\\.meta\\.url", "dg").unwrap();
    assert!(!reg.uses_ecma());
    assert!(reg.matches("new URL('./x', import.meta.url)"));
    assert!(!reg.matches("no meta url here"));

    // `i` still applies when combined with the irrelevant flags.
    let reg = HybridRegex::with_flags("abc", "gid").unwrap();
    assert!(!reg.uses_ecma());
    assert!(reg.matches("ABC"));
  }

  #[test]
  fn vite_import_meta_url_code_filters_use_the_fast_engine() {
    // Exact patterns from Vite's `assetImportMetaUrlRE` / `workerImportMetaUrlRE`.
    let asset = HybridRegex::with_flags(
      "\\bnew\\s+URL\\s*\\(\\s*('[^']+'|\"[^\"]+\"|`[^`]+`)\\s*,\\s*import\\.meta\\.url\\s*(?:,\\s*)?\\)",
      "dg",
    )
    .unwrap();
    assert!(!asset.uses_ecma());
    assert!(asset.regex_pattern().unwrap().contains("(?-u:\\b)"));
    assert!(asset.matches("const u = new URL('./a.png', import.meta.url)"));
    assert!(asset.matches("new URL(`./a.png`, import.meta.url)"));
    assert!(asset.matches("énew URL('./a.png', import.meta.url)"));
    assert!(!asset.matches("const u = new URL('./a.png', other.url)"));
    assert!(!asset.matches("function newURL() { return import.meta.url }"));

    let worker = HybridRegex::with_flags(
      "\\bnew\\s+(?:Worker|SharedWorker)\\s*\\(\\s*(new\\s+URL\\s*\\(\\s*('[^']+'|\"[^\"]+\"|`[^`]+`)\\s*,\\s*import\\.meta\\.url\\s*(?:,\\s*)?\\))",
      "dg",
    )
    .unwrap();
    assert!(!worker.uses_ecma());
    assert!(worker.matches("new Worker(new URL('./w.js', import.meta.url))"));
    assert!(worker.matches("new SharedWorker(new URL('./w.js', import.meta.url))"));
    assert!(!worker.matches("new Worker('./w.js')"));
  }

  #[test]
  fn sticky_and_unicode_sets_still_use_ecma() {
    assert!(HybridRegex::with_flags("a", "y").unwrap().uses_ecma());
    assert!(HybridRegex::with_flags("a", "dy").unwrap().uses_ecma());
    assert!(HybridRegex::with_flags("[\\p{ASCII}]", "v").unwrap().uses_ecma());
  }

  type RegexCase<'a> = (&'a str, &'a str, bool, &'a [&'a str], &'a [&'a str]);

  fn check_cases(cases: &[RegexCase<'_>]) {
    for &(pat, flags, expect_ecma, yes, no) in cases {
      let reg = HybridRegex::with_flags(pat, flags).unwrap();
      assert_eq!(reg.uses_ecma(), expect_ecma, "/{pat}/{flags} engine mismatch");
      for s in yes {
        assert!(reg.matches(s), "/{pat}/{flags} should match {s:?}");
      }
      for s in no {
        assert!(!reg.matches(s), "/{pat}/{flags} should not match {s:?}");
      }
    }
  }

  #[test]
  fn js_ascii_shorthands_and_char_classes() {
    check_cases(&[
      // Direct reproductions from #12240 and negated/boundary forms
      (r"\d{3}", "", false, &["123"], &["١٢٣"]),
      (r"\D", "", false, &["١"], &["5"]),
      (r"\wa", "", false, &["aa", "_a", "0a"], &["éa"]),
      (r"\W", "", false, &["é"], &["a", "_"]),
      (r"\bé", "", false, &["aé"], &["éa"]),
      (r"é\b", "", false, &["éa"], &["é "]),
      (r"\bnew\s+URL", "", false, &["énew URL"], &["anew URL"]),
      (r"\Bé", "", false, &["éa"], &["aé"]),
      // Inside character classes
      (r"[\d]", "", false, &["5"], &["١"]),
      (r"[^\d]", "", false, &["١"], &["5"]),
      (r"[\D]", "", false, &["١"], &["5"]),
      (r"[^\D]", "", false, &["5"], &["١"]),
      (r"[a\D]", "", false, &["a", "١"], &["5"]),
      (r"[\w]", "", false, &["a"], &["é"]),
      (r"[^\w]", "", false, &["é"], &["a"]),
      (r"[\W]", "", false, &["é"], &["a"]),
      (r"[^\W]", "", false, &["a"], &["é"]),
      (r"[a\W]", "", false, &["a", "é"], &["b"]),
      (r"[\w\W]", "", false, &["\n", "é", "a"], &[]),
      (r"[\d\D]", "", false, &["\n", "é", "a"], &[]),
      (r"[^\w-]", "", false, &["é"], &["-", "a"]),
      // Non-range dashes adjacent to shorthands stay on the fast engine
      (r"[\w-]", "", false, &["-", "_"], &["`", "é"]),
      (r"[-\w]", "", false, &["-", "_"], &["`", "é"]),
      (r"[a-z-\w]", "", false, &["-", "_"], &["`", "é"]),
      (r"[\w\-a]", "", false, &["-", "_"], &["`", "é"]),
      (r"[a\-\w]", "", false, &["-", "_"], &["`", "é"]),
      // Escapes, empty/any classes, and JS vs `regex` class-special syntax
      (r"\\b", "", false, &[r"\b"], &["b"]),
      (r"\\w", "", false, &[r"\w"], &["a"]),
      (r"\\d", "", false, &[r"\d"], &["1"]),
      (r"\\\b", "", false, &[r"\a"], &[r"\ ", r"\é"]),
      (r"\\[\d]", "", false, &[r"\5"], &[r"\١"]),
      (r"\[\d\]", "", false, &["[5]"], &["[١]"]),
      (r"[\\b]", "", false, &[r"\", "b"], &["\x08"]),
      (r"[\]\w]", "", false, &["]", "a"], &["é"]),
      (r"[\b]", "", true, &["\x08"], &["b", "a"]),
      (r"[\B]", "", true, &["B"], &[]),
      ("[]", "", true, &[], &["a", "]"]),
      ("[^]", "", true, &["\n", "]"], &[]),
      (r"[]\d]", "", true, &[], &["5"]),
      (r"[^]\w]", "", true, &["!a]"], &["!é]"]),
      (r"[a[\w]]", "", true, &["[]", "a]"], &["a"]),
      (r"[!--\w]", "", true, &["#", "a"], &["é"]),
      (r"[\w&&a]", "", true, &["&", "b"], &["é"]),
      (r"[\p{]}]", "", true, &["p}]", "{}]"], &["p]"]),
    ]);

    // Zero-width `\B` on multi-byte UTF-8 matches only at char boundaries.
    let non_b = HybridRegex::new(r"\B").unwrap();
    assert!(!non_b.uses_ecma());
    assert_eq!(non_b.replace_all("é", "|"), "|é|");
    assert_eq!(non_b.replace_all("aé", "|"), "aé|");

    // Range dashes touching shorthands fall back: literal `-` without `u`, error with `u`.
    for (pat, yes, no) in [
      (r"[\w-a]", "-", "`"),
      (r"[!-\w]", "-", "#"),
      (r"[!-\d]", "-", "#"),
      (r"[\d-a]", "-", ":"),
      (r"[--\w]", "-", "`"),
      (r"[\w--]", "-", "`"),
      (r"[a-z--\w]", "-", "`"),
    ] {
      check_cases(&[(pat, "", true, &[yes], &[no, "é"])]);
      HybridRegex::with_flags(pat, "u").unwrap_err();
    }
    HybridRegex::with_flags(r"[\B]", "u").unwrap_err();
    HybridRegex::new(r"[a--\w]").unwrap_err();
  }

  #[test]
  fn case_insensitive_and_unicode_flags_match_js_word_folding() {
    check_cases(&[
      // Non-`u` `i`: `\w`/`\W`/`\b`, literals, escapes, and pure-ASCII classes stay ASCII.
      (r"\w", "i", false, &["a", "A", "_"], &["é", "\u{017f}", "\u{212a}"]),
      (r"[\w]", "i", false, &["a", "A", "_"], &["é", "\u{017f}", "\u{212a}"]),
      (r"[\w.-]", "i", false, &["a", "A", "_"], &["é", "\u{017f}", "\u{212a}"]),
      (r"[^\W]", "i", false, &["a", "A", "_"], &["é", "\u{017f}", "\u{212a}"]),
      (r"\W", "i", false, &["é", "\u{017f}", "\u{212a}"], &["a", "A"]),
      (r"[\W]", "i", false, &["é", "\u{017f}", "\u{212a}"], &["a", "A"]),
      (r"[^\w]", "i", false, &["é", "\u{017f}", "\u{212a}"], &["a", "A"]),
      ("\\b\u{017f}", "i", false, &["a\u{017f}"], &["\u{017f}a"]),
      ("\\b\u{212a}", "i", false, &["a\u{212a}"], &["\u{212a}a"]),
      (r"[é\w]", "i", false, &["É", "a"], &["à"]),
      (r"[^a\W]", "i", false, &["b"], &["A", "é", "\u{017f}", "\u{212a}"]),
      (r"\bstyle\b", "i", false, &["Style"], &["x\u{017f}tyle", "\u{017f}tyle"]),
      (r"\bkey", "i", false, &["Key"], &["a\u{212a}ey", "\u{212a}ey"]),
      (r"\b[sk]ey", "i", false, &["sey", "Key"], &["x\u{017f}ey", "a\u{212a}ey"]),
      (r"^[a-z]+$", "i", false, &["Style"], &["x\u{017f}tyle", "a\u{212a}ey"]),
      (r"[^s]", "i", false, &["\u{017f}"], &["s", "S"]),
      (r"[^a-z]", "i", false, &["\u{017f}", "\u{212a}"], &["S", "k"]),
      (
        r"(?<style>style)-(?<key>key)",
        "i",
        false,
        &["Style-Key"],
        &["\u{017f}tyle-key", "style-\u{212a}ey"],
      ),
      (r"\b\x73tyle\b", "i", false, &["Style"], &["x\u{017f}tyle"]),
      (r"\b\u006bey", "i", false, &["Key"], &["a\u{212a}ey"]),
      (r"\b[\x73]tyle\b", "i", false, &["Style"], &["x\u{017f}tyle"]),
      (r"\b[\u0073]tyle\b", "i", false, &["Style"], &["x\u{017f}tyle"]),
      (r"\b[\x6b]ey", "i", false, &["Key"], &["a\u{212a}ey"]),
      (r"\b[\x4b]ey", "i", false, &["Key"], &["a\u{212a}ey"]),
      (r"\b[\u006b]ey", "i", false, &["Key"], &["a\u{212a}ey"]),
      (r"^[\x61-\x7a]+$", "i", false, &["Style"], &["x\u{017f}tyle", "a\u{212a}ey"]),
      (r"^[\u0061-\u007a]+$", "i", false, &["Style"], &["x\u{017f}tyle", "a\u{212a}ey"]),
      (r"[^\x73]", "i", false, &["\u{017f}"], &["s", "S"]),
      (r"[^\u0073]", "i", false, &["\u{017f}"], &["s", "S"]),
      (r"[\xe9]", "i", false, &["É"], &[]),
      (r"[a-z\d]", "i", false, &["A", "5"], &["١", "\u{017f}"]),
      // Unfinished `\x`/`\u`/`\U` escapes inside `[...]` must fall back, never merge with folded letters.
      (r"[\xa]", "i", true, &["a", "A", "x", "X"], &["\u{00aa}"]),
      (r"[\u00a]", "i", true, &["u", "U", "0", "a", "A"], &["\u{00aa}"]),
      (r"[\xB]", "i", true, &["x", "X", "b", "B"], &["\u{00bb}"]),
      (r"x[\xe]", "i", true, &["xx", "xe", "XE"], &["x\u{00ee}"]),
      (r"[\U000000a]", "i", true, &["u", "U", "0", "a", "A"], &["\u{00aa}"]),
      // One-letter ranges followed by `-x` must not start a new range from the folded letter.
      (r"[0-9_-a-z]", "i", false, &["0", "_", "`", "a", "A", "-", "z", "Z"], &["m", "M", "b", "y"]),
      (r"[a-a-e]", "i", false, &["a", "A", "-", "e", "E"], &["b", "B", "c", "d"]),
      (r"[x-x-z]", "i", false, &["x", "X", "-", "z", "Z"], &["y", "Y"]),
      (
        r"[0-9_-a-s]",
        "i",
        false,
        &["0", "_", "`", "a", "A", "-", "s", "S"],
        &["m", "M", "\u{017f}"],
      ),
      (r"[s-s-z]", "i", false, &["s", "S", "-", "z", "Z"], &["t", "u", "\u{017f}"]),
      (
        r"[^0-9_-a-s]",
        "i",
        false,
        &["m", "M", "\u{017f}"],
        &["0", "_", "`", "a", "A", "-", "s", "S"],
      ),
      (r"[s-]", "i", false, &["s", "S", "-"], &["\u{017f}", "a"]),
      (r"[-s]", "i", false, &["s", "S", "-"], &["\u{017f}", "a"]),
      // `u` alone stays ASCII; `iu` without `\b`/`\B` stays fast.
      (r"\w", "u", false, &["a"], &["é", "\u{017f}", "\u{212a}"]),
      ("style", "iu", false, &["STYLE", "\u{017f}tyle"], &[]),
      (r"\d+", "iu", false, &["123"], &["١٢٣"]),
      (r"[\W_a]", "iu", false, &["_", "é", "a", "A"], &["s", "k", "b", "\u{017f}", "\u{212a}"]),
      (
        r"[^\W_a]",
        "iu",
        false,
        &["b", "B", "s", "S", "\u{017f}", "\u{212a}"],
        &["_", "a", "A", "é"],
      ),
      (r"[\W_s]", "iu", false, &["_", "é", "s", "S", "\u{017f}"], &["a", "k", "\u{212a}"]),
      (r"[^\W_s]", "iu", false, &["a", "k", "\u{212a}"], &["_", "é", "s", "S", "\u{017f}"]),
      (r"[\W_k]", "iu", false, &["_", "é", "k", "K", "\u{212a}"], &["a", "s", "\u{017f}"]),
      (
        r"[^\W_a-m]",
        "iu",
        false,
        &["n", "Z", "s", "\u{017f}", "0"],
        &["_", "a", "M", "k", "\u{212a}", "é"],
      ),
      (
        r"[^\W_n-z]",
        "iu",
        false,
        &["a", "M", "k", "\u{212a}", "0"],
        &["_", "n", "Z", "s", "\u{017f}", "é"],
      ),
      (r"[\W\x61\u0073]", "iu", false, &["a", "A", "s", "S", "\u{017f}", "é"], &["b", "k"]),
      (
        r"[\W_\u{61}]",
        "iu",
        false,
        &["_", "é", "a", "A"],
        &["s", "k", "b", "\u{017f}", "\u{212a}"],
      ),
      (r"[\W\u{5F}]", "iu", false, &["_", "é", "!"], &["a", "s", "k", "\u{017f}", "\u{212a}"]),
      (
        r"[^\W_\u{61}-\u{6d}]",
        "iu",
        false,
        &["n", "Z", "s", "\u{017f}", "0"],
        &["_", "a", "M", "k", "\u{212a}", "é"],
      ),
      (r"[\W_\u{e9}]", "iu", false, &["_", "é", "É", "!"], &["a", "s", "\u{017f}"]),
      (r"[\W_\u{0000061}]", "iu", false, &["_", "é", "a", "A"], &["s", "k", "b", "\u{017f}"]),
      (r"[\W_é]", "iu", false, &["_", "é", "É", "!"], &["a", "s", "\u{017f}"]),
      (
        r"[\W_]config\W",
        "iu",
        false,
        &["_config!", "éCONFIG!"],
        &["sconfig!", "kconfig!", "\u{017f}config!"],
      ),
    ]);
    HybridRegex::with_flags(r"[\x73-\x5a]", "i").unwrap_err();
    HybridRegex::with_flags(r"[\W_\u{73}-\u{5a}]", "iu").unwrap_err();

    // Pure-ASCII `iu` `\W`/`\D` classes wrap in `(?-i:...)` so `regex` skips
    // case-folding the negated set at compile time (keeping compile time in µs).
    for pat in [
      r"^[^\W_]+$",
      r"[\W_]config\W",
      r"[\D_]",
      r"[\W_a]",
      r"[^\W_a]+",
      r"[\W_s]",
      r"[^\W_a-m]",
      r"[\W_\u{61}]",
      r"[\W\u{5F}]",
      r"[^\W_\u{61}-\u{6d}]",
    ] {
      let reg = HybridRegex::with_flags(pat, "iu").unwrap();
      assert!(!reg.uses_ecma(), "/{pat}/iu should stay on the fast engine");
      assert!(
        reg.regex_pattern().unwrap().contains("(?-i:["),
        "/{pat}/iu should wrap class in (?-i:...)"
      );
    }
    // Non-ASCII `iu` classes keep `i` active so non-ASCII letters still fold.
    for pat in [r"[\W_é]", r"[\W_\u{e9}]"] {
      assert!(
        !HybridRegex::with_flags(pat, "iu").unwrap().regex_pattern().unwrap().contains("(?-i:[")
      );
    }

    // `iu` flags: `\w`/`\W` stay on `regex`; `\b` falls back to `regress` with `[\W]` fixed.
    for flags in ["iu", "iug", "iud"] {
      check_cases(&[
        (r"\w", flags, false, &["\u{017f}", "\u{212a}"], &["é"]),
        (r"\W", flags, false, &["é"], &["\u{017f}", "\u{212a}", "s", "k"]),
        (r"[\w]", flags, false, &["\u{017f}", "\u{212a}"], &["é"]),
        (r"^[^\W_]+$", flags, false, &["desk", "\u{017f}", "\u{212a}"], &["_", "a_b", "é"]),
        (r"[\W_]", flags, false, &["_", "é"], &["s", "kit", "desk", "\u{017f}", "\u{212a}"]),
        ("\\b\u{017f}", flags, true, &["\u{017f}a"], &["a\u{017f}"]),
        (r"^\b[\W_]$", flags, true, &["_"], &["s", "k", "\u{017f}", "\u{212a}"]),
        (r"^\b[^\W_]+\b$", flags, true, &["desk", "DESK", "\u{017f}\u{212a}"], &["_", "a_b", "é"]),
        (r"\b[\b\W_]", flags, true, &["a\x08", "_"], &["s"]),
      ]);
      let bc = HybridRegex::with_flags(r"^\b[\W_]$", flags).unwrap();
      assert_eq!(bc.source_and_flags(), (r"^\b[\W_]$", flags));
      HybridRegex::with_flags(r"\b[\W-a]", flags).unwrap_err();
    }
  }

  #[test]
  fn scoped_inline_modifiers_track_case_insensitivity() {
    check_cases(&[
      (r"(?i:\w)", "", false, &["a"], &["\u{017f}"]),
      (r"(?i:\bstyle\b)", "", false, &["Style"], &["x\u{017f}tyle"]),
      (r"(?i:\w)", "u", false, &["\u{017f}", "\u{212a}"], &["é"]),
      (r"^(?-i:\w+)$", "iu", false, &["abc_123"], &["é", "\u{017f}", "\u{212a}"]),
      (r"^(?-i:[\w.-]+)$", "iu", false, &["abc-1.2"], &["\u{017f}"]),
      (r"(?-i:\bfoo\b)", "iu", false, &["\u{017f}foo"], &["FOO"]),
      (r"foo(?-i:\w+)", "iu", false, &["FOO_1"], &["FOO\u{017f}"]),
      (r"\w(?i:a)", "u", false, &["0A"], &["\u{017f}a"]),
      (r"(?i:(?-i:\w))", "u", false, &["a"], &["\u{017f}"]),
      (r"(?ms-i:\w)", "iu", false, &["a"], &["\u{017f}"]),
      (r"(?-i:\w+)\w", "iu", false, &["a\u{017f}"], &["\u{017f}a"]),
      (r"(?-i:(?i:\w))", "iu", false, &["\u{017f}"], &[]),
      (r"(?m:\w)", "iu", false, &["\u{017f}"], &[]),
      (r"(?i-ms:\w)", "u", false, &["\u{017f}"], &[]),
      // `\b` under active `iu` still falls back to `regress`.
      ("(?-i:\\w+)\\b\u{017f}", "iu", true, &[], &["a\u{017f}"]),
      ("(?-i:(?i:\\b\u{017f}))", "iu", true, &["\u{017f}a"], &[]),
      ("(?m:\\b\u{017f})", "iu", true, &["\u{017f}a"], &[]),
      ("(?i-ms:\\b\u{017f})", "u", true, &["\u{017f}a"], &[]),
      (r"(?i:^\b[\W_]$)", "u", true, &["_"], &["s"]),
    ]);
    HybridRegex::with_flags(r"(?i-i:\w)", "iu").unwrap_err();
  }

  #[test]
  fn unicode_whitespace_and_captures_are_preserved() {
    check_cases(&[(r"\s", "", false, &["\u{00a0}", "\u{2003}"], &[])]);
    let reg = HybridRegex::with_flags(r"\b(\w+)-(\d+)\b", "i").unwrap();
    assert!(!reg.uses_ecma());
    assert_eq!(reg.replace("éfoo-42!", "$2:$1"), "é42:foo!");
    assert_eq!(reg.replace("é-١٢", "$2:$1"), "é-١٢");
  }
}
