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
/// folding of `s`/`k`, or returns `None` when the pattern needs the `regress`
/// fallback.
///
/// In the `regex` crate (with `unicode-perl` enabled), `\b`, `\w`, and `\d`
/// are Unicode-aware — matching non-ASCII digits/letters and causing the lazy
/// DFA to bail out on non-ASCII bytes for `\b`. In JavaScript:
/// - `\d`/`\D` are always ASCII (`[0-9]` / `[^0-9]`).
/// - `\w`/`\W` are ASCII except when both `i` and `u` are active, where Unicode
///   case folding adds `\u{017f}` (`ſ`) and `\u{212a}` (`K`); emitting
///   `[0-9A-Za-z_\u{17F}\u{212A}]` (and its negation) is closed under Unicode
///   case folding and stays on the fast `regex` engine.
/// - `\b`/`\B` are ASCII (`(?-u:\b)` / `(?-u:\B)`) except under active `iu`,
///   which falls back to `regress`.
/// - Under non-`u` `i`, JS does not fold ASCII `s`/`S`/`k`/`K` onto `ſ`/`K`,
///   so those literals (and pure-ASCII classes touching them) are wrapped in
///   `(?-i:...)` with explicit ASCII folding.
///
/// The effective `i` flag is tracked per group so scoped modifiers such as
/// `(?-i:\w+)` under `iu` stay on the fast `regex` engine.
fn build_regex_crate_pattern(pattern: &str, engine_flags: &str) -> Option<String> {
  let has_u = engine_flags.contains('u');
  let mut current_i = engine_flags.contains('i');

  // ECMAScript regex treats CRLF as a line break like LF
  // (e.g. `/a$/m.test("a\r\n")` and `/a$/m.test("a\n")` both return `true`).
  // Also when `s` flag is not used, `.` does not match CRLF like LF does not.
  if !pattern.contains('\\')
    && !pattern.contains('[')
    && (has_u || (!current_i && !pattern.contains("(?")))
  {
    return Some(concat_string!("(?R", engine_flags, ")", pattern));
  }

  let mut i_stack: Vec<bool> = Vec::new();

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
        let iu_active = has_u && current_i;
        let replacement = match bytes[i + 1] {
          b'b' => {
            if iu_active {
              return None;
            }
            Some(("(?-u:\\b)", 2))
          }
          b'B' => {
            if iu_active {
              return None;
            }
            Some(("(?-u:\\B)", 2))
          }
          b'w' => Some((
            if iu_active {
              "[0-9A-Za-z_\\u{17F}\\u{212A}]"
            } else if current_i {
              "(?-i:[0-9A-Za-z_])"
            } else {
              "[0-9A-Za-z_]"
            },
            2,
          )),
          b'W' => Some((
            if iu_active {
              "[^0-9A-Za-z_\\u{17F}\\u{212A}]"
            } else if current_i {
              "(?-i:[^0-9A-Za-z_])"
            } else {
              "[^0-9A-Za-z_]"
            },
            2,
          )),
          b'd' => Some(("[0-9]", 2)),
          b'D' => Some(("[^0-9]", 2)),
          b'x' | b'u' if !has_u && current_i => parse_hex_sk_escape(bytes, i),
          _ => None,
        };
        if let Some((repl, len)) = replacement {
          out.push_str(&pattern[last_copied..i]);
          out.push_str(repl);
          i += len;
          last_copied = i;
        } else {
          i = skip_non_shorthand_escape(pattern, i);
        }
      }
      b'[' => {
        out.push_str(&pattern[last_copied..i]);
        i = rewrite_char_class(pattern, i, has_u, current_i, &mut out)?;
        last_copied = i;
      }
      b'(' => match parse_group_modifier(bytes, i)? {
        GroupModifier::Scoped { i_override, next_pos } => {
          i_stack.push(current_i);
          if let Some(v) = i_override {
            current_i = v;
          }
          i = next_pos;
        }
        GroupModifier::InlineToggle { i_override, next_pos } => {
          if let Some(v) = i_override {
            current_i = v;
          }
          i = next_pos;
        }
        GroupModifier::Named { next_pos } => {
          i_stack.push(current_i);
          i = next_pos;
        }
        GroupModifier::Normal => {
          i_stack.push(current_i);
          i += 1;
        }
      },
      b')' => {
        if let Some(prev_i) = i_stack.pop() {
          current_i = prev_i;
        }
        i += 1;
      }
      b's' | b'S' if !has_u && current_i => {
        out.push_str(&pattern[last_copied..i]);
        out.push_str("(?-i:[sS])");
        i += 1;
        last_copied = i;
      }
      b'k' | b'K' if !has_u && current_i => {
        out.push_str(&pattern[last_copied..i]);
        out.push_str("(?-i:[kK])");
        i += 1;
        last_copied = i;
      }
      _ => {
        i += 1;
      }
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

fn parse_hex_byte(hi: u8, lo: u8) -> Option<u8> {
  Some((hex_digit(hi)? << 4) | hex_digit(lo)?)
}

/// Checks if `\xHH` or `\uHHHH` at `pos` encodes ASCII `s`/`S`/`k`/`K`, which
/// Rust `regex` folds onto `ſ`/`K` under `(?i)` while non-`u` JS does not.
fn parse_hex_sk_escape(bytes: &[u8], pos: usize) -> Option<(&'static str, usize)> {
  let (val, len) = match bytes[pos + 1] {
    b'x' if pos + 4 <= bytes.len() => (parse_hex_byte(bytes[pos + 2], bytes[pos + 3])?, 4),
    b'u' if pos + 6 <= bytes.len() && bytes[pos + 2] == b'0' && bytes[pos + 3] == b'0' => {
      (parse_hex_byte(bytes[pos + 4], bytes[pos + 5])?, 6)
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

/// Complement of `[0-9A-Za-z_\u{17F}\u{212A}]` as sorted disjoint Unicode
/// ranges for `regress` under `iu`.
///
/// `regress` 0.12 expands `\W` inside `[...]` as the complement of ASCII
/// `[0-9A-Za-z_]` (which still contains `ſ` and `K`) and then case-folds the
/// bracket set, pulling `s`, `S`, `k`, and `K` into `\W`. Expanding `\W` to
/// these ranges excludes `{s, S, ſ, k, K, K}` up front so case-folding is a
/// no-op and matches ECMAScript `iu` semantics.
const REGRESS_IU_NON_WORD_RANGES: &str =
  r"\x00-\x2F\x3A-\x40\x5B-\x5E\x60\x7B-\u017E\u0180-\u2129\u212B-\u{10FFFF}";

/// Work around `regress`'s `[\W]` case-folding bug under `iu` (e.g. when `\b`
/// sends `/^\b[\W_]$/iu` or `/^\b[^\W_]+\b$/iu` to `regress`).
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
  let mut i_stack: Vec<bool> = Vec::new();
  let mut out: Option<String> = None;
  let mut last_copied = 0;
  let mut i = 0;

  while i < bytes.len() {
    match bytes[i] {
      b'\\' => {
        if i + 1 >= bytes.len() {
          break;
        }
        i = skip_non_shorthand_escape(pattern, i);
      }
      b'(' => match parse_group_modifier(bytes, i) {
        Some(GroupModifier::Scoped { i_override, next_pos }) => {
          i_stack.push(current_i);
          if let Some(v) = i_override {
            current_i = v;
          }
          i = next_pos;
        }
        Some(GroupModifier::InlineToggle { i_override, next_pos }) => {
          if let Some(v) = i_override {
            current_i = v;
          }
          i = next_pos;
        }
        Some(GroupModifier::Named { next_pos }) => {
          i_stack.push(current_i);
          i = next_pos;
        }
        Some(GroupModifier::Normal) => {
          i_stack.push(current_i);
          i += 1;
        }
        // Invalid modifier syntax; let `regress` report the original error.
        None => return Cow::Borrowed(pattern),
      },
      b')' => {
        if let Some(prev_i) = i_stack.pop() {
          current_i = prev_i;
        }
        i += 1;
      }
      b'[' => {
        let mut pos = i + 1;
        if bytes.get(pos) == Some(&b'^') {
          pos += 1;
        }
        while pos < bytes.len() && bytes[pos] != b']' {
          let atom_start = pos;
          let (is_non_word, atom_end) = scan_js_class_atom(pattern, pos);
          // Leave `lhs-rhs` ranges untouched so `[\W-a]/iu` and `[a-\W]/iu`
          // still trigger a JS `u` syntax error in `regress`.
          if bytes.get(atom_end) == Some(&b'-')
            && bytes.get(atom_end + 1).is_some_and(|&b| b != b']')
          {
            let (_, rhs_end) = scan_js_class_atom(pattern, atom_end + 1);
            pos = rhs_end;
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
        i = if pos < bytes.len() { pos + 1 } else { pos };
      }
      _ => {
        i += 1;
      }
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

/// Scans one ECMAScript `ClassAtom` inside `[...]` for `regress` rewriting,
/// returning `(is_non_word_escape, end_byte_offset)`. Unlike `parse_class_atom`,
/// accepts JS-valid literal `[` and `[\b]` inside classes.
fn scan_js_class_atom(pattern: &str, pos: usize) -> (bool, usize) {
  let bytes = pattern.as_bytes();
  if bytes[pos] == b'\\' {
    let Some(&next) = bytes.get(pos + 1) else {
      return (false, bytes.len());
    };
    let end = match next {
      b'W' => return (true, pos + 2),
      b'x'
        if bytes.get(pos + 2).is_some_and(u8::is_ascii_hexdigit)
          && bytes.get(pos + 3).is_some_and(u8::is_ascii_hexdigit) =>
      {
        pos + 4
      }
      b'u' if bytes.get(pos + 2) == Some(&b'{') => {
        let mut j = pos + 3;
        while j < bytes.len() && bytes[j].is_ascii_hexdigit() {
          j += 1;
        }
        if j > pos + 3 && bytes.get(j) == Some(&b'}') { j + 1 } else { pos + 2 }
      }
      b'u'
        if pos + 6 <= bytes.len() && bytes[pos + 2..pos + 6].iter().all(u8::is_ascii_hexdigit) =>
      {
        pos + 6
      }
      b'p' | b'P' if bytes.get(pos + 2) == Some(&b'{') => {
        let mut j = pos + 3;
        while j < bytes.len()
          && (bytes[j].is_ascii_alphanumeric() || matches!(bytes[j], b'_' | b'-' | b'='))
        {
          j += 1;
        }
        if j > pos + 3 && bytes.get(j) == Some(&b'}') { j + 1 } else { pos + 2 }
      }
      b'c' if bytes.get(pos + 2).is_some_and(u8::is_ascii_alphabetic) => pos + 3,
      _ => {
        let ch_len = pattern[pos + 1..].chars().next().map_or(1, char::len_utf8);
        pos + 1 + ch_len
      }
    };
    (false, end)
  } else {
    let ch_len = pattern[pos..].chars().next().map_or(1, char::len_utf8);
    (false, pos + ch_len)
  }
}

/// Advances past an escape sequence starting at `pos` (`'\\'`) outside `[...]`
/// so identifiers inside `\p{...}`, `\P{...}`, `\k<...>`, or `\cX` are not
/// mistaken for literal `s`/`k`.
fn skip_non_shorthand_escape(pattern: &str, pos: usize) -> usize {
  let bytes = pattern.as_bytes();
  match bytes[pos + 1] {
    b'p' | b'P' if bytes.get(pos + 2) == Some(&b'{') => {
      let mut j = pos + 3;
      while j < bytes.len()
        && (bytes[j].is_ascii_alphanumeric() || matches!(bytes[j], b'_' | b'-' | b'='))
      {
        j += 1;
      }
      if j > pos + 3 && bytes.get(j) == Some(&b'}') { j + 1 } else { pos + 2 }
    }
    b'k' if bytes.get(pos + 2) == Some(&b'<') => {
      pattern[pos + 3..].find('>').map_or(pos + 2, |rel| pos + 3 + rel + 1)
    }
    b'c' if bytes.get(pos + 2).is_some_and(u8::is_ascii_alphabetic) => pos + 3,
    _ => {
      let ch_len = pattern[pos + 1..].chars().next().map_or(1, char::len_utf8);
      pos + 1 + ch_len
    }
  }
}

enum GroupModifier {
  /// Scoped modifier group `(?ims-ims:...)`: saves the outer `i` flag on the
  /// group stack and applies `i_override` until the matching `)`.
  Scoped { i_override: Option<bool>, next_pos: usize },
  /// Bare flag toggle `(?i)` / `(?-i)`: updates the current scope's `i` flag
  /// without opening a new group.
  InlineToggle { i_override: Option<bool>, next_pos: usize },
  /// Named capture group `(?<name>...)` (or `(?P<name>...)`): saves the outer
  /// `i` flag and advances past `>` so letters in `name` are not rewritten.
  Named { next_pos: usize },
  /// Plain capturing, non-capturing `(?:...)`, or lookaround group that leaves
  /// `i` unchanged.
  Normal,
}

/// Inspects a `(` at `open_pos` outside a character class for inline modifier
/// flags (`(?ims-ims:...)` or bare `(?i)`) or named capture headers (`(?<name>`).
/// Returns `None` on invalid modifier syntax (such as duplicate `i` or `--`) so
/// `regress` reports the JS error.
fn parse_group_modifier(bytes: &[u8], open_pos: usize) -> Option<GroupModifier> {
  if bytes.get(open_pos + 1) != Some(&b'?') {
    return Some(GroupModifier::Normal);
  }
  // Named capture group `(?<name>...)` (excluding lookbehinds `(?<=` / `(?<!`)
  // and Rust/Python `(?P<name>...)`.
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
    if let Some(rel) = bytes[start..].iter().position(|&b| b == b'>') {
      return Some(GroupModifier::Named { next_pos: start + rel + 1 });
    }
    return Some(GroupModifier::Normal);
  }

  let mut j = open_pos + 2;
  let mut saw_dash = false;
  let mut saw_flag = false;
  let mut i_override = None;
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
        return Some(GroupModifier::Scoped { i_override, next_pos: j + 1 });
      }
      b')' if saw_flag => {
        return Some(GroupModifier::InlineToggle { i_override, next_pos: j + 1 });
      }
      _ => return Some(GroupModifier::Normal),
    }
  }
  Some(GroupModifier::Normal)
}

#[derive(Clone, Copy)]
enum ClassAtomKind {
  Word,
  NonWord,
  Digit,
  NonDigit,
  AsciiLit(u8),
  OtherCaseInvariant,
  OtherMaybeCased,
}

impl ClassAtomKind {
  fn is_shorthand_rewrite(self) -> bool {
    matches!(self, Self::Word | Self::NonWord | Self::Digit | Self::NonDigit)
  }
}

fn range_touches_s_or_k(lo: u8, hi: u8) -> bool {
  (lo <= b'K' && hi >= b'K')
    || (lo <= b'S' && hi >= b'S')
    || (lo <= b'k' && hi >= b'k')
    || (lo <= b's' && hi >= b's')
}

/// Appends the opposite-case ASCII letter ranges for `lo..=hi` (where `lo <= hi`).
fn push_ascii_range_case_fold(lo: u8, hi: u8, out: &mut String) {
  if lo <= b'Z' && hi >= b'A' {
    let fold_lo = lo.max(b'A') + 32;
    let fold_hi = hi.min(b'Z') + 32;
    out.push(fold_lo as char);
    if fold_lo < fold_hi {
      out.push('-');
      out.push(fold_hi as char);
    }
  }
  if lo <= b'z' && hi >= b'a' {
    let fold_lo = lo.max(b'a') - 32;
    let fold_hi = hi.min(b'z') - 32;
    out.push(fold_lo as char);
    if fold_lo < fold_hi {
      out.push('-');
      out.push(fold_hi as char);
    }
  }
}

/// Parses one ECMAScript `ClassAtom` starting at `pos` inside `[...]`.
/// Returns `None` when the class needs the `regress` fallback (unescaped `[`,
/// `[\b]`, `[\B]`, or an incomplete trailing escape).
fn parse_class_atom(pattern: &str, pos: usize) -> Option<(ClassAtomKind, usize)> {
  let bytes = pattern.as_bytes();
  match bytes[pos] {
    // In JS (without `v`), `[` inside `[...]` is literal, whereas `regex`
    // parses it as a nested character class.
    b'[' => None,
    b'\\' => {
      let next = *bytes.get(pos + 1)?;
      match next {
        b'w' => Some((ClassAtomKind::Word, pos + 2)),
        b'W' => Some((ClassAtomKind::NonWord, pos + 2)),
        b'd' => Some((ClassAtomKind::Digit, pos + 2)),
        b'D' => Some((ClassAtomKind::NonDigit, pos + 2)),
        // Inside `[...]`, `\b` is backspace (`\x08`) and `\B` is literal `'B'`
        // (or a syntax error under `u`); let `regress` handle both.
        b'b' | b'B' => None,
        b's' | b'S' | b'n' | b'r' | b't' | b'f' | b'v' => {
          Some((ClassAtomKind::OtherCaseInvariant, pos + 2))
        }
        b'x' => {
          if let (Some(&hi), Some(&lo)) = (bytes.get(pos + 2), bytes.get(pos + 3))
            && let Some(val) = parse_hex_byte(hi, lo)
          {
            let kind = if val.is_ascii() {
              ClassAtomKind::AsciiLit(val)
            } else {
              ClassAtomKind::OtherMaybeCased
            };
            Some((kind, pos + 4))
          } else {
            Some((ClassAtomKind::OtherMaybeCased, pos + 2))
          }
        }
        b'u' => {
          if bytes.get(pos + 2) == Some(&b'{') {
            let mut j = pos + 3;
            while j < bytes.len() && bytes[j].is_ascii_hexdigit() {
              j += 1;
            }
            let end = if j > pos + 3 && bytes.get(j) == Some(&b'}') { j + 1 } else { pos + 2 };
            Some((ClassAtomKind::OtherMaybeCased, end))
          } else if let (Some(&h0), Some(&h1), Some(&h2), Some(&h3)) =
            (bytes.get(pos + 2), bytes.get(pos + 3), bytes.get(pos + 4), bytes.get(pos + 5))
            && let (Some(high), Some(low)) = (parse_hex_byte(h0, h1), parse_hex_byte(h2, h3))
          {
            let kind = if high == 0 && low.is_ascii() {
              ClassAtomKind::AsciiLit(low)
            } else {
              ClassAtomKind::OtherMaybeCased
            };
            Some((kind, pos + 6))
          } else {
            Some((ClassAtomKind::OtherMaybeCased, pos + 2))
          }
        }
        b'p' | b'P' => {
          let end = if bytes.get(pos + 2) == Some(&b'{') {
            let mut j = pos + 3;
            while j < bytes.len()
              && (bytes[j].is_ascii_alphanumeric() || matches!(bytes[j], b'_' | b'-' | b'='))
            {
              j += 1;
            }
            if j > pos + 3 && bytes.get(j) == Some(&b'}') { j + 1 } else { pos + 2 }
          } else {
            pos + 2
          };
          Some((ClassAtomKind::OtherMaybeCased, end))
        }
        b'c' => {
          let end =
            if bytes.get(pos + 2).is_some_and(u8::is_ascii_alphabetic) { pos + 3 } else { pos + 2 };
          Some((ClassAtomKind::OtherMaybeCased, end))
        }
        c if c.is_ascii() && !c.is_ascii_alphanumeric() => {
          Some((ClassAtomKind::AsciiLit(c), pos + 2))
        }
        _ => {
          let ch_len = pattern[pos + 1..].chars().next().map_or(1, char::len_utf8);
          Some((ClassAtomKind::OtherMaybeCased, pos + 1 + ch_len))
        }
      }
    }
    b if b.is_ascii() => Some((ClassAtomKind::AsciiLit(b), pos + 1)),
    _ => {
      let ch_len = pattern[pos..].chars().next().map_or(1, char::len_utf8);
      Some((ClassAtomKind::OtherMaybeCased, pos + ch_len))
    }
  }
}

/// Rewrites an ECMAScript character class starting at `class_start` (`'['`)
/// into `out`, returning the byte offset immediately after the closing `']'`,
/// or `None` to fall back to `regress`.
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

  // Unclosed `[` or JS empty (`[]`) / any-char (`[^]`) class, which `regex`
  // treats as a literal `]` inside an unclosed class.
  if pos >= bytes.len() || bytes[pos] == b']' {
    return None;
  }

  let iu_active = has_u && i_active;
  let non_u_i = !has_u && i_active;
  let mut needs_no_icase = false;
  let mut all_ascii_foldable = true;

  while pos < bytes.len() && bytes[pos] != b']' {
    // Rust `regex` treats `&&` and `~~` inside `[...]` as set operators,
    // whereas JS (without `v`) treats them as literal characters.
    if matches!(bytes[pos], b'&' | b'~') && bytes.get(pos + 1) == Some(&bytes[pos]) {
      return None;
    }

    let atom_start = pos;
    let (atom, atom_end) = parse_class_atom(pattern, pos)?;

    // Check for a `lhs-rhs` range (a `-` right before `]` is a literal `-`).
    if bytes.get(atom_end) == Some(&b'-') && bytes.get(atom_end + 1).is_some_and(|&b| b != b']') {
      // Unescaped `--` is Rust `regex`'s set-difference operator (or leading
      // literal dashes), not a JS character range.
      if bytes[atom_start] == b'-' || bytes[atom_end + 1] == b'-' {
        return None;
      }
      let (rhs, rhs_end) = parse_class_atom(pattern, atom_end + 1)?;
      if atom.is_shorthand_rewrite() || rhs.is_shorthand_rewrite() {
        // In JS non-`u`, `-` adjacent to `\w`/`\W`/`\d`/`\D` is a literal `-`;
        // in JS `u`, it is a syntax error. Let `regress` handle both.
        return None;
      }
      out.push_str(&pattern[atom_start..rhs_end]);
      if non_u_i {
        match (atom, rhs) {
          (ClassAtomKind::AsciiLit(lo), ClassAtomKind::AsciiLit(hi)) if lo <= hi => {
            if range_touches_s_or_k(lo, hi) {
              needs_no_icase = true;
            }
            push_ascii_range_case_fold(lo, hi, out);
          }
          _ => {
            all_ascii_foldable = false;
          }
        }
      }
      pos = rhs_end;
    } else {
      match atom {
        ClassAtomKind::Word => {
          if iu_active {
            out.push_str("[0-9A-Za-z_\\u{17F}\\u{212A}]");
          } else {
            out.push_str("[0-9A-Za-z_]");
            if non_u_i {
              needs_no_icase = true;
            }
          }
        }
        ClassAtomKind::NonWord => {
          if iu_active {
            out.push_str("[^0-9A-Za-z_\\u{17F}\\u{212A}]");
          } else {
            out.push_str("[^0-9A-Za-z_]");
            if non_u_i {
              needs_no_icase = true;
            }
          }
        }
        ClassAtomKind::Digit => {
          out.push_str("[0-9]");
        }
        ClassAtomKind::NonDigit => {
          out.push_str("[^0-9]");
        }
        ClassAtomKind::AsciiLit(b) => {
          out.push_str(&pattern[atom_start..atom_end]);
          if non_u_i && b.is_ascii_alphabetic() {
            if matches!(b, b's' | b'S' | b'k' | b'K') {
              needs_no_icase = true;
            }
            out.push((b ^ 0x20) as char);
          }
        }
        ClassAtomKind::OtherCaseInvariant => {
          out.push_str(&pattern[atom_start..atom_end]);
        }
        ClassAtomKind::OtherMaybeCased => {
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

  if non_u_i && needs_no_icase && all_ascii_foldable {
    // Under non-`u` `i`, `regex` Unicode-case-folds ASCII `s`/`k` (and
    // `[0-9A-Za-z_]`) onto `ſ`/`K`, whereas JS does not. All ASCII items in
    // this class were explicitly case-folded above, so disabling `i` preserves
    // exact JS matching without leaking `ſ`/`K`.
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

  #[test]
  fn js_ascii_shorthands_do_not_match_unicode() {
    // Direct reproductions from https://github.com/rolldown/rolldown/issues/12240
    let digits = HybridRegex::new(r"\d{3}").unwrap();
    assert!(!digits.uses_ecma());
    assert!(!digits.matches("١٢٣"));
    assert!(digits.matches("123"));

    let non_digit = HybridRegex::new(r"\D").unwrap();
    assert!(!non_digit.uses_ecma());
    assert!(non_digit.matches("١"));
    assert!(!non_digit.matches("5"));

    let word = HybridRegex::new(r"\wa").unwrap();
    assert!(!word.uses_ecma());
    assert!(!word.matches("éa"));
    assert!(word.matches("aa"));
    assert!(word.matches("_a"));
    assert!(word.matches("0a"));

    let non_word = HybridRegex::new(r"\W").unwrap();
    assert!(!non_word.uses_ecma());
    assert!(non_word.matches("é"));
    assert!(!non_word.matches("a"));
    assert!(!non_word.matches("_"));

    let boundary = HybridRegex::new(r"\bé").unwrap();
    assert!(!boundary.uses_ecma());
    assert!(!boundary.matches("éa"));
    assert!(boundary.matches("aé"));

    let trailing_boundary = HybridRegex::new(r"é\b").unwrap();
    assert!(!trailing_boundary.uses_ecma());
    assert!(trailing_boundary.matches("éa"));
    assert!(!trailing_boundary.matches("é "));

    let ascii_word_after_non_ascii = HybridRegex::new(r"\bnew\s+URL").unwrap();
    assert!(!ascii_word_after_non_ascii.uses_ecma());
    assert!(ascii_word_after_non_ascii.matches("énew URL"));
    assert!(!ascii_word_after_non_ascii.matches("anew URL"));

    let non_boundary = HybridRegex::new(r"\Bé").unwrap();
    assert!(!non_boundary.uses_ecma());
    assert!(non_boundary.matches("éa"));
    assert!(!non_boundary.matches("aé"));

    // Zero-width `\B` on multi-byte UTF-8 must match only at char boundaries, like JS.
    let all_non_boundaries = HybridRegex::new(r"\B").unwrap();
    assert!(!all_non_boundaries.uses_ecma());
    assert_eq!(all_non_boundaries.replace_all("é", "|"), "|é|");
    assert_eq!(all_non_boundaries.replace_all("aé", "|"), "aé|");
  }

  #[test]
  fn js_ascii_shorthands_inside_char_classes() {
    for (pat, yes, no) in [
      (r"[\d]", "5", "١"),
      (r"[^\d]", "١", "5"),
      (r"[\D]", "١", "5"),
      (r"[^\D]", "5", "١"),
      (r"[a\D]", "١", "5"),
      (r"[\w]", "a", "é"),
      (r"[^\w]", "é", "a"),
      (r"[\W]", "é", "a"),
      (r"[^\W]", "a", "é"),
      (r"[a\W]", "é", "b"),
    ] {
      let reg = HybridRegex::new(pat).unwrap();
      assert!(!reg.uses_ecma(), "{pat} should stay on the fast engine");
      assert!(reg.matches(yes), "{pat} should match {yes:?}");
      assert!(!reg.matches(no), "{pat} should not match {no:?}");
    }

    assert!(HybridRegex::new(r"[a\D]").unwrap().matches("a"));
    assert!(HybridRegex::new(r"[a\W]").unwrap().matches("a"));

    for pat in [r"[\w\W]", r"[\d\D]"] {
      let reg = HybridRegex::new(pat).unwrap();
      assert!(!reg.uses_ecma(), "{pat}");
      assert!(reg.matches("\n"));
      assert!(reg.matches("é"));
      assert!(reg.matches("a"));
    }

    // Non-range dashes adjacent to shorthands stay on the fast engine.
    for pat in [r"[\w-]", r"[-\w]", r"[a-z-\w]", r"[\w\-a]", r"[a\-\w]"] {
      let reg = HybridRegex::new(pat).unwrap();
      assert!(!reg.uses_ecma(), "{pat} should stay on the fast engine");
      assert!(reg.matches("-"), "{pat} should match '-'");
      assert!(reg.matches("_"), "{pat} should match '_'");
      assert!(!reg.matches("`"), "{pat} should not match '`'");
      assert!(!reg.matches("é"), "{pat} should not match 'é'");
    }

    let neg_dash = HybridRegex::new(r"[^\w-]").unwrap();
    assert!(!neg_dash.uses_ecma());
    assert!(neg_dash.matches("é"));
    assert!(!neg_dash.matches("-"));
    assert!(!neg_dash.matches("a"));

    // Range dashes touching shorthands fall back to `regress`: literal `-` without `u`,
    // syntax error with `u`.
    for (pat, yes, no) in [
      (r"[\w-a]", "-", "`"),
      (r"[!-\w]", "-", "#"),
      (r"[!-\d]", "-", "#"),
      (r"[\d-a]", "-", ":"),
      (r"[--\w]", "-", "`"),
      (r"[\w--]", "-", "`"),
      (r"[a-z--\w]", "-", "`"),
    ] {
      let reg = HybridRegex::new(pat).unwrap();
      assert!(reg.uses_ecma(), "{pat} should fall back to regress");
      assert!(reg.matches(yes), "{pat} should match {yes:?}");
      assert!(!reg.matches(no), "{pat} should not match {no:?}");
      assert!(!reg.matches("é"), "{pat} should not match 'é'");
      assert!(HybridRegex::with_flags(pat, "u").is_err(), "/{pat}/u is a syntax error in JS");
    }
  }

  #[test]
  fn escaped_backslashes_and_class_specials_are_preserved() {
    let lit_b = HybridRegex::new(r"\\b").unwrap();
    assert!(!lit_b.uses_ecma());
    assert!(lit_b.matches(r"\b"));
    assert!(!lit_b.matches("b"));

    let lit_w = HybridRegex::new(r"\\w").unwrap();
    assert!(!lit_w.uses_ecma());
    assert!(lit_w.matches(r"\w"));
    assert!(!lit_w.matches("a"));

    let lit_d = HybridRegex::new(r"\\d").unwrap();
    assert!(!lit_d.uses_ecma());
    assert!(lit_d.matches(r"\d"));
    assert!(!lit_d.matches("1"));

    let bs_then_boundary = HybridRegex::new(r"\\\b").unwrap();
    assert!(!bs_then_boundary.uses_ecma());
    assert!(bs_then_boundary.matches(r"\a"));
    assert!(!bs_then_boundary.matches(r"\ "));
    assert!(!bs_then_boundary.matches(r"\é"));

    let bs_then_class = HybridRegex::new(r"\\[\d]").unwrap();
    assert!(!bs_then_class.uses_ecma());
    assert!(bs_then_class.matches(r"\5"));
    assert!(!bs_then_class.matches(r"\١"));

    let escaped_brackets = HybridRegex::new(r"\[\d\]").unwrap();
    assert!(!escaped_brackets.uses_ecma());
    assert!(escaped_brackets.matches("[5]"));
    assert!(!escaped_brackets.matches("[١]"));

    // Inside `[...]`, `\b` is backspace (`\x08`), not a word boundary.
    let backspace = HybridRegex::new(r"[\b]").unwrap();
    assert!(backspace.uses_ecma());
    assert!(backspace.matches("\x08"));
    assert!(!backspace.matches("b"));
    assert!(!backspace.matches("a"));

    let class_cap_b = HybridRegex::new(r"[\B]").unwrap();
    assert!(class_cap_b.uses_ecma());
    assert!(class_cap_b.matches("B"));
    HybridRegex::with_flags(r"[\B]", "u").unwrap_err();

    // `\\` inside `[...]` is a literal backslash, so `b` is a literal `b`.
    let bs_and_b = HybridRegex::new(r"[\\b]").unwrap();
    assert!(!bs_and_b.uses_ecma());
    assert!(bs_and_b.matches(r"\"));
    assert!(bs_and_b.matches("b"));
    assert!(!bs_and_b.matches("\x08"));

    let escaped_close = HybridRegex::new(r"[\]\w]").unwrap();
    assert!(!escaped_close.uses_ecma());
    assert!(escaped_close.matches("]"));
    assert!(escaped_close.matches("a"));
    assert!(!escaped_close.matches("é"));

    // JS empty class `[]` and any-char class `[^]`.
    let empty_class = HybridRegex::new("[]").unwrap();
    assert!(!empty_class.matches("a"));
    assert!(!empty_class.matches("]"));

    let any_class = HybridRegex::new("[^]").unwrap();
    assert!(any_class.matches("\n"));
    assert!(any_class.matches("]"));

    let empty_then_digit = HybridRegex::new(r"[]\d]").unwrap();
    assert!(!empty_then_digit.matches("5"));

    let any_then_word = HybridRegex::new(r"[^]\w]").unwrap();
    assert!(any_then_word.matches("!a]"));
    assert!(!any_then_word.matches("!é]"));

    // Unescaped `[` inside `[...]` is literal in JS, not a nested class.
    let literal_open = HybridRegex::new(r"[a[\w]]").unwrap();
    assert!(literal_open.uses_ecma());
    assert!(literal_open.matches("[]"));
    assert!(literal_open.matches("a]"));
    assert!(!literal_open.matches("a"));

    // Rust `regex` set operators (`--`, `&&`, `~~`) inside `[...]` are plain
    // JS ranges/literals without `v` and must not corrupt surrounding shorthands.
    HybridRegex::new(r"[a--\w]").unwrap_err();
    let range_to_dash = HybridRegex::new(r"[!--\w]").unwrap();
    assert!(range_to_dash.uses_ecma());
    assert!(range_to_dash.matches("#"));
    assert!(range_to_dash.matches("a"));
    assert!(!range_to_dash.matches("é"));

    let double_amp = HybridRegex::new(r"[\w&&a]").unwrap();
    assert!(double_amp.uses_ecma());
    assert!(double_amp.matches("&"));
    assert!(double_amp.matches("b"));
    assert!(!double_amp.matches("é"));

    // Incomplete `\p{` before `]` must not skip past the closing `]`.
    let malformed_prop = HybridRegex::new(r"[\p{]}]").unwrap();
    assert!(malformed_prop.uses_ecma());
    assert!(malformed_prop.matches("p}]"));
    assert!(malformed_prop.matches("{}]"));
    assert!(!malformed_prop.matches("p]"));
  }

  #[test]
  fn case_insensitive_and_unicode_flags_match_js_word_folding() {
    // Under `i` without `u`, JS `\w`/`\W`/`\b`/`\B` remain strictly ASCII —
    // they must not fold `\u017f` (`ſ`) or `\u212a` (`K`) into word chars.
    for pat in [r"\w", r"[\w]", r"[\w.-]", r"[^\W]"] {
      let reg = HybridRegex::with_flags(pat, "i").unwrap();
      assert!(!reg.uses_ecma(), "/{pat}/i should stay on the fast engine");
      assert!(reg.matches("a"));
      assert!(reg.matches("A"));
      assert!(reg.matches("_"));
      assert!(!reg.matches("é"), "/{pat}/i must not match 'é'");
      assert!(!reg.matches("\u{017f}"), "/{pat}/i must not match 'ſ'");
      assert!(!reg.matches("\u{212a}"), "/{pat}/i must not match 'K'");
    }

    for pat in [r"\W", r"[\W]", r"[^\w]"] {
      let reg = HybridRegex::with_flags(pat, "i").unwrap();
      assert!(!reg.uses_ecma(), "/{pat}/i should stay on the fast engine");
      assert!(reg.matches("é"), "/{pat}/i should match 'é'");
      assert!(reg.matches("\u{017f}"), "/{pat}/i should match 'ſ'");
      assert!(reg.matches("\u{212a}"), "/{pat}/i should match 'K'");
      assert!(!reg.matches("a"));
      assert!(!reg.matches("A"));
    }

    let i_boundary_s = HybridRegex::with_flags("\\b\u{017f}", "i").unwrap();
    assert!(!i_boundary_s.uses_ecma());
    assert!(!i_boundary_s.matches("\u{017f}a"));
    assert!(i_boundary_s.matches("a\u{017f}"));

    let i_boundary_k = HybridRegex::with_flags("\\b\u{212a}", "i").unwrap();
    assert!(!i_boundary_k.uses_ecma());
    assert!(!i_boundary_k.matches("\u{212a}a"));
    assert!(i_boundary_k.matches("a\u{212a}"));

    // Mixed cased chars + `\w`/`\W` inside `[...]` under `i` stay on the fast
    // engine, still fold `'é'`/`'a'`, and do not treat non-ASCII letters as `\w`.
    let mixed = HybridRegex::with_flags(r"[é\w]", "i").unwrap();
    assert!(!mixed.uses_ecma());
    assert!(mixed.matches("É"));
    assert!(mixed.matches("a"));
    assert!(!mixed.matches("à"));

    let mixed_neg = HybridRegex::with_flags(r"[^a\W]", "i").unwrap();
    assert!(!mixed_neg.uses_ecma());
    assert!(mixed_neg.matches("b"));
    assert!(!mixed_neg.matches("A"));
    assert!(!mixed_neg.matches("é"));
    assert!(!mixed_neg.matches("\u{017f}"));
    assert!(!mixed_neg.matches("\u{212a}"));

    // Non-`u` `i` literals and pure-ASCII classes must not fold `s`/`k` onto `ſ`/`K`.
    let style = HybridRegex::with_flags(r"\bstyle\b", "i").unwrap();
    assert!(!style.uses_ecma());
    assert!(style.matches("Style"));
    assert!(!style.matches("x\u{017f}tyle"));
    assert!(!style.matches("\u{017f}tyle"));

    let key = HybridRegex::with_flags(r"\bkey", "i").unwrap();
    assert!(!key.uses_ecma());
    assert!(key.matches("Key"));
    assert!(!key.matches("a\u{212a}ey"));
    assert!(!key.matches("\u{212a}ey"));

    let class_sk = HybridRegex::with_flags(r"\b[sk]ey", "i").unwrap();
    assert!(!class_sk.uses_ecma());
    assert!(class_sk.matches("sey"));
    assert!(class_sk.matches("Key"));
    assert!(!class_sk.matches("x\u{017f}ey"));
    assert!(!class_sk.matches("a\u{212a}ey"));

    let ascii_alpha = HybridRegex::with_flags(r"^[a-z]+$", "i").unwrap();
    assert!(!ascii_alpha.uses_ecma());
    assert!(ascii_alpha.matches("Style"));
    assert!(!ascii_alpha.matches("x\u{017f}tyle"));
    assert!(!ascii_alpha.matches("a\u{212a}ey"));

    let neg_s = HybridRegex::with_flags(r"[^s]", "i").unwrap();
    assert!(!neg_s.uses_ecma());
    assert!(neg_s.matches("\u{017f}"));
    assert!(!neg_s.matches("s"));
    assert!(!neg_s.matches("S"));

    let neg_alpha = HybridRegex::with_flags(r"[^a-z]", "i").unwrap();
    assert!(!neg_alpha.uses_ecma());
    assert!(neg_alpha.matches("\u{017f}"));
    assert!(neg_alpha.matches("\u{212a}"));
    assert!(!neg_alpha.matches("S"));
    assert!(!neg_alpha.matches("k"));

    // Named capture headers containing `s`/`k` must not be rewritten.
    let named_sk = HybridRegex::with_flags(r"(?<style>style)-(?<key>key)", "i").unwrap();
    assert!(!named_sk.uses_ecma());
    assert!(named_sk.matches("Style-Key"));
    assert!(!named_sk.matches("\u{017f}tyle-key"));
    assert!(!named_sk.matches("style-\u{212a}ey"));

    // Hex/Unicode escapes encoding ASCII `s`/`k` (outside and inside `[...]`)
    // also avoid `ſ`/`K` under non-`u` `i`.
    let hex_s = HybridRegex::with_flags(r"\b\x73tyle\b", "i").unwrap();
    assert!(!hex_s.uses_ecma());
    assert!(hex_s.matches("Style"));
    assert!(!hex_s.matches("x\u{017f}tyle"));

    let unicode_k = HybridRegex::with_flags(r"\b\u006bey", "i").unwrap();
    assert!(!unicode_k.uses_ecma());
    assert!(unicode_k.matches("Key"));
    assert!(!unicode_k.matches("a\u{212a}ey"));

    for pat in [r"\b[\x73]tyle\b", r"\b[\u0073]tyle\b"] {
      let reg = HybridRegex::with_flags(pat, "i").unwrap();
      assert!(!reg.uses_ecma(), "/{pat}/i should stay on the fast engine");
      assert!(reg.matches("Style"));
      assert!(!reg.matches("x\u{017f}tyle"));
    }

    for pat in [r"\b[\x6b]ey", r"\b[\x4b]ey", r"\b[\u006b]ey"] {
      let reg = HybridRegex::with_flags(pat, "i").unwrap();
      assert!(!reg.uses_ecma(), "/{pat}/i should stay on the fast engine");
      assert!(reg.matches("Key"));
      assert!(!reg.matches("a\u{212a}ey"));
    }

    for pat in [r"^[\x61-\x7a]+$", r"^[\u0061-\u007a]+$"] {
      let reg = HybridRegex::with_flags(pat, "i").unwrap();
      assert!(!reg.uses_ecma());
      assert!(reg.matches("Style"));
      assert!(!reg.matches("x\u{017f}tyle"));
      assert!(!reg.matches("a\u{212a}ey"));
    }

    for pat in [r"[^\x73]", r"[^\u0073]"] {
      let reg = HybridRegex::with_flags(pat, "i").unwrap();
      assert!(!reg.uses_ecma());
      assert!(reg.matches("\u{017f}"));
      assert!(!reg.matches("s"));
      assert!(!reg.matches("S"));
    }

    // Non-ASCII hex escapes inside `[...]` still case-fold normally, and
    // out-of-order hex ranges are still rejected.
    let hex_e_acute = HybridRegex::with_flags(r"[\xe9]", "i").unwrap();
    assert!(!hex_e_acute.uses_ecma());
    assert!(hex_e_acute.matches("É"));
    HybridRegex::with_flags(r"[\x73-\x5a]", "i").unwrap_err();

    // Digits have no case folding, so `[a-z\d]/i` stays on the fast engine.
    let alpha_digit = HybridRegex::with_flags(r"[a-z\d]", "i").unwrap();
    assert!(!alpha_digit.uses_ecma());
    assert!(alpha_digit.matches("A"));
    assert!(alpha_digit.matches("5"));
    assert!(!alpha_digit.matches("١"));
    assert!(!alpha_digit.matches("\u{017f}"));

    // `u` alone (without `i`): `\w`/`\d`/`\b` are still strictly ASCII and fast.
    let u_word = HybridRegex::with_flags(r"\w", "u").unwrap();
    assert!(!u_word.uses_ecma());
    assert!(!u_word.matches("é"));
    assert!(!u_word.matches("\u{017f}"));
    assert!(!u_word.matches("\u{212a}"));

    // `iu` flags: `\w`/`\W` (outside and inside `[...]`) include `ſ`/`K` on the
    // fast `regex` engine; only `\b`/`\B` under active `iu` fall back to `regress`.
    for flags in ["iu", "iug", "iud"] {
      let iu_word = HybridRegex::with_flags(r"\w", flags).unwrap();
      assert!(!iu_word.uses_ecma(), "/\\w/{flags} should stay on the fast engine");
      assert!(iu_word.matches("\u{017f}"));
      assert!(iu_word.matches("\u{212a}"));
      assert!(!iu_word.matches("é"));

      let iu_non_word = HybridRegex::with_flags(r"\W", flags).unwrap();
      assert!(!iu_non_word.uses_ecma(), "/\\W/{flags} should stay on the fast engine");
      assert!(!iu_non_word.matches("\u{017f}"));
      assert!(!iu_non_word.matches("\u{212a}"));
      assert!(!iu_non_word.matches("s"));
      assert!(!iu_non_word.matches("k"));
      assert!(iu_non_word.matches("é"));

      let iu_class_word = HybridRegex::with_flags(r"[\w]", flags).unwrap();
      assert!(!iu_class_word.uses_ecma());
      assert!(iu_class_word.matches("\u{017f}"));
      assert!(iu_class_word.matches("\u{212a}"));
      assert!(!iu_class_word.matches("é"));

      // Regression checks for `\W` inside character classes under `iu`:
      // `regress` wrongly folds `\W` to pull in `s`/`S`/`k`/`K`/`ſ`/`K`.
      let iu_neg_non_word_underscore = HybridRegex::with_flags(r"^[^\W_]+$", flags).unwrap();
      assert!(!iu_neg_non_word_underscore.uses_ecma());
      assert!(iu_neg_non_word_underscore.matches("desk"));
      assert!(iu_neg_non_word_underscore.matches("\u{017f}"));
      assert!(iu_neg_non_word_underscore.matches("\u{212a}"));
      assert!(!iu_neg_non_word_underscore.matches("_"));
      assert!(!iu_neg_non_word_underscore.matches("a_b"));
      assert!(!iu_neg_non_word_underscore.matches("é"));

      let iu_class_non_word_underscore = HybridRegex::with_flags(r"[\W_]", flags).unwrap();
      assert!(!iu_class_non_word_underscore.uses_ecma());
      assert!(iu_class_non_word_underscore.matches("_"));
      assert!(iu_class_non_word_underscore.matches("é"));
      assert!(!iu_class_non_word_underscore.matches("s"));
      assert!(!iu_class_non_word_underscore.matches("kit"));
      assert!(!iu_class_non_word_underscore.matches("desk"));
      assert!(!iu_class_non_word_underscore.matches("\u{017f}"));
      assert!(!iu_class_non_word_underscore.matches("\u{212a}"));

      let iu_boundary = HybridRegex::with_flags("\\b\u{017f}", flags).unwrap();
      assert!(iu_boundary.uses_ecma());
      assert!(iu_boundary.matches("\u{017f}a"));
      assert!(!iu_boundary.matches("a\u{017f}"));

      // `\b` + `[\W]` under `iu` goes through `regress`, which must still get
      // the corrected `\W` set while preserving original `source_and_flags()`.
      let iu_boundary_class = HybridRegex::with_flags(r"^\b[\W_]$", flags).unwrap();
      assert!(iu_boundary_class.uses_ecma());
      assert_eq!(iu_boundary_class.source_and_flags(), (r"^\b[\W_]$", flags));
      assert!(iu_boundary_class.matches("_"));
      assert!(!iu_boundary_class.matches("s"));
      assert!(!iu_boundary_class.matches("k"));
      assert!(!iu_boundary_class.matches("\u{017f}"));
      assert!(!iu_boundary_class.matches("\u{212a}"));

      let iu_boundary_neg_class = HybridRegex::with_flags(r"^\b[^\W_]+\b$", flags).unwrap();
      assert!(iu_boundary_neg_class.uses_ecma());
      assert!(iu_boundary_neg_class.matches("desk"));
      assert!(iu_boundary_neg_class.matches("DESK"));
      assert!(iu_boundary_neg_class.matches("\u{017f}\u{212a}"));
      assert!(!iu_boundary_neg_class.matches("_"));
      assert!(!iu_boundary_neg_class.matches("a_b"));
      assert!(!iu_boundary_neg_class.matches("é"));

      // JS-valid `[\b\W_]` alongside `\b` under `iu`, and invalid `[\W-a]/iu`.
      let iu_backspace_and_non_word = HybridRegex::with_flags(r"\b[\b\W_]", flags).unwrap();
      assert!(iu_backspace_and_non_word.uses_ecma());
      assert!(iu_backspace_and_non_word.matches("a\x08"));
      assert!(iu_backspace_and_non_word.matches("_"));
      assert!(!iu_backspace_and_non_word.matches("s"));
      HybridRegex::with_flags(r"\b[\W-a]", flags).unwrap_err();
    }

    // Patterns under `iu` without `\b`/`\B` stay on the fast engine, and `s`/`k`
    // literals under `iu` still Unicode-fold onto `ſ`/`K`.
    let iu_plain = HybridRegex::with_flags("style", "iu").unwrap();
    assert!(!iu_plain.uses_ecma());
    assert!(iu_plain.matches("STYLE"));
    assert!(iu_plain.matches("\u{017f}tyle"));

    let iu_digit = HybridRegex::with_flags(r"\d+", "iu").unwrap();
    assert!(!iu_digit.uses_ecma());
    assert!(iu_digit.matches("123"));
    assert!(!iu_digit.matches("١٢٣"));
  }

  #[test]
  fn scoped_inline_modifiers_track_case_insensitivity() {
    // ES2025 inline modifiers: track the effective `i` flag per group scope.
    let inline_i = HybridRegex::new(r"(?i:\w)").unwrap();
    assert!(!inline_i.uses_ecma());
    assert!(inline_i.matches("a"));
    assert!(!inline_i.matches("\u{017f}"));

    let inline_i_style = HybridRegex::new(r"(?i:\bstyle\b)").unwrap();
    assert!(!inline_i_style.uses_ecma());
    assert!(inline_i_style.matches("Style"));
    assert!(!inline_i_style.matches("x\u{017f}tyle"));

    let inline_iu = HybridRegex::with_flags(r"(?i:\w)", "u").unwrap();
    assert!(!inline_iu.uses_ecma());
    assert!(inline_iu.matches("\u{017f}"));
    assert!(inline_iu.matches("\u{212a}"));
    assert!(!inline_iu.matches("é"));

    // Scoped `(?-i:...)` under `iu` disables `i` for the shorthands inside,
    // so they keep the ASCII rewrite and stay on the fast `regex` engine.
    let scoped_neg_i = HybridRegex::with_flags(r"^(?-i:\w+)$", "iu").unwrap();
    assert!(!scoped_neg_i.uses_ecma());
    assert!(scoped_neg_i.matches("abc_123"));
    assert!(!scoped_neg_i.matches("é"));
    assert!(!scoped_neg_i.matches("\u{017f}"));
    assert!(!scoped_neg_i.matches("\u{212a}"));

    let scoped_neg_i_class = HybridRegex::with_flags(r"^(?-i:[\w.-]+)$", "iu").unwrap();
    assert!(!scoped_neg_i_class.uses_ecma());
    assert!(scoped_neg_i_class.matches("abc-1.2"));
    assert!(!scoped_neg_i_class.matches("\u{017f}"));

    let scoped_neg_i_boundary = HybridRegex::with_flags(r"(?-i:\bfoo\b)", "iu").unwrap();
    assert!(!scoped_neg_i_boundary.uses_ecma());
    assert!(scoped_neg_i_boundary.matches("\u{017f}foo"));
    assert!(!scoped_neg_i_boundary.matches("FOO"));

    let outer_i_inner_neg_i = HybridRegex::with_flags(r"foo(?-i:\w+)", "iu").unwrap();
    assert!(!outer_i_inner_neg_i.uses_ecma());
    assert!(outer_i_inner_neg_i.matches("FOO_1"));
    assert!(!outer_i_inner_neg_i.matches("FOO\u{017f}"));

    // Shorthand outside a `(?i:...)` scope under `u` stays on the fast engine.
    let outside_inline_i = HybridRegex::with_flags(r"\w(?i:a)", "u").unwrap();
    assert!(!outside_inline_i.uses_ecma());
    assert!(outside_inline_i.matches("0A"));
    assert!(!outside_inline_i.matches("\u{017f}a"));

    // Nested `(?i:(?-i:\w))` under `u` disables `i` again -> fast engine.
    let nested_off = HybridRegex::with_flags(r"(?i:(?-i:\w))", "u").unwrap();
    assert!(!nested_off.uses_ecma());
    assert!(nested_off.matches("a"));
    assert!(!nested_off.matches("\u{017f}"));

    // Combined modifier flags disabling `i` under `iu` -> fast engine.
    let multi_mod_off = HybridRegex::with_flags(r"(?ms-i:\w)", "iu").unwrap();
    assert!(!multi_mod_off.uses_ecma());
    assert!(multi_mod_off.matches("a"));
    assert!(!multi_mod_off.matches("\u{017f}"));

    // Mixed scopes with `\w` stay on the fast engine and respect each scope's `i`.
    let after_neg_i = HybridRegex::with_flags(r"(?-i:\w+)\w", "iu").unwrap();
    assert!(!after_neg_i.uses_ecma());
    assert!(after_neg_i.matches("a\u{017f}"));
    assert!(!after_neg_i.matches("\u{017f}a"));

    let nested_on = HybridRegex::with_flags(r"(?-i:(?i:\w))", "iu").unwrap();
    assert!(!nested_on.uses_ecma());
    assert!(nested_on.matches("\u{017f}"));

    let mod_keeps_iu = HybridRegex::with_flags(r"(?m:\w)", "iu").unwrap();
    assert!(!mod_keeps_iu.uses_ecma());
    assert!(mod_keeps_iu.matches("\u{017f}"));

    let multi_mod_on = HybridRegex::with_flags(r"(?i-ms:\w)", "u").unwrap();
    assert!(!multi_mod_on.uses_ecma());
    assert!(multi_mod_on.matches("\u{017f}"));

    // Controls with `\b` that MUST still fall back to `regress` under active `iu`:
    let boundary_after_neg_i = HybridRegex::with_flags("(?-i:\\w+)\\b\u{017f}", "iu").unwrap();
    assert!(boundary_after_neg_i.uses_ecma());
    assert!(!boundary_after_neg_i.matches("a\u{017f}"));

    let boundary_nested_on = HybridRegex::with_flags("(?-i:(?i:\\b\u{017f}))", "iu").unwrap();
    assert!(boundary_nested_on.uses_ecma());
    assert!(boundary_nested_on.matches("\u{017f}a"));

    let boundary_mod_keeps_iu = HybridRegex::with_flags("(?m:\\b\u{017f})", "iu").unwrap();
    assert!(boundary_mod_keeps_iu.uses_ecma());
    assert!(boundary_mod_keeps_iu.matches("\u{017f}a"));

    let boundary_multi_mod_on = HybridRegex::with_flags("(?i-ms:\\b\u{017f})", "u").unwrap();
    assert!(boundary_multi_mod_on.uses_ecma());
    assert!(boundary_multi_mod_on.matches("\u{017f}a"));

    let boundary_inline_iu_class = HybridRegex::with_flags(r"(?i:^\b[\W_]$)", "u").unwrap();
    assert!(boundary_inline_iu_class.uses_ecma());
    assert!(boundary_inline_iu_class.matches("_"));
    assert!(!boundary_inline_iu_class.matches("s"));

    // Duplicate `i` modifier is invalid in JS.
    HybridRegex::with_flags(r"(?i-i:\w)", "iu").unwrap_err();
  }

  #[test]
  fn unicode_whitespace_and_captures_are_preserved() {
    // `\s` is Unicode-aware in JS too and must remain so.
    let space = HybridRegex::new(r"\s").unwrap();
    assert!(!space.uses_ecma());
    assert!(space.matches("\u{00a0}"));
    assert!(space.matches("\u{2003}"));

    // Non-capturing wrappers added for `\b`/`\w`/`\W` must not shift capture indices.
    let reg = HybridRegex::with_flags(r"\b(\w+)-(\d+)\b", "i").unwrap();
    assert!(!reg.uses_ecma());
    assert_eq!(reg.replace("éfoo-42!", "$2:$1"), "é42:foo!");
    assert_eq!(reg.replace("é-١٢", "$2:$1"), "é-١٢");
  }
}
