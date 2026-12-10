use std::{borrow::Cow, fmt, ops::Range};

use crate::concat_string;

/// Uses `regex` for common JavaScript patterns and falls back to `regress` for
/// features such as backreferences and lookaround assertions.
#[derive(Clone)]
pub struct HybridRegex(HybridRegexInner);

#[derive(Clone)]
enum HybridRegexInner {
  Optimized(regex::Regex),
  /// `sticky` holds the `y` flag, which `regress` ignores. Only `matches` honors it.
  /// `regress::Regex` cannot give back its pattern, so `source` and `flags` keep it.
  Ecma {
    regex: regress::Regex,
    sticky: bool,
    source: Box<str>,
    flags: Box<str>,
  },
}

impl fmt::Debug for HybridRegex {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match &self.0 {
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
    Self(HybridRegexInner::Optimized(regex))
  }

  #[inline(never)]
  pub fn new_ecma(pattern: &str) -> anyhow::Result<Self> {
    let regex = regress::Regex::new(pattern)?;
    Ok(Self(HybridRegexInner::Ecma {
      regex,
      sticky: false,
      source: pattern.into(),
      flags: "".into(),
    }))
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
      return Ok(Self::from_optimized(reg));
    }
    let regex = regress::Regex::with_flags(pattern, flags)?;
    Ok(Self(HybridRegexInner::Ecma {
      regex,
      sticky: flags.contains('y'),
      source: pattern.into(),
      flags: flags.into(),
    }))
  }

  pub fn as_optimized(&self) -> Option<&regex::Regex> {
    match &self.0 {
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
    match &self.0 {
      HybridRegexInner::Optimized(_) => None,
      HybridRegexInner::Ecma { regex, .. } => Some(HybridMatches(regex.find_from(text, start))),
    }
  }

  pub fn regex_pattern(&self) -> Option<&str> {
    match &self.0 {
      HybridRegexInner::Optimized(regex) => Some(regex.as_str()),
      HybridRegexInner::Ecma { .. } => None,
    }
  }

  /// Returns `(pattern, flags)`. The optimized engine keeps its flags inside the
  /// pattern (for example `(?Ri)a`), so its flags part is empty.
  pub fn source_and_flags(&self) -> (&str, &str) {
    match &self.0 {
      HybridRegexInner::Optimized(regex) => (regex.as_str(), ""),
      HybridRegexInner::Ecma { source, flags, .. } => (source, flags),
    }
  }

  pub fn matches(&self, text: &str) -> bool {
    match &self.0 {
      HybridRegexInner::Optimized(regex) => regex.is_match(text),
      HybridRegexInner::Ecma { .. } => self.matches_ecma(text),
    }
  }

  pub fn replace<'a>(&self, haystack: &'a str, replacement: &str) -> Cow<'a, str> {
    match &self.0 {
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
    match &self.0 {
      HybridRegexInner::Optimized(regex) => regex.replace_all(haystack, replacement),
      HybridRegexInner::Ecma { .. } => self.replace_all_ecma(haystack, replacement),
    }
  }

  #[inline(never)]
  fn matches_ecma(&self, text: &str) -> bool {
    let HybridRegexInner::Ecma { sticky, .. } = self.0 else { unreachable!() };
    self
      .find_from(text, 0)
      .and_then(|mut matches| matches.next())
      .is_some_and(|m| !sticky || m.range().start == 0)
  }

  #[inline(never)]
  fn replace_ecma<'a>(&self, haystack: &'a str, replacement: &str) -> Cow<'a, str> {
    let HybridRegexInner::Ecma { regex, .. } = &self.0 else { unreachable!() };
    let Some(mut matches) = self.find_from(haystack, 0) else { unreachable!() };
    if matches.next().is_none() {
      return Cow::Borrowed(haystack);
    }
    Cow::Owned(regex.replace(haystack, replacement))
  }

  #[inline(never)]
  fn replace_all_ecma<'a>(&self, haystack: &'a str, replacement: &str) -> Cow<'a, str> {
    let HybridRegexInner::Ecma { regex, .. } = &self.0 else { unreachable!() };
    let Some(mut matches) = self.find_from(haystack, 0) else { unreachable!() };
    if matches.next().is_none() {
      return Cow::Borrowed(haystack);
    }
    Cow::Owned(regex.replace_all(haystack, replacement))
  }

  #[cfg(test)]
  fn uses_ecma(&self) -> bool {
    matches!(self.0, HybridRegexInner::Ecma { .. })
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

/// Builds a `regex`-crate pattern with ECMAScript semantics for CRLF and the
/// ASCII-only shorthands (`\b`, `\B`, `\w`, `\W`, `\d`, `\D`), or returns
/// `None` when the pattern needs the `regress` fallback.
///
/// In the `regex` crate (with `unicode-perl` enabled), `\b`, `\w`, and `\d`
/// are Unicode-aware — matching non-ASCII digits/letters and causing the lazy
/// DFA to bail out on non-ASCII bytes for `\b`. In JavaScript they are
/// ASCII-only, except `\w`/`\W`/`\b`/`\B` where both `i` and `u` are active
/// (which also include `\u{017f}` `ſ` and `\u{212a}` `K` and are left to
/// `regress`). The effective `i` flag is tracked per group so scoped modifiers
/// such as `(?-i:\w+)` under `iu` stay on the fast `regex` engine.
fn build_regex_crate_pattern(pattern: &str, engine_flags: &str) -> Option<String> {
  // ECMAScript regex treats CRLF as a line break like LF
  // (e.g. `/a$/m.test("a\r\n")` and `/a$/m.test("a\n")` both return `true`).
  // Also when `s` flag is not used, `.` does not match CRLF like LF does not.
  if !pattern.contains('\\') && !pattern.contains('[') {
    return Some(concat_string!("(?R", engine_flags, ")", pattern));
  }

  let has_u = engine_flags.contains('u');
  let mut current_i = engine_flags.contains('i');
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
            Some("(?-u:\\b)")
          }
          b'B' => {
            if iu_active {
              return None;
            }
            Some("(?-u:\\B)")
          }
          b'w' => {
            if iu_active {
              return None;
            }
            Some(if current_i { "(?-i:[0-9A-Za-z_])" } else { "[0-9A-Za-z_]" })
          }
          b'W' => {
            if iu_active {
              return None;
            }
            Some(if current_i { "(?-i:[^0-9A-Za-z_])" } else { "[^0-9A-Za-z_]" })
          }
          b'd' => Some("[0-9]"),
          b'D' => Some("[^0-9]"),
          _ => None,
        };
        if let Some(repl) = replacement {
          out.push_str(&pattern[last_copied..i]);
          out.push_str(repl);
          i += 2;
          last_copied = i;
        } else {
          let ch_len = pattern[i + 1..].chars().next().map_or(1, char::len_utf8);
          i += 1 + ch_len;
        }
      }
      b'[' => {
        out.push_str(&pattern[last_copied..i]);
        i = rewrite_char_class(pattern, i, has_u && current_i, current_i, &mut out)?;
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
      _ => {
        i += 1;
      }
    }
  }

  out.push_str(&pattern[last_copied..]);
  Some(out)
}

enum GroupModifier {
  /// Scoped modifier group `(?ims-ims:...)`: saves the outer `i` flag on the
  /// group stack and applies `i_override` until the matching `)`.
  Scoped { i_override: Option<bool>, next_pos: usize },
  /// Bare flag toggle `(?i)` / `(?-i)`: updates the current scope's `i` flag
  /// without opening a new group.
  InlineToggle { i_override: Option<bool>, next_pos: usize },
  /// Plain capturing, non-capturing `(?:...)`, named `(?<name>...)`, or
  /// lookaround group that leaves `i` unchanged.
  Normal,
}

/// Inspects a `(` at `open_pos` outside a character class for inline modifier
/// flags (`(?ims-ims:...)` or bare `(?i)`). Returns `None` on invalid modifier
/// syntax (such as duplicate `i` or `--`) so `regress` reports the JS error.
fn parse_group_modifier(bytes: &[u8], open_pos: usize) -> Option<GroupModifier> {
  if bytes.get(open_pos + 1) != Some(&b'?') {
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

fn range_is_case_invariant(lhs: ClassAtomKind, rhs: ClassAtomKind) -> bool {
  match (lhs, rhs) {
    (ClassAtomKind::AsciiLit(lo), ClassAtomKind::AsciiLit(hi)) if lo <= hi => {
      hi < b'A' || (lo > b'Z' && hi < b'a') || lo > b'z'
    }
    _ => false,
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
          let end = if bytes.get(pos + 2).is_some_and(u8::is_ascii_hexdigit)
            && bytes.get(pos + 3).is_some_and(u8::is_ascii_hexdigit)
          {
            pos + 4
          } else {
            pos + 2
          };
          Some((ClassAtomKind::OtherMaybeCased, end))
        }
        b'u' => {
          let end = if bytes.get(pos + 2) == Some(&b'{') {
            let mut j = pos + 3;
            while j < bytes.len() && bytes[j].is_ascii_hexdigit() {
              j += 1;
            }
            if j > pos + 3 && bytes.get(j) == Some(&b'}') { j + 1 } else { pos + 2 }
          } else if pos + 6 <= bytes.len()
            && bytes[pos + 2..pos + 6].iter().all(u8::is_ascii_hexdigit)
          {
            pos + 6
          } else {
            pos + 2
          };
          Some((ClassAtomKind::OtherMaybeCased, end))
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
  iu_active: bool,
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

  let mut has_word_class = false;
  let mut has_cased_item = false;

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
      if !range_is_case_invariant(atom, rhs) {
        has_cased_item = true;
      }
      out.push_str(&pattern[atom_start..rhs_end]);
      pos = rhs_end;
    } else {
      match atom {
        ClassAtomKind::Word => {
          if iu_active {
            return None;
          }
          has_word_class = true;
          out.push_str("[0-9A-Za-z_]");
        }
        ClassAtomKind::NonWord => {
          if iu_active {
            return None;
          }
          has_word_class = true;
          out.push_str("[^0-9A-Za-z_]");
        }
        ClassAtomKind::Digit => {
          out.push_str("[0-9]");
        }
        ClassAtomKind::NonDigit => {
          out.push_str("[^0-9]");
        }
        ClassAtomKind::AsciiLit(b) => {
          if b.is_ascii_alphabetic() {
            has_cased_item = true;
          }
          out.push_str(&pattern[atom_start..atom_end]);
        }
        ClassAtomKind::OtherCaseInvariant => {
          out.push_str(&pattern[atom_start..atom_end]);
        }
        ClassAtomKind::OtherMaybeCased => {
          has_cased_item = true;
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

  if i_active && has_word_class && !has_cased_item {
    // Under `i` (without `u`), `regex` Unicode-case-folds `[0-9A-Za-z_]` to
    // include `ſ`/`K`, whereas JS `\w`/`\W` stay strictly ASCII. Disabling `i`
    // for the class avoids that folding whenever no other item in the class is
    // case-sensitive (e.g. `[\w]`, `[^\w]`, `[\W]`, `[\w.-]`).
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
    assert_ne!(plain.source_and_flags(), insensitive.source_and_flags());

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

    // Digits have no case folding, so `[a-z\d]/i` stays on the fast engine.
    let alpha_digit = HybridRegex::with_flags(r"[a-z\d]", "i").unwrap();
    assert!(!alpha_digit.uses_ecma());
    assert!(alpha_digit.matches("A"));
    assert!(alpha_digit.matches("5"));
    assert!(!alpha_digit.matches("١"));

    // `u` alone (without `i`): `\w`/`\d`/`\b` are still strictly ASCII and fast.
    let u_word = HybridRegex::with_flags(r"\w", "u").unwrap();
    assert!(!u_word.uses_ecma());
    assert!(!u_word.matches("é"));
    assert!(!u_word.matches("\u{017f}"));
    assert!(!u_word.matches("\u{212a}"));

    // `iu` flags: JS `\w`/`\W`/`\b`/`\B` include `ſ` and `K`, so keep `regress`.
    for flags in ["iu", "iug", "iud"] {
      let iu_word = HybridRegex::with_flags(r"\w", flags).unwrap();
      assert!(iu_word.uses_ecma(), "/\\w/{flags} should use regress");
      assert!(iu_word.matches("\u{017f}"));
      assert!(iu_word.matches("\u{212a}"));
      assert!(!iu_word.matches("é"));

      let iu_non_word = HybridRegex::with_flags(r"\W", flags).unwrap();
      assert!(iu_non_word.uses_ecma());
      assert!(!iu_non_word.matches("\u{017f}"));
      assert!(!iu_non_word.matches("\u{212a}"));
      assert!(iu_non_word.matches("é"));

      let iu_class_word = HybridRegex::with_flags(r"[\w]", flags).unwrap();
      assert!(iu_class_word.uses_ecma());
      assert!(iu_class_word.matches("\u{017f}"));

      let iu_boundary = HybridRegex::with_flags("\\b\u{017f}", flags).unwrap();
      assert!(iu_boundary.uses_ecma());
      assert!(iu_boundary.matches("\u{017f}a"));
      assert!(!iu_boundary.matches("a\u{017f}"));
    }

    // Patterns under `iu` without `\w`/`\W`/`\b`/`\B` stay on the fast engine.
    let iu_plain = HybridRegex::with_flags("foo", "iu").unwrap();
    assert!(!iu_plain.uses_ecma());
    assert!(iu_plain.matches("FOO"));

    let iu_digit = HybridRegex::with_flags(r"\d+", "iu").unwrap();
    assert!(!iu_digit.uses_ecma());
    assert!(iu_digit.matches("123"));
    assert!(!iu_digit.matches("١٢٣"));

    // ES2025 inline modifiers: track the effective `i` flag per group scope.
    let inline_i = HybridRegex::new(r"(?i:\w)").unwrap();
    assert!(!inline_i.uses_ecma());
    assert!(inline_i.matches("a"));
    assert!(!inline_i.matches("\u{017f}"));

    let inline_iu = HybridRegex::with_flags(r"(?i:\w)", "u").unwrap();
    assert!(inline_iu.uses_ecma());
    assert!(inline_iu.matches("\u{017f}"));
    assert!(inline_iu.matches("\u{212a}"));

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

    // Controls that MUST still fall back to `regress`:
    // 1) A shorthand after `(?-i:...)` closes is back in outer `iu`.
    let after_neg_i = HybridRegex::with_flags(r"(?-i:\w+)\w", "iu").unwrap();
    assert!(after_neg_i.uses_ecma());
    assert!(after_neg_i.matches("a\u{017f}"));
    assert!(!after_neg_i.matches("\u{017f}a"));

    // 2) Nested `(?i:...)` inside `(?-i:...)` re-enables `i` under `iu`.
    let nested_on = HybridRegex::with_flags(r"(?-i:(?i:\w))", "iu").unwrap();
    assert!(nested_on.uses_ecma());
    assert!(nested_on.matches("\u{017f}"));

    // 3) Modifier group without `i` (e.g. `(?m:...)`) preserves outer `iu`.
    let mod_keeps_iu = HybridRegex::with_flags(r"(?m:\w)", "iu").unwrap();
    assert!(mod_keeps_iu.uses_ecma());
    assert!(mod_keeps_iu.matches("\u{017f}"));

    // 4) Combined modifier group enabling `i` under `u`.
    let multi_mod_on = HybridRegex::with_flags(r"(?i-ms:\w)", "u").unwrap();
    assert!(multi_mod_on.uses_ecma());
    assert!(multi_mod_on.matches("\u{017f}"));

    // 5) Duplicate `i` modifier is invalid in JS.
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
