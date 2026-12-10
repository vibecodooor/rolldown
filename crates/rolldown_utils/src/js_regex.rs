use std::{
  borrow::Cow,
  fmt,
  ops::Range,
  sync::{Arc, OnceLock},
};

use crate::concat_string;

/// Uses `regex` for common JavaScript patterns (rewriting `\b`, `\B`, `\w`,
/// `\W`, `\d`, `\D`, and non-`u` `i` `s`/`k` folding to ECMAScript semantics)
/// and falls back to `regress` for unsupported syntax or flags — such as
/// backreferences, lookaround assertions, `y`/`v` flags, and JS-specific
/// character-class constructs (`[\b]`, `[]`/`[^]`, or shorthand ranges).
/// Patterns with `\b`/`\B` under active `iu` run on `regex` via `(?-u:\b)`.
/// On inputs containing `ſ` (`U+017F`) or `K` (`U+212A`), pure-`iu` patterns
/// stay linear-time on `regex` by normalizing `ſ`/`K` to `s`/`k` and mapping
/// byte offsets back; mixed-scope patterns that also contain a case-sensitive
/// atom lazily fall back to `regress`.
#[derive(Clone)]
pub struct HybridRegex {
  inner: HybridRegexInner,
  source: Box<str>,
  flags: Box<str>,
}

#[derive(Clone)]
enum HybridRegexInner {
  Optimized {
    regex: regex::Regex,
    /// Handling for patterns with `\b`/`\B` under active `iu` on inputs
    /// containing `ſ` (`U+017F`) or `K` (`U+212A`).
    iu_boundary: Option<IuBoundaryFallback>,
  },
  /// `sticky` holds the `y` flag, which `regress` ignores. Only `matches` honors it.
  Ecma { regex: regress::Regex, sticky: bool },
}

#[derive(Clone)]
enum IuBoundaryFallback {
  /// Every matching atom is under `iu`, so `{s, S, ſ}` and `{k, K, K}` fold
  /// identically: normalize `ſ`/`K` to `s`/`k` and match on `regex`.
  Normalize,
  /// Pattern mixes a case-sensitive atom with an `iu` `\b`/`\B`: lazily
  /// compile and run `regress` when the text contains `ſ` or `K`.
  Regress(Arc<OnceLock<Option<regress::Regex>>>),
}

enum TextEngine<'a> {
  Optimized(&'a regex::Regex),
  Mapped(&'a regex::Regex),
  Ecma(&'a regress::Regex),
}

impl fmt::Debug for HybridRegex {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match &self.inner {
      HybridRegexInner::Optimized { regex, .. } => {
        f.debug_tuple("Optimized").field(&regex.as_str()).finish()
      }
      // `regress::Regex`'s derived formatter walks its compiled instruction program. Apart from
      // producing noisy output, calling it retains every instruction's formatter in release builds.
      HybridRegexInner::Ecma { .. } => f.write_str("Ecma(..)"),
    }
  }
}

/// An iterator over matches returned by [`HybridRegex::find_from`].
#[derive(Debug)]
pub struct HybridMatches<'regex, 'text>(HybridMatchesInner<'regex, 'text>);

#[derive(Debug)]
enum HybridMatchesInner<'regex, 'text> {
  Ecma(regress::Matches<'regex, 'text>),
  Mapped {
    regex: &'regex regex::Regex,
    mapped: String,
    offsets: Vec<(usize, usize)>,
    locs: regex::CaptureLocations,
    pos: usize,
    last_match_end: Option<usize>,
  },
}

/// A match returned by [`HybridMatches`].
#[derive(Debug, Clone)]
pub struct HybridMatch(HybridMatchInner);

#[derive(Debug, Clone)]
enum HybridMatchInner {
  Ecma(regress::Match),
  Mapped { range: Range<usize>, captures: Vec<Option<Range<usize>>> },
}

impl Iterator for HybridMatches<'_, '_> {
  type Item = HybridMatch;

  #[inline(never)]
  fn next(&mut self) -> Option<Self::Item> {
    match &mut self.0 {
      HybridMatchesInner::Ecma(matches) => {
        matches.next().map(|m| HybridMatch(HybridMatchInner::Ecma(m)))
      }
      HybridMatchesInner::Mapped { regex, mapped, offsets, locs, pos, last_match_end } => loop {
        if *pos > mapped.len() {
          return None;
        }
        let m = regex.captures_read_at(locs, mapped, *pos)?;
        let (m_start, m_end) = (m.start(), m.end());
        if m_start == m_end && *last_match_end == Some(m_end) {
          *pos =
            if m_end >= mapped.len() { mapped.len() + 1 } else { next_char_end(mapped, m_end) };
          continue;
        }
        *last_match_end = Some(m_end);
        *pos = m_end;
        let range = map_offset(m_start, offsets)..map_offset(m_end, offsets);
        let captures = (1..locs.len())
          .map(|i| locs.get(i).map(|(s, e)| map_offset(s, offsets)..map_offset(e, offsets)))
          .collect();
        return Some(HybridMatch(HybridMatchInner::Mapped { range, captures }));
      },
    }
  }
}

impl HybridMatch {
  pub fn range(&self) -> &Range<usize> {
    match &self.0 {
      HybridMatchInner::Ecma(m) => &m.range,
      HybridMatchInner::Mapped { range, .. } => range,
    }
  }

  pub fn group_count(&self) -> usize {
    match &self.0 {
      HybridMatchInner::Ecma(m) => 1 + m.captures.len(),
      HybridMatchInner::Mapped { captures, .. } => 1 + captures.len(),
    }
  }

  pub fn group(&self, index: usize) -> Option<Range<usize>> {
    match &self.0 {
      HybridMatchInner::Ecma(m) => m.group(index),
      HybridMatchInner::Mapped { range, captures } => {
        if index == 0 {
          Some(range.clone())
        } else {
          captures.get(index - 1).cloned().flatten()
        }
      }
    }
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
    Self {
      inner: HybridRegexInner::Optimized { regex, iu_boundary: None },
      source,
      flags: "".into(),
    }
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
      && let Some((regex_pattern, iu_boundary)) = build_regex_crate_pattern(pattern, &engine_flags)
      && let Ok(reg) = regex::Regex::new(&regex_pattern)
    {
      return Ok(Self {
        inner: HybridRegexInner::Optimized { regex: reg, iu_boundary },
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

  /// Returns the optimized `regex::Regex` when it can match `text` directly, or
  /// `None` when the caller must use [`Self::find_from`] (for `Ecma`, or when
  /// an `iu` `\b`/`\B` pattern runs on text containing `ſ` or `K`).
  pub fn as_optimized_for(&self, text: &str) -> Option<&regex::Regex> {
    match self.engine_for(text) {
      TextEngine::Optimized(regex) => Some(regex),
      TextEngine::Mapped(_) | TextEngine::Ecma(_) => None,
    }
  }

  /// Returns matches when [`Self::as_optimized_for`] returns `None` (either the
  /// normalized `regex` path for `iu` `\b`/`\B` on `ſ`/`K` text or `regress`),
  /// or `None` when the optimized engine can run directly on `text`.
  // Keep every call into regress behind an out-of-line boundary. Its public
  // matching entry points are inline and would otherwise copy the executor
  // into each crate using HybridRegex.
  #[inline(never)]
  pub fn find_from<'regex, 'text>(
    &'regex self,
    text: &'text str,
    start: usize,
  ) -> Option<HybridMatches<'regex, 'text>> {
    match self.engine_for(text) {
      TextEngine::Optimized(_) => None,
      TextEngine::Mapped(regex) => Some(HybridMatches(Self::find_from_mapped(regex, text, start))),
      TextEngine::Ecma(regex) => {
        Some(HybridMatches(HybridMatchesInner::Ecma(regex.find_from(text, start))))
      }
    }
  }

  pub fn regex_pattern(&self) -> Option<&str> {
    match &self.inner {
      HybridRegexInner::Optimized { regex, .. } => Some(regex.as_str()),
      HybridRegexInner::Ecma { .. } => None,
    }
  }

  /// Returns the original `(source, flags)` used to construct this regex.
  pub fn source_and_flags(&self) -> (&str, &str) {
    (&self.source, &self.flags)
  }

  pub fn matches(&self, text: &str) -> bool {
    match &self.inner {
      HybridRegexInner::Ecma { regex, sticky } => Self::matches_ecma(regex, *sticky, text),
      HybridRegexInner::Optimized { regex, iu_boundary: None } => regex.is_match(text),
      HybridRegexInner::Optimized { regex, iu_boundary: Some(fallback) } => {
        self.matches_iu_boundary(regex, fallback, text)
      }
    }
  }

  pub fn replace<'a>(&self, haystack: &'a str, replacement: &str) -> Cow<'a, str> {
    match self.engine_for(haystack) {
      TextEngine::Optimized(regex) => regex.replace(haystack, replacement),
      TextEngine::Mapped(regex) => Self::replace_mapped(regex, haystack, replacement, false),
      // `regress` uses regex-crate-style replacement tokens, not full
      // `String.prototype.replace` semantics. Numbered captures match JS and
      // are what Vite aliases rely on.
      TextEngine::Ecma(regex) => Self::replace_ecma(regex, haystack, replacement),
    }
  }

  pub fn replace_all<'a>(&self, haystack: &'a str, replacement: &str) -> Cow<'a, str> {
    match self.engine_for(haystack) {
      TextEngine::Optimized(regex) => regex.replace_all(haystack, replacement),
      TextEngine::Mapped(regex) => Self::replace_mapped(regex, haystack, replacement, true),
      TextEngine::Ecma(regex) => Self::replace_all_ecma(regex, haystack, replacement),
    }
  }

  fn engine_for(&self, text: &str) -> TextEngine<'_> {
    match &self.inner {
      HybridRegexInner::Ecma { regex, .. } => TextEngine::Ecma(regex),
      HybridRegexInner::Optimized { regex, iu_boundary: Some(fallback) }
        if contains_iu_word_non_ascii(text) =>
      {
        match fallback {
          IuBoundaryFallback::Normalize => TextEngine::Mapped(regex),
          IuBoundaryFallback::Regress(cell) => self
            .init_iu_boundary_fallback(cell)
            .map_or(TextEngine::Optimized(regex), TextEngine::Ecma),
        }
      }
      HybridRegexInner::Optimized { regex, .. } => TextEngine::Optimized(regex),
    }
  }

  #[cold]
  #[inline(never)]
  fn init_iu_boundary_fallback<'a>(
    &self,
    cell: &'a OnceLock<Option<regress::Regex>>,
  ) -> Option<&'a regress::Regex> {
    cell
      .get_or_init(|| {
        let ecma_pattern = rewrite_ecma_pattern_for_regress(&self.source, &self.flags);
        regress::Regex::with_flags(&ecma_pattern, self.flags.as_ref()).ok()
      })
      .as_ref()
  }

  fn matches_iu_boundary(
    &self,
    regex: &regex::Regex,
    fallback: &IuBoundaryFallback,
    text: &str,
  ) -> bool {
    // Try an early match on a bounded prefix before scanning/normalizing the
    // full input. Because `regex` has no lookaround assertions, a match that
    // stays strictly before a prefix cut and has no `ſ`/`K` inside its span or
    // immediate neighbors is guaranteed valid on the full normalized input.
    let truncated = text.len() > EARLY_MATCH_PREFIX_BYTES;
    let prefix =
      if truncated { &text[..text.floor_char_boundary(EARLY_MATCH_PREFIX_BYTES)] } else { text };
    let prefix_matched = match regex.find(prefix) {
      Some(m) => {
        if (!truncated || m.end() < prefix.len())
          && !contains_iu_word_non_ascii(adjacent_slice(text, m.start(), m.end()))
        {
          return true;
        }
        true
      }
      None => false,
    };

    if !contains_iu_word_non_ascii(text) {
      return if truncated { regex.is_match(text) } else { prefix_matched };
    }
    match fallback {
      IuBoundaryFallback::Normalize => Self::matches_mapped(regex, text),
      IuBoundaryFallback::Regress(cell) => match self.init_iu_boundary_fallback(cell) {
        Some(ecma) => Self::matches_ecma(ecma, false, text),
        None => {
          if truncated {
            regex.is_match(text)
          } else {
            prefix_matched
          }
        }
      },
    }
  }

  #[cold]
  #[inline(never)]
  fn matches_mapped(regex: &regex::Regex, text: &str) -> bool {
    let mapped = normalize_iu_word_chars(text, None);
    regex.is_match(&mapped)
  }

  #[cold]
  #[inline(never)]
  fn find_from_mapped<'regex, 'text>(
    regex: &'regex regex::Regex,
    text: &str,
    start: usize,
  ) -> HybridMatchesInner<'regex, 'text> {
    let mut offsets = Vec::new();
    let mapped = normalize_iu_word_chars(text, Some(&mut offsets));
    let pos = if start > text.len() {
      mapped.len() + 1
    } else {
      assert!(text.is_char_boundary(start), "byte index {start} is not a char boundary");
      let idx = offsets.partition_point(|&(mapped_end, extra)| mapped_end + extra <= start);
      start - if idx == 0 { 0 } else { offsets[idx - 1].1 }
    };
    HybridMatchesInner::Mapped {
      regex,
      mapped,
      offsets,
      locs: regex.capture_locations(),
      pos,
      last_match_end: None,
    }
  }

  #[cold]
  #[inline(never)]
  fn replace_mapped<'a>(
    regex: &regex::Regex,
    haystack: &'a str,
    replacement: &str,
    all: bool,
  ) -> Cow<'a, str> {
    let mut offsets = Vec::new();
    let mapped = normalize_iu_word_chars(haystack, Some(&mut offsets));
    let mut out: Option<String> = None;
    let mut last_orig = 0;

    if replacement.contains('$') {
      for caps in regex.captures_iter(&mapped) {
        let m = caps.get(0).unwrap();
        let buf = out.get_or_insert_with(|| String::with_capacity(haystack.len()));
        let orig_start = map_offset(m.start(), &offsets);
        let orig_end = map_offset(m.end(), &offsets);
        buf.push_str(&haystack[last_orig..orig_start]);
        expand_mapped(replacement, haystack, &caps, &offsets, buf);
        last_orig = orig_end;
        if !all {
          break;
        }
      }
    } else {
      for m in regex.find_iter(&mapped) {
        let buf = out.get_or_insert_with(|| String::with_capacity(haystack.len()));
        let orig_start = map_offset(m.start(), &offsets);
        let orig_end = map_offset(m.end(), &offsets);
        buf.push_str(&haystack[last_orig..orig_start]);
        buf.push_str(replacement);
        last_orig = orig_end;
        if !all {
          break;
        }
      }
    }

    match out {
      Some(mut buf) => {
        buf.push_str(&haystack[last_orig..]);
        Cow::Owned(buf)
      }
      None => Cow::Borrowed(haystack),
    }
  }

  #[inline(never)]
  fn matches_ecma(regex: &regress::Regex, sticky: bool, text: &str) -> bool {
    regex.find_from(text, 0).next().is_some_and(|m| !sticky || m.range.start == 0)
  }

  #[inline(never)]
  fn replace_ecma<'a>(
    regex: &regress::Regex,
    haystack: &'a str,
    replacement: &str,
  ) -> Cow<'a, str> {
    if regex.find_from(haystack, 0).next().is_none() {
      return Cow::Borrowed(haystack);
    }
    Cow::Owned(regex.replace(haystack, replacement))
  }

  #[inline(never)]
  fn replace_all_ecma<'a>(
    regex: &regress::Regex,
    haystack: &'a str,
    replacement: &str,
  ) -> Cow<'a, str> {
    if regex.find_from(haystack, 0).next().is_none() {
      return Cow::Borrowed(haystack);
    }
    Cow::Owned(regex.replace_all(haystack, replacement))
  }

  #[cfg(test)]
  fn uses_ecma(&self) -> bool {
    matches!(self.inner, HybridRegexInner::Ecma { .. })
  }

  #[cfg(test)]
  fn uses_iu_boundary_normalize(&self) -> bool {
    matches!(
      self.inner,
      HybridRegexInner::Optimized { iu_boundary: Some(IuBoundaryFallback::Normalize), .. }
    )
  }

  #[cfg(test)]
  fn uses_iu_boundary_regress(&self) -> bool {
    matches!(
      self.inner,
      HybridRegexInner::Optimized { iu_boundary: Some(IuBoundaryFallback::Regress(_)), .. }
    )
  }
}

const EARLY_MATCH_PREFIX_BYTES: usize = 4096;
const LONG_S: &[u8] = "\u{017F}".as_bytes();
const KELVIN: &[u8] = "\u{212A}".as_bytes();

fn adjacent_slice(text: &str, start: usize, end: usize) -> &str {
  let check_start = text[..start].char_indices().next_back().map_or(0, |(idx, _)| idx);
  let check_end = if end < text.len() { next_char_end(text, end) } else { text.len() };
  &text[check_start..check_end]
}

/// Returns `true` if `text` contains `ſ` (`U+017F`, UTF-8 `[0xC5, 0xBF]`) or
/// `K` (`U+212A`, UTF-8 `[0xE2, 0x84, 0xAA]`), the only non-ASCII characters
/// where ECMAScript `iu` `\b`/`\B` differs from ASCII `(?-u:\b)`/`(?-u:\B)`.
fn contains_iu_word_non_ascii(text: &str) -> bool {
  let bytes = text.as_bytes();
  memchr::memmem::find(bytes, LONG_S).is_some() || memchr::memmem::find(bytes, KELVIN).is_some()
}

/// Replaces every `ſ` (`U+017F`) with `s` and `K` (`U+212A`) with `k`.
/// When `offsets` is `Some`, appends `(mapped_end, cum_extra)` entries that map
/// UTF-8 byte offsets in the returned string back to `text`.
fn normalize_iu_word_chars(text: &str, mut offsets: Option<&mut Vec<(usize, usize)>>) -> String {
  let bytes = text.as_bytes();
  let mut mapped = String::with_capacity(text.len());
  let mut pos = 0;
  let mut cum_extra = 0;
  let s_finder = memchr::memmem::Finder::new(LONG_S);
  let k_finder = memchr::memmem::Finder::new(KELVIN);
  let mut next_s = s_finder.find(bytes);
  let mut next_k = k_finder.find(bytes);

  while let Some((hit, is_s)) = match (next_s, next_k) {
    (Some(s), Some(k)) => Some(if s < k { (s, true) } else { (k, false) }),
    (Some(s), None) => Some((s, true)),
    (None, Some(k)) => Some((k, false)),
    (None, None) => None,
  } {
    mapped.push_str(&text[pos..hit]);
    let (repl, needle_len) = if is_s { ('s', LONG_S.len()) } else { ('k', KELVIN.len()) };
    mapped.push(repl);
    if let Some(offsets) = offsets.as_deref_mut() {
      cum_extra += needle_len - 1;
      offsets.push((mapped.len(), cum_extra));
    }
    pos = hit + needle_len;
    if is_s {
      next_s = s_finder.find(&bytes[pos..]).map(|rel| pos + rel);
    } else {
      next_k = k_finder.find(&bytes[pos..]).map(|rel| pos + rel);
    }
  }
  mapped.push_str(&text[pos..]);
  mapped
}

fn map_offset(mapped_pos: usize, offsets: &[(usize, usize)]) -> usize {
  let idx = offsets.partition_point(|&(mapped_end, _)| mapped_end <= mapped_pos);
  mapped_pos + if idx == 0 { 0 } else { offsets[idx - 1].1 }
}

/// Expands `regex`-style replacement tokens (`$$`, `$0`, `$1`, `$name`, `${...}`)
/// using slices of the original `haystack` so `ſ`/`K` are preserved verbatim.
fn expand_mapped(
  mut replacement: &str,
  haystack: &str,
  caps: &regex::Captures<'_>,
  offsets: &[(usize, usize)],
  out: &mut String,
) {
  while let Some(dollar) = replacement.find('$') {
    out.push_str(&replacement[..dollar]);
    replacement = &replacement[dollar..];
    let bytes = replacement.as_bytes();
    if bytes.get(1) == Some(&b'$') {
      out.push('$');
      replacement = &replacement[2..];
    } else if bytes.get(1) == Some(&b'{')
      && let Some(end) = replacement[2..].find('}')
    {
      push_mapped_capture(&replacement[2..2 + end], haystack, caps, offsets, out);
      replacement = &replacement[3 + end..];
    } else {
      let end = bytes.get(1..).map_or(0, |rest| {
        rest.iter().take_while(|&&b| b.is_ascii_alphanumeric() || b == b'_').count()
      });
      if end > 0 {
        push_mapped_capture(&replacement[1..=end], haystack, caps, offsets, out);
        replacement = &replacement[1 + end..];
      } else {
        out.push('$');
        replacement = &replacement[1..];
      }
    }
  }
  out.push_str(replacement);
}

fn push_mapped_capture(
  token: &str,
  haystack: &str,
  caps: &regex::Captures<'_>,
  offsets: &[(usize, usize)],
  out: &mut String,
) {
  let matched = match token.parse::<usize>() {
    Ok(idx) => caps.get(idx),
    Err(_) => caps.name(token),
  };
  if let Some(m) = matched {
    out.push_str(&haystack[map_offset(m.start(), offsets)..map_offset(m.end(), offsets)]);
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

/// Builds `(regex_crate_pattern, iu_boundary)` with ECMAScript semantics
/// for CRLF, `\b`/`\B`/`\w`/`\W`/`\d`/`\D`, and non-`u` `i` folding of `s`/`k`,
/// or returns `None` to fall back directly to `regress`.
fn build_regex_crate_pattern(
  pattern: &str,
  engine_flags: &str,
) -> Option<(String, Option<IuBoundaryFallback>)> {
  let has_u = engine_flags.contains('u');
  let mut current_i = engine_flags.contains('i');

  if !pattern.contains('\\')
    && !pattern.contains('[')
    && (has_u || (!current_i && !pattern.contains("(?")))
  {
    return Some((concat_string!("(?R", engine_flags, ")", pattern), None));
  }

  let mut i_stack = Vec::new();
  let mut out = String::with_capacity(4 + engine_flags.len() + pattern.len());
  out.push_str("(?R");
  out.push_str(engine_flags);
  out.push(')');

  let bytes = pattern.as_bytes();
  let (mut i, mut last_copied, mut has_iu_boundary, mut has_non_iu_atom) = (0, 0, false, false);

  while i < bytes.len() {
    match bytes[i] {
      b'\\' => {
        if i + 1 >= bytes.len() {
          break;
        }
        let iu = has_u && current_i;
        has_non_iu_atom |= !iu;
        let replacement = match bytes[i + 1] {
          b'b' => {
            has_iu_boundary |= iu;
            Some(("(?-u:\\b)", 2))
          }
          b'B' => {
            has_iu_boundary |= iu;
            Some(("(?-u:\\B)", 2))
          }
          b'w' => Some((
            match (iu, current_i) {
              (true, _) => "(?-i:[0-9A-Za-z_\\u{17F}\\u{212A}])",
              (false, true) => "(?-i:[0-9A-Za-z_])",
              (false, false) => "[0-9A-Za-z_]",
            },
            2,
          )),
          b'W' => Some((
            match (iu, current_i) {
              (true, _) => "(?-i:[^0-9A-Za-z_\\u{17F}\\u{212A}])",
              (false, true) => "(?-i:[^0-9A-Za-z_])",
              (false, false) => "[^0-9A-Za-z_]",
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
        has_non_iu_atom |= !(has_u && current_i);
        out.push_str(&pattern[last_copied..i]);
        i = rewrite_char_class(pattern, i, has_u, current_i, &mut out)?;
        last_copied = i;
      }
      b'(' => {
        let (next, non_iu_mod) = step_group(bytes, i, &mut current_i, &mut i_stack)?;
        has_non_iu_atom |= non_iu_mod;
        i = next;
      }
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
      _ => {
        has_non_iu_atom |= !(has_u && current_i);
        i += 1;
      }
    }
  }

  out.push_str(&pattern[last_copied..]);
  let iu_boundary = has_iu_boundary.then(|| {
    if has_non_iu_atom {
      IuBoundaryFallback::Regress(Arc::new(OnceLock::new()))
    } else {
      IuBoundaryFallback::Normalize
    }
  });
  Some((out, iu_boundary))
}

fn next_char_end(s: &str, pos: usize) -> usize {
  pos + s[pos..].chars().next().map_or(1, char::len_utf8)
}

fn parse_hex_byte(bytes: &[u8], pos: usize) -> Option<u8> {
  let pair = bytes.get(pos..pos + 2)?;
  pair
    .iter()
    .all(u8::is_ascii_hexdigit)
    .then(|| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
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
    _ => next_char_end(pattern, pos + 1),
  }
}

/// Tracks `i` across `(` groups (named captures, scoped modifiers, and inline
/// toggles), returning `(next_pos, saw_non_iu_modifier)`. Returns `None` on
/// invalid modifier syntax so `regress` reports it.
fn step_group(
  bytes: &[u8],
  open_pos: usize,
  current_i: &mut bool,
  i_stack: &mut Vec<bool>,
) -> Option<(usize, bool)> {
  if bytes.get(open_pos + 1) != Some(&b'?') {
    i_stack.push(*current_i);
    return Some((open_pos + 1, false));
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
    return Some((
      bytes[start..].iter().position(|&b| b == b'>').map_or(open_pos + 1, |rel| start + rel + 1),
      false,
    ));
  }

  let (mut j, mut saw_dash, mut saw_flag, mut non_iu_mod, mut i_override) =
    (open_pos + 2, false, false, false, None);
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
      b'u' => {
        non_iu_mod |= saw_dash;
        saw_flag = true;
        j += 1;
      }
      b'x' => {
        non_iu_mod |= !saw_dash;
        saw_flag = true;
        j += 1;
      }
      b'm' | b's' | b'R' | b'U' => {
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
      b':' | b')' if bytes[j] == b':' || saw_flag => {
        if bytes[j] == b':' {
          i_stack.push(*current_i);
        }
        if let Some(v) = i_override {
          *current_i = v;
        }
        return Some((j + 1, non_iu_mod));
      }
      _ => break,
    }
  }
  i_stack.push(*current_i);
  Some((open_pos + 1, false))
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
        let Some((next, _)) = step_group(bytes, i, &mut current_i, &mut i_stack) else {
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
          if bytes[p] == b'\\' { skip_escape(pattern, p, true) } else { next_char_end(pattern, p) }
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
      _ => Some((ClassAtom::Other, next_char_end(pattern, pos + 1))),
    },
    b if b.is_ascii() => Some((ClassAtom::Ascii(b), pos + 1)),
    _ => Some((ClassAtom::Other, next_char_end(pattern, pos))),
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
            needs_no_icase |= non_u_i && b"KSks".iter().any(|&c| lo <= c && c <= hi);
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

    // `iu` flags: `\w`/`\W` and `\b`/`\B` stay on `regex`; `\b`/`\B` under active
    // `iu` lazily falls back to `regress` only on inputs containing `ſ` or `K`.
    for flags in ["iu", "iug", "iud"] {
      check_cases(&[
        (r"\w", flags, false, &["\u{017f}", "\u{212a}"], &["é"]),
        (r"\W", flags, false, &["é"], &["\u{017f}", "\u{212a}", "s", "k"]),
        (r"[\w]", flags, false, &["\u{017f}", "\u{212a}"], &["é"]),
        (r"^[^\W_]+$", flags, false, &["desk", "\u{017f}", "\u{212a}"], &["_", "a_b", "é"]),
        (r"[\W_]", flags, false, &["_", "é"], &["s", "kit", "desk", "\u{017f}", "\u{212a}"]),
        ("\\b\u{017f}", flags, false, &["\u{017f}a"], &["a\u{017f}"]),
        ("\\b\u{212a}", flags, false, &["\u{212a}a"], &["a\u{212a}"]),
        (r"^\b[\W_]$", flags, false, &["_"], &["s", "k", "\u{017f}", "\u{212a}"]),
        (r"^\b[^\W_]+\b$", flags, false, &["desk", "DESK", "\u{017f}\u{212a}"], &["_", "a_b", "é"]),
        (r"\b[\b\W_]", flags, true, &["a\x08", "_"], &["s"]),
      ]);
      let bc = HybridRegex::with_flags(r"^\b[\W_]$", flags).unwrap();
      assert!(bc.uses_iu_boundary_normalize());
      assert!(bc.as_optimized_for("_").is_some());
      assert!(bc.as_optimized_for("’Ł語說¿ª").is_some());
      assert!(bc.as_optimized_for("\u{017f}").is_none());
      assert!(bc.as_optimized_for("’\u{017f}").is_none());
      assert!(bc.as_optimized_for("Ł\u{212a}").is_none());
      assert_eq!(bc.source_and_flags(), (r"^\b[\W_]$", flags));
      HybridRegex::with_flags(r"\b[\W-a]", flags).unwrap_err();
    }
  }

  #[test]
  fn iu_boundary_normalization_stays_linear_and_preserves_chars() {
    // Backtracking-hostile `iu` `\b` pattern stays linear-time on `regex` even
    // when the input contains `ſ` or `K` (normalized instead of running `regress`).
    let pathological = HybridRegex::with_flags(r"\b(?:(?:a*){2})+x", "iu").unwrap();
    assert!(pathological.uses_iu_boundary_normalize());
    assert!(pathological.as_optimized_for("abx").is_some());
    assert!(!pathological.matches("abx"));
    assert!(pathological.matches("ax"));
    assert_eq!(pathological.replace("abx", "Y"), "abx");
    assert_eq!(pathological.replace_all("ax", "Y"), "Y");
    for suffix in ["\u{017f}", "\u{212a}"] {
      let input = format!("{}{suffix}", "a".repeat(24));
      assert!(pathological.as_optimized_for(&input).is_none());
      assert!(!pathological.matches(&input));
      assert_eq!(pathological.replace(&input, "Y"), input);
      assert_eq!(pathological.replace_all(&input, "Y"), input);
      assert!(pathological.find_from(&input, 0).unwrap().next().is_none());
    }

    // Normalized `iu` `\b`/`\B` preserves original `ſ`/`K` in replacements,
    // captures, zero-width matches, and non-zero `find_from` offsets.
    let iu_b_rep = HybridRegex::with_flags(r"\b(?<word>\w+)\b", "iu").unwrap();
    assert!(iu_b_rep.uses_iu_boundary_normalize());
    assert_eq!(iu_b_rep.replace("foo bar", "X"), "X bar");
    assert_eq!(iu_b_rep.replace_all("\u{017f}a \u{212a}b", "X"), "X X");
    assert_eq!(iu_b_rep.replace("\u{017f}a \u{212a}b", "[$1]"), "[\u{017f}a] \u{212a}b");
    assert_eq!(
      iu_b_rep.replace_all("\u{017f}a \u{212a}b", "$0:${1}:$word:${word}:$$:${}:$!:${unclosed"),
      "\u{017f}a:\u{017f}a:\u{017f}a:\u{017f}a:$::$!:${unclosed \u{212a}b:\u{212a}b:\u{212a}b:\u{212a}b:$::$!:${unclosed"
    );
    let iu_b = HybridRegex::with_flags(r"\b", "iu").unwrap();
    let iu_non_b = HybridRegex::with_flags(r"\B", "iu").unwrap();
    assert_eq!(iu_b.replace_all("\u{017f}", "|"), "|\u{017f}|");
    assert_eq!(iu_non_b.replace_all("\u{017f}a", "|"), "\u{017f}|a");
    assert_eq!(iu_non_b.replace_all("\u{017f}\u{212a}", "|"), "\u{017f}|\u{212a}");
    let ranges = |re: &HybridRegex, s: &str, start: usize| -> Vec<std::ops::Range<usize>> {
      re.find_from(s, start).unwrap().map(|m| m.range().clone()).collect()
    };
    assert_eq!(ranges(&iu_b, "a\u{017f}", 0), vec![0..0, 3..3]);
    assert_eq!(ranges(&iu_b, "a\u{017f}", 1), vec![3..3]);
    assert_eq!(ranges(&iu_b, "\u{017f}a", 2), vec![3..3]);
    assert_eq!(ranges(&iu_b, " \u{017f}a", 1), vec![1..1, 4..4]);
    assert_eq!(ranges(&iu_b, "a\u{017f}", 3), vec![3..3]);
    assert_eq!(ranges(&iu_b, "a\u{017f}", 4), [] as [std::ops::Range<usize>; 0]);
    let alt_empty = HybridRegex::with_flags(r"a|\b", "iu").unwrap();
    assert_eq!(ranges(&alt_empty, "a \u{017f}", 0), vec![0..1, 2..2, 4..4]);
    assert_eq!(alt_empty.replace_all("a \u{017f}", "|"), "| |\u{017f}|");
    let cap_matches: Vec<_> = iu_b_rep.find_from("é\u{017f}a \u{212a}中", 0).unwrap().collect();
    assert_eq!(cap_matches.len(), 2);
    assert_eq!(cap_matches[0].group_count(), 2);
    assert_eq!(cap_matches[0].group(0), Some(2..5));
    assert_eq!(cap_matches[0].group(1), Some(2..5));
    assert_eq!(cap_matches[1].group(1), Some(6..9));
  }

  #[test]
  fn iu_boundary_early_prefix_matches_and_controls() {
    let glob = HybridRegex::with_flags(r"\bimport\.meta\.glob\b", "iu").unwrap();
    let pad_5k = " ".repeat(5000);
    // Early match with `ſ`/`K` after it (short and >4 KB)
    assert!(glob.matches("import.meta.glob(\"*.js\"); // \u{017f}"));
    assert!(glob.matches(&format!("import.meta.glob(\"*.js\"); // \u{017f}{pad_5k}")));
    assert!(glob.matches(&format!("import.meta.glob(\"*.js\"); // \u{212a}{pad_5k}")));
    // Match spanning across or appearing after the 4096-byte prefix cut
    let span_cut = format!("{}import.meta.glob // \u{017f}", " ".repeat(4090));
    assert!(glob.matches(&span_cut));
    assert!(glob.matches(&format!("{pad_5k}import.meta.glob // \u{017f}")));
    assert!(glob.matches(&format!("{pad_5k}import.meta.glob")));

    // False-positive controls: `ſ`/`K` adjacent to or inside the unnormalized match
    let word_foo = HybridRegex::with_flags(r"\bfoo\b", "iu").unwrap();
    for bad in ["foo\u{017f}", "foo\u{212a}", "\u{017f}foo", "\u{212a}foo"] {
      assert!(!word_foo.matches(bad), "short {bad:?}");
      assert!(!word_foo.matches(&format!("{bad}{pad_5k}")), "long {bad:?}");
    }
    // False positive at start followed by a real match past the prefix cut
    assert!(word_foo.matches(&format!("foo\u{017f}{pad_5k} foo ")));
    // Boundary inside match and `\B` adjacent to `ſ`
    let inner_b = HybridRegex::with_flags(r"a\b\u{017f}", "iu").unwrap();
    assert!(!inner_b.matches("a\u{017f}"));
    assert!(!inner_b.matches(&format!("a\u{017f}{pad_5k}")));
    let non_b_s = HybridRegex::with_flags(r"\B\u{017f}", "iu").unwrap();
    assert!(!non_b_s.matches(" \u{017f}"));
    assert!(!non_b_s.matches(&format!(" \u{017f}{pad_5k}")));

    // Prefix-truncation boundary controls right at 4096 bytes
    let foo_b = HybridRegex::with_flags(r"foo\b", "iu").unwrap();
    let foo_end = HybridRegex::with_flags(r"\bfoo$", "imu").unwrap();
    let cut_ascii = format!("{}foobar", " ".repeat(4093));
    let cut_with_s = format!("{}foobar // \u{017f}", " ".repeat(4093));
    assert!(!foo_b.matches(&cut_ascii));
    assert!(!foo_b.matches(&cut_with_s));
    assert!(!foo_end.matches(&cut_ascii));
    assert!(!foo_end.matches(&cut_with_s));
    // Multi-byte `ſ` straddling or ending at byte 4096
    assert!(!foo_b.matches(&format!("{}foo\u{017f}bar", " ".repeat(4092))));
    assert!(!foo_b.matches(&format!("{}foo\u{017f}bar", " ".repeat(4091))));
    // CRLF `\r\n` straddling byte 4096 (`a\r` ends at 4096, `\n` is at 4096)
    let cr_end = HybridRegex::with_flags(r"\ba\r$", "imu").unwrap();
    assert!(!cr_end.matches(&format!("{}a\r\n", " ".repeat(4094))));
    assert!(!cr_end.matches(&format!("{}a\r\n\u{017f}", " ".repeat(4094))));

    // Mixed-scope `Regress` fallback respects the same prefix/neighbor controls
    let mixed = HybridRegex::with_flags(r"(?-i:s)\b", "iu").unwrap();
    assert!(mixed.uses_iu_boundary_regress());
    assert!(mixed.matches(&format!("s {pad_5k}\u{017f}")));
    assert!(!mixed.matches(&format!("s\u{017f}{pad_5k}")));
    assert!(!mixed.matches(&format!("{}sa\u{017f}", " ".repeat(4095))));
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
      // `\b` under active `iu` stays on `regex`: pure-`iu` normalizes `ſ`/`K`,
      // mixed-scope with case-sensitive atoms lazily falls back to `regress`.
      ("(?-i:\\w+)\\b\u{017f}", "iu", false, &[], &["a\u{017f}"]),
      ("(?-i:s)\\b", "iu", false, &["s", "s "], &["\u{017f}", "s\u{017f}", "S"]),
      (
        "s (?i:\\b\u{017f})",
        "u",
        false,
        &["s \u{017f}", "s s"],
        &["\u{017f} \u{017f}", "S \u{017f}"],
      ),
      ("(?-i:(?i:\\b\u{017f}))", "iu", false, &["\u{017f}a"], &[]),
      ("(?m:\\b\u{017f})", "iu", false, &["\u{017f}a"], &[]),
      ("(?i-ms:\\b\u{017f})", "u", false, &["\u{017f}a"], &[]),
      (r"(?i:^\b[\W_]$)", "u", false, &["_"], &["s", "\u{017f}"]),
      ("(?-u:s)\\b", "iu", false, &["s"], &["\u{017f}"]),
    ]);
    let cs_b = HybridRegex::with_flags(r"(?-i:\bfoo\b)", "iu").unwrap();
    assert!(!cs_b.uses_iu_boundary_normalize() && !cs_b.uses_iu_boundary_regress());
    for (pat, flags) in [
      ("(?-i:(?i:\\b\u{017f}))", "iu"),
      ("(?m:\\b\u{017f})", "iu"),
      ("(?i-ms:\\b\u{017f})", "u"),
      (r"(?i:^\b[\W_]$)", "u"),
    ] {
      assert!(
        HybridRegex::with_flags(pat, flags).unwrap().uses_iu_boundary_normalize(),
        "/{pat}/{flags} should use Normalize"
      );
    }
    for (pat, flags) in [
      ("(?-i:\\w+)\\b\u{017f}", "iu"),
      ("(?-i:s)\\b", "iu"),
      ("s (?i:\\b\u{017f})", "u"),
      ("(?-u:s)\\b", "iu"),
    ] {
      assert!(
        HybridRegex::with_flags(pat, flags).unwrap().uses_iu_boundary_regress(),
        "/{pat}/{flags} should use Regress"
      );
    }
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
