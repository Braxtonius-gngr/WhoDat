"""Score a WhoDat result against the script that was read aloud.

Standard library only. Usage:
  py score.py --scripts <practice-visits.md> --script A --hyp <result.json>

Reports:
  words      share of the script's words the engine got right (1 - word error rate)
  words_no_numbers   the same with number words and digits left out on both sides,
             since "one forty-two" and "142" mean the same but never match as text
  medicines  share of word-list terms said in the script that the engine wrote down
  speakers   share of matched words given to the right speaker, after pairing each
             engine voice with the script role it overlaps most
"""

import argparse
import json
import re
import sys
from collections import Counter
from difflib import SequenceMatcher

NUMBER_WORDS = set((
  "zero one two three four five six seven eight nine ten eleven twelve thirteen "
  "fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty "
  "sixty seventy eighty ninety hundred thousand point half"
).split())


def tokens(text):
  text = text.lower().replace("â€™", "'")
  return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text)


def is_number(tok):
  return tok.isdigit() or tok in NUMBER_WORDS


def parse_scripts(markdown):
  """Return {letter: [(role, text), ...]} and the word-list terms."""
  scripts = {}
  current = None
  terms = []
  in_words = False
  for line in markdown.splitlines():
    head = re.match(r"^## Script ([A-Z])\b", line)
    if head:
      current = head.group(1)
      scripts[current] = []
      in_words = False
      continue
    if line.startswith("## "):
      current = None
      in_words = line.lower().startswith("## word list")
      continue
    if current:
      m = re.match(r"^\*\*([^*:]+):\*\*\s*(.+)$", line.strip())
      if m:
        scripts[current].append((m.group(1).strip(), m.group(2).strip()))
    elif in_words:
      m = re.match(r"^-\s+(.+)$", line.strip())
      if m:
        item = m.group(1)
        main = re.sub(r"\(.*?\)", "", item).strip()
        if main:
          terms.append(main)
        terms.extend(x.strip() for x in re.findall(r"\((.*?)\)", item) if x.strip())
  return scripts, terms


def edit_distance(a, b):
  prev = list(range(len(b) + 1))
  for i, x in enumerate(a, 1):
    cur = [i] + [0] * len(b)
    for j, y in enumerate(b, 1):
      cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
    prev = cur
  return prev[-1]


def word_accuracy(ref, hyp):
  if not ref:
    return None
  return max(0.0, 1 - edit_distance(ref, hyp) / len(ref))


def count_term(toks, term):
  t = tokens(term)
  n = len(t)
  return sum(1 for i in range(len(toks) - n + 1) if toks[i:i + n] == t) if n else 0


def score(lines, segments, terms):
  ref_words = [(tok, role) for role, text in lines for tok in tokens(text)]
  hyp_words = [(tok, seg.get("speaker", "UNKNOWN"))
               for seg in segments for tok in tokens(seg.get("text", ""))]
  ref = [w for w, _ in ref_words]
  hyp = [w for w, _ in hyp_words]

  out = {
    "ref_words": len(ref),
    "hyp_words": len(hyp),
    "words": word_accuracy(ref, hyp),
    "words_no_numbers": word_accuracy([w for w in ref if not is_number(w)],
                                      [w for w in hyp if not is_number(w)]),
  }

  said = found = 0
  missed = []
  for term in terms:
    r = count_term(ref, term)
    if r:
      h = min(r, count_term(hyp, term))
      said += r
      found += h
      if h < r:
        missed.append(term)
  out["medicines"] = (found / said) if said else None
  out["medicines_missed"] = missed

  pairs = Counter()
  matched = []
  for block in SequenceMatcher(None, ref, hyp, autojunk=False).get_matching_blocks():
    for k in range(block.size):
      r_role = ref_words[block.a + k][1]
      h_spk = hyp_words[block.b + k][1]
      pairs[(h_spk, r_role)] += 1
      matched.append((r_role, h_spk))
  mapping = {}
  for (h_spk, r_role), _ in pairs.most_common():
    if h_spk not in mapping:
      mapping[h_spk] = r_role
  right = sum(1 for r_role, h_spk in matched if mapping.get(h_spk) == r_role)
  out["speakers"] = (right / len(matched)) if matched else None
  out["speaker_map"] = mapping
  out["voices_found"] = len({s for _, s in hyp_words})
  out["voices_in_script"] = len({r for _, r in ref_words})
  return out


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  ap.add_argument("--scripts", required=True)
  ap.add_argument("--script", required=True, help="Script letter, e.g. A")
  ap.add_argument("--hyp", required=True, help="Engine result JSON")
  args = ap.parse_args(argv)
  with open(args.scripts, encoding="utf-8") as f:
    scripts, terms = parse_scripts(f.read())
  if args.script not in scripts:
    sys.exit("No script %s in %s" % (args.script, args.scripts))
  with open(args.hyp, encoding="utf-8") as f:
    hyp = json.load(f)
  hyp = hyp.get("output", hyp)
  result = score(scripts[args.script], hyp.get("segments", []), terms)
  print(json.dumps(result, indent=2))


if __name__ == "__main__":
  main()
