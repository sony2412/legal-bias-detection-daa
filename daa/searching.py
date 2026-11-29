"""
searching.py — Searching algorithms.

1. AhoCorasick : find ALL occurrences of MANY patterns in ONE pass over the text.
2. naive_search: the baseline we compare against (one scan per pattern).
3. scan_document: uses binary search (bisect) to map a match position back to
   the sentence it belongs to.

Complexity
----------
Naive search          : O(P * n)         P = number of patterns, n = text length
Aho-Corasick build    : O(M)             M = total characters in all patterns
Aho-Corasick search   : O(n + z)         z = number of matches reported
Binary search (bisect): O(log S) per match, S = number of sentences
"""
from collections import deque, defaultdict
import bisect


def _safe_lower(text):
    """Lowercase without changing the string length, so match offsets stay valid."""
    low = text.lower()
    if len(low) == len(text):
        return low
    return "".join(c.lower() if len(c.lower()) == 1 else c for c in text)


def _is_whole_word(text, start, end):
    """True if text[start:end] is not glued to letters/digits on either side."""
    before_ok = start == 0 or not text[start - 1].isalnum()
    after_ok = end == len(text) or not text[end].isalnum()
    return before_ok and after_ok


class AhoCorasick:
    """A trie + failure links (like KMP, but for many patterns at once)."""

    def __init__(self, patterns):
        self.goto = [{}]     # goto[node][char] -> child node
        self.fail = [0]      # fail[node]       -> longest proper suffix that is also a prefix
        self.out = [[]]      # out[node]        -> patterns that end at this node
        for p in sorted(set(p.lower() for p in patterns if p)):
            self._insert(p)
        self._build_failure_links()

    def _insert(self, pattern):
        node = 0
        for ch in pattern:
            if ch not in self.goto[node]:
                self.goto.append({})
                self.fail.append(0)
                self.out.append([])
                self.goto[node][ch] = len(self.goto) - 1
            node = self.goto[node][ch]
        self.out[node].append(pattern)

    def _build_failure_links(self):
        # Breadth-first traversal of the trie (BFS again!)
        queue = deque(self.goto[0].values())          # depth-1 nodes: fail = root
        while queue:
            u = queue.popleft()
            for ch, v in self.goto[u].items():
                queue.append(v)
                f = self.fail[u]
                while f and ch not in self.goto[f]:
                    f = self.fail[f]
                self.fail[v] = self.goto[f].get(ch, 0)
                # a pattern ending at the fail-node also ends here
                self.out[v] = self.out[v] + self.out[self.fail[v]]

    def search(self, text, whole_word=True):
        """Return a list of (start, end, pattern). Case-insensitive."""
        text = _safe_lower(text)
        node, hits = 0, []
        for i, ch in enumerate(text):
            while node and ch not in self.goto[node]:
                node = self.fail[node]
            node = self.goto[node].get(ch, 0)
            for p in self.out[node]:
                start, end = i - len(p) + 1, i + 1
                if not whole_word or _is_whole_word(text, start, end):
                    hits.append((start, end, p))
        return hits


def naive_search(text, patterns, whole_word=True):
    """Baseline: scan the text once per pattern. O(P * n)."""
    text = _safe_lower(text)
    hits = []
    for p in set(p.lower() for p in patterns if p):
        pos = text.find(p)
        while pos != -1:
            if not whole_word or _is_whole_word(text, pos, pos + len(p)):
                hits.append((pos, pos + len(p), p))
            pos = text.find(p, pos + 1)
    return hits


def scan_document(sentences, matcher, term_to_categories):
    """
    Run the matcher ONCE over the whole document, then use binary search to
    decide which sentence each hit belongs to.

    Returns a list (one dict per sentence): {category: count}.
    """
    starts, pos = [], 0
    for s in sentences:                 # start offset of every sentence
        starts.append(pos)
        pos += len(s) + 1               # +1 for the "\n" separator
    text = "\n".join(sentences)

    counts = [defaultdict(int) for _ in sentences]
    for start, _end, term in matcher.search(text):
        i = bisect.bisect_right(starts, start) - 1      # binary search: O(log S)
        for cat in term_to_categories[term]:
            counts[i][cat] += 1
    return [dict(c) for c in counts]
