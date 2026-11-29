"""
sorting.py — Merge sort (divide & conquer) and heap-based top-k.

Merge sort recurrence : T(n) = 2T(n/2) + Theta(n)  ->  Theta(n log n)
                        (Master theorem, case 2: a=2, b=2, f(n)=n=n^(log_2 2))
Top-k with a heap     : O(n log k) time, O(k) extra space
"""
import heapq


def merge_sort(items, key=lambda x: x, reverse=False):
    """Stable merge sort. Returns a NEW sorted list."""
    if len(items) <= 1:
        return list(items)
    mid = len(items) // 2
    left = merge_sort(items[:mid], key, reverse)      # divide
    right = merge_sort(items[mid:], key, reverse)     # divide
    return _merge(left, right, key, reverse)          # combine: Theta(n)


def _merge(left, right, key, reverse):
    out, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        a, b = key(left[i]), key(right[j])
        take_left = (a >= b) if reverse else (a <= b)   # <= keeps the sort stable
        if take_left:
            out.append(left[i]); i += 1
        else:
            out.append(right[j]); j += 1
    out.extend(left[i:])
    out.extend(right[j:])
    return out


def top_k(items, k, key=lambda x: x):
    """The k items with the LARGEST key, best first, using a size-k min-heap."""
    heap = []                                   # holds (key, tie_breaker, item)
    for idx, item in enumerate(items):
        entry = (key(item), -idx, item)         # -idx: earlier item wins ties
        if len(heap) < k:
            heapq.heappush(heap, entry)
        elif entry > heap[0]:
            heapq.heapreplace(heap, entry)      # O(log k)
    heap.sort(reverse=True)
    return [item for _key, _idx, item in heap]
