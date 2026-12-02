"""Word ownership: every word gets exactly one owning region.

Stage 4 of the region-first pipeline (plan
``docs/plans/2026-10-22_region-first-redesign.md``). The typed regions of
``regions.type_regions`` may overlap and may leave a straddling word half in a
box; ``assign_owners`` resolves that so each word lies inside exactly one
word-owning region's box and no other word-owning region's box contains or
overlaps it. A straddling word moves a boundary or merges regions; it is never
split or copied. Pure: no PyMuPDF.

Containment and no-overlap require finite word boxes. Non-finite boxes keep
the no-crash ownership fallback, without those geometric guarantees.
"""

from __future__ import annotations

import heapq
import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final

from pypdftomd.geometry import bbox_union
from pypdftomd.page_model import Ownership, Region

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pypdftomd.geometry import BBox
    from pypdftomd.page_model import (
        EvidenceKind,
        PageText,
        RegionKind,
        Word,
    )

# Kinds whose top and bottom edges move past a straddling word (plan stage 4).
_SHRINKABLE: Final = frozenset(("ruled_frame", "chart"))
# A merge of different kinds takes the first of these present (plan stage 4).
# A merge of different text kinds (prose, equation, caption, aligned_block,
# list_like) is prose: once merged their own evidence no longer describes the
# region, and unclear evidence means prose.
_MERGE_PRECEDENCE: Final[tuple[RegionKind, ...]] = ("chart", "ruled_frame")


def _contains(outer: BBox, box: BBox) -> bool:
    return (
        outer[0] <= box[0]
        and outer[1] <= box[1]
        and box[2] <= outer[2]
        and box[3] <= outer[3]
    )


def _touches(word: BBox, box: BBox) -> bool:
    """Containment or open-interval overlap, including zero-width word boxes."""
    return _contains(box, word) or (
        word[0] < box[2] and box[0] < word[2] and word[1] < box[3] and box[1] < word[3]
    )


def _finite(box: BBox) -> bool:
    return all(math.isfinite(v) for v in box)


class _WordIndex:
    """Word boxes sorted by top edge, for the words a box touches.

    Words with a non-finite box take no part: no box touches them.
    """

    def __init__(self, words: Sequence[Word]) -> None:
        self.boxes = [word.bbox for word in words]
        self.live = [i for i, box in enumerate(self.boxes) if _finite(box)]
        self._order = sorted(self.live, key=lambda i: (self.boxes[i][1], i))
        self._tops = [self.boxes[i][1] for i in self._order]
        # A touching word's top is at most its height above the box; the
        # extra point absorbs rounding.
        heights = (self.boxes[i][3] - self.boxes[i][1] for i in self.live)
        self._reach = max(heights, default=0.0) + 1.0

    def touching(self, box: BBox) -> list[int]:
        """Indices of the words ``box`` contains or overlaps, in index order."""
        low = bisect_left(self._tops, box[1] - self._reach)
        high = bisect_right(self._tops, box[3])
        return [
            i for i in sorted(self._order[low:high]) if _touches(self.boxes[i], box)
        ]


def _shrink(box: BBox, words: _WordIndex) -> BBox | None:
    """Move the top and bottom edges past every word crossing them.

    Returns None when the edges meet. One sweep per edge reaches the fixed
    point: the top edge only moves down, so a word passed in top-edge order
    can never cross it again (and likewise for the bottom edge).
    """
    x0, top, x1, bottom = box
    across = [
        b
        for b in (words.boxes[i] for i in words.touching(box))
        if b[0] < x1 and b[2] > x0
    ]
    for b in sorted(across, key=lambda b: b[1]):
        if b[1] >= top:
            break
        top = max(top, b[3])
    for b in sorted(across, key=lambda b: b[3], reverse=True):
        if b[3] <= bottom:
            break
        bottom = min(bottom, b[1])
    return (x0, top, x1, bottom) if top < bottom else None


@dataclass(slots=True)
class _Work:
    """A non-figure region being resolved; ``words`` are the words it touches."""

    id: int
    kind: RegionKind
    bbox: BBox
    evidence: tuple[EvidenceKind, ...]
    words: set[int] = field(default_factory=set[int])
    frames: tuple[BBox, ...] = ()


def _merged(parts: Sequence[_Work], box: BBox) -> _Work:
    """One region covering ``parts`` and ``box``, keeping the smallest id."""
    kinds = {part.kind for part in parts}
    kind: RegionKind = parts[0].kind
    if len(kinds) > 1:
        ranked: list[RegionKind] = [k for k in _MERGE_PRECEDENCE if k in kinds]
        kind = ranked[0] if ranked else "prose"
    evidence: set[EvidenceKind] = {"merged"}
    for part in parts:
        evidence.update(part.evidence)
    return _Work(
        min(part.id for part in parts),
        kind,
        bbox_union([*(part.bbox for part in parts), box]),
        tuple(sorted(evidence)),
        frames=tuple(dict.fromkeys(box for part in parts for box in part.frames)),
    )


class _Assignment:
    """Regions with the words each touches, and the words to recheck."""

    def __init__(self, words: _WordIndex) -> None:
        self.words = words
        self.regions: dict[int, _Work] = {}
        self.touching: list[set[int]] = [set() for _ in words.boxes]
        self._queued = [True] * len(words.boxes)
        self._queue = list(range(len(words.boxes)))

    def _push(self, word: int) -> None:
        if not self._queued[word]:
            self._queued[word] = True
            heapq.heappush(self._queue, word)

    def add(self, region: _Work) -> None:
        region.words = set(self.words.touching(region.bbox))
        self.regions[region.id] = region
        for word in region.words:
            self.touching[word].add(region.id)
            self._push(word)

    def remove(self, region: _Work) -> None:
        del self.regions[region.id]
        for word in region.words:
            self.touching[word].discard(region.id)
            self._push(word)

    def settle(self) -> None:
        """Fix the first unsettled word in id order until every word is settled.

        A word is settled when no region touches it (an orphan) or exactly one
        region touches it and contains it. Several touching regions merge,
        with the word, into one; a single region only overlapping the word
        grows to contain it.
        """
        while self._queue:
            word = heapq.heappop(self._queue)
            self._queued[word] = False
            ids = self.touching[word]
            if not ids:
                continue
            box = self.words.boxes[word]
            if len(ids) == 1:
                region = self.regions[next(iter(ids))]
                if _contains(region.bbox, box):
                    continue
                self.remove(region)
                region.bbox = bbox_union((region.bbox, box))
                self.add(region)
                continue
            parts = [self.regions[region_id] for region_id in sorted(ids)]
            for part in parts:
                self.remove(part)
            self.add(_merged(parts, box))


def _orphan_runs(
    words: Sequence[Word], orphans: Sequence[int], blockers: Sequence[BBox]
) -> list[list[int]]:
    """Group orphan word indices per line, left to right, into runs whose
    union box overlaps none of ``blockers``."""
    by_line: dict[int, list[int]] = {}
    for index in orphans:
        by_line.setdefault(words[index].line_id, []).append(index)
    runs: list[list[int]] = []
    for line_id in sorted(by_line):
        run: list[int] = []
        run_box: BBox | None = None
        for index in sorted(by_line[line_id], key=lambda i: (words[i].bbox[0], i)):
            word_box = words[index].bbox
            box = word_box if run_box is None else bbox_union((run_box, word_box))
            if run and any(_touches(box, b) for b in blockers):
                runs.append(run)
                run, box = [], word_box
            run.append(index)
            run_box = box
        runs.append(run)
    return runs


def assign_owners(
    text: PageText, regions: Sequence[Region]
) -> tuple[tuple[Region, ...], Ownership]:
    """Give every word exactly one owning region, adjusting regions as needed.

    Figures pass through unchanged and own no words, even words inside the
    image box. For the other regions, in order:

    1. shrink: a ``ruled_frame`` or ``chart`` edge crossed by a word moves
       past it, top and bottom edges only; a region whose edges meet is
       dropped;
    2. merge: taking words in id order, the first word touched (contained, or
       overlapped on both open intervals) by several regions merges them, with
       the word, into one region (box = union, id = the smallest, evidence =
       union plus ``merged``; kind ``chart`` if any part is one, else
       ``ruled_frame`` if any part is one, else the parts' kind when they
       share one, else ``prose``); a single region only overlapping the word
       grows to contain it.
       Repeats until every touched word lies inside its one touching region;
    3. orphans: words no region touches form, per line and left to right,
       runs whose union box overlaps no region; each run becomes a new
       ``prose`` region with the next free id, then step 2 reruns;
    4. finish: regions owning no word are dropped (except figures); regions
       return sorted by id.

    Non-figure input regions sharing an id merge first, since an owner is named
    by id; an id shared with a figure gets a fresh non-figure id. A
    non-figure region whose box has a non-finite coordinate bounds nothing and
    is dropped. A word with a non-finite box, which no box can contain, gets
    its own ``prose`` region. Words of one source line may end in different
    regions when a boundary falls in a gap between them. Word ids must be
    dense (``build_text``'s). The containment and no-overlap invariants require
    finite word boxes; the non-finite fallback preserves ownership without
    promising those geometric invariants.

    Total for any input regions, and terminates: each shrink edge move passes
    a word that can never cross that edge again (at most two moves per word
    per region). In step 2 boxes only grow, so a contained word stays
    contained; each change either merges (the region count falls and never
    rises within step 2) or grows a region over a word no region contained
    before, so step 2 makes at most (regions + words) changes and rechecks
    only words a change touched. Step 3 runs once: afterwards every word lies
    in a region, and step 2 keeps that.
    """
    words = text.words
    index = _WordIndex(words)
    figures = [region for region in regions if region.kind == "figure"]
    figure_ids = {region.id for region in figures}
    next_id = max((region.id for region in regions), default=-1) + 1
    initial: dict[int, _Work] = {}
    for region in regions:
        if region.kind == "figure" or not _finite(region.bbox):
            continue
        box: BBox | None = region.bbox
        if region.kind in _SHRINKABLE:
            box = _shrink(region.bbox, index)
        if box is None:
            continue
        region_id = region.id
        if region.id in initial:
            region_id = initial[region.id].id
        elif region.id in figure_ids:
            region_id = next_id
            next_id += 1
        item = _Work(
            region_id, region.kind, box, tuple(region.evidence), frames=region.frames
        )
        if region.id in initial:
            item = _merged((initial[region.id], item), box)
        initial[region.id] = item

    assignment = _Assignment(index)
    for item in initial.values():
        assignment.add(item)
    assignment.settle()

    # Every word that is ever an orphan, or never takes part, gets its owner
    # here; any other word keeps a touching region from the start.
    fallback: dict[int, int] = {}
    created: list[_Work] = []
    for i, box in enumerate(index.boxes):
        if not _finite(box):
            fallback[i] = next_id
            created.append(_Work(next_id, "prose", box, ()))
            next_id += 1
    orphans = [i for i in index.live if not assignment.touching[i]]
    blockers = [region.bbox for region in assignment.regions.values()]
    for run in _orphan_runs(words, orphans, blockers):
        for i in run:
            fallback[i] = next_id
        assignment.add(
            _Work(next_id, "prose", bbox_union(words[i].bbox for i in run), ())
        )
        next_id += 1
    assignment.settle()

    owners = tuple(
        min(ids) if ids else fallback[i] for i, ids in enumerate(assignment.touching)
    )
    owning = set(owners)
    kept = [
        Region(item.id, item.kind, item.bbox, item.evidence, item.frames)
        for item in [*assignment.regions.values(), *created]
        if item.id in owning
    ]
    result = sorted([*figures, *kept], key=lambda region: region.id)
    return tuple(result), Ownership(owners)


__all__ = ["assign_owners"]
