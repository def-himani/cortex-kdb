"""Conservative physical selectors for the existing scientific compiler.

Candidate IDs are coordinates derived from the local PDF grid, not scientific
assertions. The model must still supply the meaning and source evidence.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Literal
from pydantic import Field
from .semantic_mapping import StrictModel, Index, Label, Support, SourceQuote, Alias, Mapping, CompactTablePlan

VERSION = 'scientific-table-candidates-v5'


@dataclass(frozen=True)
class Candidate:
    id: int
    model_axis: str
    model_index: int
    header_index: int
    rows: tuple[int, ...]
    columns: tuple[int, ...]
    header: str
    task_header: bool


def _label(grid, r, c):
    if 1 <= r <= len(grid) and 1 <= c <= len(grid[r-1]):
        return str(grid[r-1][c-1] or '').strip()
    return ''


def _normalized(s):
    return ' '.join(s.casefold().split())


def _task_label(s):
    return _normalized(s) not in {'', 'average', 'avg', 'mean', 'overall', 'total', 'all'}


def build_candidates(grid, target, *, parse_value=None):
    """Return positional candidates; do not parse compound numerical values.

    A literal Task heading is stronger evidence of an axis than a generic
    rectangular heuristic. Without one, consider both orientations and let the
    model select. Numeric metadata is not automatically a result.
    """
    if parse_value is None:
        from .tables import parse_numeric_cell
        parse_value = parse_numeric_cell
    target = sorted(set(target))
    if not target or min(target) < 1 or max(target) > len(grid):
        raise ValueError('Invalid target row scope')
    width = max(map(len, grid))
    header_rows = [r for r in range(1, len(grid)+1) if r not in target]
    from functools import lru_cache
    @lru_cache(maxsize=None)
    def numeric(r,c):
        try:
            parse_value(_label(grid,r,c))
            return True
        except (TypeError, ValueError):
            return False
    @lru_cache(maxsize=None)
    def text(r,c):
        s = _label(grid,r,c)
        return bool(s) and not numeric(r,c) and not re.match(r'^[-+]?(?:\d|\.\d)', s)
    # Explicit dataset catalogue, not a performance table. Only classify when
    # every populated header is an exact catalogue/metadata label.
    meta = re.compile(r'^(?:dataset(?:s)?|#\s*(?:traj(?:ectories)?\.?|skills?(?:\s*\d+)?|env(?:ironments)?\.?)(?:\s*\d+)?|lang(?:uage)?\.?|public data|public robot|collection|modalities|size|source)$',re.I)
    for h in header_rows:
        labels = [_label(grid,h,c) for c in range(1,width+1) if _label(grid,h,c)]
        if len(labels) >= 3 and _normalized(labels[0]) in {'dataset','datasets'} and all(meta.fullmatch(s) for s in labels):
            return [], 'Dataset catalogue headings; no experimental result candidates'
    task_anchors = [(h,c) for h in header_rows for c in range(1,width+1) if _normalized(_label(grid,h,c)) in {'task','tasks','task name'}]
    candidates=[]
    def add(axis,mi,hi,rows,cols,label,task):
        if rows and cols and label and len(candidates)<192:
            candidates.append(Candidate(len(candidates)+1,axis,mi,hi,tuple(rows),tuple(cols),label,task))
    if task_anchors:
        for h,c in task_anchors:
            for r in target:
                label=_label(grid,r,c)
                if not text(r,c) or not _task_label(label): continue
                cols=[j for j in range(1,width+1) if j!=c and text(h,j) and numeric(r,j)]
                add('columns',h,c,[r],cols,label,True)
        return candidates, None if candidates else 'Task axis present but no supported single-valued outcome cells'
    # General grids: enumerate structurally plausible axes without choosing one.
    for h in header_rows:
        for c in range(1,width+1):
            if len(candidates) >= 192:
                return candidates, None
            for j in range(1,width+1):
                if j==c or not text(h,j): continue
                rows=[r for r in target if text(r,c) and numeric(r,j)]
                add('rows',c,h,rows,[j],_label(grid,h,j),False)
            for r in target:
                if not text(r,c): continue
                cols=[j for j in range(1,width+1) if j!=c and text(h,j) and numeric(r,j)]
                add('columns',h,c,[r],cols,_label(grid,r,c),False)
    return candidates, None if candidates else 'No unambiguous label/value geometry for supported single-valued cells'


class Selection(StrictModel):
    candidate_ids: list[Index] = Field(min_length=1,max_length=192)
    metric: Label
    task: Label | None = None
    benchmark: Label | None = None
    suite: Label | None = None
    embodiment: Label | None = None
    perturbation: Label | None = None
    support: list[Support] = Field(default_factory=list,max_length=5)
    trials: Index | None = None
    trials_evidence: SourceQuote | None = None


class CandidatePlan(StrictModel):
    mappings: list[Selection] = Field(max_length=64)
    attributions: list[Alias] = Field(default_factory=list,max_length=32)
    no_results_reason: str | None = None


INSTRUCTIONS = '''Interpret the supplied table and experiment-specific source text. Python has already
listed possible physical outcome selectors. Select candidate_ids only for genuine experimental
measurements of named models. Do not select dataset statistics, counts, hyperparameters, training
settings or aggregate values without a supported scientific task. Do not generate coordinates or
numbers. When the candidate has task_header=true, Python reads the exact printed task label;
leave task null. Otherwise give the shared task only when explicitly supported. Supply metric,
benchmark, suite, embodiment and relevant perturbation using the supplied ontology vocabulary
when supported; unknown fields are null. Each condition beyond its printed task header or
caption requires support with the field and exactly one printed cell or exact quote on a supplied
condition-context page. Never invent missing conditions. Do not attach a source to a null field.
Preserve the metric scale. Trials require an explicit count and quote. For anonymous model labels,
attributions need the original model-cell coordinate and exact naming quote. Share a mapping
across candidate IDs only when the semantic conditions really match. Different footnote-defined
conditions require different selections. Return mappings=[] and no_results_reason for a table
without supported experimental outcomes. Never use the alternative candidates to invent an axis.'''


def candidate_payload(candidates):
    return [asdict(c) for c in candidates]


def translate(raw, grid, target):
    """Convert selected candidate IDs to v4 mappings; preserve all evidence rules."""
    candidates, reason=build_candidates(grid,target)
    index={c.id:c for c in candidates}
    mappings=[]; rejected=[]
    if not candidates:
        return {'mappings':[], 'no_results_reason':reason}, [{'reason':reason}]
    for i,item in enumerate(raw.get('mappings',[]),1):
        try:
            s=Selection.model_validate(item)
            staged=[]
            for cid in dict.fromkeys(s.candidate_ids):
                c=index.get(cid)
                if c is None: raise ValueError(f'Unknown candidate ID {cid}')
                data=s.model_dump(mode='json',exclude={'candidate_ids'})
                if c.task_header:
                    if s.task is not None and _normalized(s.task)!=_normalized(c.header):
                        raise ValueError('Shared task disagrees with selected printed task')
                    data['task']=c.header
                data.update(rows=list(c.rows), columns=list(c.columns),model_axis=c.model_axis,
                            model_index=c.model_index,header_index=c.header_index)
                staged.append(Mapping.model_validate(data).model_dump(mode='json'))
            if len(mappings)+len(staged)>64: raise ValueError('Selection exceeds compiler mapping limit')
            mappings.extend(staged)
        except (TypeError,ValueError) as e:
            rejected.append({'selection':i,'reason':str(e)})
    return {'mappings':mappings,'attributions':raw.get('attributions',[]),
            'no_results_reason':raw.get('no_results_reason') or 'No valid selected candidates'},rejected


def repair_v4(raw,grid,target):
    """Repair only uniquely established task-axis selections in historical plans.

    No new conditions, model names, citations or measured values are supplied.
    Ambiguous scope or inconsistent field evidence is not relaxed.
    """
    candidates,reason=build_candidates(grid,target)
    if not candidates and reason and reason.startswith("Dataset catalogue"):
        return {'mappings':[],'no_results_reason':reason},[{'reason':reason}]
    explicit=[c for c in candidates if c.task_header]
    out=[]; rejected=[]
    for i,item in enumerate(raw.get('mappings',[]),1):
        try:
            if not isinstance(item,dict): raise ValueError('Mapping must be an object')
            d=dict(item)
            task=d.get('task')
            # Existing explicit row/column scope is a hard bound. Never broaden it.
            rows=d.get('rows')
            cols=d.get('columns')
            if explicit and isinstance(task,str) and not _task_label(task):
                raise ValueError('Aggregate header is not a specific experimental task')
            if explicit and task and isinstance(cols,list) and all(type(c) is int for c in cols):
                match=[c for c in explicit if _normalized(c.header)==_normalized(task)]
                if len(match)==1:
                    c=match[0]
                    if rows=='all' or (isinstance(rows,list) and set(c.rows)<=set(rows)) or rows is None:
                        scoped_cols=sorted(set(c.columns)&set(cols))
                        if not scoped_cols: raise ValueError('No valid outcome columns within original selection')
                        d.update(rows=list(c.rows),columns=scoped_cols,model_axis=c.model_axis,
                                 model_index=c.model_index,header_index=c.header_index,task_from_header=False)
            out.append(Mapping.model_validate(d).model_dump(mode='json'))
        except (ValueError,TypeError) as e:
            rejected.append({'mapping':i,'reason':str(e)})
    return {'mappings':out,'attributions':raw.get('attributions',[]),
            'no_results_reason':raw.get('no_results_reason') or 'No recoverable mappings'},rejected
