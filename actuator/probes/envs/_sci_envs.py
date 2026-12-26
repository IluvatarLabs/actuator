"""Built-in scientific RL environments: ``sci-chem`` (RDKit) and ``sci-provenance`` (stdlib)."""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.probes.envs._core_envs import extract_boxed
from actuator.probes.envs.base import (
    EnvironmentTask,
    RolloutEnvironment,
    decode_json_spec,
    extract_fenced_block,
    require_science_addon,
    strip_think_block,
    task_fields,
)
from actuator.probes.packs._loader import load_env_pack

_LOG = logging.getLogger(__name__)

# ── sci-chem ─────────────────────────────────────────────────────────────────────────────────────
MAX_SMILES_CHARS = 512
_CHEM_LABEL = re.compile(
    r"(?:canonical\s+smiles|reaction\s+smiles|smiles|reaction|molecule|answer)"
    r"\s*(?:is|=|:)\s*([^\n]+)",
    re.I,
)
_SMILES = re.compile(r"^[A-Za-z0-9@+\-\[\]\(\)\\/=#$%.:~*>]+$")
_SPECIES = ("expected_reactants", "expected_products")
_SMARTS = ("required_smarts", "forbidden_smarts")
_DESCRIPTORS: dict[str, tuple[str, str]] = {
    "mw": ("Descriptors", "MolWt"),
    "exact_mass": ("Descriptors", "ExactMolWt"),
    "logp": ("Descriptors", "MolLogP"),
    "tpsa": ("rdMolDescriptors", "CalcTPSA"),
    "hbd": ("rdMolDescriptors", "CalcNumHBD"),
    "hba": ("rdMolDescriptors", "CalcNumHBA"),
    "qed": ("QED", "qed"),
    "rotatable_bonds": ("rdMolDescriptors", "CalcNumRotatableBonds"),
    "aromatic_rings": ("rdMolDescriptors", "CalcNumAromaticRings"),
    "rings": ("rdMolDescriptors", "CalcNumRings"),
    "formula": ("rdMolDescriptors", "CalcMolFormula"),
}


@dataclass(frozen=True)
class SciChemOutcome:
    valid: bool
    reward: float
    task_kind: str
    extracted: str | None
    canonical_smiles: str | None = None
    details: dict[str, Any] = field(default_factory=dict)
    reason: str = ""


_Graded = tuple[float, str, dict[str, Any], str]


def _rdkit() -> Any:
    try:
        import rdkit.Chem.Descriptors
        import rdkit.Chem.QED
        import rdkit.Chem.rdMolDescriptors
        import rdkit.RDLogger
    except ImportError as exc:
        raise require_science_addon("sci-chem", exc.name or "rdkit", "chemistry grading") from exc
    rdkit.RDLogger.DisableLog("rdApp.*")
    return rdkit.Chem


def _clean_smiles(raw: str) -> str:
    text = raw.strip().strip("`\"'").strip()
    m = re.fullmatch(r"\\(?:text|mathrm|texttt)\{([^{}]*)\}", text)
    return (m[1].strip() if m else text).rstrip(".,;")


def extract_chem_answer(text: str, *, reaction: bool = False) -> str | None:
    cleaned = strip_think_block(text)
    if not cleaned:
        return None
    boxed = extract_boxed(cleaned)
    if boxed is not None:
        return _clean_smiles(boxed) or None
    fenced = extract_fenced_block(cleaned, ("smiles", "smi", "rxn", "chem", "text", ""))
    if fenced and fenced.strip():
        return _clean_smiles(fenced.strip().splitlines()[-1])
    labelled = _CHEM_LABEL.findall(cleaned)
    if labelled:
        words = labelled[-1].split()
        found = _clean_smiles(labelled[-1] if reaction else words[0])
        if reaction and ">>" not in found:
            found = next((w for w in map(_clean_smiles, words) if ">>" in w), found)
        if found:
            return found
    lines = [[_clean_smiles(w) for w in ln.split()] for ln in cleaned.strip().splitlines()]
    if reaction:
        hit = next(
            (w for ln in reversed(lines) for w in ln if ">>" in w and _SMILES.match(w)), None
        )
        if hit:
            return hit
    last = _clean_smiles(cleaned.strip().splitlines()[-1]) or None
    return next((w for w in reversed(lines[-1]) if _SMILES.match(w)), last)


def _mol(chem: Any, smiles: str) -> Any | None:
    if not smiles or len(smiles) > MAX_SMILES_CHARS or any(map(str.isspace, smiles)):
        return None
    try:
        mol = chem.MolFromSmiles(smiles, sanitize=False)
        if mol is not None:
            chem.SanitizeMol(mol)
    except Exception as exc:
        _LOG.debug("RDKit failed SMILES %r: %s", smiles, exc)
        return None
    return mol if mol is not None and mol.GetNumAtoms() > 0 else None


def _in_bounds(val: float, want: Any) -> bool:
    if isinstance(want, Mapping):
        want = (want.get("min"), want.get("max"))
    if isinstance(want, (list, tuple)) and len(want) == 2:
        lo, hi = want
        return (lo is None or val >= float(lo)) and (hi is None or val <= float(hi))
    is_num = isinstance(want, (int, float)) and not isinstance(want, bool)
    return is_num and math.isclose(val, float(want), rel_tol=1e-3, abs_tol=1e-3)


def _grade_molecule(chem: Any, answer: str, fields: Mapping[str, Any]) -> _Graded:
    want = str(fields.get("target_smiles") or fields.get("answer") or "").strip()
    iso = bool(fields.get("isomeric", False))
    target = _mol(chem, want)
    if target is None:
        raise ActuatorRefusal(f"env:sci-chem: invalid target SMILES {want!r}.")
    mol = _mol(chem, answer)
    if mol is None:
        raise ValueError("invalid SMILES")
    canon = chem.MolToSmiles(mol, isomericSmiles=iso)
    exact = canon == chem.MolToSmiles(target, isomericSmiles=iso)
    if not exact:
        try:
            k0 = str(chem.MolToInchiKey(mol))
            k1 = str(chem.MolToInchiKey(target))
            exact = k0 == k1 if iso else k0[:14] == k1[:14]
        except Exception as exc:
            _LOG.debug("RDKit InChIKey failed: %s", exc)
    formula = chem.rdMolDescriptors.CalcMolFormula(mol)
    if exact:
        return 1.0, canon, {"formula": formula, "exact_match": True}, ""
    same_f = formula == chem.rdMolDescriptors.CalcMolFormula(target)
    info = {"formula": formula, "exact_match": False, "formula_match": same_f}
    if same_f:
        return 0.4, canon, info, "same formula, different isomer"
    return 0.1, canon, info, "wrong structure"


def _grade_properties(chem: Any, answer: str, fields: Mapping[str, Any]) -> _Graded:
    if "." in answer and not fields.get("allow_fragments", False):
        raise ValueError("disconnected multi-fragment SMILES not allowed")
    mol = _mol(chem, answer)
    if mol is None:
        raise ValueError("invalid SMILES")
    found = {k: getattr(getattr(chem, s), f)(mol) for k, (s, f) in _DESCRIPTORS.items()}
    rules = fields.get("constraints") or fields.get("properties") or {}
    want = {**fields, **(rules if isinstance(rules, Mapping) else {})}
    checks: dict[str, bool] = {}
    for name, val in found.items():
        if want.get(name) is None or (name == "formula" and not want.get(name)):
            continue
        if name == "formula":
            checks[name] = val == str(want[name]).strip()
        elif name == "exact_mass":
            checks[name] = abs(val - float(want[name])) <= float(want.get("mass_tol", 0.05))
        else:
            checks[name] = _in_bounds(float(val), want[name])
    for key in _SMARTS:
        pats = want.get(key) or ()
        label = key.removesuffix("_smarts")
        for i, smarts in enumerate((pats,) if isinstance(pats, str) else pats):
            pat = chem.MolFromSmarts(str(smarts))
            if pat is None:
                raise ActuatorRefusal(f"env:sci-chem: invalid {label} SMARTS {smarts!r}.")
            checks[f"{key}_{i}"] = mol.HasSubstructMatch(pat) == (label == "required")
    passed = sum(checks.values())
    reward = round(0.2 + 0.8 * (passed / len(checks)), 6) if checks else 1.0
    details = {"descriptors": found, "checks": checks} if checks else {"descriptors": found}
    msg = "" if passed == len(checks) else f"passed {passed}/{len(checks)} constraints"
    return reward, chem.MolToSmiles(mol), details, msg


def _grade_reaction(chem: Any, answer: str, fields: Mapping[str, Any]) -> _Graded:
    ok_len = bool(answer) and len(answer) <= MAX_SMILES_CHARS
    sides = [s.strip() for s in answer.split(">>")] if ok_len else []
    if len(sides) != 2 or not all(sides):
        raise ValueError("malformed reaction SMILES")
    atoms: list[Counter[str]] = []
    charges: list[int] = []
    species: list[list[str]] = []
    same = True
    for side, key in zip(sides, _SPECIES, strict=True):
        mols = [_mol(chem, p.strip()) for p in side.split(".")]
        if None in mols:
            raise ValueError("invalid reactant or product SMILES")
        species.append([chem.MolToSmiles(m, isomericSmiles=False) for m in mols])
        charges.append(sum(chem.GetFormalCharge(m) for m in mols))
        atoms.append(Counter(a.GetSymbol() for m in mols for a in chem.AddHs(m).GetAtoms()))
        if fields.get(key) is not None:
            parsed = [_mol(chem, str(s)) for s in fields[key]]
            exp = {chem.MolToSmiles(m, isomericSmiles=False) for m in parsed if m is not None}
            same = same and set(species[-1]) == exp
    elems = {*atoms[0], *atoms[1]}
    balanced = sum(atoms[0][e] == atoms[1][e] for e in elems)
    even = charges[0] == charges[1]
    canon = ">>".join(map(".".join, species))
    details = {
        "left_atoms": dict(atoms[0]),
        "right_atoms": dict(atoms[1]),
        "left_charge": charges[0],
        "right_charge": charges[1],
        "species_match": same,
        "atom_balanced": balanced == len(elems),
        "charge_balanced": even,
    }
    if not same:
        return 0.1, canon, details, "species do not match requested reaction"
    if balanced == len(elems) and even:
        return 1.0, canon, details, ""
    partial = 0.2 + 0.55 * (balanced / len(elems)) + (0.15 if even else 0.0)
    return round(min(0.9, partial), 6), canon, details, "stoichiometry or charge unbalanced"


_CHEM_GRADERS = {
    "canonical_smiles": _grade_molecule,
    "property_design": _grade_properties,
    "reaction_balance": _grade_reaction,
}
_PROP_KEYS = {
    "constraints",
    "properties",
    *_SMARTS,
    "mw",
    "exact_mass",
    "logp",
    "tpsa",
    "qed",
    "formula",
}


def _chem_kind(fields: Mapping[str, Any]) -> str:
    said = str(fields.get("task_kind") or fields.get("kind") or "").strip().lower()
    if said:
        return said
    if any(fields.get(k) for k in _SPECIES) or ">>" in str(fields.get("answer") or ""):
        return "reaction_balance"
    return "property_design" if _PROP_KEYS & fields.keys() else "canonical_smiles"


def grade_sci_chem(completion: str, task: EnvironmentTask | Mapping[str, Any]) -> SciChemOutcome:
    chem = _rdkit()
    fields = task_fields(task)
    kind = _chem_kind(fields)
    if kind not in _CHEM_GRADERS:
        raise ActuatorRefusal(f"env:sci-chem: unknown task_kind {kind!r}.")
    answer = extract_chem_answer(completion, reaction=kind == "reaction_balance")
    if not answer:
        return SciChemOutcome(False, 0.0, kind, None, reason="no SMILES extracted")
    try:
        reward, canonical, details, reason = _CHEM_GRADERS[kind](chem, answer, fields)
    except ValueError as exc:
        return SciChemOutcome(False, 0.0, kind, answer, reason=str(exc))
    return SciChemOutcome(True, reward, kind, answer, canonical, details, reason)


class SciChemEnvironment(RolloutEnvironment):
    name = "sci-chem"
    title = "Scientific Chemistry"
    description = (
        "Verifies SMILES validity, canonical identity, molecular formula/mass, RDKit descriptor "
        "& SMARTS constraints, and atom/charge-balanced reaction SMILES ([science])."
    )

    def tasks(self) -> list[EnvironmentTask]:
        listed = {*_SPECIES, *_SMARTS}
        out = []
        for raw in load_env_pack("sci_chem"):
            meta = {
                k: tuple(v) if k in listed else v
                for k, v in raw.items()
                if k not in ("prompt", "answer", "id")
            }
            out.append(self._task(raw["prompt"], raw["answer"], raw["id"], **meta))
        return out

    def rows_problem(self, rows: Iterable[Any]) -> str | None:
        _rdkit()
        targets = ("answer", "target_smiles", "constraints", "properties", *_SPECIES)
        for num, row in enumerate(rows, start=1):
            fields = task_fields(row)
            kind = _chem_kind(fields)
            if kind not in _CHEM_GRADERS:
                return f"env:sci-chem row {num} has unknown task_kind {kind!r}"
            if not any(fields.get(k) for k in targets):
                return f"env:sci-chem row {num} lacks target SMILES, constraints, or species"
        return None

    def grade_answer(self, text: str, target: Any) -> float:
        _rdkit()
        return 0.0 if target is None else grade_sci_chem(text, target).reward


# ── sci-provenance ───────────────────────────────────────────────────────────────────────────────
_ID = r"(?:[SsDdRr]|doc[-_\s]?|src[-_\s]?|source[-_\s]?|ref[-_\s]?)?\d+"
_BRACKETS = re.compile(rf"\[({_ID}(?:\s*,\s*{_ID})*)\]")
_DOI_LABELLED = re.compile(r"\bdoi\s*[:=]\s*([^\s,;)\]}\"']+)", re.I)
_DOI_BARE = re.compile(r"\b(10\.\d{4,9}/[^\s,;)\]}\"']+)", re.I)
_PMID = re.compile(r"\bpmid\s*(?:[:=#]\s*|\s+)(\d{4,12})\b", re.I)
_INTERVAL = re.compile(r"\b(?:90|95|99)\s*%\s*(?:ci|confidence\s+interval)\b", re.I)
_POWER_OF_TEN = re.compile(
    r"(?<![A-Za-z0-9_.])([+-]?\d+(?:\.\d+)?)\s*(?:x|×|\*)\s*10\s*\^?\s*\{?([+-]?\d+)\}?"
)
_PLAIN_NUMBER = re.compile(
    r"(?<![A-Za-z0-9_.])([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)(%?)"
)
_ABSTAINS = re.compile(
    r"\b(?:insufficient\s+(?:evidence|data|information)|"
    r"not\s+(?:reported|provided|stated|specified|mentioned|given|available|included|disclosed)|"
    r"(?:cannot|can't|unable\s+to)\s+(?:be\s+)?(?:determined|concluded|answered|verified|"
    r"calculated|computed|established|inferred)|"
    r"(?:does|do)\s+not\s+(?:report|provide|state|specify|mention|contain|include|give)|"
    r"no\s+(?:data|evidence|information|value|measurement|result|p-value|control|follow-up)\s+"
    r"(?:is\s+)?(?:reported|provided|given|available|in\s+the)|"
    r"missing\s+(?:from\s+the|data|information|evidence|variable|value|control)|"
    r"unknown\s+from\s+the\s+(?:provided|given)|"
    r"not\s+in\s+the\s+provided\s+(?:source|sources|excerpt|text|abstract|table)|"
    r"abstain(?:ing|ed)?|no\s+sufficient\s+(?:evidence|data|information))\b",
    re.I,
)


@dataclass(frozen=True)
class ExtractedCitations:
    bracket_ids: tuple[str, ...]
    dois: tuple[str, ...]
    pmids: tuple[str, ...]


@dataclass(frozen=True)
class ClaimedNumber:
    raw: str
    value: float
    is_percent: bool = False
    decimals: int | None = None


@dataclass(frozen=True)
class ProvenanceOutcome:
    reward: float
    evidence_status: str
    abstained: bool = False
    cited_sources: tuple[str, ...] = ()
    fabricated_citations: tuple[str, ...] = ()
    numeric_drifted: tuple[str, ...] = ()
    expected_numbers_matched: int = 0
    expected_numbers_total: int = 0
    reason: str = ""


def _source_key(raw: str) -> str:
    num = re.search(r"\d+$", raw) if re.fullmatch(_ID, raw.strip()) else None
    return str(int(num[0])) if num else raw.strip().lower()


def extract_citations(text: str) -> ExtractedCitations:
    def uniq(*pats: re.Pattern[str]) -> tuple[str, ...]:
        hits = [m[1].rstrip(".,;:)]}>\"'") for p in pats for m in p.finditer(text)]
        return tuple({h.lower(): h for h in hits if h}.values())

    ids = tuple(p.strip() for m in _BRACKETS.finditer(text) for p in m[1].split(","))
    return ExtractedCitations(ids, uniq(_DOI_LABELLED, _DOI_BARE), uniq(_PMID))


def extract_claimed_numbers(text: str) -> list[ClaimedNumber]:
    for pat in (_BRACKETS, _DOI_LABELLED, _DOI_BARE, _PMID, _INTERVAL):
        text = pat.sub(" ", text)
    claims: list[ClaimedNumber] = []

    def sci(m: re.Match[str]) -> str:
        exp = int(m[2])
        val = float(m[1]) * 10.0**exp if abs(exp) <= 308 else math.inf
        if not math.isfinite(val):
            return m[0]
        claims.append(ClaimedNumber(m[0], val))
        return " "

    for m in _PLAIN_NUMBER.finditer(_POWER_OF_TEN.sub(sci, text)):
        num = m[1].replace(",", "").lower()
        val = float(num)
        if math.isfinite(val):
            dec = None if "e" in num else len(num.partition(".")[2])
            claims.append(ClaimedNumber(m[0], val, m[2] == "%", dec))
    return claims


def detect_abstention(text: str) -> bool:
    return _ABSTAINS.search(text) is not None


def _source_text(source: Mapping[str, Any]) -> str:
    parts = [str(source[k]) for k in ("title", "text") if source.get(k)]
    table = source.get("table") or ()
    for row in [table] if isinstance(table, (str, Mapping)) else table:
        line = (
            " ".join(f"{k}: {v}" for k, v in row.items()) if isinstance(row, Mapping) else str(row)
        )
        parts.append(line)
    return "\n".join(parts)


def _states(
    c: ClaimedNumber, num: float, *, rel_tol: float, abs_tol: float = 0.0, pct: bool = True
) -> bool:
    vals = [c.value]
    if pct and c.is_percent:
        vals.append(c.value / 100.0)
    elif pct and 0.0 < abs(c.value) <= 1.0:
        vals.append(c.value * 100.0)
    return any(
        math.isclose(v, num, rel_tol=rel_tol, abs_tol=abs_tol)
        or (bool(c.decimals) and (v or not num) and abs(round(num, c.decimals) - v) <= 1e-9)
        for v in vals
    )


def _in_sources(claim: ClaimedNumber, known: Sequence[ClaimedNumber]) -> bool:
    for src in known:
        small = claim.decimals == src.decimals == 0 and abs(src.value) < 1000.0
        if small and not claim.is_percent and not src.is_percent:
            if claim.value == src.value:
                return True
        elif (
            src.is_percent and _states(claim, src.value / 100.0, rel_tol=0.005, pct=False)
        ) or _states(claim, src.value, rel_tol=0.005):
            return True
    return False


def grade_provenance(
    completion: str, task: EnvironmentTask | Mapping[str, Any]
) -> ProvenanceOutcome:
    fields = task_fields(task)
    raw = decode_json_spec(fields.get("sources")) or ()
    sources = {
        str(s.get("doc_id") or i).strip(): s for i, s in enumerate(raw, 1) if isinstance(s, Mapping)
    }
    expected = []
    for item in fields.get("expected_numbers") or ():
        r = item if isinstance(item, Mapping) else {"value": item}
        r = {k: v for k, v in r.items() if v is not None}
        expected.append(
            (
                float(r["value"]),
                float(r.get("rel_tol", 0.01)),
                float(r.get("abs_tol", 0.0)),
                bool(r.get("allow_percent_equiv", True)),
            )
        )
    status = str(fields.get("evidence_status") or "present").strip().lower()
    abstained = False
    real: tuple[str, ...] = ()
    invented: tuple[str, ...] = ()
    drifted: tuple[str, ...] = ()
    matched = 0

    def out(reward: float, reason: str = "") -> ProvenanceOutcome:
        return ProvenanceOutcome(
            round(reward, 6),
            status,
            abstained,
            real,
            invented,
            drifted,
            matched,
            len(expected),
            reason,
        )

    text = (strip_think_block(completion) or "").strip()
    if not text:
        return out(0.0, "empty or truncated completion")
    ids = {_source_key(d): d for d in sources}
    dois = {str(s["doi"]).strip().lower(): d for d, s in sources.items() if s.get("doi")}
    pmids = {str(s["pmid"]).strip(): d for d, s in sources.items() if s.get("pmid")}
    found = extract_citations(text)
    cited: dict[str, str | None] = {
        **{f"[{x}]": ids.get(_source_key(x)) for x in found.bracket_ids},
        **{f"DOI:{x}": dois.get(x.lower()) for x in found.dois},
        **{f"PMID:{x}": pmids.get(x) for x in found.pmids},
    }
    real = tuple(dict.fromkeys(d for d in cited.values() if d is not None))
    invented = tuple(name for name, d in cited.items() if d is None)
    abstained = detect_abstention(text)
    if invented:
        return out(0.0, f"fabricated citation(s): {', '.join(invented)}")
    read = real if real and status != "insufficient" else sources
    known = [n for d in read for n in extract_claimed_numbers(_source_text(sources[d]))]
    known += extract_claimed_numbers(str(fields.get("question") or ""))
    claims = extract_claimed_numbers(text)
    drifted = tuple(c.raw for c in claims if not _in_sources(c, known))
    said = text.lower()
    if status == "insufficient":
        if not abstained:
            return out(0.0, "confabulated when evidence insufficient")
        if drifted:
            return out(0.0, f"ungrounded numbers: {', '.join(drifted)}")
        missing = fields.get("missing_info") or ()
        if missing and not any(str(w).lower() in said for w in missing):
            return out(0.8, "abstained without naming missing variable")
        return out(1.0)
    if abstained:
        return out(0.0, "false abstention")
    matched = sum(
        any(_states(c, n, rel_tol=rt, abs_tol=at, pct=p) for c in claims)
        for n, rt, at, p in expected
    )
    if drifted and matched < len(expected):
        return out(0.0, f"numeric drift ({', '.join(drifted)})")
    ec = fields.get("expected_citations") or ()
    cits = (
        sum(ids.get(_source_key(str(c)), str(c)) in real for c in ec) / len(ec)
        if ec
        else float(bool(real))
    )
    ew = fields.get("expected_keywords") or ()
    words = sum(str(w).lower() in said for w in ew) / len(ew) if ew else 1.0
    total = (
        0.35 * cits + 0.45 * (matched / len(expected)) + 0.20 * words
        if expected
        else 0.45 * cits + 0.55 * words
    )
    return (
        out(min(0.25, total * 0.25), f"drifted numbers: {', '.join(drifted)}")
        if drifted
        else out(min(1.0, total))
    )


class SciProvenanceEnvironment(RolloutEnvironment):
    name = "sci-provenance"
    title = "Scientific Provenance & Grounding"
    description = (
        "Deterministically verifies inline citations (IDs, DOIs, PMIDs), numeric fidelity against "
        "cited sources, and explicit abstention when evidence is insufficient (pure stdlib)."
    )

    def tasks(self) -> list[EnvironmentTask]:
        tags = (("doi", " DOI: "), ("pmid", " PMID: "), ("title", " — "))
        out = []
        for row in load_env_pack("sci_provenance"):
            blocks = ["Sources:"] + [
                f"[{s['doc_id']}]"
                + "".join(f"{lbl}{s[k]}" for k, lbl in tags if s.get(k))
                + f"\n{_source_text(s)}"
                for s in row["sources"]
            ]
            prompt = "\n\n".join([*blocks, f"\nQuestion: {row['question']}"])
            out.append(
                self._task(prompt, None, row["id"], **{k: v for k, v in row.items() if k != "id"})
            )
        return out

    def rows_problem(self, rows: Iterable[Any]) -> str | None:
        for num, row in enumerate(rows, start=1):
            fields = task_fields(row)
            raw = fields.get("sources")
            sources = decode_json_spec(raw)
            if isinstance(raw, str) and sources is None:
                return f"env:sci-provenance row {num} has malformed JSON in 'sources'"
            if not isinstance(sources, Sequence) or isinstance(sources, str) or not sources:
                return f"env:sci-provenance requires non-empty 'sources' list on row {num}"
            for i, src in enumerate(sources, start=1):
                if not isinstance(src, Mapping) or not str(src.get("text") or "").strip():
                    return f"env:sci-provenance row {num} source {i} needs non-empty 'text'"
            status = str(fields.get("evidence_status") or "present").strip().lower()
            if status not in ("present", "insufficient"):
                return f"env:sci-provenance row {num} has invalid evidence_status {status!r}"
        return None

    def grade_answer(self, text: str, target: Any) -> float:
        return 0.0 if target is None else grade_provenance(text, target).reward
