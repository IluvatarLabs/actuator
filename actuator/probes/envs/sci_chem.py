"""Built-in ``sci-chem`` RL environment: RDKit molecular design and reaction stoichiometry.

Verifies SMILES canonicalization/identification, molecular formula and exact mass, RDKit descriptor
bounds, SMARTS substructure inclusion/exclusion, and exact atom + net-charge stoichiometric
balancing for reaction SMILES (``A.B>>C.D``). RDKit is imported lazily from ``[science]`` and
refuses loudly with ``ActuatorRefusal(code="addon_missing")`` when absent.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from actuator.errors import ActuatorRefusal, install_command
from actuator.probes.envs.base import (
    EnvironmentTask,
    RolloutEnvironment,
    completion_text,
    extract_fenced_block,
    strip_think_block,
)

__all__ = [
    "MAX_SMILES_CHARS",
    "SciChemEnvironment",
    "SciChemOutcome",
    "extract_chem_answer",
    "grade_sci_chem",
]

_LOG = logging.getLogger(__name__)
MAX_SMILES_CHARS = 512
_BOXED = "\\boxed{"
_LABELLED_LINE_RE = re.compile(
    r"(?:canonical\s+smiles|reaction\s+smiles|smiles|reaction|molecule|answer)\s*(?:is|=|:)\s*([^\n]+)",
    re.IGNORECASE,
)
_SMILES_TOKEN_RE = re.compile(r"^[A-Za-z0-9@+\-\[\]\(\)\\/=#$%.:~*>]+$")


@dataclass(frozen=True)
class SciChemOutcome:
    """Detailed deterministic grading result for one ``env:sci-chem`` answer."""

    valid: bool
    reward: float
    task_kind: str
    extracted: str | None
    canonical_smiles: str | None = None
    details: dict[str, Any] = field(default_factory=dict)
    reason: str = ""


def _require_rdkit() -> tuple[Any, Any, Any, Any, Any]:
    try:
        from rdkit import Chem, RDLogger  # noqa: PLC0415
        from rdkit.Chem import QED, Descriptors, rdMolDescriptors  # noqa: PLC0415
    except ImportError as exc:
        command = install_command("science")
        raise ActuatorRefusal(
            f"env:sci-chem requires RDKit from the science extra ({exc.name or 'rdkit'} is not "
            f"installed here): install Science Verifiers from the app, or run {command}.",
            code="addon_missing",
            facts={"addon": "science", "missing": "rdkit"},
            remedies=({"addon": "science"}, {"command": command}),
        ) from exc
    RDLogger.DisableLog("rdApp.*")
    try:
        from rdkit.Chem import inchi as rd_inchi  # noqa: PLC0415
    except ImportError:
        rd_inchi = None
    return Chem, Descriptors, QED, rdMolDescriptors, rd_inchi


def _extract_boxed(text: str) -> str | None:
    start = text.rfind(_BOXED)
    if start == -1:
        return None
    cursor = start + len(_BOXED)
    depth = 1
    for idx in range(cursor, len(text)):
        depth += (text[idx] == "{") - (text[idx] == "}")
        if depth == 0:
            return text[cursor:idx].strip()
    return None


def _clean_chem_token(raw: str) -> str:
    text = raw.strip()
    for q in ("`", '"', "'"):
        if text.startswith(q) and text.endswith(q) and len(text) >= 2:
            text = text[1:-1].strip()
    m = re.fullmatch(r"\\(?:text|mathrm|texttt)\{([^{}]*)\}", text)
    if m:
        text = m.group(1).strip()
    return text.rstrip(".,;")


def extract_chem_answer(text: str, *, reaction: bool = False) -> str | None:
    """Extract a SMILES or reaction SMILES string from a model completion."""
    cleaned = strip_think_block(text)
    if cleaned is None or not cleaned:
        return None
    boxed = _extract_boxed(cleaned)
    if boxed is not None:
        return _clean_chem_token(boxed) or None
    fenced = extract_fenced_block(cleaned, languages=("smiles", "smi", "rxn", "chem", "text", ""))
    if (fenced) is not None:
        lines = [ln.strip() for ln in fenced.splitlines() if ln.strip()]
        if lines:
            return _clean_chem_token(lines[-1])
    labelled = _LABELLED_LINE_RE.findall(cleaned)
    if labelled:
        candidate = _clean_chem_token(labelled[-1].split()[0] if not reaction else labelled[-1])
        if reaction and ">>" not in candidate:
            for part in labelled[-1].split():
                tok = _clean_chem_token(part)
                if ">>" in tok:
                    return tok
        if candidate:
            return candidate
    if reaction:
        for line in reversed(cleaned.splitlines()):
            for part in line.split():
                tok = _clean_chem_token(part)
                if ">>" in tok and _SMILES_TOKEN_RE.match(tok):
                    return tok
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not lines:
        return None
    for tok in reversed([_clean_chem_token(t) for t in lines[-1].split()]):
        if tok and _SMILES_TOKEN_RE.match(tok):
            return tok
    return _clean_chem_token(lines[-1]) or None


def _parse_valid_mol(Chem: Any, smiles: str) -> Any | None:
    if not smiles or len(smiles) > MAX_SMILES_CHARS or any(ch.isspace() for ch in smiles):
        return None
    try:
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is None:
            return None
        Chem.SanitizeMol(mol)
    except Exception as exc:
        _LOG.debug("RDKit failed to parse/sanitize SMILES %r: %s", smiles, exc)
        return None
    return mol if mol.GetNumAtoms() > 0 else None


def _inchikey_of(rd_inchi: Any, mol: Any) -> str | None:
    if rd_inchi is None:
        return None
    try:
        return str(rd_inchi.MolToInchiKey(mol))
    except Exception as exc:
        _LOG.debug("RDKit InChIKey conversion failed: %s", exc)
        return None


def _compute_descriptors(
    mol: Any, Descriptors: Any, QED: Any, rdMolDescriptors: Any
) -> dict[str, Any]:
    return {
        "mw": float(Descriptors.MolWt(mol)),
        "exact_mass": float(Descriptors.ExactMolWt(mol)),
        "logp": float(Descriptors.MolLogP(mol)),
        "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
        "hbd": int(rdMolDescriptors.CalcNumHBD(mol)),
        "hba": int(rdMolDescriptors.CalcNumHBA(mol)),
        "qed": float(QED.qed(mol)),
        "rotatable_bonds": int(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        "aromatic_rings": int(rdMolDescriptors.CalcNumAromaticRings(mol)),
        "rings": int(rdMolDescriptors.CalcNumRings(mol)),
        "formula": str(rdMolDescriptors.CalcMolFormula(mol)),
    }


def _check_bounds(value: float, spec: Any) -> bool:
    if isinstance(spec, (list, tuple)) and len(spec) == 2:
        lo, hi = spec
        return (lo is None or value >= float(lo)) and (hi is None or value <= float(hi))
    if isinstance(spec, Mapping):
        lo = spec.get("min")
        hi = spec.get("max")
        return (lo is None or value >= float(lo)) and (hi is None or value <= float(hi))
    if isinstance(spec, (int, float)) and not isinstance(spec, bool):
        return math.isclose(value, float(spec), rel_tol=1e-3, abs_tol=1e-3)
    return False


def _grade_canonical_smiles(
    candidate: str, fields: Mapping[str, Any], rdkit_mods: tuple[Any, Any, Any, Any, Any]
) -> SciChemOutcome:
    Chem, _Desc, _QED, rdMolDescriptors, rd_inchi = rdkit_mods
    target_smiles = str(fields.get("target_smiles") or fields.get("answer") or "").strip()
    isomeric = bool(fields.get("isomeric", False))
    target_mol = _parse_valid_mol(Chem, target_smiles)
    if target_mol is None:
        raise ActuatorRefusal(
            f"env:sci-chem: task target SMILES {target_smiles!r} is not a valid molecule."
        )
    mol = _parse_valid_mol(Chem, candidate)
    if mol is None:
        return SciChemOutcome(False, 0.0, "canonical_smiles", candidate, reason="invalid SMILES")
    cand_canon = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=isomeric)
    targ_canon = Chem.MolToSmiles(target_mol, canonical=True, isomericSmiles=isomeric)
    exact = cand_canon == targ_canon
    if not exact and rd_inchi is not None:
        c_ik = _inchikey_of(rd_inchi, mol)
        t_ik = _inchikey_of(rd_inchi, target_mol)
        if c_ik and t_ik:
            exact = c_ik == t_ik if isomeric else c_ik.split("-")[0] == t_ik.split("-")[0]
    cand_f = str(rdMolDescriptors.CalcMolFormula(mol))
    targ_f = str(rdMolDescriptors.CalcMolFormula(target_mol))
    if exact:
        return SciChemOutcome(
            True,
            1.0,
            "canonical_smiles",
            candidate,
            cand_canon,
            {"formula": cand_f, "exact_match": True},
        )
    if cand_f == targ_f:
        return SciChemOutcome(
            True,
            0.4,
            "canonical_smiles",
            candidate,
            cand_canon,
            {"formula": cand_f, "exact_match": False, "formula_match": True},
            "same molecular formula, different connectivity/isomer",
        )
    return SciChemOutcome(
        True,
        0.1,
        "canonical_smiles",
        candidate,
        cand_canon,
        {"formula": cand_f, "exact_match": False, "formula_match": False},
        "valid molecule, wrong structure",
    )


def _check_smarts_group(
    Chem: Any, mol: Any, patterns: Any, *, required: bool, checks: dict[str, bool]
) -> None:
    if isinstance(patterns, str):
        patterns = (patterns,)
    label = "required" if required else "forbidden"
    for idx, smarts in enumerate(patterns or ()):
        patt = Chem.MolFromSmarts(str(smarts))
        if patt is None:
            raise ActuatorRefusal(f"env:sci-chem: invalid {label} SMARTS pattern {smarts!r}.")
        matched = bool(mol.HasSubstructMatch(patt))
        checks[f"{label}_smarts_{idx}"] = matched if required else not matched


def _grade_property_design(
    candidate: str, fields: Mapping[str, Any], rdkit_mods: tuple[Any, Any, Any, Any, Any]
) -> SciChemOutcome:
    Chem, Descriptors, QED, rdMolDescriptors, _rd_inchi = rdkit_mods
    if not bool(fields.get("allow_fragments", False)) and "." in candidate:
        return SciChemOutcome(
            False,
            0.0,
            "property_design",
            candidate,
            reason="disconnected multi-fragment SMILES not allowed",
        )
    mol = _parse_valid_mol(Chem, candidate)
    if mol is None:
        return SciChemOutcome(False, 0.0, "property_design", candidate, reason="invalid SMILES")
    canon = Chem.MolToSmiles(mol, canonical=True)
    desc = _compute_descriptors(mol, Descriptors, QED, rdMolDescriptors)
    checks: dict[str, bool] = {}
    raw_c = fields.get("constraints") or fields.get("properties") or {}
    constraints = dict(raw_c) if isinstance(raw_c, Mapping) else {}
    for prop in (
        "mw",
        "logp",
        "tpsa",
        "hbd",
        "hba",
        "qed",
        "rotatable_bonds",
        "aromatic_rings",
        "rings",
    ):
        spec = constraints.get(prop) if prop in constraints else fields.get(prop)
        if spec is not None:
            checks[prop] = _check_bounds(float(desc[prop]), spec)
    expected_formula = constraints.get("formula") or fields.get("formula")
    if expected_formula:
        checks["formula"] = desc["formula"] == str(expected_formula).strip()
    expected_mass = (
        constraints.get("exact_mass") if "exact_mass" in constraints else fields.get("exact_mass")
    )
    if expected_mass is not None:
        mass_tol = float(constraints.get("mass_tol", fields.get("mass_tol", 0.05)))
        checks["exact_mass"] = abs(float(desc["exact_mass"]) - float(expected_mass)) <= mass_tol
    _check_smarts_group(
        Chem,
        mol,
        fields.get("required_smarts") or constraints.get("required_smarts"),
        required=True,
        checks=checks,
    )
    _check_smarts_group(
        Chem,
        mol,
        fields.get("forbidden_smarts") or constraints.get("forbidden_smarts"),
        required=False,
        checks=checks,
    )
    if not checks:
        return SciChemOutcome(True, 1.0, "property_design", candidate, canon, {"descriptors": desc})
    passed = sum(1 for ok in checks.values() if ok)
    return SciChemOutcome(
        True,
        round(0.2 + 0.8 * (passed / len(checks)), 6),
        "property_design",
        candidate,
        canon,
        {"descriptors": desc, "checks": checks},
        "" if passed == len(checks) else f"passed {passed}/{len(checks)} constraints",
    )


def _side_atoms_and_charge(
    Chem: Any, species_list: Sequence[str]
) -> tuple[Counter[str], int, list[str]] | None:
    atoms: Counter[str] = Counter()
    total_charge = 0
    canonical_species = []
    for raw in species_list:
        smi = raw.strip()
        if not smi:
            return None
        mol = _parse_valid_mol(Chem, smi)
        if mol is None:
            return None
        canonical_species.append(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False))
        total_charge += int(Chem.GetFormalCharge(mol))
        for atom in Chem.AddHs(mol).GetAtoms():
            atoms[atom.GetSymbol()] += 1
    return atoms, total_charge, canonical_species


def _canon_species_set(Chem: Any, items: Iterable[Any]) -> set[str]:
    out: set[str] = set()
    for s in items:
        m = _parse_valid_mol(Chem, str(s))
        if m is not None:
            out.add(Chem.MolToSmiles(m, canonical=True, isomericSmiles=False))
    return out


def _grade_reaction_balance(
    candidate: str, fields: Mapping[str, Any], rdkit_mods: tuple[Any, Any, Any, Any, Any]
) -> SciChemOutcome:
    Chem = rdkit_mods[0]
    if not candidate or len(candidate) > MAX_SMILES_CHARS:
        return SciChemOutcome(
            False, 0.0, "reaction_balance", candidate, reason="empty or oversized reaction"
        )
    if ">>" not in candidate:
        return SciChemOutcome(
            False, 0.0, "reaction_balance", candidate, reason="missing '>>' reaction separator"
        )
    parts = candidate.split(">>")
    if len(parts) != 2:
        return SciChemOutcome(
            False, 0.0, "reaction_balance", candidate, reason="malformed reaction arrow"
        )
    left_raw = parts[0].strip()
    right_raw = parts[1].strip()
    if not left_raw or not right_raw:
        return SciChemOutcome(
            False, 0.0, "reaction_balance", candidate, reason="empty reactants or products"
        )
    left_p = _side_atoms_and_charge(Chem, left_raw.split("."))
    right_p = _side_atoms_and_charge(Chem, right_raw.split("."))
    if left_p is None or right_p is None:
        return SciChemOutcome(
            False, 0.0, "reaction_balance", candidate, reason="invalid reactant or product SMILES"
        )
    left_atoms, left_charge, left_species = left_p
    right_atoms, right_charge, right_species = right_p
    canon_rxn = ".".join(left_species) + ">>" + ".".join(right_species)
    exp_r = fields.get("expected_reactants")
    exp_p = fields.get("expected_products")
    species_ok = (exp_r is None or set(left_species) == _canon_species_set(Chem, exp_r)) and (
        exp_p is None or set(right_species) == _canon_species_set(Chem, exp_p)
    )
    all_el = sorted(set(left_atoms) | set(right_atoms))
    bal_el = sum(1 for el in all_el if left_atoms[el] == right_atoms[el])
    atom_bal = bal_el == len(all_el) and bool(all_el)
    charge_bal = left_charge == right_charge
    details = {
        "left_atoms": dict(left_atoms),
        "right_atoms": dict(right_atoms),
        "left_charge": left_charge,
        "right_charge": right_charge,
        "species_match": species_ok,
        "atom_balanced": atom_bal,
        "charge_balanced": charge_bal,
    }
    if not species_ok:
        return SciChemOutcome(
            True,
            0.1,
            "reaction_balance",
            candidate,
            canon_rxn,
            details,
            "valid reaction SMILES, but species do not match the requested reaction",
        )
    if atom_bal and charge_bal:
        return SciChemOutcome(True, 1.0, "reaction_balance", candidate, canon_rxn, details)
    reward = 0.2 + 0.55 * (bal_el / len(all_el) if all_el else 0.0) + (0.15 if charge_bal else 0.0)
    return SciChemOutcome(
        True,
        round(min(0.9, reward), 6),
        "reaction_balance",
        candidate,
        canon_rxn,
        details,
        "stoichiometry or net charge is unbalanced",
    )


def _extract_chem_fields(target: EnvironmentTask | Mapping[str, Any] | None) -> dict[str, Any]:
    if isinstance(target, EnvironmentTask):
        meta = dict(target.metadata)
        return {
            **meta,
            "answer": target.answer if target.answer is not None else meta.get("answer"),
        }
    if isinstance(target, Mapping):
        raw_meta = target.get("metadata")
        return {**(dict(raw_meta) if isinstance(raw_meta, Mapping) else {}), **dict(target)}
    return {}


_PROP_KEYS = (
    "constraints",
    "properties",
    "required_smarts",
    "forbidden_smarts",
    "mw",
    "logp",
    "tpsa",
    "qed",
    "formula",
    "exact_mass",
)


def grade_sci_chem(completion: str, task: EnvironmentTask | Mapping[str, Any]) -> SciChemOutcome:
    """Deterministically grade a chemistry SMILES, property-design, or reaction-balance completion."""
    rdkit_mods = _require_rdkit()
    fields = _extract_chem_fields(task)
    kind = str(fields.get("task_kind") or fields.get("kind") or "").strip().lower()
    if not kind:
        if (
            fields.get("expected_reactants")
            or fields.get("expected_products")
            or ">>" in str(fields.get("answer") or "")
        ):
            kind = "reaction_balance"
        elif any(k in fields for k in _PROP_KEYS):
            kind = "property_design"
        else:
            kind = "canonical_smiles"
    extracted = extract_chem_answer(completion, reaction=(kind == "reaction_balance"))
    if not extracted:
        return SciChemOutcome(False, 0.0, kind, None, reason="no SMILES extracted")
    if kind == "canonical_smiles":
        return _grade_canonical_smiles(extracted, fields, rdkit_mods)
    if kind == "property_design":
        return _grade_property_design(extracted, fields, rdkit_mods)
    if kind == "reaction_balance":
        return _grade_reaction_balance(extracted, fields, rdkit_mods)
    raise ActuatorRefusal(
        (
            f"env:sci-chem: unknown task_kind {kind!r}; expected 'canonical_smiles', "
            "'property_design', or 'reaction_balance'."
        )
    )


_SYSTEM_PROMPT = (
    "Answer the chemistry problem using valid SMILES (or reaction SMILES in A.B>>C.D form for "
    "reactions). Put your final SMILES string inside \\boxed{...}."
)


def _smi(tid: str, name: str, answer: str) -> dict[str, Any]:
    return {
        "id": tid,
        "task_kind": "canonical_smiles",
        "prompt": f"Provide a valid SMILES string for {name}. Put only the SMILES in \\boxed{{...}}.",
        "answer": answer,
    }


def _prop(
    tid: str,
    prompt: str,
    answer: str,
    constraints: dict[str, Any],
    req: tuple[str, ...] = (),
    forb: tuple[str, ...] = (),
) -> dict[str, Any]:
    d: dict[str, Any] = {
        "id": tid,
        "task_kind": "property_design",
        "prompt": prompt,
        "answer": answer,
        "constraints": constraints,
    }
    if req:
        d["required_smarts"] = req
    if forb:
        d["forbidden_smarts"] = forb
    return d


def _rxn(
    tid: str, prompt: str, answer: str, react: tuple[str, ...], prod: tuple[str, ...]
) -> dict[str, Any]:
    return {
        "id": tid,
        "task_kind": "reaction_balance",
        "prompt": prompt,
        "answer": answer,
        "expected_reactants": react,
        "expected_products": prod,
    }


_STARTER_TASKS: tuple[dict[str, Any], ...] = (
    _smi("scichem_smi_01", "ethanol (ethyl alcohol)", "CCO"),
    _smi("scichem_smi_02", "acetic acid (ethanoic acid)", "CC(=O)O"),
    _smi("scichem_smi_03", "benzene", "c1ccccc1"),
    _smi("scichem_smi_04", "aspirin (acetylsalicylic acid)", "CC(=O)Oc1ccccc1C(=O)O"),
    _smi(
        "scichem_smi_05",
        "acetaminophen (paracetamol, N-(4-hydroxyphenyl)acetamide)",
        "CC(=O)Nc1ccc(O)cc1",
    ),
    _smi("scichem_smi_06", "caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
    _smi(
        "scichem_smi_07",
        "ibuprofen (2-(4-isobutylphenyl)propanoic acid, ignoring stereochemistry)",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    ),
    _smi("scichem_smi_08", "salicylic acid (2-hydroxybenzoic acid)", "O=C(O)c1ccccc1O"),
    _smi("scichem_smi_09", "urea (carbamide)", "NC(=O)N"),
    _smi("scichem_smi_10", "acetone (propan-2-one)", "CC(=O)C"),
    _smi("scichem_smi_11", "the amino acid glycine", "NCC(=O)O"),
    _smi("scichem_smi_12", "phenol (hydroxybenzene)", "Oc1ccccc1"),
    _prop(
        "scichem_prop_01",
        (
            "Design a single valid organic alcohol molecule (containing a hydroxyl group) "
            "with no nitrogen or sulfur atoms, molecular weight between 30 and 100 Da, and 1 "
            "to 2 H-bond donors. Put its SMILES in \\boxed{...}."
        ),
        "CCO",
        {"mw": [30.0, 100.0], "hbd": [1, 2]},
        ("[OX2H]",),
        ("[#7]", "[#16]"),
    ),
    _prop(
        "scichem_prop_02",
        (
            "Design a single valid aromatic carboxylic acid containing a benzene ring and a "
            "carboxylic acid group, with molecular weight between 110 and 200 Da and TPSA "
            "between 30 and 80 square angstroms. Put its SMILES in \\boxed{...}."
        ),
        "O=C(O)c1ccccc1",
        {"mw": [110.0, 200.0], "tpsa": [30.0, 80.0]},
        ("c1ccccc1", "C(=O)[OX2H]"),
    ),
    _prop(
        "scichem_prop_03",
        (
            "Design a drug-like aromatic amide containing a benzene ring and an amide group, "
            "with no nitro groups, MW in [120, 350], LogP in [-1.0, 4.0], HBD <= 3, HBA in "
            "[1, 6], and QED >= 0.50. Put its SMILES in \\boxed{...}."
        ),
        "CC(=O)Nc1ccc(O)cc1",
        {
            "mw": [120.0, 350.0],
            "logp": [-1.0, 4.0],
            "hbd": [0, 3],
            "hba": [1, 6],
            "qed": [0.5, 1.0],
        },
        ("c1ccccc1", "C(=O)[#7]"),
        ("[$([#7](=O)=O),$([#7+](=O)[O-])]",),
    ),
    _prop(
        "scichem_prop_04",
        (
            "Provide a valid single-molecule SMILES with exact molecular formula C2H6O that "
            "contains an alcohol hydroxyl group (not an ether). Put its SMILES in "
            "\\boxed{...}."
        ),
        "CCO",
        {"formula": "C2H6O"},
        ("[OX2H]",),
    ),
    _prop(
        "scichem_prop_05",
        (
            "Provide a valid single-molecule SMILES with exact molecular formula C6H6 "
            "containing a six-membered aromatic ring. Put its SMILES in \\boxed{...}."
        ),
        "c1ccccc1",
        {"formula": "C6H6", "aromatic_rings": [1, 1]},
        ("c1ccccc1",),
    ),
    _prop(
        "scichem_prop_06",
        (
            "Design a polar, water-compatible small molecule with MW in [60, 200], LogP <= "
            "0.5, TPSA between 40 and 140, and 1 to 4 H-bond donors. Put its SMILES in "
            "\\boxed{...}."
        ),
        "NCC(=O)O",
        {"mw": [60.0, 200.0], "logp": [-4.0, 0.5], "tpsa": [40.0, 140.0], "hbd": [1, 4]},
    ),
    _prop(
        "scichem_prop_07",
        (
            "Design a halogen-free organic ester (containing C(=O)O-C) with MW in [70, 200] "
            "and 2 to 4 H-bond acceptors. Put its SMILES in \\boxed{...}."
        ),
        "CCOC(=O)C",
        {"mw": [70.0, 200.0], "hba": [2, 4]},
        ("C(=O)O[#6]",),
        ("[F,Cl,Br,I]",),
    ),
    _prop(
        "scichem_prop_08",
        (
            "Design a valid primary amine (non-amide) containing no nitro or carbonyl "
            "groups, with MW in [40, 180] and 1 to 2 H-bond donors. Put its SMILES in "
            "\\boxed{...}."
        ),
        "Nc1ccccc1",
        {"mw": [40.0, 180.0], "hbd": [1, 2]},
        ("[#7;v3;!$([#7]([!#1])[!#1]);!$([#7]=*);!$([#7]#*);!$([#7]C=O);$([#7][!#1])]",),
        ("[$([#7](=O)=O),$([#7+](=O)[O-])]", "C=O"),
    ),
    _prop(
        "scichem_prop_09",
        (
            "Design a halogen-free, nitro-free phenol derivative (benzene ring bearing -OH) "
            "with MW in [90, 220], LogP in [0.0, 3.5], TPSA in [20, 80], and QED >= 0.45. "
            "Put its SMILES in \\boxed{...}."
        ),
        "O=C(O)c1ccccc1O",
        {"mw": [90.0, 220.0], "logp": [0.0, 3.5], "tpsa": [20.0, 80.0], "qed": [0.45, 1.0]},
        ("c1ccccc1[OX2H]",),
        ("[$([#7](=O)=O),$([#7+](=O)[O-])]", "[F,Cl,Br,I]"),
    ),
    _prop(
        "scichem_prop_10",
        (
            "Design a valid aliphatic ketone with exact monoisotopic mass 58.042 Da "
            "(tolerance 0.05 Da). Put its SMILES in \\boxed{...}."
        ),
        "CC(=O)C",
        {"exact_mass": 58.0419, "mass_tol": 0.05},
        ("[#6]C(=O)[#6]",),
    ),
    _rxn(
        "scichem_rxn_01",
        (
            "Write the balanced reaction SMILES (repeating species with '.' for "
            "stoichiometry) for complete combustion of methane (C) with molecular oxygen "
            "(O=O) to carbon dioxide (O=C=O) and water (O). Put the reaction SMILES in "
            "\\boxed{...}."
        ),
        "C.O=O.O=O>>O=C=O.O.O",
        ("C", "O=O"),
        ("O=C=O", "O"),
    ),
    _rxn(
        "scichem_rxn_02",
        (
            "Write the balanced reaction SMILES for water synthesis from molecular hydrogen "
            "([H][H]) and molecular oxygen (O=O) forming water (O). Put the reaction SMILES "
            "in \\boxed{...}."
        ),
        "[H][H].[H][H].O=O>>O.O",
        ("[H][H]", "O=O"),
        ("O",),
    ),
    _rxn(
        "scichem_rxn_03",
        (
            "Write the balanced reaction SMILES for ammonia synthesis from molecular "
            "nitrogen (N#N) and molecular hydrogen ([H][H]) forming ammonia (N). Put the "
            "reaction SMILES in \\boxed{...}."
        ),
        "N#N.[H][H].[H][H].[H][H]>>N.N",
        ("N#N", "[H][H]"),
        ("N",),
    ),
    _rxn(
        "scichem_rxn_04",
        (
            "Write the balanced reaction SMILES for catalytic hydrogenation of ethene (C=C) "
            "with molecular hydrogen ([H][H]) to yield ethane (CC). Put the reaction SMILES "
            "in \\boxed{...}."
        ),
        "C=C.[H][H]>>CC",
        ("C=C", "[H][H]"),
        ("CC",),
    ),
    _rxn(
        "scichem_rxn_05",
        (
            "Write the balanced reaction SMILES for acid-catalyzed dehydration of ethanol "
            "(CCO) into ethene (C=C) and water (O). Put the reaction SMILES in \\boxed{...}."
        ),
        "CCO>>C=C.O",
        ("CCO",),
        ("C=C", "O"),
    ),
    _rxn(
        "scichem_rxn_06",
        (
            "Write the balanced reaction SMILES for Fischer esterification of acetic acid "
            "(CC(=O)O) with ethanol (CCO) forming ethyl acetate (CC(=O)OCC) and water (O). "
            "Put the reaction SMILES in \\boxed{...}."
        ),
        "CC(=O)O.CCO>>CC(=O)OCC.O",
        ("CC(=O)O", "CCO"),
        ("CC(=O)OCC", "O"),
    ),
    _rxn(
        "scichem_rxn_07",
        (
            "Write the balanced reaction SMILES for hydration of carbon dioxide (O=C=O) with "
            "water (O) to form carbonic acid (O=C(O)O). Put the reaction SMILES in "
            "\\boxed{...}."
        ),
        "O=C=O.O>>O=C(O)O",
        ("O=C=O", "O"),
        ("O=C(O)O",),
    ),
    _rxn(
        "scichem_rxn_08",
        (
            "Write the balanced reaction SMILES for methanol (CO) synthesis from carbon "
            "monoxide ([C-]#[O+]) and molecular hydrogen ([H][H]). Put the reaction SMILES "
            "in \\boxed{...}."
        ),
        "[C-]#[O+].[H][H].[H][H]>>CO",
        ("[C-]#[O+]", "[H][H]"),
        ("CO",),
    ),
    _rxn(
        "scichem_rxn_09",
        (
            "Write the balanced reaction SMILES for complete combustion of ethanol (CCO) "
            "with molecular oxygen (O=O) to yield carbon dioxide (O=C=O) and water (O). Put "
            "the reaction SMILES in \\boxed{...}."
        ),
        "CCO.O=O.O=O.O=O>>O=C=O.O=C=O.O.O.O",
        ("CCO", "O=O"),
        ("O=C=O", "O"),
    ),
    _rxn(
        "scichem_rxn_10",
        (
            "Write the balanced acid-base proton transfer reaction SMILES between acetic "
            "acid (CC(=O)O) and pyridine (n1ccccc1) forming acetate (CC(=O)[O-]) and "
            "pyridinium (c1cc[nH+]cc1), preserving both atoms and net charge. Put the "
            "reaction SMILES in \\boxed{...}."
        ),
        "CC(=O)O.n1ccccc1>>CC(=O)[O-].c1cc[nH+]cc1",
        ("CC(=O)O", "n1ccccc1"),
        ("CC(=O)[O-]", "c1cc[nH+]cc1"),
    ),
)


class SciChemEnvironment(RolloutEnvironment):
    """Deterministic RDKit molecular design & reaction balancing verifier (``env:sci-chem``)."""

    name = "sci-chem"
    title = "Scientific Chemistry"
    description = (
        "Verifies SMILES chemical validity, canonical identity, molecular formula/mass, RDKit "
        "descriptor & SMARTS constraints, and atom/charge-balanced reaction SMILES (requires [science])."
    )
    multi_turn = False
    max_turns = 1

    def tasks(self) -> list[EnvironmentTask]:
        return [
            EnvironmentTask(
                task_id=str(e["id"]),
                prompt=str(e["prompt"]),
                answer=str(e["answer"]),
                metadata={k: v for k, v in e.items() if k not in ("id", "prompt", "answer")},
                system_prompt=_SYSTEM_PROMPT,
            )
            for e in _STARTER_TASKS
        ]

    def rows_problem(self, rows: Iterable[Any]) -> str | None:
        _require_rdkit()
        for number, row in enumerate(rows, start=1):
            fields = _extract_chem_fields(row)
            kind = str(fields.get("task_kind") or fields.get("kind") or "").strip().lower()
            if kind and kind not in ("canonical_smiles", "property_design", "reaction_balance"):
                return (
                    f"env:sci-chem row {number} has unknown task_kind {kind!r}; expected "
                    "'canonical_smiles', 'property_design', or 'reaction_balance'"
                )
            if not any(
                fields.get(k)
                for k in (
                    "answer",
                    "target_smiles",
                    "constraints",
                    "properties",
                    "expected_reactants",
                    "expected_products",
                )
            ):
                return (
                    f"env:sci-chem row {number} has neither 'answer'/'target_smiles', "
                    "'constraints'/'properties', nor reaction species"
                )
        return None

    def score(
        self, state: Any, completion: Any, task: EnvironmentTask | Mapping[str, Any] | None = None
    ) -> float:
        target = (
            task
            if task is not None
            else (state.get("task") if isinstance(state, Mapping) else None)
        )
        if target is None:
            _require_rdkit()
            return 0.0
        return max(0.0, min(1.0, float(grade_sci_chem(completion_text(completion), target).reward)))
