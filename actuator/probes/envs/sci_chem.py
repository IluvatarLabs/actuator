"""Built-in ``sci-chem`` RL environment: RDKit molecular design and reaction stoichiometry.

Verifies small-molecule SMILES canonicalization/identification, molecular formula and exact
mass constraints, RDKit physicochemical descriptor bounds (``MW``, ``LogP``, ``TPSA``, ``HBD``,
``HBA``, ``QED``, ``rotatable_bonds``, ``aromatic_rings``), SMARTS substructure inclusion and
exclusion, and exact atom-count + net-charge stoichiometric balancing for reaction SMILES
(``A.B>>C.D``).

RDKit is imported lazily from the optional ``[science]`` extra; when absent, ``env:sci-chem``
refuses loudly with ``ActuatorRefusal(..., code="addon_missing", facts={"addon": "science"})``
rather than silently returning 0.
"""

from __future__ import annotations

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
    """Lazily import RDKit modules or fail loudly with ``addon_missing``."""
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import QED, Descriptors, rdMolDescriptors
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
        from rdkit.Chem import inchi as rd_inchi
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
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[cursor:idx].strip()
    return None


def _clean_chem_token(raw: str) -> str:
    text = raw.strip()
    if text.startswith("`") and text.endswith("`") and len(text) >= 2:
        text = text[1:-1].strip()
    if text.startswith('"') and text.endswith('"') and len(text) >= 2:
        text = text[1:-1].strip()
    if text.startswith("'") and text.endswith("'") and len(text) >= 2:
        text = text[1:-1].strip()
    # Strip LaTeX \text{...} wrapper if present.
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
        token = _clean_chem_token(boxed)
        return token or None
    fenced = extract_fenced_block(cleaned, languages=("smiles", "smi", "rxn", "chem", "text", ""))
    if fenced is not None:
        lines = [ln.strip() for ln in fenced.splitlines() if ln.strip()]
        if lines:
            return _clean_chem_token(lines[-1])
    labelled = _LABELLED_LINE_RE.findall(cleaned)
    if labelled:
        candidate = _clean_chem_token(labelled[-1].split()[0] if not reaction else labelled[-1])
        if reaction and ">>" not in candidate:
            # Take the token containing ">>" if present on that line.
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
    last_line = lines[-1]
    tokens = [_clean_chem_token(tok) for tok in last_line.split()]
    for tok in reversed(tokens):
        if tok and _SMILES_TOKEN_RE.match(tok):
            return tok
    return _clean_chem_token(last_line) or None


def _parse_valid_mol(Chem: Any, smiles: str) -> Any | None:
    if not smiles or len(smiles) > MAX_SMILES_CHARS:
        return None
    if any(ch.isspace() for ch in smiles):
        return None
    try:
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is None:
            return None
        Chem.SanitizeMol(mol)
    except Exception:  # noqa: BLE001 - RDKit C++ bindings raise ValueError / KekulizeException / AtomValenceException
        return None
    if mol.GetNumAtoms() == 0:
        return None
    return mol


def _inchikey_of(rd_inchi: Any, mol: Any) -> str | None:
    if rd_inchi is None:
        return None
    try:
        return str(rd_inchi.MolToInchiKey(mol))
    except Exception:  # noqa: BLE001 - RDKit InChI conversion can raise C++ runtime errors
        return None


def _compute_descriptors(
    mol: Any,
    Descriptors: Any,
    QED: Any,
    rdMolDescriptors: Any,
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
        if lo is not None and value < float(lo):
            return False
        return not (hi is not None and value > float(hi))
    if isinstance(spec, Mapping):
        if spec.get("min") is not None and value < float(spec["min"]):
            return False
        return not (spec.get("max") is not None and value > float(spec["max"]))
    if isinstance(spec, (int, float)) and not isinstance(spec, bool):
        return math.isclose(value, float(spec), rel_tol=1e-3, abs_tol=1e-3)
    return False


def _grade_canonical_smiles(
    candidate: str,
    fields: Mapping[str, Any],
    rdkit_mods: tuple[Any, Any, Any, Any, Any],
) -> SciChemOutcome:
    Chem, _Descriptors, _QED, rdMolDescriptors, rd_inchi = rdkit_mods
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
        cand_ik = _inchikey_of(rd_inchi, mol)
        targ_ik = _inchikey_of(rd_inchi, target_mol)
        if cand_ik and targ_ik:
            exact = cand_ik == targ_ik if isomeric else cand_ik.split("-")[0] == targ_ik.split("-")[0]

    cand_formula = str(rdMolDescriptors.CalcMolFormula(mol))
    targ_formula = str(rdMolDescriptors.CalcMolFormula(target_mol))
    if exact:
        return SciChemOutcome(
            True,
            1.0,
            "canonical_smiles",
            candidate,
            canonical_smiles=cand_canon,
            details={"formula": cand_formula, "exact_match": True},
        )
    if cand_formula == targ_formula:
        return SciChemOutcome(
            True,
            0.4,
            "canonical_smiles",
            candidate,
            canonical_smiles=cand_canon,
            details={"formula": cand_formula, "exact_match": False, "formula_match": True},
            reason="same molecular formula, different connectivity/isomer",
        )
    return SciChemOutcome(
        True,
        0.1,
        "canonical_smiles",
        candidate,
        canonical_smiles=cand_canon,
        details={"formula": cand_formula, "exact_match": False, "formula_match": False},
        reason="valid molecule, wrong structure",
    )


def _grade_property_design(
    candidate: str,
    fields: Mapping[str, Any],
    rdkit_mods: tuple[Any, Any, Any, Any, Any],
) -> SciChemOutcome:
    Chem, Descriptors, QED, rdMolDescriptors, _rd_inchi = rdkit_mods
    allow_fragments = bool(fields.get("allow_fragments", False))
    if not allow_fragments and "." in candidate:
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

    raw_constraints = fields.get("constraints") or fields.get("properties") or {}
    constraints = dict(raw_constraints) if isinstance(raw_constraints, Mapping) else {}
    for prop in ("mw", "logp", "tpsa", "hbd", "hba", "qed", "rotatable_bonds", "aromatic_rings", "rings"):
        spec = constraints.get(prop) if prop in constraints else fields.get(prop)
        if spec is not None:
            checks[prop] = _check_bounds(float(desc[prop]), spec)

    expected_formula = constraints.get("formula") or fields.get("formula")
    if expected_formula:
        checks["formula"] = desc["formula"] == str(expected_formula).strip()

    expected_mass = constraints.get("exact_mass") if "exact_mass" in constraints else fields.get("exact_mass")
    if expected_mass is not None:
        mass_tol = float(constraints.get("mass_tol", fields.get("mass_tol", 0.05)))
        checks["exact_mass"] = abs(float(desc["exact_mass"]) - float(expected_mass)) <= mass_tol

    req_smarts = fields.get("required_smarts") or constraints.get("required_smarts") or ()
    if isinstance(req_smarts, str):
        req_smarts = (req_smarts,)
    for idx, smarts in enumerate(req_smarts):
        patt = Chem.MolFromSmarts(str(smarts))
        if patt is None:
            raise ActuatorRefusal(f"env:sci-chem: invalid required SMARTS pattern {smarts!r}.")
        checks[f"required_smarts_{idx}"] = bool(mol.HasSubstructMatch(patt))

    forb_smarts = fields.get("forbidden_smarts") or constraints.get("forbidden_smarts") or ()
    if isinstance(forb_smarts, str):
        forb_smarts = (forb_smarts,)
    for idx, smarts in enumerate(forb_smarts):
        patt = Chem.MolFromSmarts(str(smarts))
        if patt is None:
            raise ActuatorRefusal(f"env:sci-chem: invalid forbidden SMARTS pattern {smarts!r}.")
        checks[f"forbidden_smarts_{idx}"] = not bool(mol.HasSubstructMatch(patt))

    if not checks:
        return SciChemOutcome(
            True, 1.0, "property_design", candidate, canonical_smiles=canon, details={"descriptors": desc}
        )
    passed = sum(1 for ok in checks.values() if ok)
    reward = 0.2 + 0.8 * (passed / len(checks))
    return SciChemOutcome(
        True,
        round(reward, 6),
        "property_design",
        candidate,
        canonical_smiles=canon,
        details={"descriptors": desc, "checks": checks},
        reason="" if passed == len(checks) else f"passed {passed}/{len(checks)} constraints",
    )


def _side_atoms_and_charge(
    Chem: Any,
    species_list: Sequence[str],
) -> tuple[Counter[str], int, list[str]] | None:
    atoms: Counter[str] = Counter()
    total_charge = 0
    canonical_species: list[str] = []
    for raw in species_list:
        smi = raw.strip()
        if not smi:
            return None
        mol = _parse_valid_mol(Chem, smi)
        if mol is None:
            return None
        canonical_species.append(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False))
        total_charge += int(Chem.GetFormalCharge(mol))
        mol_h = Chem.AddHs(mol)
        for atom in mol_h.GetAtoms():
            atoms[atom.GetSymbol()] += 1
    return atoms, total_charge, canonical_species


def _grade_reaction_balance(
    candidate: str,
    fields: Mapping[str, Any],
    rdkit_mods: tuple[Any, Any, Any, Any, Any],
) -> SciChemOutcome:
    Chem, _Descriptors, _QED, _rdMolDescriptors, _rd_inchi = rdkit_mods
    if not candidate or len(candidate) > MAX_SMILES_CHARS:
        return SciChemOutcome(False, 0.0, "reaction_balance", candidate, reason="empty or oversized reaction")

    # Accept A.B>>C.D or A.B>>C.D with empty agent section (A.B>>C.D splits into 2 on '>>').
    if ">>" in candidate:
        parts = candidate.split(">>")
        if len(parts) != 2:
            return SciChemOutcome(False, 0.0, "reaction_balance", candidate, reason="malformed reaction arrow")
        left_raw, right_raw = parts[0].strip(), parts[1].strip()
    else:
        return SciChemOutcome(False, 0.0, "reaction_balance", candidate, reason="missing '>>' reaction separator")

    if not left_raw or not right_raw:
        return SciChemOutcome(False, 0.0, "reaction_balance", candidate, reason="empty reactants or products")

    left_parsed = _side_atoms_and_charge(Chem, left_raw.split("."))
    right_parsed = _side_atoms_and_charge(Chem, right_raw.split("."))
    if left_parsed is None or right_parsed is None:
        return SciChemOutcome(
            False, 0.0, "reaction_balance", candidate, reason="invalid reactant or product SMILES"
        )

    left_atoms, left_charge, left_species = left_parsed
    right_atoms, right_charge, right_species = right_parsed
    canon_rxn = ".".join(left_species) + ">>" + ".".join(right_species)

    # Anti-gaming check: ensure the reaction uses the prompt's target reactant and product species.
    exp_react = fields.get("expected_reactants")
    exp_prod = fields.get("expected_products")
    species_ok = True
    if exp_react is not None:
        req_r = {
            Chem.MolToSmiles(_parse_valid_mol(Chem, str(s)), canonical=True, isomericSmiles=False)
            for s in exp_react
            if _parse_valid_mol(Chem, str(s)) is not None
        }
        if set(left_species) != req_r:
            species_ok = False
    if exp_prod is not None:
        req_p = {
            Chem.MolToSmiles(_parse_valid_mol(Chem, str(s)), canonical=True, isomericSmiles=False)
            for s in exp_prod
            if _parse_valid_mol(Chem, str(s)) is not None
        }
        if set(right_species) != req_p:
            species_ok = False

    all_elements = sorted(set(left_atoms) | set(right_atoms))
    balanced_elements = sum(1 for elem in all_elements if left_atoms[elem] == right_atoms[elem])
    atom_balanced = balanced_elements == len(all_elements) and bool(all_elements)
    charge_balanced = left_charge == right_charge

    details = {
        "left_atoms": dict(left_atoms),
        "right_atoms": dict(right_atoms),
        "left_charge": left_charge,
        "right_charge": right_charge,
        "species_match": species_ok,
        "atom_balanced": atom_balanced,
        "charge_balanced": charge_balanced,
    }

    if not species_ok:
        return SciChemOutcome(
            True,
            0.1,
            "reaction_balance",
            candidate,
            canonical_smiles=canon_rxn,
            details=details,
            reason="valid reaction SMILES, but species do not match the requested reaction",
        )
    if atom_balanced and charge_balanced:
        return SciChemOutcome(
            True,
            1.0,
            "reaction_balance",
            candidate,
            canonical_smiles=canon_rxn,
            details=details,
        )
    elem_frac = balanced_elements / len(all_elements) if all_elements else 0.0
    reward = 0.2 + 0.55 * elem_frac + (0.15 if charge_balanced else 0.0)
    return SciChemOutcome(
        True,
        round(min(0.9, reward), 6),
        "reaction_balance",
        candidate,
        canonical_smiles=canon_rxn,
        details=details,
        reason="stoichiometry or net charge is unbalanced",
    )


def _extract_chem_fields(target: EnvironmentTask | Mapping[str, Any] | None) -> dict[str, Any]:
    if isinstance(target, EnvironmentTask):
        meta = dict(target.metadata)
        answer = target.answer if target.answer is not None else meta.get("answer")
        return {**meta, "answer": answer}
    if isinstance(target, Mapping):
        raw_meta = target.get("metadata")
        meta = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
        return {**meta, **dict(target)}
    return {}


def grade_sci_chem(
    completion: str,
    task: EnvironmentTask | Mapping[str, Any],
) -> SciChemOutcome:
    """Deterministically grade a chemistry SMILES, property-design, or reaction-balance completion."""
    rdkit_mods = _require_rdkit()
    fields = _extract_chem_fields(task)
    kind = str(fields.get("task_kind") or fields.get("kind") or "").strip().lower()
    if not kind:
        if fields.get("expected_reactants") or fields.get("expected_products") or ">>" in str(fields.get("answer") or ""):
            kind = "reaction_balance"
        elif any(
            k in fields
            for k in (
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
        ):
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
        f"env:sci-chem: unknown task_kind {kind!r}; expected 'canonical_smiles', "
        "'property_design', or 'reaction_balance'."
    )


_SYSTEM_PROMPT = (
    "Answer the chemistry problem using valid SMILES (or reaction SMILES in A.B>>C.D form for "
    "reactions). Put your final SMILES string inside \\boxed{...}."
)

# 32 curated verified starter tasks:
# - 12 SMILES identification / canonicalization tasks
# - 10 property-constrained & substructure-constrained molecular design tasks
# - 10 stoichiometric reaction balancing tasks (atom + net-charge balance, species-checked)
_STARTER_TASKS: tuple[dict[str, Any], ...] = (
    # --- Canonical SMILES identification (12) ---
    {
        "id": "scichem_smi_01",
        "task_kind": "canonical_smiles",
        "prompt": "Provide a valid SMILES string for ethanol (ethyl alcohol). Put only the SMILES in \\boxed{...}.",
        "answer": "CCO",
    },
    {
        "id": "scichem_smi_02",
        "task_kind": "canonical_smiles",
        "prompt": "Provide a valid SMILES string for acetic acid (ethanoic acid). Put only the SMILES in \\boxed{...}.",
        "answer": "CC(=O)O",
    },
    {
        "id": "scichem_smi_03",
        "task_kind": "canonical_smiles",
        "prompt": "Provide a valid SMILES string for benzene. Put only the SMILES in \\boxed{...}.",
        "answer": "c1ccccc1",
    },
    {
        "id": "scichem_smi_04",
        "task_kind": "canonical_smiles",
        "prompt": "Provide a valid SMILES string for aspirin (acetylsalicylic acid). Put only the SMILES in \\boxed{...}.",
        "answer": "CC(=O)Oc1ccccc1C(=O)O",
    },
    {
        "id": "scichem_smi_05",
        "task_kind": "canonical_smiles",
        "prompt": "Provide a valid SMILES string for acetaminophen (paracetamol, N-(4-hydroxyphenyl)acetamide). Put only the SMILES in \\boxed{...}.",
        "answer": "CC(=O)Nc1ccc(O)cc1",
    },
    {
        "id": "scichem_smi_06",
        "task_kind": "canonical_smiles",
        "prompt": "Provide a valid SMILES string for caffeine. Put only the SMILES in \\boxed{...}.",
        "answer": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    },
    {
        "id": "scichem_smi_07",
        "task_kind": "canonical_smiles",
        "prompt": "Provide a valid SMILES string for ibuprofen (2-(4-isobutylphenyl)propanoic acid, ignoring stereochemistry). Put only the SMILES in \\boxed{...}.",
        "answer": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    },
    {
        "id": "scichem_smi_08",
        "task_kind": "canonical_smiles",
        "prompt": "Provide a valid SMILES string for salicylic acid (2-hydroxybenzoic acid). Put only the SMILES in \\boxed{...}.",
        "answer": "O=C(O)c1ccccc1O",
    },
    {
        "id": "scichem_smi_09",
        "task_kind": "canonical_smiles",
        "prompt": "Provide a valid SMILES string for urea (carbamide). Put only the SMILES in \\boxed{...}.",
        "answer": "NC(=O)N",
    },
    {
        "id": "scichem_smi_10",
        "task_kind": "canonical_smiles",
        "prompt": "Provide a valid SMILES string for acetone (propan-2-one). Put only the SMILES in \\boxed{...}.",
        "answer": "CC(=O)C",
    },
    {
        "id": "scichem_smi_11",
        "task_kind": "canonical_smiles",
        "prompt": "Provide a valid SMILES string for the amino acid glycine. Put only the SMILES in \\boxed{...}.",
        "answer": "NCC(=O)O",
    },
    {
        "id": "scichem_smi_12",
        "task_kind": "canonical_smiles",
        "prompt": "Provide a valid SMILES string for phenol (hydroxybenzene). Put only the SMILES in \\boxed{...}.",
        "answer": "Oc1ccccc1",
    },
    # --- Property- & substructure-constrained molecular design (10) ---
    {
        "id": "scichem_prop_01",
        "task_kind": "property_design",
        "prompt": (
            "Design a single valid organic alcohol molecule (containing a hydroxyl group) with no "
            "nitrogen or sulfur atoms, molecular weight between 30 and 100 Da, and 1 to 2 H-bond "
            "donors. Put its SMILES in \\boxed{...}."
        ),
        "answer": "CCO",
        "constraints": {"mw": [30.0, 100.0], "hbd": [1, 2]},
        "required_smarts": ("[OX2H]",),
        "forbidden_smarts": ("[#7]", "[#16]"),
    },
    {
        "id": "scichem_prop_02",
        "task_kind": "property_design",
        "prompt": (
            "Design a single valid aromatic carboxylic acid containing a benzene ring and a "
            "carboxylic acid group, with molecular weight between 110 and 200 Da and TPSA between "
            "30 and 80 square angstroms. Put its SMILES in \\boxed{...}."
        ),
        "answer": "O=C(O)c1ccccc1",
        "constraints": {"mw": [110.0, 200.0], "tpsa": [30.0, 80.0]},
        "required_smarts": ("c1ccccc1", "C(=O)[OX2H]"),
    },
    {
        "id": "scichem_prop_03",
        "task_kind": "property_design",
        "prompt": (
            "Design a drug-like aromatic amide containing a benzene ring and an amide group, with "
            "no nitro groups, MW in [120, 350], LogP in [-1.0, 4.0], HBD <= 3, HBA in [1, 6], "
            "and QED >= 0.50. Put its SMILES in \\boxed{...}."
        ),
        "answer": "CC(=O)Nc1ccc(O)cc1",
        "constraints": {
            "mw": [120.0, 350.0],
            "logp": [-1.0, 4.0],
            "hbd": [0, 3],
            "hba": [1, 6],
            "qed": [0.5, 1.0],
        },
        "required_smarts": ("c1ccccc1", "C(=O)[#7]"),
        "forbidden_smarts": ("[$([#7](=O)=O),$([#7+](=O)[O-])]",),
    },
    {
        "id": "scichem_prop_04",
        "task_kind": "property_design",
        "prompt": (
            "Provide a valid single-molecule SMILES with exact molecular formula C2H6O that "
            "contains an alcohol hydroxyl group (not an ether). Put its SMILES in \\boxed{...}."
        ),
        "answer": "CCO",
        "constraints": {"formula": "C2H6O"},
        "required_smarts": ("[OX2H]",),
    },
    {
        "id": "scichem_prop_05",
        "task_kind": "property_design",
        "prompt": (
            "Provide a valid single-molecule SMILES with exact molecular formula C6H6 containing "
            "a six-membered aromatic ring. Put its SMILES in \\boxed{...}."
        ),
        "answer": "c1ccccc1",
        "constraints": {"formula": "C6H6", "aromatic_rings": [1, 1]},
        "required_smarts": ("c1ccccc1",),
    },
    {
        "id": "scichem_prop_06",
        "task_kind": "property_design",
        "prompt": (
            "Design a polar, water-compatible small molecule with MW in [60, 200], LogP <= 0.5, "
            "TPSA between 40 and 140, and 1 to 4 H-bond donors. Put its SMILES in \\boxed{...}."
        ),
        "answer": "NCC(=O)O",
        "constraints": {
            "mw": [60.0, 200.0],
            "logp": [-4.0, 0.5],
            "tpsa": [40.0, 140.0],
            "hbd": [1, 4],
        },
    },
    {
        "id": "scichem_prop_07",
        "task_kind": "property_design",
        "prompt": (
            "Design a halogen-free organic ester (containing C(=O)O-C) with MW in [70, 200] and "
            "2 to 4 H-bond acceptors. Put its SMILES in \\boxed{...}."
        ),
        "answer": "CCOC(=O)C",
        "constraints": {"mw": [70.0, 200.0], "hba": [2, 4]},
        "required_smarts": ("C(=O)O[#6]",),
        "forbidden_smarts": ("[F,Cl,Br,I]",),
    },
    {
        "id": "scichem_prop_08",
        "task_kind": "property_design",
        "prompt": (
            "Design a valid primary amine (non-amide) containing no nitro or carbonyl groups, "
            "with MW in [40, 180] and 1 to 2 H-bond donors. Put its SMILES in \\boxed{...}."
        ),
        "answer": "Nc1ccccc1",
        "constraints": {"mw": [40.0, 180.0], "hbd": [1, 2]},
        "required_smarts": ("[#7;v3;!$([#7]([!#1])[!#1]);!$([#7]=*);!$([#7]#*);!$([#7]C=O);$([#7][!#1])]",),
        "forbidden_smarts": ("[$([#7](=O)=O),$([#7+](=O)[O-])]", "C=O"),
    },
    {
        "id": "scichem_prop_09",
        "task_kind": "property_design",
        "prompt": (
            "Design a halogen-free, nitro-free phenol derivative (benzene ring bearing -OH) with "
            "MW in [90, 220], LogP in [0.0, 3.5], TPSA in [20, 80], and QED >= 0.45. Put its "
            "SMILES in \\boxed{...}."
        ),
        "answer": "O=C(O)c1ccccc1O",
        "constraints": {
            "mw": [90.0, 220.0],
            "logp": [0.0, 3.5],
            "tpsa": [20.0, 80.0],
            "qed": [0.45, 1.0],
        },
        "required_smarts": ("c1ccccc1[OX2H]",),
        "forbidden_smarts": ("[$([#7](=O)=O),$([#7+](=O)[O-])]", "[F,Cl,Br,I]"),
    },
    {
        "id": "scichem_prop_10",
        "task_kind": "property_design",
        "prompt": (
            "Design a valid aliphatic ketone with exact monoisotopic mass 58.042 Da (tolerance "
            "0.05 Da). Put its SMILES in \\boxed{...}."
        ),
        "answer": "CC(=O)C",
        "constraints": {"exact_mass": 58.0419, "mass_tol": 0.05},
        "required_smarts": ("[#6]C(=O)[#6]",),
    },
    # --- Reaction stoichiometry balancing in reaction SMILES A.B>>C.D (10) ---
    {
        "id": "scichem_rxn_01",
        "task_kind": "reaction_balance",
        "prompt": (
            "Write the balanced reaction SMILES (repeating species with '.' for stoichiometry) "
            "for complete combustion of methane (C) with molecular oxygen (O=O) to carbon dioxide "
            "(O=C=O) and water (O). Put the reaction SMILES in \\boxed{...}."
        ),
        "answer": "C.O=O.O=O>>O=C=O.O.O",
        "expected_reactants": ("C", "O=O"),
        "expected_products": ("O=C=O", "O"),
    },
    {
        "id": "scichem_rxn_02",
        "task_kind": "reaction_balance",
        "prompt": (
            "Write the balanced reaction SMILES for water synthesis from molecular hydrogen "
            "([H][H]) and molecular oxygen (O=O) forming water (O). Put the reaction SMILES in "
            "\\boxed{...}."
        ),
        "answer": "[H][H].[H][H].O=O>>O.O",
        "expected_reactants": ("[H][H]", "O=O"),
        "expected_products": ("O",),
    },
    {
        "id": "scichem_rxn_03",
        "task_kind": "reaction_balance",
        "prompt": (
            "Write the balanced reaction SMILES for ammonia synthesis from molecular nitrogen "
            "(N#N) and molecular hydrogen ([H][H]) forming ammonia (N). Put the reaction SMILES "
            "in \\boxed{...}."
        ),
        "answer": "N#N.[H][H].[H][H].[H][H]>>N.N",
        "expected_reactants": ("N#N", "[H][H]"),
        "expected_products": ("N",),
    },
    {
        "id": "scichem_rxn_04",
        "task_kind": "reaction_balance",
        "prompt": (
            "Write the balanced reaction SMILES for catalytic hydrogenation of ethene (C=C) with "
            "molecular hydrogen ([H][H]) to yield ethane (CC). Put the reaction SMILES in "
            "\\boxed{...}."
        ),
        "answer": "C=C.[H][H]>>CC",
        "expected_reactants": ("C=C", "[H][H]"),
        "expected_products": ("CC",),
    },
    {
        "id": "scichem_rxn_05",
        "task_kind": "reaction_balance",
        "prompt": (
            "Write the balanced reaction SMILES for acid-catalyzed dehydration of ethanol (CCO) "
            "into ethene (C=C) and water (O). Put the reaction SMILES in \\boxed{...}."
        ),
        "answer": "CCO>>C=C.O",
        "expected_reactants": ("CCO",),
        "expected_products": ("C=C", "O"),
    },
    {
        "id": "scichem_rxn_06",
        "task_kind": "reaction_balance",
        "prompt": (
            "Write the balanced reaction SMILES for Fischer esterification of acetic acid "
            "(CC(=O)O) with ethanol (CCO) forming ethyl acetate (CC(=O)OCC) and water (O). "
            "Put the reaction SMILES in \\boxed{...}."
        ),
        "answer": "CC(=O)O.CCO>>CC(=O)OCC.O",
        "expected_reactants": ("CC(=O)O", "CCO"),
        "expected_products": ("CC(=O)OCC", "O"),
    },
    {
        "id": "scichem_rxn_07",
        "task_kind": "reaction_balance",
        "prompt": (
            "Write the balanced reaction SMILES for hydration of carbon dioxide (O=C=O) with "
            "water (O) to form carbonic acid (O=C(O)O). Put the reaction SMILES in \\boxed{...}."
        ),
        "answer": "O=C=O.O>>O=C(O)O",
        "expected_reactants": ("O=C=O", "O"),
        "expected_products": ("O=C(O)O",),
    },
    {
        "id": "scichem_rxn_08",
        "task_kind": "reaction_balance",
        "prompt": (
            "Write the balanced reaction SMILES for methanol (CO) synthesis from carbon monoxide "
            "([C-]#[O+]) and molecular hydrogen ([H][H]). Put the reaction SMILES in \\boxed{...}."
        ),
        "answer": "[C-]#[O+].[H][H].[H][H]>>CO",
        "expected_reactants": ("[C-]#[O+]", "[H][H]"),
        "expected_products": ("CO",),
    },
    {
        "id": "scichem_rxn_09",
        "task_kind": "reaction_balance",
        "prompt": (
            "Write the balanced reaction SMILES for complete combustion of ethanol (CCO) with "
            "molecular oxygen (O=O) to yield carbon dioxide (O=C=O) and water (O). Put the "
            "reaction SMILES in \\boxed{...}."
        ),
        "answer": "CCO.O=O.O=O.O=O>>O=C=O.O=C=O.O.O.O",
        "expected_reactants": ("CCO", "O=O"),
        "expected_products": ("O=C=O", "O"),
    },
    {
        "id": "scichem_rxn_10",
        "task_kind": "reaction_balance",
        "prompt": (
            "Write the balanced acid-base proton transfer reaction SMILES between acetic acid "
            "(CC(=O)O) and pyridine (n1ccccc1) forming acetate (CC(=O)[O-]) and pyridinium "
            "(c1cc[nH+]cc1), preserving both atoms and net charge. Put the reaction SMILES in "
            "\\boxed{...}."
        ),
        "answer": "CC(=O)O.n1ccccc1>>CC(=O)[O-].c1cc[nH+]cc1",
        "expected_reactants": ("CC(=O)O", "n1ccccc1"),
        "expected_products": ("CC(=O)[O-]", "c1cc[nH+]cc1"),
    },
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
        out: list[EnvironmentTask] = []
        for entry in _STARTER_TASKS:
            meta = {k: v for k, v in entry.items() if k not in ("id", "prompt", "answer")}
            out.append(
                EnvironmentTask(
                    task_id=str(entry["id"]),
                    prompt=str(entry["prompt"]),
                    answer=str(entry["answer"]),
                    metadata=meta,
                    system_prompt=_SYSTEM_PROMPT,
                )
            )
        return out

    def rows_problem(self, rows: Iterable[Any]) -> str | None:
        """Verify RDKit availability and row schema before spending compute."""
        _require_rdkit()
        for number, row in enumerate(rows, start=1):
            fields = _extract_chem_fields(row)
            kind = str(fields.get("task_kind") or fields.get("kind") or "").strip().lower()
            if kind and kind not in ("canonical_smiles", "property_design", "reaction_balance"):
                return (
                    f"env:sci-chem row {number} has unknown task_kind {kind!r}; expected "
                    "'canonical_smiles', 'property_design', or 'reaction_balance'"
                )
            has_target = bool(
                fields.get("answer")
                or fields.get("target_smiles")
                or fields.get("constraints")
                or fields.get("properties")
                or fields.get("expected_reactants")
                or fields.get("expected_products")
            )
            if not has_target:
                return (
                    f"env:sci-chem row {number} has neither 'answer'/'target_smiles', "
                    "'constraints'/'properties', nor reaction species"
                )
        return None

    def score(
        self,
        state: Any,
        completion: Any,
        task: EnvironmentTask | Mapping[str, Any] | None = None,
    ) -> float:
        text = completion_text(completion)
        target = task if task is not None else (state.get("task") if isinstance(state, Mapping) else None)
        if target is None:
            _require_rdkit()
            return 0.0
        outcome = grade_sci_chem(text, target)
        return max(0.0, min(1.0, float(outcome.reward)))
