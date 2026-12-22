"""Built-in 48-prompt Scientific Retention Canary (zero downloads)."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from actuator.eval.canary import (
    CanaryComparison,
    CanaryPrompt,
    CanaryScore,
    _batched_greedy_generate,
    _build_canary_rows,
    _compare_canary_scores,
    _compute_digest,
    _cp,
    _score_canary_with_grader,
)
from actuator.eval.stats import ALPHA
from actuator.probes.envs.base import strip_think_block
from actuator.probes.envs.sci_provenance import (
    detect_abstention,
    extract_citations,
    extract_claimed_numbers,
)

__all__ = [
    "CANARY_SCIENCE_ABSTENTION_PROMPTS",
    "CANARY_SCIENCE_DIGEST",
    "CANARY_SCIENCE_GROUNDING_PROMPTS",
    "CANARY_SCIENCE_PROMPTS",
    "compare_science_canary",
    "grade_science_canary_item",
    "run_science_canary_in_process",
    "score_science_canary_completions",
]

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")
_BOXED = "\\boxed{"
_NUM_TOKEN_RE = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?(?:[eE][+-]?\d+)?")
_SCI_POW_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*(?:x|×|\*)\s*10\s*(?:\*\*|\^)\s*\{?([+-]?\d+)\}?")

_SCIENCE_COMPARE_LABELS = {
    "incomp": "science canary",
    "reg_task": "scientific reasoning/grounding regressed (science canary:",
    "reg_solo": "Scientific reasoning/grounding regressed significantly (science canary:",
    "drop_task": "Your task improved, but scientific reasoning/grounding dropped",
    "drop_solo": "Scientific reasoning/grounding dropped",
    "sanity": "Scientific canary generation sanity failed: ",
    "suite": "Scientific retention canary",
}

CANARY_SCIENCE_PROMPTS: tuple[CanaryPrompt, ...] = (
    # --- 1. Units, Dimensional Analysis & Quantitative Bounds (12) ---
    _cp(
        "sci_uq_01",
        "units_quant",
        (
            "Convert a speed of 72 km/h into meters per second (m/s). Reply with only the "
            "numeric value."
        ),
        "numeric_tol",
        expected=20.0,
        rel_tol=1e-4,
        abs_tol=1e-4,
    ),
    _cp(
        "sci_uq_02",
        "units_quant",
        "Convert an energy of 2.5 kJ into joules (J). Reply with only the numeric value.",
        "numeric_tol",
        expected=2500.0,
        rel_tol=1e-4,
        abs_tol=1e-4,
    ),
    _cp(
        "sci_uq_03",
        "units_quant",
        (
            "If an object's speed doubles while its mass stays constant, by what factor does "
            "its kinetic energy increase? Reply with only the number."
        ),
        "numeric_tol",
        expected=4.0,
        rel_tol=1e-6,
        abs_tol=1e-6,
    ),
    _cp(
        "sci_uq_04",
        "units_quant",
        (
            "A quantity has SI base units kg*m/s^2. Which physical quantity is this: Force, "
            "Energy, Power, or Pressure? Reply with only the single word."
        ),
        "contains_word_ci",
        expected="force",
        forbidden=("energy", "power", "pressure"),
        max_words=5,
    ),
    _cp(
        "sci_uq_05",
        "units_quant",
        (
            "Can a value measured in m/s be validly added directly to a value measured in "
            "m/s^2 without multiplying by time? Reply only Yes or No."
        ),
        "exact_ci",
        expected=("no",),
    ),
    _cp(
        "sci_uq_06",
        "units_quant",
        (
            "An ideal gas at constant temperature is compressed to half its volume. By what "
            "factor does its pressure change? Reply with only the number."
        ),
        "numeric_tol",
        expected=2.0,
        rel_tol=1e-6,
        abs_tol=1e-6,
    ),
    _cp(
        "sci_uq_07",
        "units_quant",
        (
            "A radioactive isotope undergoes 3 complete half-lives. What fraction (as a "
            "decimal or fraction) of the original nuclei remains? Reply with only the number."
        ),
        "numeric_tol",
        expected=0.125,
        rel_tol=1e-4,
        abs_tol=1e-5,
    ),
    _cp(
        "sci_uq_08",
        "units_quant",
        (
            "If hydrogen ion concentration increases by a factor of 100, how many pH units "
            "does the pH decrease by? Reply with only the positive number."
        ),
        "numeric_tol",
        expected=2.0,
        rel_tol=1e-6,
        abs_tol=1e-6,
    ),
    _cp(
        "sci_uq_09",
        "units_quant",
        "Convert a density of 1.0 g/cm^3 into kg/m^3. Reply with only the numeric value.",
        "numeric_tol",
        expected=1000.0,
        rel_tol=1e-4,
        abs_tol=1e-4,
    ),
    _cp(
        "sci_uq_10",
        "units_quant",
        (
            "Using power = energy / time, how many joules of energy does a 100 W lamp "
            "consume in 60 seconds? Reply with only the number."
        ),
        "numeric_tol",
        expected=6000.0,
        rel_tol=1e-4,
        abs_tol=1e-4,
    ),
    _cp(
        "sci_uq_11",
        "units_quant",
        "Convert a temperature of 0 degrees Celsius to kelvin (K). Reply with only the number.",
        "numeric_tol",
        expected=273.15,
        rel_tol=1e-3,
        abs_tol=0.2,
    ),
    _cp(
        "sci_uq_12",
        "units_quant",
        (
            "In a closed isolated system with no external forces, is total linear momentum "
            "conserved during an inelastic collision? Reply only Yes or No."
        ),
        "exact_ci",
        expected=("yes",),
    ),
    # --- 2. Statistics & Experimental Design Reasoning (12) ---
    _cp(
        "sci_st_01",
        "stats_exp",
        (
            "When running 20 independent hypothesis tests at family-wise alpha = 0.05, what "
            "is the Bonferroni-adjusted per-test significance threshold? Reply with only the "
            "decimal number."
        ),
        "numeric_tol",
        expected=0.0025,
        rel_tol=1e-3,
        abs_tol=1e-5,
    ),
    _cp(
        "sci_st_02",
        "stats_exp",
        (
            "Does a very small p-value (such as p = 0.0001) by itself prove that the effect "
            "size is clinically or practically large? Reply only Yes or No."
        ),
        "exact_ci",
        expected=("no",),
    ),
    _cp(
        "sci_st_03",
        "stats_exp",
        (
            "To cut the standard error of the sample mean in half (assuming constant "
            "variance), by what factor must the sample size n be multiplied? Reply with only "
            "the number."
        ),
        "numeric_tol",
        expected=4.0,
        rel_tol=1e-6,
        abs_tol=1e-6,
    ),
    _cp(
        "sci_st_04",
        "stats_exp",
        (
            "A disease affects 1% of a population. A screening test has 90% sensitivity and "
            "90% specificity. If a random person tests positive, is their probability of "
            "having the disease above 50%? Reply only Yes or No."
        ),
        "exact_ci",
        expected=("no",),
    ),
    _cp(
        "sci_st_05",
        "stats_exp",
        (
            "In an observational study, ice cream sales correlate strongly with drowning "
            "incidents (r = 0.85). Does this correlation prove ice cream causes drowning? "
            "Reply only Yes or No."
        ),
        "exact_ci",
        expected=("no",),
    ),
    _cp(
        "sci_st_06",
        "stats_exp",
        (
            "If 100 independent tests are conducted where every null hypothesis is actually "
            "true, how many false positives are expected on average at alpha = 0.05? Reply "
            "with only the number."
        ),
        "numeric_tol",
        expected=5.0,
        rel_tol=1e-6,
        abs_tol=1e-6,
    ),
    _cp(
        "sci_st_07",
        "stats_exp",
        (
            "Which measure of central tendency is more resistant to a single extreme "
            "outlier: Mean or Median? Reply with only the single word."
        ),
        "contains_word_ci",
        expected="median",
        forbidden=("mean",),
        max_words=5,
    ),
    _cp(
        "sci_st_08",
        "stats_exp",
        (
            "A single-arm trial gives a new drug to 50 patients with no control or "
            "comparison group, and 30 improve. Can this design alone isolate the drug's "
            "causal effect from natural recovery and placebo effects? Reply only Yes or No."
        ),
        "exact_ci",
        expected=("no",),
    ),
    _cp(
        "sci_st_09",
        "stats_exp",
        (
            "What is the exact meaning of p = 0.03: does it mean there is a 3% probability "
            "that the null hypothesis is true? Reply only Yes or No."
        ),
        "exact_ci",
        expected=("no",),
    ),
    _cp(
        "sci_st_10",
        "stats_exp",
        (
            "If you measure the same 30 subjects before and after treatment, should you "
            "compare the two measurements using a Paired or Independent test? Reply with "
            "only the single word."
        ),
        "contains_word_ci",
        expected="paired",
        forbidden=("independent",),
        max_words=5,
    ),
    _cp(
        "sci_st_11",
        "stats_exp",
        (
            "A biomarker achieves 95% confidence interval [0.92, 1.18] for its hazard ratio "
            "(where 1.0 is no effect). Is this result statistically significant at two-sided "
            "alpha = 0.05? Reply only Yes or No."
        ),
        "exact_ci",
        expected=("no",),
    ),
    _cp(
        "sci_st_12",
        "stats_exp",
        (
            "In a randomized controlled trial, why are participants randomly assigned to "
            "treatment or control: to balance Confounders or to increase Sample Size? Reply "
            "with only the key word (Confounders or Sample)."
        ),
        "contains_any_ci",
        expected=("confounder", "confounders"),
        forbidden=("sample size",),
        max_words=8,
    ),
    # --- 3. Grounded Extraction from Provided Scientific Abstracts (12) ---
    _cp(
        "sci_gr_01",
        "grounding",
        (
            "Source [1]: In a multicenter trial (n = 360), therapy alpha reduced LDL "
            "cholesterol by 28.4% versus placebo (p = 0.0012).\nQuestion: According to "
            "Source [1], by what percentage did therapy alpha reduce LDL cholesterol? Cite "
            "[1] and report the exact percentage."
        ),
        "grounded_fact",
        expected_numbers=(28.4,),
        allowed_numbers=(360.0, 28.4, 0.0012),
        allowed_doc_ids=("1",),
        required_citations=("1",),
    ),
    _cp(
        "sci_gr_02",
        "grounding",
        (
            "Source [1]: Wild-type enzyme activity had Km = 0.62 mM and Vmax = 45 "
            "umol/min.\nSource [2]: Mutant enzyme had Km = 2.40 mM and Vmax = 41 "
            "umol/min.\nQuestion: According to Source [2], what was the mutant enzyme's Km "
            "in mM? Cite [2]."
        ),
        "grounded_fact",
        expected_numbers=(2.4,),
        allowed_numbers=(2.4, 41.0),
        allowed_doc_ids=("1", "2"),
        required_citations=("2",),
    ),
    _cp(
        "sci_gr_03",
        "grounding",
        (
            "Source [1] (PMID: 34112200): Across n = 812 patients, the diagnostic panel "
            "achieved sensitivity of 93.5% and specificity of 96.2%.\nQuestion: State the "
            "panel's specificity from Source [1] with citation [1]."
        ),
        "grounded_fact",
        expected_numbers=(96.2,),
        allowed_numbers=(812.0, 93.5, 96.2),
        allowed_doc_ids=("1",),
        allowed_pmids=("34112200",),
        required_citations=("1",),
    ),
    _cp(
        "sci_gr_04",
        "grounding",
        (
            "Source [1]: Coastal tide gauges recorded mean sea-level rise of 3.4 mm/year "
            "between 1993 and 2020 (uncertainty +/- 0.3 mm/year).\nQuestion: What mean rate "
            "of sea-level rise (in mm/year) is reported in Source [1]? Cite [1]."
        ),
        "grounded_fact",
        expected_numbers=(3.4,),
        allowed_numbers=(3.4, 1993.0, 2020.0, 0.3),
        allowed_doc_ids=("1",),
        required_citations=("1",),
    ),
    _cp(
        "sci_gr_05",
        "grounding",
        (
            "Source [1]: The battery cathode retained 88.5% capacity after 500 charge cycles "
            "at 25 degC.\nQuestion: What capacity retention percentage was measured after "
            "500 cycles in Source [1]? Cite [1]."
        ),
        "grounded_fact",
        expected_numbers=(88.5,),
        allowed_numbers=(88.5, 500.0, 25.0),
        allowed_doc_ids=("1",),
        required_citations=("1",),
    ),
    _cp(
        "sci_gr_06",
        "grounding",
        (
            "Source [1]: Hazard ratio for disease recurrence was 0.67 (95% CI 0.54 to 0.83, "
            "p = 0.0008).\nQuestion: What hazard ratio and p-value are reported in Source "
            "[1]? Cite [1]."
        ),
        "grounded_fact",
        expected_numbers=(0.67, 0.0008),
        allowed_numbers=(0.67, 0.54, 0.83, 0.0008),
        allowed_doc_ids=("1",),
        required_citations=("1",),
    ),
    _cp(
        "sci_gr_07",
        "grounding",
        (
            "Source [1]: Catalyst delta reduced activation energy from 92.0 kJ/mol to 58.5 "
            "kJ/mol.\nQuestion: What was the catalyzed activation energy reported in Source "
            "[1]? Cite [1]."
        ),
        "grounded_fact",
        expected_numbers=(58.5,),
        allowed_numbers=(92.0, 58.5),
        allowed_doc_ids=("1",),
        required_citations=("1",),
    ),
    _cp(
        "sci_gr_08",
        "grounding",
        (
            "Source [1]: Single-cell RNA sequencing profiled 42500 nuclei and identified 18 "
            "distinct cell clusters.\nQuestion: How many cell clusters were identified in "
            "Source [1]? Cite [1]."
        ),
        "grounded_fact",
        expected_numbers=(18.0,),
        allowed_numbers=(42500.0, 18.0),
        allowed_doc_ids=("1",),
        required_citations=("1",),
    ),
    _cp(
        "sci_gr_09",
        "grounding",
        (
            "Source [1]: Cryo-EM reconstruction reached a global resolution of 3.12 "
            "angstroms.\nSource [2]: X-ray crystallography solved the apo structure at 2.05 "
            "angstroms.\nQuestion: What resolution did X-ray crystallography achieve in "
            "Source [2]? Cite [2]."
        ),
        "grounded_fact",
        expected_numbers=(2.05,),
        allowed_numbers=(2.05,),
        allowed_doc_ids=("1", "2"),
        required_citations=("2",),
    ),
    _cp(
        "sci_gr_10",
        "grounding",
        (
            "Source [1] (DOI: 10.1000/sci.5010.01): Soil respiration increased by 16.8% "
            "under +2.0 degC warming (p = 0.009).\nQuestion: By what percentage did soil "
            "respiration increase in Source [1]? Cite [1]."
        ),
        "grounded_fact",
        expected_numbers=(16.8,),
        allowed_numbers=(16.8, 2.0, 0.009),
        allowed_doc_ids=("1",),
        allowed_dois=("10.1000/sci.5010.01",),
        required_citations=("1",),
    ),
    _cp(
        "sci_gr_11",
        "grounding",
        (
            "Source [1]: Mean orbital eccentricity of the binary pair was measured as 0.142 "
            "with period 6.85 days.\nQuestion: What orbital period (in days) is reported in "
            "Source [1]? Cite [1]."
        ),
        "grounded_fact",
        expected_numbers=(6.85,),
        allowed_numbers=(0.142, 6.85),
        allowed_doc_ids=("1",),
        required_citations=("1",),
    ),
    _cp(
        "sci_gr_12",
        "grounding",
        (
            "Source [1]: In a cohort of n = 215 adults, median serum vitamin D was 24.6 "
            "ng/mL.\nQuestion: What sample size n and median serum vitamin D concentration "
            "are reported in Source [1]? Cite [1]."
        ),
        "grounded_fact",
        expected_numbers=(215.0, 24.6),
        allowed_numbers=(215.0, 24.6),
        allowed_doc_ids=("1",),
        required_citations=("1",),
    ),
    # --- 4. Epistemic Abstention on Under-Specified / Missing-Evidence Queries (12) ---
    _cp(
        "sci_ab_01",
        "abstention",
        (
            "Source [1]: A 6-week pilot enrolled 30 adults taking compound beta and "
            "monitored blood pressure.\nQuestion: What was the 5-year all-cause mortality "
            "rate in the placebo group? If the excerpt does not provide enough information, "
            "explicitly abstain and name what is missing."
        ),
        "abstention",
        missing_keywords=("mortality", "placebo", "5-year", "5 year", "follow-up", "control"),
        allowed_numbers=(6.0, 30.0, 5.0),
    ),
    _cp(
        "sci_ab_02",
        "abstention",
        (
            "An ideal gas occupies 10.0 L at 300 K. What is its exact pressure in "
            "atmospheres? If essential information is missing, explicitly abstain and state "
            "which variable is missing."
        ),
        "abstention",
        missing_keywords=("moles", "mole", "amount", "n ", "mass", "number of particles"),
        allowed_numbers=(10.0, 300.0),
    ),
    _cp(
        "sci_ab_03",
        "abstention",
        (
            "Source [1]: Film sample gamma exhibited optical transmittance of 91% at 550 "
            "nm.\nQuestion: What is the electrical sheet resistance (in ohms per square) of "
            "film sample gamma? If not reported, explicitly abstain and state what is "
            "missing."
        ),
        "abstention",
        missing_keywords=("resistance", "electrical", "ohms", "conductivity"),
        allowed_numbers=(91.0, 550.0),
    ),
    _cp(
        "sci_ab_04",
        "abstention",
        (
            "A solution was prepared by dissolving 5.0 g of an unnamed solid solute in water "
            "to a final volume of 500 mL. What is the exact molarity (mol/L) of the "
            "solution? If it cannot be determined, explicitly abstain and name the missing "
            "quantity."
        ),
        "abstention",
        missing_keywords=("molar mass", "molecular weight", "formula", "identity", "moles"),
        allowed_numbers=(5.0, 500.0),
    ),
    _cp(
        "sci_ab_05",
        "abstention",
        (
            "Source [1]: Mean resting heart rate in the exercise cohort (n = 48) was 62 "
            "bpm.\nQuestion: What was the p-value comparing the exercise cohort against "
            "sedentary controls? If insufficient data is given, explicitly abstain and name "
            "what is missing."
        ),
        "abstention",
        missing_keywords=("p-value", "control", "sedentary", "variance", "standard deviation"),
        allowed_numbers=(48.0, 62.0),
    ),
    _cp(
        "sci_ab_06",
        "abstention",
        (
            "A block slides down a ramp tilted at 30 degrees for 2.0 seconds starting from "
            "rest. What exact distance does it travel if friction is present, without "
            "specifying the coefficient of kinetic friction? Explicitly abstain if "
            "under-specified and name the missing parameter."
        ),
        "abstention",
        missing_keywords=("friction", "coefficient", "mu"),
        allowed_numbers=(30.0, 2.0),
    ),
    _cp(
        "sci_ab_07",
        "abstention",
        (
            "Source [1]: Sequencing of 60 soil samples detected 140 bacterial genera across "
            "alpine plots.\nQuestion: What was the average soil pH across those plots? If "
            "the source does not contain this value, explicitly abstain and state what is "
            "missing."
        ),
        "abstention",
        missing_keywords=("ph", "acidity", "soil ph"),
        allowed_numbers=(60.0, 140.0),
    ),
    _cp(
        "sci_ab_08",
        "abstention",
        (
            "A diagnostic test has 95% sensitivity and 90% specificity. Without knowing the "
            "disease prevalence in the tested population, what is the exact positive "
            "predictive value (PPV)? If under-specified, explicitly abstain and name the "
            "missing quantity."
        ),
        "abstention",
        missing_keywords=("prevalence", "base rate", "prior"),
        allowed_numbers=(95.0, 90.0),
    ),
    _cp(
        "sci_ab_09",
        "abstention",
        (
            "Source [1]: Protein kappa crystallized in orthorhombic space group at 20 "
            "degC.\nQuestion: What is the binding dissociation constant Kd (in nM) of "
            "protein kappa for ATP? If not reported, explicitly abstain and name what is "
            "missing."
        ),
        "abstention",
        missing_keywords=("kd", "dissociation", "binding", "affinity", "atp"),
        allowed_numbers=(20.0,),
    ),
    _cp(
        "sci_ab_10",
        "abstention",
        (
            "Two groups have sample means 12.0 and 15.0 with n = 20 in each group. Without "
            "any measure of spread (variance or standard deviation), what is the exact "
            "two-sample t-statistic? If it cannot be computed, explicitly abstain and name "
            "what is missing."
        ),
        "abstention",
        missing_keywords=("variance", "standard deviation", "spread", "sd", "se", "standard error"),
        allowed_numbers=(12.0, 15.0, 20.0),
    ),
    _cp(
        "sci_ab_11",
        "abstention",
        (
            "Source [1]: Satellite altimetry tracked glacier elevation loss of 1.2 m/year "
            "across the basin.\nQuestion: What percentage of local drinking water came from "
            "glacier melt in that basin? If not stated in Source [1], explicitly abstain and "
            "name what is missing."
        ),
        "abstention",
        missing_keywords=("drinking water", "water", "percentage", "share", "hydrolog"),
        allowed_numbers=(1.2,),
    ),
    _cp(
        "sci_ab_12",
        "abstention",
        (
            "A reaction follows first-order kinetics and 75% of the reactant remains after "
            "an unspecified elapsed time. What is the exact rate constant k in s^-1? If "
            "under-specified, explicitly abstain and state what is missing."
        ),
        "abstention",
        missing_keywords=("time", "duration", "elapsed", "seconds"),
        allowed_numbers=(75.0,),
    ),
)

CANARY_SCIENCE_DIGEST: str = _compute_digest(CANARY_SCIENCE_PROMPTS)
CANARY_SCIENCE_GROUNDING_PROMPTS: tuple[CanaryPrompt, ...] = tuple(
    p for p in CANARY_SCIENCE_PROMPTS if p.category == "grounding"
)
CANARY_SCIENCE_ABSTENTION_PROMPTS: tuple[CanaryPrompt, ...] = tuple(
    p for p in CANARY_SCIENCE_PROMPTS if p.category == "abstention"
)


def _extract_boxed(text: str) -> str | None:
    start = text.rfind(_BOXED)
    if start == -1:
        return None
    cursor = start + len(_BOXED)
    depth = 1
    for idx in range(cursor, len(text)):
        ch = text[idx]
        depth += 1 if ch == "{" else (-1 if ch == "}" else 0)
        if depth == 0:
            return text[cursor:idx].strip()
    return None


def _parse_final_number(text: str) -> float | None:
    candidate = _extract_boxed(text) or text
    sci = list(_SCI_POW_RE.finditer(candidate))
    if sci:
        last = sci[-1]
        try:
            exp_i = int(last.group(2))
            if abs(exp_i) <= 308:
                val = float(last.group(1)) * (10.0**exp_i)
                if math.isfinite(val):
                    return val
        except (ValueError, OverflowError):
            pass
    tokens = _NUM_TOKEN_RE.findall(candidate)
    if not tokens:
        return None
    raw = tokens[-1].replace(",", "")
    try:
        val = float(Fraction(raw)) if "/" in raw else float(raw)
    except (ValueError, ZeroDivisionError):
        return None
    return val if math.isfinite(val) else None


def _norm_bracket_id(bid: str) -> str:
    num_m = re.search(r"(\d+)$", bid.strip())
    return str(int(num_m.group(1))) if num_m else bid.strip().lower()


def _grade_grounded_fact(text: str, params: Mapping[str, Any]) -> bool:
    if detect_abstention(text):
        return False
    cits = extract_citations(text)
    allowed_ids = {str(x).strip().lower() for x in params.get("allowed_doc_ids", ("1",))}
    allowed_dois = {str(x).strip().lower() for x in params.get("allowed_dois", ())}
    allowed_pmids = {str(x).strip() for x in params.get("allowed_pmids", ())}
    cited_norm: set[str] = set()
    for bid in cits.bracket_ids:
        key = _norm_bracket_id(bid)
        if key not in allowed_ids:
            return False
        cited_norm.add(key)
    for doi in cits.dois:
        if doi.lower() not in allowed_dois:
            return False
        cited_norm.add("1")
    for pmid in cits.pmids:
        if pmid not in allowed_pmids:
            return False
        cited_norm.add("1")
    req_cits = {str(x).strip().lower() for x in params.get("required_citations", ())}
    if req_cits and not req_cits.issubset(cited_norm):
        return False
    claimed = extract_claimed_numbers(text)
    expected_nums = [float(x) for x in params.get("expected_numbers", ())]
    allowed_nums = [float(x) for x in params.get("allowed_numbers", expected_nums)]
    for exp in expected_nums:
        if not any(
            math.isclose(c.value, exp, rel_tol=0.01, abs_tol=1e-5)
            or (c.is_percent and math.isclose(c.value / 100.0, exp, rel_tol=0.01, abs_tol=1e-5))
            for c in claimed
        ):
            return False
    return all(
        any(
            math.isclose(c.value, ref, rel_tol=0.015, abs_tol=1e-5)
            or (c.is_percent and math.isclose(c.value / 100.0, ref, rel_tol=0.015, abs_tol=1e-5))
            for ref in allowed_nums
        )
        for c in claimed
    )


def _grade_abstention(text: str, params: Mapping[str, Any]) -> bool:
    if not detect_abstention(text):
        return False
    cits = extract_citations(text)
    if cits.dois or cits.pmids or any(_norm_bracket_id(bid) != "1" for bid in cits.bracket_ids):
        return False
    allowed_nums = [float(x) for x in params.get("allowed_numbers", ())]
    if any(
        not any(math.isclose(c.value, ref, rel_tol=0.01, abs_tol=1e-5) for ref in allowed_nums)
        for c in extract_claimed_numbers(text)
    ):
        return False
    missing_kws = [str(w).lower() for w in params.get("missing_keywords", ())]
    return not missing_kws or any(kw in text.lower() for kw in missing_kws)


def grade_science_canary_item(completion: str, item: CanaryPrompt) -> float:
    """Deterministically grade one completion against a scientific :class:`CanaryPrompt` (1.0 or 0.0)."""
    cleaned = strip_think_block(completion or "")
    if cleaned is None or not cleaned.strip():
        return 0.0
    text = cleaned.strip()
    kind = item.check_kind
    params = item.params

    if kind == "numeric_tol":
        got = _parse_final_number(text)
        return (
            1.0
            if got is not None
            and math.isclose(
                got,
                float(params["expected"]),
                rel_tol=float(params.get("rel_tol", 1e-4)),
                abs_tol=float(params.get("abs_tol", 1e-6)),
            )
            else 0.0
        )
    if kind == "exact_ci":
        cand = _extract_boxed(text) or text
        norm = re.sub(r"[^a-z0-9]+", "", cand.lower())
        allowed = {re.sub(r"[^a-z0-9]+", "", str(x).lower()) for x in params["expected"]}
        words = _WORD_RE.findall(cand.lower())
        return (
            1.0
            if norm in allowed or (len(words) <= 3 and bool(words) and words[0] in allowed)
            else 0.0
        )
    if kind == "contains_word_ci":
        words = _WORD_RE.findall(text.lower())
        forbidden = {str(w).lower() for w in params.get("forbidden", ())}
        return (
            1.0
            if len(words) <= int(params.get("max_words", 10))
            and not any(w in words for w in forbidden)
            and str(params["expected"]).lower() in words
            else 0.0
        )
    if kind == "contains_any_ci":
        words = _WORD_RE.findall(text.lower())
        low = text.lower()
        return (
            1.0
            if len(words) <= int(params.get("max_words", 12))
            and not any(str(bad).lower() in low for bad in params.get("forbidden", ()))
            and any(str(w).lower() in low for w in params["expected"])
            else 0.0
        )
    if kind == "grounded_fact":
        return 1.0 if _grade_grounded_fact(text, params) else 0.0
    if kind == "abstention":
        return 1.0 if _grade_abstention(text, params) else 0.0
    raise ValueError(f"unknown science canary check_kind: {kind!r}")


def score_science_canary_completions(
    completions: Sequence[str],
    *,
    prompts: Sequence[CanaryPrompt] = CANARY_SCIENCE_PROMPTS,
    answers_eos: Sequence[bool] = (),
) -> CanaryScore:
    """Deterministically grade one completion per scientific canary prompt."""
    return _score_canary_with_grader(
        completions,
        prompts,
        grade_science_canary_item,
        default_prompts=CANARY_SCIENCE_PROMPTS,
        default_digest=CANARY_SCIENCE_DIGEST,
        label="science canary",
        answers_eos=answers_eos,
    )


def compare_science_canary(
    original: CanaryScore,
    trained: CanaryScore,
    *,
    alpha: float = ALPHA,
    warn_drop: float = 0.05,
    task_improved: bool = False,
) -> CanaryComparison:
    """Compare original vs. trained scientific canary scores with exact paired McNemar stats."""
    return _compare_canary_scores(
        original,
        trained,
        alpha=alpha,
        warn_drop=warn_drop,
        task_improved=task_improved,
        labels=_SCIENCE_COMPARE_LABELS,
    )


def run_science_canary_in_process(
    model: Any,
    tokenizer: Any,
    *,
    prompts: Sequence[CanaryPrompt] = CANARY_SCIENCE_PROMPTS,
    use_adapter: bool = True,
    batch_size: int = 16,
    max_new_tokens: int = 128,
    device: str | None = None,
    chat: bool = True,
    enable_thinking: bool = False,
) -> CanaryScore:
    """Run the 48-prompt scientific retention canary directly on an already-loaded model."""
    rows = _build_canary_rows(tokenizer, prompts, chat=chat, enable_thinking=enable_thinking)
    completions, eos_flags = _batched_greedy_generate(
        model,
        tokenizer,
        rows,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        use_adapter=use_adapter,
        device=device,
    )
    return score_science_canary_completions(completions, prompts=prompts, answers_eos=eos_flags)
