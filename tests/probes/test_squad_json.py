"""The SQuAD extraction pack must score values, not just valid JSON."""

import json

from actuator.probes import load_pack


def test_frozen_extraction_pack_scores_gold_and_rejects_valid_json_with_wrong_values():
    pack = load_pack("squad-json-mini")
    gold = [json.dumps({"answer": json.loads(p.answer)[0]}) for p in pack.prompts]
    assert pack.score(gold).hits == len(pack.prompts)
    assert pack.score(['{"answer": "not an annotated answer"}'] * len(gold)).hits == 0
