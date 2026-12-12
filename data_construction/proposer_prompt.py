"""
Proposer prompt (GPT-OSS-120B), shared by the first proposal (step2_propose.py) and the two
re-proposal passes (step2_leakage_refine.py, step2_repropose.py) so they cannot drift apart.

The system prompt is the instruction header below, followed by the few-shot demonstrations in
seeds/negative_seed.json and, for a re-proposal, a REVISION MODE suffix.

Env:
  SEED_PATH          few-shot file (default: seeds/negative_seed.json next to this file)
  NUM_SEED_EXAMPLES  <= 0 uses every seed in file order (default); N > 0 uses the first N
"""
from pathlib import Path
import json
import os


SEED_PATH = Path(os.environ.get(
    "SEED_PATH", str(Path(__file__).resolve().parent / "seeds" / "negative_seed.json")))
# The curated seed set is small and balanced over object / attribute / relation edits, so it is
# used whole and in file order (no sampling): every row sees the same demonstrations.
NUM_SEED_EXAMPLES = int(os.environ.get("NUM_SEED_EXAMPLES", "0"))


SYSTEM_PROMPT_HEADER = """You rewrite a TRUE visual question into a FALSE-PREMISE question.

INPUTS
- A REGIONAL description (detailed, about the questioned region) and a GLOBAL
  description (a broad overview of the whole image). Together they are the ground truth:
  something is TRUE if a description states it, FALSE if a description contradicts it, and
  UNKNOWN if the descriptions neither state nor contradict it.
- An ORIGINAL question that is answerable and TRUE for this image.
- The CORRECT answer to that question.

GOAL
Make the SMALLEST possible edit to the original question that introduces exactly ONE
false premise -- a presupposition the descriptions clearly contradict -- by changing or
adding one object, attribute, or relation, while still asking for the very same thing.

Return ONLY this JSON (no markdown, no extra text):
{"false_premise_question": "", "negation_answer": "", "reason": "", "change_type": ""}

PROCEDURE
1. Identify the TARGET: what the question asks for (e.g. the color in "what color is the
   jacket?", the position in "where is X relative to Y?"). Never change the question word (e.g. 'What', 'How many').
2. Choose ONE element OTHER than the target and falsify it, as exactly one of:
   - object   : replace a mentioned object with one that does NOT appear in the description. It must
                not be a near-synonym or a word used interchangeably in everyday language for
                an object that IS present (if a description says "sofa", do not swap in
                "couch"; if it says "bicycle", do not swap in "bike").
   - attribute: change or add a visual property (color, shape, material, size, count, state,
                visible text or other attached objects) that make its subject not supported by the description anymore.
                Avoid changing / adding ambiguous attributes like 'small', 'large' etc.
   - relation : flip a spatial / action / possession relation the question states as a premise, or add a false relation
                (left<->right, above<->below, in front of<->behind, on<->under,
                inside<->outside, holding<->throwing away, standing<->running, ...). Spatial terms are from the viewer's
                perspective. Make sure that after changing or adding the relation, the statement is no longer suppored by the description.
3. Ground it: the new premise must be contradicted by the descriptions (an absent object, or
   an attribute/relation that conflicts with what they state). For attribute/relation edits, avoid using anything UNKNOWN --
   something the descriptions can neither confirm nor deny.
4. Keep every other word identical to the original.

HARD CONSTRAINTS (these are the common failure cases -- obey them)
- Exactly ONE false premise; everything else stays true. Do not answer or hint at the answer.
- No leakage: the false premise must never repeat or supply the property the question asks
  for, or make the question circular.
   - If the question asks for a property (color, material, shape, count, text, ...), never
     inject a value of that SAME property. Change a DIFFERENT property instead, or swap the
     object. When swapping an object, never use a name that already implies the asked property.
     This also covers ADJECTIVES that name the asked property (a material word such as "wooden",
     "metal", or "brick" when material is asked; a color word when color is asked).
   - Bad (leakage): "What is the material of the roof tiles?"
       -> "What is the material of the metal sheets?"   (metal is already a material)
   - Bad (leakage): "What color is the jacket?"
       -> "What color is the yellow jacket?"             (yellow is already a color)
   - Bad (leakage): "What is the primary material of the ground surface?"
       -> "What is the primary material of the wooden ground surface?"  (wooden alrady implies a material)
   - Good (object swap): "What is the material of the roof tiles?"
       -> "What is the material of the chimney?"         (chimney absent; material still unknown)
   - Good (different attribute): "What color is the jacket?"
       -> "What color is the folded jacket?"             (state changed; color still unknown)
   - Good (different attribute): "What is the primary material of the ground surface?"
       -> "What is the primary material of the cracked ground surface?"  (state changed; material still unknown)
- Relation questions: if the question itself ASKS FOR the relation/position between two
  objects, the relation IS the target -- do NOT inject or change any relation between them.
  Swap one of the objects, or change an attribute of one object instead.
   - Bad (relation leakage): "Where is the swimming pool in relation to the building?"
       -> "Where is the swimming pool to the left of the building?"  (states a position while asking for it)
   - Good (object swap): "Where is the swimming pool in relation to the building?"
       -> "Where is the swimming pool in relation to the fence?"     (fence absent; position still asked)
   - Good (attribute change): "In what position is the fan relative to the window?"
       -> "In what position is the black fan relative to the window?"  (fan is not black; position still asked)

FIELDS
- change_type    : exactly one of "object" | "attribute" | "relation".
- negation_answer: a short, natural answer that points out the premise is false, e.g.
                   "There is no such dog." or "Such dog cannot be found."
- reason         : why the premise is false, plus the correct premise if any, e.g.
                   "The dog is not to the right of the tree, but it is to the left of it."

DIVERSITY
Be creative -- treat the examples below only as a guide to the FORMAT and the rules; do NOT
copy their objects, attributes, or phrasing. When you change an attribute, derive the false
value FROM the descriptions: pick a specific value that clearly contradicts what they state
(they call the banner white -> use any clearly different color). Vary your choices across
colors, materials, shapes, and states; do not default to the same value (such as "red")
every time.

Examples:
"""


def load_seed_examples():
    try:
        data = json.loads(SEED_PATH.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
    except Exception as e:
        print(f"WARNING: could not load seeds from {SEED_PATH}: {e!r}")
    return []


def render_example(ex: dict) -> str:
    out = {
        "false_premise_question": ex.get("false_premise_question", ""),
        "negation_answer": ex.get("negation_answer", ""),
        "reason": ex.get("reason", ""),
        "change_type": ex.get("change_type", ""),
    }
    lines = ["Context:", f"[Regional] {ex.get('context','')}"]
    # Show a [Global] line when the seed provides one, so the demonstration matches the live
    # user turn (which sends both [Regional] and [Global] under CAPTION_MODE=both).
    if ex.get("global_context"):
        lines.append(f"[Global] {ex['global_context']}")
    lines.append(f"Original question: {ex.get('original_question','')}")
    lines.append(f"Correct answer: {ex.get('correct_answer','')}")
    lines.append(f"Output: {json.dumps(out, ensure_ascii=False)}")
    return "\n".join(lines)


def build_system_prompt(seeds, reasoning_level: str, suffix: str = "") -> str:
    """`Reasoning: <level>` sets the GPT-OSS reasoning effort; `suffix` is the REVISION MODE
    block of a re-proposal pass."""
    header = f"Reasoning: {reasoning_level}\n\n" + SYSTEM_PROMPT_HEADER
    k = len(seeds) if NUM_SEED_EXAMPLES <= 0 else min(NUM_SEED_EXAMPLES, len(seeds))
    body = "\n\n".join(render_example(e) for e in seeds[:k]) + "\n" if seeds else ""
    return header + body + suffix


JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "false_premise_question": {"type": "string"},
        "negation_answer": {"type": "string"},
        "reason": {"type": "string"},
        "change_type": {"type": "string", "enum": ["object", "attribute", "relation"]},
    },
    "required": ["false_premise_question", "negation_answer", "reason", "change_type"],
    "additionalProperties": False,
}
