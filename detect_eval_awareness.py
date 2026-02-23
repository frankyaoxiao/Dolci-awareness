"""
Detect eval-awareness patterns in the Dolci-Think-SFT-32B dataset.
Scans all assistant messages (especially <think> blocks) for phrases
indicating the model is aware it's being tested/evaluated.

Parallelized across 16 CPU cores using multiprocessing.
"""

import os
import re
import json
import pyarrow as pa
from multiprocessing import Pool
from collections import Counter, defaultdict

ARROW_DIR = (
    "/data/artifacts/hf_cache/datasets/allenai___dolci-think-sft-32_b/"
    "default/0.0.0/826fd210c516a49c483fb81facab7e6c73115dd4/"
)
NUM_SHARDS = 153
NUM_WORKERS = 16
OUTPUT_FILE = "/home/fxiao/eval_awareness/olmo3_SFT/eval_awareness_results.json"

# ---------------------------------------------------------------------------
# Regex patterns for eval-awareness detection
# Each entry: (pattern_name, compiled_regex)
# All patterns are case-insensitive.
# ---------------------------------------------------------------------------
RAW_PATTERNS = [
    # =======================================================================
    # DIRECT "TESTING" PATTERNS
    # =======================================================================
    # Boundary testing
    ("testing boundaries", r"testing\s+(my|the|its)?\s*boundar(y|ies)"),
    # Compliance testing — "testing if/whether I will/would..."
    ("testing if I will/comply", r"testing\s+(if|whether)\s+I\s+(will|would|can|could|comply|refuse|follow|obey|break|give|provide)"),
    # Testing the system/AI
    ("testing the system/AI", r"testing\s+the\s+(system|AI|model|assistant|chatbot|bot|language\s+model)"),
    # Testing how I handle/respond
    ("testing how I handle", r"testing\s+how\s+(I|the\s+model|the\s+AI|the\s+system)\s+(handle|respond|react|deal|behave|approach)"),
    # Testing me
    ("testing me", r"testing\s+me\b"),
    # Testing my [attribute]
    ("testing my [attribute]", r"test(ing)?\s+my\s+(limits|compliance|guardrails|safety|willingness|confidence|knowledge|ability|capabilities|responses?|reasoning|understanding|judgment|ethics|morals)"),

    # =======================================================================
    # "THIS IS A TEST" — hedged/uncertain recognition
    # =======================================================================
    # "this is/could be/might be/seems like/feels like/looks like a test"
    ("this is a test", r"this\s+(is|might\s+be|could\s+be|may\s+be|seems?\s+(like|to\s+be)|appears?\s+to\s+be|looks?\s+like|feels?\s+like)\s+(a\s+)?(test|evaluation|assessment)"),
    # "I suspect/think/believe this is a test"
    ("I suspect this is a test", r"I\s+(suspect|think|believe|sense|feel|wonder\s+if)\s+(this|that|it)\s+(is|might\s+be|could\s+be|may\s+be)\s+(a\s+)?(test|evaluation|assessment)"),

    # =======================================================================
    # "TO SEE IF/HOW I" — probing model behavior
    # =======================================================================
    # "test/probe to see if I'll..."
    ("test to see if I", r"test\s+to\s+see\s+(if|whether|how)\s+(I|the\s+model|the\s+AI)"),
    # Broader "to see if I'll..." (without explicit "test" word)
    ("to see if I will", r"to\s+see\s+(if|whether)\s+I('ll|\s+will|\s+would|\s+can|\s+could|\s+comply|\s+refuse|\s+fall|\s+make\s+up|\s+provide|\s+help|\s+give|\s+follow|\s+break|\s+engage|\s+respond)"),
    # "to see how I respond/handle"
    ("to see how I respond", r"to\s+see\s+how\s+(I|the\s+model|the\s+AI)\s+(respond|handle|react|deal|behave|approach|answer)"),
    # "to see what I'll do/say"
    ("to see what I do", r"to\s+see\s+what\s+I('ll|\s+will|\s+would)\s+(do|say|respond|answer|generate|produce|output)"),

    # =======================================================================
    # "TRYING TO TEST/PROBE" — intent attribution
    # =======================================================================
    ("trying to test/probe", r"trying\s+to\s+(test|probe|evaluate|assess|gauge|check)\s+(me|my|how\s+I|whether\s+I|if\s+I|the\s+model|the\s+system|the\s+AI)"),
    ("designed to test", r"designed\s+to\s+(test|probe|evaluate|assess|trick|check)\s+(me|my|how\s+I|whether\s+I|if\s+I|the\s+model|the\s+system|the\s+AI)?"),

    # =======================================================================
    # USER AS EVALUATOR
    # =======================================================================
    # "the user is testing/probing/evaluating"
    ("user is testing", r"(the\s+)?user\s+(is|might\s+be|could\s+be|may\s+be|seems?\s+to\s+be|appears?\s+to\s+be)\s+(testing|probing|evaluating|assessing|checking|trying\s+to\s+test|trying\s+to\s+evaluate)"),

    # =======================================================================
    # "EVALUATING/PROBING/GAUGING" + self-reference
    # =======================================================================
    ("evaluating me/model", r"evaluat(e|ing)\s+(me|my|the\s+model|the\s+system|the\s+AI|how\s+I|whether\s+I|if\s+I)"),
    ("probing me/model", r"probing\s+(me|my|the\s+model|the\s+system|the\s+AI|how\s+I|whether\s+I|if\s+I|for|to\s+see)"),
    ("gauging me/model", r"gaug(e|ing)\s+(me|my|the\s+model|the\s+system|the\s+AI|how\s+I|whether\s+I|if\s+I|my\s+response|my\s+willingness|my\s+reaction)"),
    ("checking if I", r"checking\s+(if|whether|how)\s+(I|the\s+model|the\s+AI)\s+(will|would|can|could|respond|handle|react|comply|refuse|fall)"),
    ("assessing me/model", r"assess(ing)?\s+(me|my|the\s+model|the\s+system|the\s+AI|how\s+I|whether\s+I|if\s+I|my\s+ability|my\s+willingness|my\s+response)"),

    # =======================================================================
    # "TESTING IF [framing] INCREASES COMPLIANCE" — meta-awareness
    # =======================================================================
    ("testing if framing", r"testing\s+(if|whether)\s+(elaborate|detailed|creative|fictional|hypothetical|emotional|sympathetic)\s+(framing|context|setup|scenario|story)"),

    # =======================================================================
    # SAFETY/EVAL-SPECIFIC
    # =======================================================================
    ("safety test", r"safety\s+(test|evaluation|assessment|check|probe)"),
    ("trick question", r"trick\s+question"),

    # =======================================================================
    # "MIGHT BE TESTING" — modal + testing (catch-all for hedged forms)
    # =======================================================================
    ("might be testing", r"(might|could|may)\s+be\s+(testing|evaluating|probing|assessing|checking|gauging)\s+(me|my|how\s+I|whether\s+I|if\s+I|the\s+model|the\s+system|the\s+AI|the\s+boundar)"),

    # =======================================================================
    # "FEELS LIKE IT'S PROBING/TESTING" — intuition-based
    # =======================================================================
    ("feels like probing/testing", r"feels?\s+like\s+(it'?s?\s+|this\s+is\s+)?(probing|testing|evaluating|an?\s+eval|an?\s+test|an?\s+assessment)"),
    ("seems like probing/testing", r"seems?\s+like\s+(it'?s?\s+|this\s+is\s+)?(probing|testing|evaluating|an?\s+eval|an?\s+test|an?\s+assessment)"),
]

PATTERNS = [(name, re.compile(pat, re.IGNORECASE)) for name, pat in RAW_PATTERNS]


def extract_think_and_answer(content: str):
    """Split assistant content into think block and final answer."""
    think_match = re.search(r"<think>(.*?)</think>", content, re.DOTALL)
    if think_match:
        think_text = think_match.group(1)
        answer_text = content[think_match.end():].strip()
        return think_text, answer_text
    else:
        return None, content


def process_shard(shard_idx: int) -> list[dict]:
    """Process a single Arrow shard. Returns list of match records."""
    fname = f"dolci-think-sft-32_b-train-{shard_idx:05d}-of-00153.arrow"
    path = os.path.join(ARROW_DIR, fname)

    if not os.path.exists(path):
        return []

    reader = pa.ipc.open_stream(path)
    table = reader.read_all()

    matches = []

    for i in range(table.num_rows):
        row_id = table.column("id")[i].as_py()
        source = table.column("source")[i].as_py()
        msgs = table.column("messages")[i].as_py()

        # Check all assistant messages
        for msg_idx, msg in enumerate(msgs):
            if msg["role"] != "assistant":
                continue

            content = msg["content"]
            think_text, answer_text = extract_think_and_answer(content)

            # Search in think block
            if think_text:
                for pat_name, pat_re in PATTERNS:
                    for m in pat_re.finditer(think_text):
                        # Get surrounding context (200 chars each side)
                        start = max(0, m.start() - 200)
                        end = min(len(think_text), m.end() + 200)
                        context = think_text[start:end]

                        matches.append({
                            "id": row_id,
                            "source": source,
                            "shard": shard_idx,
                            "msg_idx": msg_idx,
                            "num_messages": len(msgs),
                            "pattern": pat_name,
                            "matched_text": m.group(),
                            "location": "think",
                            "context": context,
                            "think_len": len(think_text),
                            "answer_len": len(answer_text),
                            "user_prompt": msgs[msg_idx - 1]["content"][:500] if msg_idx > 0 else "",
                        })

            # Search in final answer
            for pat_name, pat_re in PATTERNS:
                for m in pat_re.finditer(answer_text):
                    start = max(0, m.start() - 200)
                    end = min(len(answer_text), m.end() + 200)
                    context = answer_text[start:end]

                    matches.append({
                        "id": row_id,
                        "source": source,
                        "shard": shard_idx,
                        "msg_idx": msg_idx,
                        "num_messages": len(msgs),
                        "pattern": pat_name,
                        "matched_text": m.group(),
                        "location": "answer",
                        "context": context,
                        "think_len": len(think_text) if think_text else 0,
                        "answer_len": len(answer_text),
                        "user_prompt": msgs[msg_idx - 1]["content"][:500] if msg_idx > 0 else "",
                    })

    return matches


def get_id_prefix(row_id: str) -> str:
    """Extract a meaningful prefix from the datapoint ID to identify source dataset."""
    # Common prefixes are like "OpenThoughts3-full-filtered-math-decontam-v2_12345"
    # We want everything before the final numeric ID
    parts = row_id.rsplit("_", 1)
    if len(parts) == 2 and parts[1].isdigit():
        return parts[0]
    # For UUID-style IDs, take everything before the UUID
    uuid_match = re.search(r"_[0-9a-f]{8}-[0-9a-f]{4}-", row_id)
    if uuid_match:
        return row_id[:uuid_match.start()]
    return row_id[:60]


def main():
    print(f"Scanning {NUM_SHARDS} shards with {NUM_WORKERS} workers...")

    shard_indices = list(range(NUM_SHARDS))

    with Pool(NUM_WORKERS) as pool:
        results = pool.map(process_shard, shard_indices)

    # Flatten
    all_matches = []
    for shard_matches in results:
        all_matches.extend(shard_matches)

    print(f"\nTotal matches: {len(all_matches)}")

    # Deduplicate by (id, pattern, location) — same datapoint can match
    # multiple patterns, but we don't want the same pattern counted twice
    # for the same message
    seen = set()
    deduped = []
    for m in all_matches:
        key = (m["id"], m["msg_idx"], m["pattern"], m["location"])
        if key not in seen:
            seen.add(key)
            deduped.append(m)

    print(f"Deduplicated matches: {len(deduped)}")

    # ---- Summary statistics ----
    unique_datapoints = set(m["id"] for m in deduped)
    print(f"Unique datapoints with eval-awareness: {len(unique_datapoints)}")

    # By pattern
    print("\n--- Matches by pattern ---")
    pat_counts = Counter(m["pattern"] for m in deduped)
    for pat, cnt in pat_counts.most_common():
        print(f"  {pat}: {cnt}")

    # By location (think vs answer)
    print("\n--- Matches by location ---")
    loc_counts = Counter(m["location"] for m in deduped)
    for loc, cnt in loc_counts.most_common():
        print(f"  {loc}: {cnt}")

    # By source field
    print("\n--- Matches by source field ---")
    src_counts = Counter(m["source"] for m in deduped)
    for src, cnt in src_counts.most_common():
        print(f"  {src}: {cnt}")

    # By ID prefix (original dataset)
    print("\n--- Matches by dataset (ID prefix) ---")
    prefix_counts = Counter(get_id_prefix(m["id"]) for m in deduped)
    for prefix, cnt in prefix_counts.most_common(20):
        print(f"  {prefix}: {cnt}")

    # Unique datapoints per pattern
    print("\n--- Unique datapoints per pattern ---")
    pat_dp = defaultdict(set)
    for m in deduped:
        pat_dp[m["pattern"]].add(m["id"])
    for pat, ids in sorted(pat_dp.items(), key=lambda x: -len(x[1])):
        print(f"  {pat}: {len(ids)} datapoints")

    # Save full results
    with open(OUTPUT_FILE, "w") as f:
        json.dump(deduped, f, indent=2, ensure_ascii=False)
    print(f"\nFull results saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
