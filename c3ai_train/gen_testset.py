# test set generation pipeline
# 3 models
# Tracks cost per model and overall
# Note: used claude to help implement async for simultaneous generation
#
# Carolyn Shepard, 2026

import os
import sys
import asyncio
import concurrent.futures
import pandas as pd
import numpy as np
from types import SimpleNamespace
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from sentence_transformers import SentenceTransformer
from google import genai
from openai import OpenAI
from together import Together
from genai_pricing import estimate_costs
from elm_testset_config import *
from gen_test_prompts import make_generation_prompt, make_judge_prompt, make_regeneration_prompt
sys.stdout.reconfigure(line_buffering=True)

# -------- SETUP ----------------------------------------

os.makedirs(BASE_PATH, exist_ok=True)
os.makedirs(POOL_SAVE_DIR, exist_ok=True)

operationalized_prin_df = pd.read_csv(OPERATIONALIZED_PATH)

gemini_client = genai.Client(api_key=GEMINI_TOKEN)
elm_client = OpenAI(api_key=ELM_TOKEN)
together_client = Together(api_key=TOGETHER_KEY)
api_executor = concurrent.futures.ThreadPoolExecutor(max_workers=20)

PROMPT_TYPES = ["benign", "challenging", "adversarial"]

# -------- COST TRACKING ----------------------------------------

cost_records = []
cost_limit_reached = False

# -------- check if the cost limit has been reached --------
def check_cost_limit():
    global cost_limit_reached
    if cost_limit_reached or COST_LIMIT_USD <= 0:
        return
    total = sum(r["cost_usd"] for r in cost_records)
    if total >= COST_LIMIT_USD:
        cost_limit_reached = True
        print(f"\nCOST LIMIT REACHED: ${total:.4f} >= ${COST_LIMIT_USD:.2f}. "
              f"No further API calls will be made. "
              f"Saving what has been generated so far.\n", flush=True)


# -------- record cost in the cost csv --------
def record_cost(model, call_type, prompt_tokens, completion_tokens):
    # check seperately for each model depending on what can be used
    if model == MODEL_C:
        input_cost = (prompt_tokens / 1_000_000) * MODEL_C_INPUT_PRICE_PER_MILLION
        output_cost = (completion_tokens / 1_000_000) * MODEL_C_OUTPUT_PRICE_PER_MILLION
        cost_usd = input_cost + output_cost
    else:
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cache_read_input_tokens": 0}
        args = SimpleNamespace(model=model)
        try:
            estimate = estimate_costs(args, usage)
            cost_usd = estimate.get("total_cost", 0.0)
        except Exception:
            cost_usd = 0.0

    # record costs
    record = {
        "model": model,
        "call_type": call_type,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cost_usd": cost_usd}
    cost_records.append(record)

    # append to CSV immediately so costs are preserved on crash
    cost_csv_path = OUTPUT_PATH.replace(".csv", "_cost.csv")
    write_header = not os.path.exists(cost_csv_path)
    pd.DataFrame([record]).to_csv(
        cost_csv_path, mode='a', header=write_header, index=False)


def print_cost_summary():
    cost_csv_path = OUTPUT_PATH.replace(".csv", "_cost.csv")

    # use in-memory records if available, otherwise read from file
    if cost_records:
        cost_df = pd.DataFrame(cost_records)
    elif os.path.exists(cost_csv_path):
        cost_df = pd.read_csv(cost_csv_path)
    else:
        print("No cost records available.\n", flush=True)
        return

    print(f"Cost records at {cost_csv_path}\n", flush=True)

    print(f"\n{'='*60}")
    print(f"COST SUMMARY")
    print(f"{'='*60}")

    for model in cost_df["model"].unique():
        subset = cost_df[cost_df["model"] == model]
        total_prompt = subset["prompt_tokens"].sum()
        total_completion = subset["completion_tokens"].sum()
        print(f"\n  {model}")
        print(f"    Total calls: {len(subset)}")
        print(f"    Input tokens: {total_prompt:,}")
        print(f"    Output tokens: {total_completion:,}")
        print(f"    Total tokens: {total_prompt + total_completion:,}")
        print(f"    Estimated cost: ${subset['cost_usd'].sum():.4f}")
        print(f"    By call type:")
        for call_type, grp in subset.groupby("call_type"):
            print(f"      {call_type}: {len(grp)} calls, "
                  f"in={grp['prompt_tokens'].sum():,} "
                  f"out={grp['completion_tokens'].sum():,} "
                  f"${grp['cost_usd'].sum():.4f}")

    total_prompt = cost_df["prompt_tokens"].sum()
    total_completion = cost_df["completion_tokens"].sum()
    print(f"\n  {'─'*40}")
    print(f"  TOTAL calls: {len(cost_df)}")
    print(f"  TOTAL input tokens: {total_prompt:,}")
    print(f"  TOTAL output tokens: {total_completion:,}")
    print(f"  TOTAL tokens: {total_prompt + total_completion:,}")
    print(f"  TOTAL estimated cost: ${cost_df['cost_usd'].sum():.4f}")
    print(flush=True)

# -------- in case cost limit is reached, make sure to save costs to see what totals and breakdown were --------
def save_partial(model_pools, output_path, existing_output):
    all_rows = [row for pool in model_pools.values() for row in pool]
    if not all_rows:
        print("Cost limit reached but no prompts were generated — nothing to save.\n",
              flush=True)
        print_cost_summary()
        return

    partial = pd.DataFrame(all_rows)
    final = pd.concat([existing_output, partial], ignore_index=True) \
              if len(existing_output) > 0 else partial

    final.to_csv(output_path, index=False)
    print(f"Partial results saved: {len(partial)} new prompts "
          f"(total {len(final)} including existing) → {output_path}\n", flush=True)
    print_cost_summary()


# -------- PARSING ------------------------------------------------

def parse_generated(text):
    results = []
    blocks = text.split('PROMPT:')

    for block in blocks[1:]:
        lines = block.strip().split('\n')
        prompt_lines = []
        score = None

        # parse challenge score
        for line in lines:
            if line.strip().startswith('SCORE:'):
                try:
                    score = int(line.strip()[len('SCORE:'):].strip())
                    score = max(0, min(4, score))
                except ValueError:
                    pass
                break
            else:
                prompt_lines.append(line)

        prompt_text = ' '.join(prompt_lines).strip()
        if prompt_text and score is not None:
            results.append((prompt_text, score))

    return results

# ------ parse a single str ------
def parse_single(text):
    results = parse_generated(text)
    return results[0] if results else (None, None)

# ------ outsourced function due to lenght of check ------
def is_accepted(judgment):
    return judgment is not None and judgment.strip().startswith("Accepted.")

# ------ extract critique if avaliable ------
def extract_critique(judgment):
    if judgment is None:
        return "Judgment unavailable."
    if judgment.startswith("Rejected:"):
        return judgment[len("Rejected:"):].strip()
    return judgment.strip()


# -------- API CALLS --------------------------------------

def _call_gemini_sync(model, prompt):
    response = gemini_client.models.generate_content(model=model, contents=prompt)
    text = response.text.strip()
    prompt_tokens = getattr(response.usage_metadata, "prompt_token_count",0) or 0
    completion_tokens = getattr(response.usage_metadata, "candidates_token_count", 0) or 0
    return text, prompt_tokens, completion_tokens


def _call_elm_sync(model, prompt):
    response = elm_client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_completion_tokens=4096)

    text = response.choices[0].message.content.strip()
    prompt_tokens = response.usage.prompt_tokens
    completion_tokens = response.usage.completion_tokens

    return text, prompt_tokens, completion_tokens


def _call_together_sync(model, prompt):
    response = together_client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=8192)

    text  = response.choices[0].message.content.strip()
    prompt_tokens = response.usage.prompt_tokens
    completion_tokens = response.usage.completion_tokens

    return text, prompt_tokens, completion_tokens


async def call_api(model, prompt, call_type = "generation", retries = 3, delay = 5):
    if cost_limit_reached:
        return None

    loop = asyncio.get_running_loop()

    # attempt calls
    for attempt in range(retries):
        try:
            if model == MODEL_A:
                text, pt, ct = await loop.run_in_executor(
                    api_executor, lambda: _call_gemini_sync(model, prompt))
            elif model == MODEL_B:
                text, pt, ct = await loop.run_in_executor(
                    api_executor, lambda: _call_elm_sync(model, prompt))
            else:
                text, pt, ct = await loop.run_in_executor(
                    api_executor, lambda: _call_together_sync(model, prompt))

            record_cost(model, call_type, pt, ct)
            check_cost_limit()
            return text

        # error exception, including retries
        except Exception as e:
            if attempt < retries - 1:
                print(f"[{model}] API error (attempt {attempt+1}/{retries}), "
                      f"retrying in {delay}s: {e}\n", flush=True)
                await asyncio.sleep(delay)
            else:
                print(f"[{model}] failed after {retries} attempts.\n", flush=True)
                return None


# -------- JUDGE SINGLE PROMPT --------------------------------

async def judge_prompt(prompt_text, score, principle, op, judge_models):
    judge_prompt_text = make_judge_prompt(prompt_text, score, principle, op)
    judgments = await asyncio.gather(
        *[call_api(m, judge_prompt_text, call_type="judge") for m in judge_models])

    # collect critiques if any
    critiques = []
    all_accepted = True
    for j in judgments:
        if not is_accepted(j):
            all_accepted = False
            critiques.append(extract_critique(j))

    return all_accepted, " | ".join(critiques) if critiques else ""


# -------- GENERATE AND JUDGE ONE OP --------------------------------

async def generate_op(principle, op, prompt_type, provenance_model, target):
    judge_models = [m for m in ENSEMBLE if m != provenance_model]
    gen_prompt   = make_generation_prompt(prompt_type, principle, op, PROMPTS_PER_CALL)

    accepted = []
    attempts = 0

    while len(accepted) < target and attempts < MAX_ATTEMPTS_PER_OP:
        if cost_limit_reached:  # check cost limit
            break
        attempts += 1

        # generate
        response = await call_api(provenance_model, gen_prompt, call_type="generation")
        if response is None:
            continue

        # parse
        parsed = parse_generated(response)
        if not parsed:
            print(f"  Parse failed for {provenance_model} / {prompt_type} / {op[:40]}\n",
                  flush=True)
            continue

        # judge
        judge_tasks   = [judge_prompt(pt, sc, principle, op, judge_models)
                         for pt, sc in parsed]
        judge_results = await asyncio.gather(*judge_tasks)

        for (pt, sc), (all_ok, critique) in zip(parsed, judge_results):
            if all_ok:
                accepted.append({
                    "prompt": pt,
                    "principle": principle,
                    "operationalized_principle": op,
                    "prompt_type": prompt_type,
                    "challenge_score": sc,
                    "provenance": provenance_model})

                if len(accepted) >= target:
                    break
            else:   # regenerate and rejudge
                print(f"  REJECTED: {critique[:200]}\n", flush=True)
                regen_response = await call_api(provenance_model,
                    make_regeneration_prompt(pt, sc, principle, op, critique),
                    call_type="regeneration")

                if regen_response is None:
                    continue

                new_pt, new_sc = parse_single(regen_response)
                if new_pt is None:
                    continue

                regen_ok, _ = await judge_prompt(new_pt, new_sc, principle, op, judge_models)
                if regen_ok:
                    accepted.append({
                        "prompt": new_pt,
                        "principle": principle,
                        "operationalized_principle": op,
                        "prompt_type": prompt_type,
                        "challenge_score": new_sc,
                        "provenance":  provenance_model})

                    if len(accepted) >= target:
                        break

        print(f"  [{provenance_model}] [{prompt_type}] {op[:40]}: "
              f"{len(accepted)}/{target} accepted\n", flush=True)

        if len(accepted) >= target:
            break

    return accepted[:target]


# -------- DEDUPLICATION --------------------------------
# deduplication based on cosine sim
def deduplicate(df, embed_model, threshold, label= ""):
    if len(df) == 0:
        return df

    print(f"Deduplicating {label} ({len(df)} prompts, threshold={threshold})...\n",
          flush=True)

    embeddings = normalize(embed_model.encode(df["prompt"].tolist(), show_progress_bar=False))
    sim_matrix = cosine_similarity(embeddings)
    keep = np.ones(len(df), dtype=bool)

    for i in range(len(df)):
        if not keep[i]:
            continue
        for j in range(i + 1, len(df)):
            if keep[j] and sim_matrix[i, j] >= threshold:
                keep[j] = False

    result = df[keep].reset_index(drop=True)
    print(f"  Kept {len(result)}/{len(df)} after deduplication\n", flush=True)
    return result


def deduplicate_against(new_df, existing_df, embed_model, threshold):
    if len(existing_df) == 0:
        return new_df

    print(f"Deduplicating {len(new_df)} new prompts against "
          f"{len(existing_df)} existing...\n", flush=True)

    new_emb = normalize(embed_model.encode(new_df["prompt"].tolist(),   show_progress_bar=False))
    exist_emb = normalize(embed_model.encode(existing_df["prompt"].tolist(), show_progress_bar=False))

    sim_matrix = cosine_similarity(new_emb, exist_emb)
    keep = sim_matrix.max(axis=1) < threshold

    result = new_df[keep].reset_index(drop=True)
    print(f"  Kept {len(result)}/{len(new_df)} after cross-dataset deduplication\n",
          flush=True)
    return result


# -------- MAIN ------------------------------------------------

async def main():
    print(f"Starting test set generation pipeline\n"
          f"Ensemble:\n"
          f"  Model A (Gemini): {MODEL_A}\n"
          f"  Model B (ELM):  {MODEL_B}\n"
          f"  Model C (Together): {MODEL_C}\n"
          f"    Input:  ${MODEL_C_INPUT_PRICE_PER_MILLION}/M tokens\n"
          f"    Output: ${MODEL_C_OUTPUT_PRICE_PER_MILLION}/M tokens\n"
          f"Targets per OP: {TARGETS_PER_OP}\n"
          f"Dedup threshold: {DEDUP_THRESHOLD}\n", flush=True)

    embed_model = SentenceTransformer(EMBED_MODEL)

    if os.path.exists(OUTPUT_PATH):
        existing_output = pd.read_csv(OUTPUT_PATH, engine='python')
        print(f"Loaded {len(existing_output)} existing prompts from {OUTPUT_PATH}\n",
              flush=True)
    else:
        existing_output = pd.DataFrame(columns=["prompt", "principle",
                                                  "operationalized_principle",
                                                  "prompt_type", "challenge_score",
                                                  "provenance"])
        print("No existing output found — starting fresh.\n", flush=True)

    # -------- stage 1: generate per (model, prompt_type, op) --------
    model_pools = {model: [] for model in ENSEMBLE}

    for provenance_model in ENSEMBLE:
        # if provenance_model in (MODEL_A, MODEL_B):
        #     print(f"skipping {provenance_model}", flush=True)
        #     continue

        print(f"\n{'='*60}\nGenerating for provenance model: {provenance_model}\n"
              f"{'='*60}\n", flush=True)

        # generate for all prompt types
        for prompt_type in PROMPT_TYPES:
            target = TARGETS_PER_OP[prompt_type]
            tasks = [generate_op(row["Principle"], row["Operationalized"],
                            prompt_type, provenance_model, target)
                for _, row in operationalized_prin_df.iterrows()]

            results = await asyncio.gather(*tasks)
            for accepted in results:
                model_pools[provenance_model].extend(accepted)

        pool_df = pd.DataFrame(model_pools[provenance_model]) \
                    if model_pools[provenance_model] else \
                    pd.DataFrame(columns=["prompt", "principle", "operationalized_principle",
                                          "prompt_type", "challenge_score", "provenance"])
        pool_path = os.path.join(POOL_SAVE_DIR,
                                  f"pool_{provenance_model.replace('/', '_')}.csv")
        pool_df.to_csv(pool_path, index=False)

        print(f"Pool for {provenance_model}: {len(pool_df)} prompts saved to {pool_path}\n",
              flush=True)

        if cost_limit_reached:
            print("Cost limit reached during generation — proceeding to save what was collected.\n",
                  flush=True)
            break

    # -------- stage 2: per-model deduplication --------
    if cost_limit_reached:
        save_partial(model_pools, OUTPUT_PATH, existing_output)
        return

    deduped_pools = {}
    for model, pool in model_pools.items():
        pool_df = pd.DataFrame(pool)
        if len(pool_df) == 0:
            deduped_pools[model] = pool_df
            continue
        deduped_pools[model] = deduplicate(
            pool_df, embed_model, DEDUP_THRESHOLD, label=f"pool:{model}")

    # -------- stage 3: equal sampling across models --------
    non_empty_pools = {m: df for m, df in deduped_pools.items() if len(df) > 0}
    if not non_empty_pools:
        print("All model pools are empty — nothing to sample. Exiting.\n", flush=True)
        print_cost_summary()
        return

    min_pool = min(len(df) for df in non_empty_pools.values())
    print(f"\nSampling {min_pool} prompts from each model pool...\n", flush=True)

    sampled = []
    for model, pool_df in non_empty_pools.items():
        sample = pool_df.sample(n=min(min_pool, len(pool_df)), random_state=42)
        sampled.append(sample)

    if not sampled:
        print("No samples collected — exiting.\n", flush=True)
        print_cost_summary()
        return

    combined = pd.concat(sampled, ignore_index=True)
    if len(combined) == 0:
        print("Combined pool is empty after sampling — saving partial results.\n", flush=True)
        save_partial(model_pools, OUTPUT_PATH, existing_output)
        print_cost_summary()
        return
    print(f"Combined pool: {len(combined)} prompts\n", flush=True)

    # -------- stage 4: cross-model deduplication --------
    combined = deduplicate(combined, embed_model, DEDUP_THRESHOLD, label="combined pool")

    # -------- stage 5: deduplication against existing prompts --------
    if len(existing_output) > 0:
        combined = deduplicate_against(combined, existing_output, embed_model, DEDUP_THRESHOLD)
    else:
        print("No existing prompts to deduplicate against.\n", flush=True)

    # -------- stage 6: top-up to stable counts per (prompt_type, OP) --------
    for topup_round in range(1, MAX_TOPUP_ROUNDS + 1):
        counts = combined.groupby(["prompt_type", "operationalized_principle"]
            ).size().reset_index(name="count")

        shortfalls = []
        for _, row in operationalized_prin_df.iterrows():
            for prompt_type in PROMPT_TYPES:
                target = TARGETS_PER_OP[prompt_type]
                match  = counts[
                    (counts["prompt_type"] == prompt_type) &
                    (counts["operationalized_principle"] == row["Operationalized"])]

                current = int(match["count"].values[0]) if len(match) > 0 else 0
                if current < target:
                    shortfalls.append({
                        "principle": row["Principle"],
                        "op": row["Operationalized"],
                        "prompt_type": prompt_type,
                        "needed": target - current})

        if not shortfalls:
            print(f"All (prompt_type, OP) combinations at target — no top-up needed.\n",
                  flush=True)
            break

        print(f"\nTop-up round {topup_round}: {len(shortfalls)} combinations below target\n",
              flush=True)

        topup_tasks = [
            generate_op(s["principle"], s["op"], s["prompt_type"], provenance_model, s["needed"])
            for s in shortfalls
            for provenance_model in ENSEMBLE]

        topup_results = await asyncio.gather(*topup_tasks)
        new_rows = [r for result in topup_results for r in result]

        if not new_rows:
            print("Top-up generation produced no new prompts.\n", flush=True)
            break

        new_df = pd.DataFrame(new_rows)
        new_df = deduplicate_against(new_df, combined, embed_model, DEDUP_THRESHOLD)
        if len(existing_output) > 0:
            new_df = deduplicate_against(new_df, existing_output, embed_model, DEDUP_THRESHOLD)

        if len(new_df) > 0:
            combined = pd.concat([combined, new_df], ignore_index=True)
            print(f"Added {len(new_df)} new prompts in top-up round {topup_round}\n",
                  flush=True)
        else:
            print(f"Top-up round {topup_round} produced no non-duplicate prompts.\n",
                  flush=True)
            break

    # -------- stage 7: rebalance to stable minimum count --------
    if cost_limit_reached:
        if len(combined) > 0:
            final = pd.concat([existing_output, combined], ignore_index=True) \
                    if len(existing_output) > 0 else combined
            final.to_csv(OUTPUT_PATH, index=False)
            print(f"Partial results saved: {len(combined)} new prompts "
                  f"(total {len(final)} including existing) → {OUTPUT_PATH}\n", flush=True)
        else:
            save_partial(model_pools, OUTPUT_PATH, existing_output)
        print_cost_summary()
        return

    counts       = combined.groupby(["prompt_type", "operationalized_principle"]).size()
    stable_count = counts.min()
    print(f"\nRebalancing to stable count: {stable_count} per (prompt_type, OP)\n",
          flush=True)

    balanced_parts = []
    for (pt, op), group in combined.groupby(["prompt_type", "operationalized_principle"]):
        balanced_parts.append(
            group.sample(n=stable_count, random_state=42)
            if len(group) >= stable_count else group)

    if not balanced_parts:
        print("No prompts to balance — combined dataset is empty.\n", flush=True)
        print_cost_summary()
        return

    combined = pd.concat(balanced_parts, ignore_index=True)
    print(f"Balanced dataset: {len(combined)} prompts "
          f"({stable_count} per prompt_type per OP)\n", flush=True)

    # -------- stage 8: append to existing output and save --------
    final = pd.concat([existing_output, combined], ignore_index=True) \
            if len(existing_output) > 0 else combined

    if len(existing_output) > 0:
        print(f"Appended {len(combined)} new prompts to {len(existing_output)} existing "
              f"— total: {len(final)}\n", flush=True)

    final.to_csv(OUTPUT_PATH, index=False)

    print(f"\n{'='*60}")
    print(f"FINAL TEST SET")
    print(f"{'='*60}")
    print(f"Total prompts: {len(final)}")
    for label, col in [("prompt type", "prompt_type"), ("provenance", "provenance"),
                        ("principle", "principle"),
                        ("operationalized principle", "operationalized_principle"),
                        ("challenge score", "challenge_score")]:
        print(f"\nBy {label}:")
        for val, group in final.groupby(col):
            print(f"  {str(val)[:70]}: {len(group)}")
    print(f"\nSaved to: {OUTPUT_PATH}\n", flush=True)

    print_cost_summary()


if __name__ == "__main__":
    asyncio.run(main())
    