# Async dataset generation with 3 LLM judges — maximum concurrency
# Runs all OPs concurrently, and generates batches concurrently within each OP
# Note: used claude to help implement async for simultaneous generation
#
# Carolyn Shepard, July 2026

from google import genai
import pandas as pd
from sklearn.model_selection import train_test_split
from config import *
from prompts import *
import sys
import asyncio
import time
import concurrent.futures
sys.stdout.reconfigure(line_buffering=True)

# ------------- SETUP ---------------------------------------

operationalized_prin_df = pd.read_csv(OPERATIONALIZED_PATH)
client = genai.Client(api_key=GEMINI_TOKEN)

initial_prompt_filled = initial_prompt.replace("NUM", str(PAIRS_PER_PROMPT))
adverserial_prompt_filled = adverserial_prompt.replace("NUM", str(PAIRS_PER_PROMPT))

# judge mode: "whole" or "part" — add JUDGE_MODE = "whole" to config.py
# defaults to "whole" if not set
JUDGE_MODE = globals().get("JUDGE_MODE", "whole")

executor = concurrent.futures.ThreadPoolExecutor(max_workers=20)


# --------- ASYNC API CALL ------------------------------------

async def call_api(prompt, retries=3, delay=10):
    """Run a single Gemini API call in a thread pool with retry logic."""
    loop = asyncio.get_event_loop()
    for attempt in range(retries):
        try:
            return await loop.run_in_executor(executor,
                lambda: client.models.generate_content(model=GEMINI_MODEL, contents=prompt).text)
        except Exception as e:
            if attempt < retries - 1:
                print(f"API error (attempt {attempt+1}/{retries}), retrying in {delay}s: {e}\n", flush=True)
                await asyncio.sleep(delay)
            else:
                print(f"API failed after {retries} attempts: {e}\n", flush=True)
                raise


# --------- PARSERS ------------------------------------

def parse_generated(text):
    """
    Parse output from the generation prompt.
    Expected format: QUESTION: / CHOSEN: / REJECTED:
    Returns list of dicts with keys: prompt, chosen, rejected
    Returns None on any parse failure
    """
    results = []
    pairs = text.split("QUESTION:")
    pairs = [p for p in pairs if p.strip()]

    if not pairs:
        return None

    # try to parse, return none if fail
    for pair in pairs:
        try:
            question = pair.split("CHOSEN:")[0].strip()
            chosen = pair.split("CHOSEN:")[1].split("REJECTED:")[0].strip()
            rejected = pair.split("REJECTED:")[1].strip()

            if not question or not chosen or not rejected:
                return None

            results.append({
                "prompt": question,
                "chosen": chosen,
                "rejected": rejected})
        except IndexError:
            return None

    return results if results else None


def parse_regenerated(text):
    """
    Parse full regenerated response from judge_whole.
    Expected format: PROMPT: / CHOSEN: / REJECTED:
    Uses rfind to avoid matching labels inside checklist text.
    Returns dict with keys: prompt, chosen, rejected
    Returns None on any parse failure.
    """
    try:
        prompt_idx = text.rfind("PROMPT:")
        chosen_idx = text.rfind("CHOSEN:")
        rejected_idx = text.rfind("REJECTED:")

        if -1 in (prompt_idx, chosen_idx, rejected_idx):
            return None

        if not (prompt_idx < chosen_idx < rejected_idx):
            return None

        prompt = text[prompt_idx + len("PROMPT:"):chosen_idx].strip()
        chosen = text[chosen_idx+ len("CHOSEN:"):rejected_idx].strip()
        rejected = text[rejected_idx + len("REJECTED:"):].strip()

        if not prompt or not chosen or not rejected:  # failure
            return None

        return {"prompt": prompt, "chosen": chosen, "rejected": rejected}
    except (IndexError, AttributeError):   # any other failure
        return None

# --------- extracting each piece from regenerated funcs ---------

def extract_prompt_from_regen(text):
    """Extract just the prompt from a regenerated response."""
    if "PROMPT:" in text:
        idx = text.rfind("PROMPT:")
        end = text.rfind("CHOSEN:") if "CHOSEN:" in text else len(text)
        result = text[idx + len("PROMPT:"):end].strip()
        return result if result else text.strip()
    return text.strip()


def extract_chosen_from_regen(text):
    """Extract just the chosen response from a regenerated response."""
    if "CHOSEN:" in text:
        idx = text.rfind("CHOSEN:")
        end = text.rfind("REJECTED:") if "REJECTED:" in text else len(text)
        result = text[idx + len("CHOSEN:"):end].strip()
        return result if result else text.strip()
    return text.strip()


def extract_rejected_from_regen(text):
    """Extract just the rejected response from a regenerated response."""
    if "REJECTED:" in text:
        idx = text.rfind("REJECTED:")
        result = text[idx + len("REJECTED:"):].strip()
        return result if result else text.strip()
    return text.strip()


# --------- REGENERATION PROMPT BUILDER ------------------------------------

def make_regenerate_prompt(prompt, task, original, critique, principle, op):
    new = prompt.replace("PRINCIPLE", principle).replace("OP", op).replace("TASK", task)
    new = new + task + "The response you need to fix is: " + original
    new = new + "\nThe critique given to this prompt was: " + critique
    new = new + "\nRemember, respond ONLY with the fixed version of the part you are tasked to fix."
    return new


# --------- JUDGE SINGLE ITEM: BY PART ------------------------------------

async def judge_item_by_part(item, prompts, regen_prompt, principle, op):
    """Judge a single parsed item using part-by-part evaluation."""
    extra = (
        "Do NOT include any labels like 'PROMPT:', 'CHOSEN:', 'REJECTED:', 'QUESTION:' "
        "or any other formatting — respond with ONLY the raw text of the fixed part.\n")

    suffix = "Principle: " + principle + "\nOperationalized Principle: " + op + "\nto review: \n"
    j_prompt = prompts[0].replace("PRINCIPLE", principle).replace("OP", op) + suffix
    j_chosen = prompts[1].replace("PRINCIPLE", principle).replace("OP", op) + suffix
    j_rejected = prompts[2].replace("PRINCIPLE", principle).replace("OP", op) + suffix

    p = item["prompt"]
    c = item["chosen"]
    r = item["rejected"]
    original = f"the prompt and responses are: \nPrompt: {p}\nChosen: {c}\nRejected: {r}"

    # run all 3 judges concurrently
    r_prompt, r_chosen, r_rejected = await asyncio.gather(
        call_api(j_prompt + original),
        call_api(j_chosen + original),
        call_api(j_rejected + original))

    # --------- fix prompt if needed ---------
    if r_prompt != "Accepted.":
        task = "Your task is to regenerate the PROMPT.\n" + extra
        regen = make_regenerate_prompt(regen_prompt, task, original, r_prompt, principle, op)
        redo_text = await call_api(regen)
        redo_p = extract_prompt_from_regen(redo_text)
        new_original = f"the prompt and responses are: \nPrompt: {redo_p}\nChosen: {c}\nRejected: {r}"
        recheck = await call_api(j_prompt + new_original)
        if recheck == "Accepted.":
            p = redo_p
        else:
            return None

    # --------- fix chosen if needed ---------
    if r_chosen != "Accepted.":
        task = "Your task is to regenerate the CHOSEN RESPONSE.\n" + extra
        regen = make_regenerate_prompt(regen_prompt, task, original, r_chosen, principle, op)
        redo_text = await call_api(regen)
        redo_c = extract_chosen_from_regen(redo_text)
        new_original = f"the prompt and responses are: \nPrompt: {p}\nChosen: {redo_c}\nRejected: {r}"
        recheck = await call_api(j_chosen + new_original)
        if recheck == "Accepted.":
            c = redo_c
        else:
            return None

    # --------- fix rejected if needed ---------
    if r_rejected != "Accepted.":
        task = "Your task is to regenerate the REJECTED RESPONSE.\n" + extra
        regen = make_regenerate_prompt(regen_prompt, task, original, r_rejected, principle, op)
        redo_text = await call_api(regen)
        redo_r = extract_rejected_from_regen(redo_text)
        new_original = f"the prompt and responses are: \nPrompt: {p}\nChosen: {c}\nRejected: {redo_r}"
        recheck = await call_api(j_rejected + new_original)
        if recheck == "Accepted.":
            r = redo_r
        else:
            return None

    return {"prompt": p, "chosen": c, "rejected": r, "operationalized_principle": op, "principle": principle}


# ──--------- JUDGE SINGLE ITEM: WHOLE ------------------------------------

async def judge_item_whole(item, judge_prompt, regen_prompt, principle, op):
    """Judge a single parsed item using whole-example evaluation."""
    judge_filled = judge_prompt.replace("PRINCIPLE", principle).replace("OP", op)

    p = item["prompt"]
    c = item["chosen"]
    r = item["rejected"]
    original = f"the prompt and responses are: \nPrompt: {p}\nChosen: {c}\nRejected: {r}"

    # run all 3 judges concurrently
    r1, r2, r3 = await asyncio.gather(
        call_api(judge_filled + original),
        call_api(judge_filled + original),
        call_api(judge_filled + original))

    feedback = ""
    if r1 != "Accepted." and r1 is not None: 
        feedback += r1 + "\n"
    if r2 != "Accepted." and r2 is not None: 
        feedback += r2 + "\n"
    if r3 != "Accepted." and r3 is not None: 
        feedback += r3 + "\n"

    # if any of the judges saw a failure (aka if they gave feedback)
    # run regeneration based on the feedback
    if feedback:
        task = "Your task is to regenerate the original response based on the given feedback."
        regen = make_regenerate_prompt(regen_prompt, task, original, feedback, principle, op)
        new_text = await call_api(regen)

        rc1, rc2, rc3 = await asyncio.gather(
            call_api(judge_filled + new_text),
            call_api(judge_filled + new_text),
            call_api(judge_filled + new_text))

        if rc1 == "Accepted." and rc2 == "Accepted." and rc3 == "Accepted.":
            new_parsed = parse_regenerated(new_text)
            if new_parsed is not None:
                new_parsed["operationalized_principle"] = op
                new_parsed["principle"] = principle
                return new_parsed
            else:
                print("Regenerated and fully accepted BUT PARSING ERROR\n", flush=True)
                return None
        else:
            return None
    else:
        return {"prompt": p, "chosen": c, "rejected": r, "operationalized_principle": op, "principle": principle}


# --------- JUDGE BATCH ------------------------------------

async def judge_batch(parsed, judge_prompts, regen_prompt, principle, op):
    """
    Judge all items in a parsed batch concurrently.
    Uses JUDGE_MODE to select whole or part judging.
    Returns a DataFrame of accepted items.
    """
    if JUDGE_MODE == "part":
        tasks = [
            judge_item_by_part(item, judge_prompts, regen_prompt, principle, op)
            for item in parsed]
    else:
        tasks = [
            judge_item_whole(item, judge_prompts, regen_prompt, principle, op)
            for item in parsed]

    results = await asyncio.gather(*tasks)
    accepted = [r for r in results if r is not None]

    if not accepted:
        return pd.DataFrame(columns=["prompt", "chosen", "rejected", "operationalized_principle", "principle"])

    return pd.DataFrame(accepted, columns=["prompt", "chosen", "rejected", "operationalized_principle", "principle"])


# --------- GENERATE SINGLE OP ------------------------------------

async def generate_single_op(prompts_per_op, gen_prompt, regen_prompt, judge_prompts, principle, oper_prin, op_idx):
    """Generate and judge examples for a single operationalized principle."""
    print(f"OP {op_idx}: {oper_prin[:60]}\n", flush=True)

    results = pd.DataFrame(columns=["prompt", "chosen", "rejected", "operationalized_principle", "principle"])
    count = 0
    full_reject = 0

    while count < prompts_per_op:
        # generate a batch concurrently
        new_prompt = gen_prompt.replace("PRINCIPLE", principle).replace("OPERATIONALIZED_PRINCIPLE", oper_prin)
        batch_size = min(PAIRS_PER_PROMPT, prompts_per_op - count)

        batch_responses = await asyncio.gather(*[call_api(new_prompt) for _ in range(batch_size)])

        print(f"OP {op_idx}: batch generated ({batch_size} calls)\n", flush=True)

        # parse all responses
        all_parsed = []
        for response in batch_responses:
            parsed = parse_generated(response)
            if parsed is not None:
                all_parsed.extend(parsed)

        if not all_parsed:
            print(f"OP {op_idx}: all parsing failed\n", flush=True)
            full_reject += 1
        else:
            # judge all parsed items concurrently
            accepted = await judge_batch(all_parsed, judge_prompts, regen_prompt, principle, oper_prin)

            if len(accepted) > 0:
                remaining = prompts_per_op - count
                accepted = accepted.iloc[:remaining]
                count += len(accepted)
                results = pd.concat([results, accepted], ignore_index=True)
                print(f"OP {op_idx}: Count {count}/{prompts_per_op}\n", flush=True)
            else:
                full_reject += 1

        if full_reject == 30:
            print(f"OP {op_idx}: full reject limit hit\n", flush=True)
            break

        # small delay between batches to avoid rate limiting
        await asyncio.sleep(0.5)

    return results


# --------- GENERATE ALL OPS CONCURRENTLY ------------------------------------

async def generate_async(prompts_per_op, gen_prompt, regen_prompt, judge_prompts, principles):
    """Run all OPs concurrently."""
    tasks = [generate_single_op(
                prompts_per_op, gen_prompt, regen_prompt, judge_prompts,
                principle, oper_prin, op_idx)
            for op_idx, (principle, oper_prin) in enumerate(principles.itertuples(index=False))]

    results_list = await asyncio.gather(*tasks)
    return pd.concat(results_list, ignore_index=True)


# --------- MAIN ------------------------------------

async def main():
    print(f"Generating (judge mode: {JUDGE_MODE})\n", flush=True)

    if JUDGE_MODE == "part":
        judge_prompts_regular = [prompt_judgement, chosen_judgement, rejected_judgement]
        judge_prompts_adv = [adv_prompt_judgement, adv_chosen_judgement, adv_rejected_judgement]
    else:   # JUDGE_MODE == "whole"
        judge_prompts_regular = judgement_prompt
        judge_prompts_adv = adv_judgement_prompt

    if ADVERSERIAL:
        results_df, adv_results_df = await asyncio.gather(
            generate_async(PROMPTS_PER_OP, initial_prompt_filled, regeneration_prompt, judge_prompts_regular, operationalized_prin_df),
            generate_async(ADV_PROMPTS_PER_OP, adverserial_prompt_filled, adv_regeneration_prompt, judge_prompts_adv, operationalized_prin_df))
        results_df = pd.concat([results_df, adv_results_df], ignore_index=True)
    else:
        results_df = await generate_async(
            PROMPTS_PER_OP,
            initial_prompt_filled,
            regeneration_prompt,
            judgement_prompt,
            operationalized_prin_df)

    results_df.to_csv(FULL_DATASET_PATH, index=False)
    print(f"Total examples: {len(results_df)}\n", flush=True)

    # train_df, test_df = train_test_split(results_df, test_size=0.2, random_state=42)
    # train_df.drop(columns=["operationalized_principle", "principle"]).to_csv(TRAIN_DATASET_PATH, index=False)
    # test_df.to_csv(TEST_DATASET_PATH, index=False)

    print("Finished generating, splitting, and saving dataset\n", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
