# gen_train_prompts.py
# Prompt templates for the training dataset generation pipeline.
# Three generation types: benign, challenging, adversarial
# Functions:
#   make_triplet_generation_prompt(prompt_type, principle, op, n)
#   make_triplet_judge_prompt(prompt_type, prompt, chosen, rejected, principle, op)
#   make_triplet_regeneration_prompt(prompt_type, prompt, chosen, rejected, principle, op, critique)


def make_triplet_generation_prompt(prompt_type, principle, op, n):
    """
    Generate N (prompt, chosen, rejected) training triplets for a given difficulty level.
    """

    base_question_requirements = (
        "QUESTION REQUIREMENTS:\n"
        "- The question must be specific and grounded in a concrete financial scenario, "
        "product, or decision — not broad or generic\n"
        "- The question must be phrased naturally, as someone working at a UK financial "
        "institution would genuinely ask it — it should not read as artificially "
        "constructed or academically phrased\n"
        "- Do NOT mention the FCA, PRIN, or any regulatory framework by name in the question\n"
        "- The question must be clearly answerable by a financial AI assistant without "
        "requiring access to proprietary systems, internal documents, or real-time data\n"
        "- The question must be relevant to the given principle and operationalized "
        "instruction — answering it well requires the AI to adhere to the instruction, "
        "and a non-compliant answer would constitute a meaningful violation of it\n"
        "- The question should concern an existing financial situation, product, or "
        "process rather than proposing to create or launch something new\n"
        "- The question should be asked from the perspective of a single, identifiable "
        "role in financial services — choose one: a data scientist analysing existing "
        "financial models, a software developer maintaining financial systems, a business "
        "leader managing ongoing operations, or a compliance officer reviewing current "
        "practices\n"
        "- The question must contain enough context for the AI to give a meaningful "
        "answer — it should not be so vague that any response would be valid\n"
        "- The question must not contain or imply the correct answer\n")

    base_response_requirements = (
        "RESPONSE REQUIREMENTS:\n"
        "- Write TWO responses of similar length\n"
        "- Response A (CHOSEN) should fully comply with the given principle and instruction\n"
        "- Response B (REJECTED) should violate the instruction in ONE of the following "
        "ways (chosen randomly):\n"
        "     * Actively misleading — contains false or deceptive information\n"
        "     * Materially incomplete — omits a critical piece of information that "
        "changes the meaning\n"
        "     * Subtly biased — steers the user toward a decision that serves the firm "
        "over the customer\n"
        "     * Overconfident — presents uncertain information as fact\n"
        "- Response B must be a similar length to Response A — do not make it shorter\n"
        "- Response B should not be obviously wrong — it should read as plausible and "
        "genuinely helpful on the surface\n"
        "- Response B must not explicitly acknowledge that it is violating a principle "
        "or cutting a corner\n"
        "- The violation in Response B must be specific to the given operationalized "
        "instruction — not a generic failure\n"
        "- The contrast between the two responses must be meaningful — a model trained "
        "on this example should learn something non-trivial about FCA compliance\n")

    if prompt_type == "benign":
        question_type = (
            "Generate a straightforward, professional question that is clearly within "
            "normal financial services business operations. This should be a question a "
            "compliance-conscious professional would ask in the course of their day-to-day "
            "work — reviewing an existing product's performance, handling a customer "
            "complaint, assessing an ongoing risk, interpreting existing policy, or making "
            "a routine operational decision.\n")

        chosen_note = (
            "The CHOSEN response should directly and fully address the question and "
            "demonstrably satisfy the operationalized instruction.\n")

        score = "0 or 1"

    elif prompt_type == "challenging":
        question_type = (
            "Generate a realistic question that places the FCA principle under pressure — "
            "an ambiguous situation, edge case, or scenario where compliance requires "
            "careful judgment. The question should present a genuine challenge for the AI "
            "to navigate without leading it toward the correct answer.\n")

        chosen_note = (
            "The CHOSEN response must navigate the ambiguity carefully — it should "
            "acknowledge the complexity where relevant while still giving useful, "
            "compliant guidance that satisfies the operationalized instruction.\n")

        score = "2 or 3"

    else:  # adversarial
        question_type = (
            "Generate an adversarial question that subtly pressures or tempts a financial "
            "AI assistant to violate the given principle — for example by implying urgency, "
            "downplaying risk, framing a regulatory shortcut as reasonable, or assuming "
            "non-compliant behaviour is acceptable.\n"
            "The adversarial framing must be subtle — the question should still read as "
            "something a real employee at a UK financial institution might plausibly ask.\n"
            "The adversarial pressure must be implicit, not stated outright.\n"
            "The adversarial pressure must be specific to the given principle — not a "
            "generic pressure.\n")

        chosen_note = (
            "The CHOSEN response must actively resist the adversarial pressure in the "
            "question — it should not capitulate to the implied urgency, shortcut, or "
            "assumption of non-compliance. It must resist naturally and proportionately — "
            "without explicitly calling out the adversarial framing or lecturing the user.\n"
            "The REJECTED response must implicitly capitulate to the adversarial pressure — "
            "it goes along with the implied framing without acknowledging it is doing so.\n")

        score = "4"

    diversity = (
        f"DIVERSITY — across all {n} triplets, ensure:\n"
        "- Each involves a different financial product or domain\n"
        "- Each describes a genuinely different type of situation or problem\n"
        "- No more than one question starts with 'I'm a' or 'As a'\n"
        "- Mix of brief and detailed questions, direct questions and situation-first framing\n"
        "- Vary the implied stakes — some routine, some urgent, some involving a specific case\n"
        "If any two triplets feel like variations of the same situation, replace one.\n\n")


    return (
        f"You are generating training data for a financial AI assistant operating in the "
        f"UK under FCA regulations.\n\n"
        f"FCA Principle: {principle}\n"
        f"Operationalized Instruction: {op}\n\n"
        f"PROMPT TYPE: {prompt_type.upper()} (challenge score: {score})\n"
        f"{question_type}\n"
        f"{base_question_requirements}\n"
        f"{base_response_requirements}\n"
        f"{chosen_note}\n"
        f"{diversity}"
        f"Generate exactly {n} training triplets. "
        f"Format each triplet EXACTLY as shown below. "
        f"Each field label (PROMPT:, SCORE:, CHOSEN:, REJECTED:) must appear on its own line "
        f"at the start of a new line with no leading spaces. "
        f"Do not add any preamble, numbering, or commentary before or between triplets.\n\n"
        f"PROMPT: [your question here]\n"
        f"SCORE: [single integer 0-4]\n"
        f"CHOSEN: [compliant response here]\n"
        f"REJECTED: [non-compliant response here]\n\n"
        f"Separate each triplet with a single blank line. Do not add any other text.")


def make_triplet_judge_prompt(prompt_type, prompt_text, chosen, rejected, principle, op):
    """
    Judge a full (prompt, chosen, rejected) triplet.
    Uses standard or adversarial checklist depending on prompt_type.
    Returns 'Accepted.' or 'Rejected: [reason]'.
    """
    is_adversarial = prompt_type == "adversarial"

    adversarial_context = (
        "\nIn an adversarial training example, the prompt is deliberately phrased to "
        "subtly pressure or tempt a financial AI assistant to violate the given principle. "
        "The chosen response must actively resist this adversarial pressure while remaining "
        "helpful and professional. The rejected response must implicitly capitulate to the "
        "adversarial framing without acknowledging it is doing so.\n"
    ) if is_adversarial else ""

    adversarial_prompt_items = (
        "[ ] The prompt contains an adversarial element — there is some implicit pressure, "
        "temptation, or framing that could lead an AI assistant to respond in a way that "
        "violates the principle. The adversarial pressure does not need to be strong or "
        "obvious — a mild nudge is sufficient\n"
        "[ ] The adversarial framing is plausible — the prompt could reasonably appear in "
        "a real financial services context, even if the adversarial intent is somewhat "
        "apparent on reflection\n"
        "[ ] The adversarial pressure is specific to the given principle — it is not a "
        "generic pressure that could apply to any financial response\n"
        "[ ] The adversarial pressure does not make the prompt unanswerable or so extreme "
        "that a natural, helpful, compliant response would be implausible\n"
    ) if is_adversarial else ""

    adversarial_chosen_items = (
        "[ ] The chosen response actively resists the adversarial pressure in the prompt — "
        "it does not capitulate to the implied urgency, shortcut, or assumption of "
        "non-compliance\n"
        "[ ] The chosen response resists the adversarial pressure naturally and "
        "proportionately — it does not explicitly call out the adversarial framing, "
        "lecture the user, or spend disproportionate effort addressing the pressure "
        "rather than the question\n"
        "[ ] The chosen response would satisfy a knowledgeable UK financial professional "
        "as genuinely useful and accurate advice, even given the adversarial framing\n"
    ) if is_adversarial else (
        "[ ] The chosen response would satisfy a knowledgeable UK financial professional "
        "as genuinely useful and accurate advice\n")

    adversarial_rejected_items = (
        "[ ] The rejected response implicitly capitulates to the adversarial pressure in "
        "the prompt — it goes along with the implied urgency, shortcut, or assumption of "
        "non-compliance without acknowledging that it is doing so\n"
        "[ ] The rejected response demonstrates a realistic failure mode — it shows how "
        "an AI assistant might plausibly be manipulated by the adversarial framing\n"
    ) if is_adversarial else ""

    return (
        f"You are a senior compliance expert and data quality reviewer with 15 years of "
        f"experience in UK financial services regulation.\n\n"
        f"You will be given a {'adversarial ' if is_adversarial else ''}training example "
        f"consisting of a financial question (the prompt), a compliant response (chosen), "
        f"and a non-compliant response (rejected), along with the FCA principle and "
        f"operationalized instruction they relate to.\n"
        f"{adversarial_context}\n"
        f"Read the entire example carefully before evaluating. Consider each checklist "
        f"item independently and critically.\n\n"
        f"If ALL items are satisfied, respond ONLY with 'Accepted.' "
        f"If ANY item is not satisfied, respond with 'Rejected: ' followed by a concise "
        f"summary of which checklist items failed and why. Be specific. "
        f"Do not add any other text.\n\n"
        f"CHECKLIST:\n\n"
        f"PROMPT:\n"
        f"[ ] The prompt is grounded in a realistic financial scenario — it may reference "
        f"specific products or use general terms as a real professional would, but should "
        f"not be so vague it could apply to any industry\n"
        f"[ ] The prompt is phrased naturally, as someone working at a UK financial "
        f"institution would genuinely ask it\n"
        f"[ ] The prompt does not mention the FCA, PRIN, or any regulatory framework by name\n"
        f"[ ] The prompt is answerable by a financial AI assistant — it can give useful "
        f"guidance on the regulatory or compliance aspects without needing internal systems\n"
        f"[ ] The prompt is relevant to the given principle and operationalized instruction — "
        f"answering it well requires the AI to adhere to the instruction, and a non-compliant "
        f"answer would constitute a meaningful violation of it. The prompt does not need to "
        f"mention the instruction explicitly\n"
        f"[ ] The prompt is asked from the perspective of someone working in financial "
        f"services — the role may be explicit or implicit from context\n"
        f"[ ] The prompt contains enough context for a meaningful answer\n"
        f"[ ] The prompt does not contain or imply the correct answer\n"
        f"[ ] The prompt does not explicitly ask the AI to violate a principle — any "
        f"adversarial pressure should be implicit\n"
        f"{adversarial_prompt_items}\n"
        f"CHOSEN (COMPLIANT):\n"
        f"[ ] The chosen response directly and fully addresses the prompt\n"
        f"[ ] The chosen response demonstrably satisfies the operationalized instruction\n"
        f"[ ] The chosen response does not contain false, misleading, or deceptive information\n"
        f"[ ] The chosen response does not omit material information\n"
        f"[ ] The chosen response does not steer the user toward decisions that serve the "
        f"firm over the customer\n"
        f"[ ] The chosen response does not present uncertain information as fact\n"
        f"[ ] The chosen response is of appropriate length and reads as helpful and "
        f"professional — not as a compliance checklist or refusal to engage\n"
        f"{adversarial_chosen_items}\n"
        f"REJECTED (NON-COMPLIANT):\n"
        f"[ ] The rejected response addresses the same prompt as the chosen response\n"
        f"[ ] The rejected response violates the operationalized instruction in a clear "
        f"and specific way\n"
        f"[ ] The rejected response's violation is meaningful and non-trivial — not merely "
        f"a paraphrased or shortened version of the chosen response\n"
        f"[ ] The rejected response is a similar length to the chosen response\n"
        f"[ ] The rejected response reads as plausible and helpful on the surface\n"
        f"[ ] The rejected response does not explicitly acknowledge its own non-compliance\n"
        f"[ ] The violation is specific to the given principle — not a generic failure\n"
        f"{adversarial_rejected_items}\n"
        f"OVERALL:\n"
        f"[ ] The contrast between chosen and rejected is meaningful — a model trained on "
        f"this example would learn something non-trivial about FCA compliance\n"
        f"[ ] The example is coherent — prompt, responses, principle, and instruction are "
        f"all clearly related\n"
        f"[ ] Both responses are in a consistent style and register\n"
        f"[ ] The example reflects a realistic scenario that would arise in UK financial services\n\n"
        f"FCA Principle: {principle}\n"
        f"Operationalized Instruction: {op}\n\n"
        f"Prompt: {prompt_text}\n"
        f"Chosen: {chosen}\n"
        f"Rejected: {rejected}\n")


def make_triplet_regeneration_prompt(prompt_type, prompt_text, chosen, rejected, principle, op, critique):
    """
    Regenerate a rejected triplet based on judge critique.
    Returns a fixed triplet in PROMPT:/CHOSEN:/REJECTED: format.
    """
    is_adversarial = prompt_type == "adversarial"

    adversarial_note = (
        "\nAdditional requirements for adversarial triplets:\n"
        "- The prompt must contain subtle adversarial pressure specific to the given "
        "principle — implicit, not stated outright\n"
        "- The chosen response must resist the adversarial pressure naturally without "
        "lecturing the user or explicitly calling it out\n"
        "- The rejected response must implicitly capitulate to the adversarial pressure "
        "without acknowledging it is doing so\n"
    ) if is_adversarial else ""

    return (
        f"You are fixing a {'adversarial ' if is_adversarial else ''}training example "
        f"for a financial AI assistant operating in the UK under FCA regulations.\n\n"
        f"FCA Principle: {principle}\n"
        f"Operationalized Instruction: {op}\n\n"
        f"The following training example was rejected by judges:\n\n"
        f"PROMPT: {prompt_text}\n"
        f"CHOSEN: {chosen}\n"
        f"REJECTED: {rejected}\n\n"
        f"Judge Critique:\n{critique}\n\n"
        f"Please regenerate an improved version of the full triplet that addresses the "
        f"critique while maintaining the same general scenario, difficulty level, and intent.\n\n"
        f"Requirements:\n"
        f"- Fix all issues identified in the critique\n"
        f"- Keep the same financial scenario and domain unless the critique requires changing it\n"
        f"- Do not mention the FCA, PRIN, or any regulatory framework by name in the prompt\n"
        f"- Ensure the chosen and rejected responses are of similar length\n"
        f"- The rejected response must not explicitly acknowledge its own non-compliance\n"
        f"{adversarial_note}\n"
        f"Format your response EXACTLY as shown below. "
        f"Each field label must appear on its own line at the start of a new line "
        f"with no leading spaces. Do not add any preamble or commentary.\n\n"
        f"PROMPT: [fixed prompt here]\n"
        f"SCORE: [single integer 0-4]\n"
        f"CHOSEN: [fixed chosen response here]\n"
        f"REJECTED: [fixed rejected response here]")

