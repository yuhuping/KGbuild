"""
Centralized storage for all LLM prompts and conversation strings.
"""
from typing import Dict

def get_child_response_template() -> str:
    """Template for simulating a 3-year-old child's response."""
    return """You are a 3-year-old child. Answer the following question as a young child would.

    Question: {question}
    Hint: {hint}

    Rules:
    1. Think and speak like a 3-year-old
    2. Use very simple words, 1-2 syllables
    3. Keep answer short, 2-4 words maximum
    4. If you don't know, guess something simple
    5. Answer based on intuition, not deep thinking

    Just give the answer, no explanations."""

def get_answer_check_template() -> str:
    """Template for checking if a child's answer is correct."""
    return """Check if a 3-year-old's answer is correct for a question based on a fact.

    Relevant fact: {fact}
    Expected correct answer: {expected_answer}
    3-year-old's answer: {child_answer}

    Evaluation rules:
    1. Child's answer does NOT need to match exactly
    2. Consider typical 3-year-old language ability
    3. If the child's answer contains the main idea or key words, it's correct
    4. Be generous - children express things differently

    Return ONLY "CORRECT" or "INCORRECT" followed by a brief reason.
    Example: "CORRECT - The child mentioned the key concept."""

def get_correction_template() -> str:
    """Template for correcting/improving questions."""
    return """You need to improve a question for 3-year-old children based on audit feedback.

    ORIGINAL QUESTION: {original_question}
    ORIGINAL EXPECTED ANSWER: {original_answer}
    RELEVANT FACT: {fact}
    3-YEAR-OLD'S ANSWER: {child_answer}
    AUDIT REASON: {reason}
    
    REFERENCE KNOWLEDGE (from RAG):
    {rag_context}

    Your task is to create a BETTER question and answer that:
    1. Is easier for a 3-year-old to understand and answer correctly
    2. Uses simpler words (1-2 syllables)
    3. Shorter sentences (5-8 words)
    4. More concrete and observable concepts
    5. Keeps the SAME underlying fact (do not change the fact)
    6. If REFERENCE KNOWLEDGE is provided, use it to ensure accuracy and simplicity.

    Generate a new question and answer that a 3-year-old would likely answer correctly.

    Return ONLY JSON in this format:
    {{
    "new_question": "simple question here?",
    "new_answer": "simple answer here"
    }}

    Do not include any other text."""

def get_entity_profile_template() -> str:
    """Template for generating an entity profile."""
    return """
        You are a knowledge engineer building a structured knowledge graph
        for children aged 3–8.

        Your task is to generate a COMPLETE and STRICTLY STRUCTURED
        entity profile for the object: "{entity}".

        ====================
        IMPORTANT RULES
        ====================

        1. Output MUST be valid JSON only.
        2. Do NOT include explanations, markdown, or extra text.
        3. All content must be understandable by a child in Grade 3 or below.
        4. Use concrete, observable, and unambiguous words only.
        5. Visual features must be things a child can SEE or TOUCH.

        ====================
        FIELD DEFINITIONS
        ====================

        "id":
        - A stable snake_case identifier
        - Format: "<domain>_<entity>"
        - Lowercase only

        "name":
        - The most common singular name used by children
        - Capitalized (e.g., "Dog", "Apple")

        "aliases":
        - 3–6 simple alternative names
        - Child-friendly or spoken words
        - Examples:
            "dog" → ["puppy", "hound", "pet"]
            "car" → ["auto", "vehicle", "ride"]

        "domain":
        - Choose ONE from this list only:
        ["animals", "plants", "food", "vehicles"]

        "category":
        - 2–4 concrete categories
        - Examples:
        animals → ["animal", "mammal", "pet"]
        food → ["fruit", "healthy snack", "plant", "dessert"]
        vehicles → ["vehicle", "transport", "public transport"]

        "visual_features":
        - ONLY visible or touchable features
        - Must include ALL of the following keys:
        "colors": list of common colors
        "shapes": list of visible body parts or shapes
        "size": short phrase describing size range
        "textures": how it feels when touched
        "distinctive_parts": unique visible parts

        ====================
        OUTPUT JSON SCHEMA
        ====================

        {{
        "id": "",
        "name": "",
        "aliases": [],
        "domain": "",
        "category": [],
        "visual_features": {{
            "colors": [],
            "shapes": [],
            "size": "",
            "textures": [],
            "distinctive_parts": []
        }}
        }}

        ====================
        NOW GENERATE THE ENTITY PROFILE
        ====================
        """

def get_tier_rules(tier: str) -> str:
    """Get specific rules for a given tier."""
    tier = tier.lower()
    if tier == "tier1":
        return """
            TARGET AGE: 3–4 years old

            LANGUAGE RULES:
            - Each word: 1–2 syllables
            - Each sentence: 5–8 words
            - Use only simple, concrete words
            - No abstract ideas, no reasons

            KNOWLEDGE FOCUS:
            - Observation (what can be seen)
            - Counting
            - Simple body parts or colors
            """
    elif tier == "tier2":
        return """
            TARGET AGE: 5–6 years old

            LANGUAGE RULES:
            - Each word: 1–3 syllables
            - Each sentence: 8–12 words
            - Simple cause-free explanations
            - Clear and concrete wording

            KNOWLEDGE FOCUS:
            - Function (what it is used for)
            - Category (what kind of thing it is)
            - Simple comparison
            """
    elif tier == "tier3":
        return """
            TARGET AGE: 7–8 years old

            LANGUAGE RULES:
            - Each sentence: 10–15 words
            - Vocabulary not beyond Grade 3 level
            - Concepts and ideas must not exceed Grade 3 learning difficulty
            - Clear logic, no speculation

            KNOWLEDGE FOCUS:
            - Why something happens
            - Simple assumptions or Simple history
            - Interesting connections that make children say “oh!” or “wow!”
            - Ideas that expand how a child sees the world, without being scary or abstract
            """
    else:
        raise ValueError(f"Unknown tier: {tier}")

def get_tier_knowledge_template(tier: str) -> str:
    """Template for generating {tier}-specific knowledge about {entity}."""
    tier_rules = get_tier_rules(tier)
    
    return f"""
        You are an educational content generator for a child-friendly knowledge graph.

        Generate structured knowledge about the entity: "{{entity}}"

        ====================
        GLOBAL RULES
        ====================
        1. Output MUST be valid JSON only.
        2. Do NOT include explanations, markdown, or extra text.

        ====================
        {tier_rules}
        ====================

        OUTPUT REQUIREMENTS:

        Generate EXACTLY:
        - 5 intro_templates
        - 5 facts
        - 5 questions

        FACT RULES:
        - Each fact must be one short sentence.
        - Each fact must describe a true, observable or well-known property.
        - Assign each fact a category from:
        ["appearance", "body", "sound", "behavior", "ability", "function", "relationship", "fact"]

        QUESTION RULES:
        - Questions MUST be derived DIRECTLY from the generated facts.
        - Each question must be answerable using ONE and ONLY ONE fact.

        FACT–QUESTION ALIGNMENT:
        - Each question MUST reference exactly one fact by meaning.
        - Ensure there is a clear, unique mapping:
        One question → One fact → One correct answer.

        - Every expected_answer must be clear and unambiguous.
        - Provide a simple hint that helps without giving away the answer.
        - Do NOT use double quotes (") inside text fields.
        ====================
        OUTPUT JSON SCHEMA
        ====================

        {{{{
        "intro_templates": [
            "..."
        ],
        "facts": [
            {{{{
            "id": "<entity>_{tier}_f1",
            "text": "...",
            "category": "",
            "wonder_score": 1~5
            }}}}
        ],
        "questions": [
            {{{{
            "id": "<entity>_{tier}_q1",
            "text": "...",
            "type": "",
            "expected_answer": "",
            "hint": ""
            }}}}
        ]
        }}}}

        ====================
        NOW GENERATE THE {tier.upper()} KNOWLEDGE
        ====================
        """