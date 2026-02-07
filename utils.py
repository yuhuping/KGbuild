import os
import re
import json
import logging
from typing import Dict, List, Any
from langchain_google_genai import ChatGoogleGenerativeAI

# Import prompts
from prompt import (
    get_entity_profile_template,
    get_tier_knowledge_template
)

# Configure logging
logger = logging.getLogger(__name__)

# ==============================================================================
# LLM Initialization & Interaction
# ==============================================================================

def init_langchain_client(model_name: str = "gemini-2.5-pro") -> ChatGoogleGenerativeAI:
    """
    Initialize LangChain Gemini client.
    
    Args:
        model_name: The name of the model to use (default: gemini-2.5-pro)
    
    Returns:
        ChatGoogleGenerativeAI instance
    """
    # Try to get credentials from environment or default location
    credentials_path = os.environ.get('GOOGLE_APPLICATION_CREDENTIALS')
    if credentials_path and not os.environ.get('GOOGLE_APPLICATION_CREDENTIALS_SET'):
        os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = credentials_path
        os.environ['GOOGLE_APPLICATION_CREDENTIALS_SET'] = '1'
        
    # Initialize client using ADC (Application Default Credentials)
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=None,  # Use ADC
        project="elaborate-baton-480304-r8",
        location="us-central1"
        # temperature=0.7,
        # max_output_tokens=8192
    )
    return llm

def call_gemini_api(llm, prompt: str) -> str:
    """
    Call Gemini API via LangChain.
    """
    try:
        response = llm.invoke(prompt)
        return response.content
    except Exception as e:
        logger.error(f"Failed to call Gemini API via LangChain: {e}")
        raise

# ==============================================================================
# JSON Parsing & Handling
# ==============================================================================

def extract_json_block(text: str) -> str:
    """
    Extract the first valid JSON block ({...}) from text.
    Removes markdown code fences.
    """
    # Remove markdown fences
    text = re.sub(r"```json|```", "", text).strip()

    # Find first JSON object
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("No JSON object found in text")

    json_str = match.group(0)
    
    # Common fixes
    # 1. Fix smart quotes
    json_str = json_str.replace("“", "\"").replace("”", "\"")
    
    # 2. Remove trailing commas before closing braces/brackets
    json_str = re.sub(r",\s*([}\]])", r"\1", json_str)
    
    return json_str

def parse_json_safely(text: str) -> Dict[str, Any]:
    """
    Safely extract and parse JSON from text.
    """
    try:
        json_str = extract_json_block(text)
        return json.loads(json_str)
    except Exception as e:
        logger.warning(f"Failed to parse JSON: {e}")
        # Try direct parse if extraction failed but text might be pure JSON
        try:
            return json.loads(text)
        except:
            raise ValueError(f"Could not parse JSON from text: {e}")

# ==============================================================================
# Configuration Loading
# ==============================================================================

def load_domain_entities(config_path: str) -> Dict[str, List[Dict]]:
    """
    Load domain entity configurations from a JSON file.
    """
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

        domains = config.get("Domains", [])
        domain_entities = {}

        for domain in domains:
            key = f"{domain}_entity"
            entities = config.get(key, [])
            if entities:
                domain_entities[domain] = entities

        return domain_entities
    except Exception as e:
        logger.error(f"Failed to load domain entities from {config_path}: {e}")
        return {}

# ==============================================================================
# Prompt Builders & Parsers (KG Construction)
# ==============================================================================

def build_entity_profile_prompt(entity: str) -> str:
    """Generate prompt for basic entity profile."""
    template = get_entity_profile_template()
    return template.format(entity=entity)

def build_tier_prompt(entity: str, tier: str) -> str:
    """
    Build a strict tier-specific prompt for child-facing knowledge generation.
    """
    template = get_tier_knowledge_template(tier)
    # The template returned by get_tier_knowledge_template has {entity} placeholder
    # because we used {{entity}} in the f-string in prompt.py.
    return template.format(entity=entity)

def parse_entity_profile(raw_output: str, entity: str) -> Dict:
    """
    Parse entity profile JSON.
    """
    try:
        data = parse_json_safely(raw_output)
        
    except Exception as e:
        raise ValueError(f"Failed to parse entity profile JSON for entity '{entity}': {e}")

    # Basic required fields with defaults
    profile = {
        "id": data.get("id", "").strip(),
        "name": data.get("name", entity.capitalize()),
        "aliases": data.get("aliases", []),
        "domain": data.get("domain", ""),
        "category": data.get("category", []),
        "visual_features": data.get("visual_features", {})
    }

    # Normalize ID
    if not profile["id"]:
        profile["id"] = entity.lower().replace(" ", "_")
    profile["id"] = profile["id"].lower()

    # Normalize aliases
    if isinstance(profile["aliases"], str):
        profile["aliases"] = [profile["aliases"]]
    profile["aliases"] = list(
        {a.strip().lower() for a in profile["aliases"] if a.strip()}
    )

    # Normalize category
    if isinstance(profile["category"], str):
        profile["category"] = [profile["category"]]
    profile["category"] = [
        c.strip().lower()
        for c in profile["category"]
        if isinstance(c, str) and c.strip()
    ]

    # Normalize visual_features
    vf = profile["visual_features"]

    def _listify(value):
        if isinstance(value, list):
            return [v.strip() for v in value if isinstance(v, str)]
        if isinstance(value, str) and value.strip():
            return [value.strip()]
        return []

    profile["visual_features"] = {
        "colors": _listify(vf.get("colors", [])),
        "shapes": _listify(vf.get("shapes", [])),
        "size": vf.get("size", "").strip(),
        "textures": _listify(vf.get("textures", [])),
        "distinctive_parts": _listify(vf.get("distinctive_parts", []))
    }

    return profile

def parse_tier_output(raw_output: str, entity: str, tier: str) -> Dict:
    """
    Parse tier-level knowledge (intro_templates, facts, questions).
    """
    tier = tier.lower()

    try:
        data = parse_json_safely(raw_output)
    except Exception as e:
        raise ValueError(f"Failed to parse {tier} output for entity '{entity}': {e}")

    parsed = {
        "intro_templates": [],
        "facts": [],
        "questions": []
    }

    # intro_templates
    intros = data.get("intro_templates", [])
    if isinstance(intros, list):
        parsed["intro_templates"] = [
            s.strip() for s in intros if isinstance(s, str) and s.strip()
        ]

    # facts
    facts = data.get("facts", [])
    if isinstance(facts, list):
        for idx, f in enumerate(facts, start=1):
            if not isinstance(f, dict):
                continue
            fact = {
                "id": f.get("id", f"{entity.lower().replace(' ', '_')}_{tier}_f{idx}"),
                "text": f.get("text", "").strip(),
                "category": f.get("category", "").strip().lower(),
                "wonder_score": f.get("wonder_score", 0)
            }
            if fact["text"]:
                parsed["facts"].append(fact)

    # questions
    questions = data.get("questions", [])
    if isinstance(questions, list):
        for idx, q in enumerate(questions, start=1):
            if not isinstance(q, dict):
                continue
            question = {
                "id": q.get("id", f"{entity.lower().replace(' ', '_')}_{tier}_q{idx}"),
                "text": q.get("text", "").strip(),
                "type": q.get("type", "").strip().lower(),
                "expected_answer": q.get("expected_answer", "").strip(),
                "hint": q.get("hint", "").strip()
            }
            if question["text"]:
                parsed["questions"].append(question)

    return parsed
