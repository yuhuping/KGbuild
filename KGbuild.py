from google import genai
import os
import json
from typing import Dict, List
from utils import * 
import logging

if True:# set log
    # 先创建日志目录
    log_dir = "./logs"
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        filename="./logs/KG_v1.3_build.log",
        filemode="a",
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )

    logger = logging.getLogger(__name__)
    logger.info("\n")
    logging.getLogger("google_genai.models").disabled = True
    for noisy in [
        "httpx",
    ]:
        logging.getLogger(noisy).disabled = True


def generate_entity_profile(llm, entity: str) -> Dict:
    """
    Generate entity-level metadata:
    id, name, aliases, domain, category, visual_features
    """
    prompt = build_entity_profile_prompt(entity)
    raw_output = call_gemini_api(llm, prompt)
    entity_profile = parse_entity_profile(raw_output=raw_output,entity=entity)
    return entity_profile

def generate_tier_knowledge(
    llm,
    entity: str,
    tier: str
) -> Dict:
    """
    Generate tier-specific knowledge (intro, facts, questions)
    """
    prompt = build_tier_prompt(entity=entity,tier=tier)
    raw_output = call_gemini_api(llm=llm,prompt=prompt)
    tier_data = parse_tier_output(
        raw_output=raw_output,
        entity=entity,
        tier=tier
    )
    return tier_data

def build_entity_object(llm, entity: str) -> Dict:
    """
    Build the final entity object matching entity_Example.json schema
    """
    # Basical entity profile
    entity_obj = generate_entity_profile(llm, entity)

    # Tier knowledge
    for tier in ["tier1", "tier2", "tier3"]:
        entity_obj[tier] = generate_tier_knowledge(
            llm=llm,
            entity=entity,
            tier=tier
        )
        
    return entity_obj

import time
def main():
    llm = init_langchain_client()
    domain_entities = load_domain_entities("config.json")

    for domain, entities in domain_entities.items():
        logger.info(f"Processing domain: {domain}")
        output_file = f"./raw/{domain}.json"

        # 如果文件已存在，先读入（支持断点续跑）
        if os.path.exists(output_file):
            with open(output_file, "r", encoding="utf-8") as f:
                try:
                    domain_results = json.load(f)
                except json.JSONDecodeError:
                    domain_results = []
        else:
            domain_results = []
        # 已生成实体集合（防重复）
        existing_entities = {
            item.get("name", "").lower()
            for item in domain_results
            if isinstance(item, dict)
        }

        for entity in entities:
            if entity.lower() in existing_entities:
                continue

            logger.info(f"[INFO] Generating knowledge for entity: {entity}")
            try:
                entity_knowledge = build_entity_object(
                    llm=llm,
                    entity=entity
                )
            except Exception as e:
                logger.error(f"[ERROR] Failed to generate {entity}: {e}")
                continue

            # 立刻追加并写入文件
            domain_results.append(entity_knowledge)
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(domain_results, f, ensure_ascii=False, indent=2)
            logger.info(f"[INFO] Saved {entity} to {output_file}")
        logger.info(f"[INFO] Domain {domain} completed.")

    logger.info("\n[INFO] All domains processed.")

if __name__ == "__main__":
    main()