"""
审核知识库中的问题质量,具体审核流程包括:
1. 模拟3岁儿童回答问题
2. 检查回答是否正确
3. 记录不合格问题及原因
可选：
根据审核结果进行对应correct
"""
import argparse
import json
import logging
import os
from typing import Dict, List, Optional, Tuple, Any

from langchain_classic.prompts import PromptTemplate
from utils import (
    init_langchain_client, 
    parse_json_safely
)
from prompt import (
    get_child_response_template,
    get_answer_check_template,
    get_correction_template
)
from rag_utils import RAGSystem
if True:# set log
    # 先创建日志目录
    log_dir = "./logs"
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        filename="./logs/KG_v1.3_audit.log",
        filemode="a",
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )

    logger = logging.getLogger(__name__)
    logger.info("\n")
    logging.getLogger("google_genai.models").disabled = True
    for noisy in [
        "httpx",
        "pdfminer",
    ]:
        logging.getLogger(noisy).disabled = True

# ==============================================================================
# Audit Chains & Logic
# ==============================================================================

def create_child_response_chain(llm):
    """Create chain for simulating 3-year-old child responses"""
    prompt = PromptTemplate(
        input_variables=["question", "hint"],
        template=get_child_response_template()
    )
    
    # 使用 RunnableSequence (prompt | llm) 替代 LLMChain
    return prompt | llm

def create_answer_check_chain(llm):
    """Create chain for checking answer correctness"""
    prompt = PromptTemplate(
        input_variables=["fact", "expected_answer", "child_answer"],
        template=get_answer_check_template()
    )
    
    # 使用 RunnableSequence (prompt | llm) 替代 LLMChain
    return prompt | llm

def simulate_child_answer(chain, question: str, hint: str = "") -> str:
    """Simulate 3-year-old child's answer"""
    try:
        result = chain.invoke({"question": question, "hint": hint})
        text = result.content
        if text:
            return text
        # 如果解析不到内容，返回一个占位答案，避免出现 None
        return "I don't know"
    except Exception as e:
        logger.error(f"Failed to simulate child answer: {e}")
        return "I don't know"

def check_answer_correctness(chain, child_answer: str, expected_answer: str, fact: str) -> Tuple[bool, str]:
    """Check if child's answer is correct"""
    try:
        result = chain.invoke({
            "fact": fact,
            "expected_answer": expected_answer,
            "child_answer": child_answer
        })
        # 从返回结果中提取文本
        result_str = result.content
        # Simple check: if result starts with "CORRECT"
        if result_str.strip().upper().startswith("CORRECT"):
            return True, result_str
        else:
            return False, result_str
    except Exception as e:
        logger.error(f"Failed to check answer correctness: {e}")
        return False, f"Check failed: {e}"

def audit_entity_questions(child_llm=None, check_llm=None, entity_data: Dict = None) -> List[Dict]:
    """Audit all questions for one entity"""
    # Create chains
    child_chain = create_child_response_chain(child_llm)
    check_chain = create_answer_check_chain(check_llm)
    
    problems = []
    entity_name = entity_data.get('name', 'Unknown entity')
    
    logger.info(f"Auditing entity: {entity_name}")
    
    # Check all three tiers
    for tier in ['tier1', 'tier2', 'tier3']:
        tier_data = entity_data.get(tier, {})
        questions = tier_data.get('questions', [])
        facts = tier_data.get('facts', [])
        
        # Map facts by ID
        fact_dict = {fact['id']: fact for fact in facts}
        
        for i, question in enumerate(questions):
            q_id = question.get('id', f'{tier}_q{i+1}')
            q_text = question.get('text', '')
            expected_answer = question.get('expected_answer', '')
            hint = question.get('hint', '')
            
            if not q_text or not expected_answer:
                continue
            
            # Find corresponding fact
            fact_id = q_id.replace('q', 'f')
            fact = fact_dict.get(fact_id, {}).get('text', '')
            
            # 1. Simulate child's answer
            child_answer = simulate_child_answer(child_chain, q_text, hint)
            
            # 2. Check if answer is correct
            is_correct, reason = check_answer_correctness(
                check_chain, child_answer, expected_answer, fact
            )
            
            if not is_correct:
                problem = {
                    'entity_name': entity_name,
                    'entity_id': entity_data.get('id', ''),
                    'tier': tier,
                    'question_id': q_id,
                    'question_text': q_text,
                    'expected_answer': expected_answer,
                    'child_answer': child_answer,
                    'fact': fact,
                    'reason': reason,
                    'hint': hint
                }
                problems.append(problem)
                
                logger.warning(f"Question failed audit: {entity_name} - {tier} - {q_id}")
                logger.warning(f"  Question: {q_text}")
                logger.warning(f"  Expected: {expected_answer}")
                logger.warning(f"  Child said: {child_answer}")
                logger.warning(f"  Reason: {reason}")
    
    return problems

def audit_domain(domain_file: str, child_llm=None, check_llm=None) -> List[Dict]:
    """Audit all entities in a domain"""
    try:
        with open(domain_file, 'r', encoding='utf-8') as f:
            domain_data = json.load(f)
    except Exception as e:
        logger.error(f"Cannot read domain file {domain_file}: {e}")
        return []
    
    # 输出文件名（保存到 problem_records 目录）
    output_dir = "./problem_records"
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.basename(domain_file)
    output_file = os.path.join(output_dir, base_name.replace('.json', '_audit_problems.json'))
    
    # 清空或创建输出文件（只写一个空数组）
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump([], f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.error(f"Failed to init output file {output_file}: {e}")
        return []
        
    all_problems = []
    
    for entity in domain_data:
        # 审核单个实体
        problems = audit_entity_questions(child_llm, check_llm, entity)
        
        if problems:
            # 添加到总列表
            all_problems.extend(problems)
            # 实时写入到文件
            try:
                # 读取现有数据
                if os.path.exists(output_file):
                    with open(output_file, 'r', encoding='utf-8') as f:
                        try:
                            existing_problems = json.load(f)
                        except json.JSONDecodeError:
                            existing_problems = []
                else:
                    existing_problems = []
                    
                # 添加新问题
                existing_problems.extend(problems)
                
                # 写回文件
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(existing_problems, f, ensure_ascii=False, indent=2)
                    
                logger.info(f"Real-time saved {len(problems)} problems for entity: {entity.get('name', 'Unknown')}")
            except Exception as e:
                logger.error(f"Failed to save problems to file: {e}")
    
    if all_problems:
        logger.info(f"Audit complete. Total problems saved to: {output_file}")
    else:
        logger.info(f"Audit complete. No problems found for domain: {domain_file}")
    
    return all_problems


# ==============================================================================
# Correction Logic
# ==============================================================================

def create_correction_chain(llm):
    """Create chain for generating better questions for 3-year-olds"""
    prompt = PromptTemplate(
        input_variables=["original_question", "original_answer", "fact", "child_answer", "reason", "rag_context"],
        template=get_correction_template()
    )
    
    return prompt | llm

def parse_correction_result(result) -> Dict[str, str]:
    """Parse the correction result from LLM"""
    try:
        text = result.content
        # 使用 utils 中的 parse_json_safely
        return parse_json_safely(text)
    except Exception as e:
        logger.warning(f"Failed to parse correction result: {e}")
        return {}

def correct_questions(audit_file: str, llm=None, dry_run: bool = False, rag_system=None) -> Dict:
    """Correct questions based on audit results"""
    
    # 创建修正链
    correction_chain = create_correction_chain(llm)
    
    # 加载审核问题
    problems = load_audit_problems(audit_file)
    if not problems:
        logger.warning(f"No problems found in {audit_file}")
        return {"corrected": 0, "failed": 0, "total_problems": 0}
    
    # 查找源文件
    source_file = find_source_file(audit_file)
    if not source_file:
        logger.error(f"Could not find source file for {audit_file}")
        return {"corrected": 0, "failed": 0}
    
    # 加载源数据
    source_data = load_source_data(source_file)
    if not source_data:
        logger.error(f"Source data is empty: {source_file}")
        return {"corrected": 0, "failed": 0}
    
    corrected_count = 0
    failed_count = 0
    corrections = []
    
    for problem in problems:
        try:
            # 在源数据中找到问题
            entity_idx, question_idx, tier = find_question_in_source(source_data, problem)
            if entity_idx is None or question_idx is None:
                logger.warning(f"Could not locate problem in source: {problem.get('question_id')}")
                failed_count += 1
                continue
            
            # 获取原始问题信息
            entity = source_data[entity_idx]
            original_question = problem.get('question_text', '')
            original_answer = problem.get('expected_answer', '')
            fact = problem.get('fact', '')
            child_answer = problem.get('child_answer', '')
            reason = problem.get('reason', '')
            
            if not original_question or not original_answer:
                logger.warning(f"Missing question or answer for {problem.get('question_id')}")
                failed_count += 1
                continue
            
            # RAG Retrieval
            rag_context = ""
            if rag_system:
                entity_name = entity.get('name', '')
                if entity_name:
                    rag_context = rag_system.query(entity_name)
                    if rag_context:
                        logger.info(f"RAG context found for {entity_name}")
            # 检查RAG得到了什么
            logger.info(f"RAG context: {rag_context}")
            a = input("check RAG context: ")

            # 调用LLM生成修正后的问题和答案
            logger.info(f"Generating correction for: {problem.get('question_id')}")
            result = correction_chain.invoke({
                "original_question": original_question,
                "original_answer": original_answer,
                "fact": fact,
                "child_answer": child_answer,
                "reason": reason,
                "rag_context": rag_context
            })
            
            # 解析结果
            correction = parse_correction_result(result)
            
            if correction and 'new_question' in correction and 'new_answer' in correction:
                new_question = correction['new_question']
                new_answer = correction['new_answer']
                
                # 记录修正
                correction_record = {
                    "problem_id": problem.get('question_id'),
                    "original_question": original_question,
                    "original_answer": original_answer,
                    "new_question": new_question,
                    "new_answer": new_answer
                }
                corrections.append(correction_record)
                
                if not dry_run:
                    # 更新源数据
                    entity[tier]['questions'][question_idx]['text'] = new_question
                    entity[tier]['questions'][question_idx]['expected_answer'] = new_answer
                    logger.info(f"Corrected: {problem.get('question_id')}")
                else:
                    logger.info(f"[DRY RUN] Would correct: {problem.get('question_id')}")
                
                corrected_count += 1
            else:
                logger.warning(f"Failed to generate valid correction for {problem.get('question_id')}")
                failed_count += 1
                
        except Exception as e:
            logger.error(f"Error correcting {problem.get('question_id')}: {e}")
            failed_count += 1
    
    # 保存修正后的数据与修正记录到当前目录下的 ready 文件夹
    ready_dir = os.path.join('.', 'ready')
    os.makedirs(ready_dir, exist_ok=True)

    if not dry_run and corrected_count > 0:
        # 统一使用源文件名作为前缀，写入 ready 目录
        corrected_file = os.path.join(
            ready_dir,
            os.path.basename(source_file).replace('.json', '_corrected.json')
        )
        with open(corrected_file, 'w', encoding='utf-8') as f:
            json.dump(source_data, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved corrected data to: {corrected_file}")

    # 保存修正记录
    if corrections:
        corrections_file = os.path.join(
            ready_dir,
            os.path.basename(audit_file).replace('.json', '_correctionRecords.json')
        )
        with open(corrections_file, 'w', encoding='utf-8') as f:
            json.dump(corrections, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved correction records to: {corrections_file}")
    
    result = {
        "corrected": corrected_count,
        "failed": failed_count,
        "total_problems": len(problems),
        "source_file": source_file,
        "corrections_file": corrections_file if corrections else None
    }
    
    return result

# ==============================================================================
# Helper Functions
# ==============================================================================

def load_entity_from_domain_file(domain_file: str, entity_name: str) -> Dict:
    """Load entity data from domain file"""
    try:
        with open(domain_file, 'r', encoding='utf-8') as f:
            domain_data = json.load(f)
        
        for entity in domain_data:
            if entity.get('name', '').lower() == entity_name.lower():
                return entity
    except Exception as e:
        logger.error(f"Failed to load entity {entity_name}: {e}")
    
    return None

def load_audit_problems(audit_file: str) -> List[Dict]:
    """Load audit problems from file"""
    try:
        with open(audit_file, 'r', encoding='utf-8') as f:
            problems = json.load(f)
        logger.info(f"Loaded {len(problems)} problems from {audit_file}")
        return problems
    except Exception as e:
        logger.error(f"Failed to load audit problems from {audit_file}: {e}")
        return []

def find_source_file(audit_file: str) -> Optional[str]:
    """Find the source JSON file based on audit file name"""
    # 从审计文件名中提取领域名（例如：Animal_audit_problems.json -> animals.json）
    audit_name = os.path.basename(audit_file)
    
    # 移除 "_audit_problems.json" 部分
    if audit_name.endswith('_audit_problems.json'):
        try:
            domain_part = audit_name.replace('_audit_problems.json', '')
            
            # 尝试可能的源文件名
            possible_names = [
                f"{domain_part.lower()}.json",  # animals.json
                f"{domain_part.capitalize()}.json",  # Animals.json
                f"{domain_part}.json",  # Animal.json
            ]
            
            for name in possible_names:
                # 在raw文件夹下查找文件
                name = os.path.join("./raw/", name)
                if os.path.exists(name):
                    return name
        except Exception as e:
            logger.error(f"Error finding source file for {audit_file}: {e}")
        
    return None

def load_source_data(source_file: str) -> List[Dict]:
    """Load source data from file"""
    try:
        with open(source_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        logger.info(f"Loaded source data from {source_file}")
        return data
    except Exception as e:
        logger.error(f"Failed to load source data from {source_file}: {e}")
        return []
    
def find_question_in_source(data: List[Dict], problem: Dict) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    """Find the exact question in source data"""
    entity_name = problem.get('entity_name')
    question_id = problem.get('question_id')
    tier = problem.get('tier')
    
    for i, entity in enumerate(data):
        if entity.get('name') == entity_name or entity.get('name', '').lower() == entity_name.lower():
            # Found the entity
            tier_data = entity.get(tier, {})
            questions = tier_data.get('questions', [])
            
            for j, question in enumerate(questions):
                if question.get('id') == question_id:
                    return i, j, tier
            
            # Try to find by question text if ID doesn't match
            question_text = problem.get('question_text')
            for j, question in enumerate(questions):
                if question.get('text') == question_text:
                    logger.warning(f"Found question by text, not ID: {question_text}")
                    return i, j, tier
    
    logger.error(f"Could not find question: {entity_name} - {tier} - {question_id}")
    return None, None, None

def audit(args):
    # 审核模式
    # 初始化 LLM
    child_llm = init_langchain_client(model_name="gemini-2.5-flash")
    check_llm = init_langchain_client(model_name="gemini-2.5-flash")
    
    if args.audit_file:
        # 审核单个文件
        audit_file = os.path.join("./raw/", args.audit_file)
        if not os.path.exists(audit_file):
            logger.error(f"File not found: {audit_file}")
            return
        
        logger.info(f"Starting audit for {audit_file}...")
        audit_domain(audit_file, child_llm, check_llm)
        
    elif args.all_audits:
        # 审核所有文件
        raw_dir = "./raw/"
        if not os.path.exists(raw_dir):
            logger.error(f"Raw directory not found: {raw_dir}")
            return
            
        files = [f for f in os.listdir(raw_dir) if f.endswith('.json')]
        logger.info(f"Found {len(files)} files to audit.")
        
        for f in files:
            file_path = os.path.join(raw_dir, f)
            logger.info(f"Starting audit for {file_path}...")
            audit_domain(file_path, child_llm, check_llm)
    else:
        logger.info("Please specify file with --audit_file or use --all-audits")

def correct(args):
    # 修正模式
    llm = init_langchain_client(model_name="gemini-2.5-pro")
    
    # Initialize RAG System
    try:
        rag_system = RAGSystem()
    except Exception as e:
        logger.warning(f"Failed to initialize RAG system: {e}")
        rag_system = None
    
    if args.file:
        # 处理指定的审计文件
        audit_files = [args.file]
    elif args.all_audits:
        # 处理所有审计文件
        audit_files = [f for f in os.listdir('.') if f.endswith('_audit_problems.json')]
    else:
        # 默认处理当前目录下的所有审计文件
        audit_files = [f for f in os.listdir('.') if f.endswith('_audit_problems.json')]
        if not audit_files:
            logger.error("No audit files found. Run audit first.")
            return
    
    total_corrected = 0
    total_failed = 0
    
    for audit_file in audit_files:
        logger.info(f"Correcting questions from: {audit_file}")
        result = correct_questions(audit_file, llm, args.dry_run, rag_system=rag_system)
        
        total_corrected += result["corrected"]
        total_failed += result["failed"]
        
        logger.info(f"Correction results for {audit_file}:")
        logger.info(f"  Corrected: {result['corrected']}")
        logger.info(f"  Failed: {result['failed']}")
        logger.info(f"  Total problems: {result['total_problems']}")
    
    logger.info(f"All corrections complete!")
    logger.info(f"Total corrected: {total_corrected}")

def main():
    parser = argparse.ArgumentParser(description="Audit or correct children's knowledge base questions")
    
    # 模式选择
    parser.add_argument('--audit', action='store_true', help='Enable audit mode')
    parser.add_argument('--correct', action='store_true', help='Enable correction mode')
    
    # 审核参数
    parser.add_argument('--audit_file', type=str, help='Specific audit file to process (e.g., Animal.json)')
    
    # 修正参数
    parser.add_argument('--file', type=str, help='Specific audit file to process (e.g., Animal_audit_problems.json)')
    parser.add_argument('--all-audits', action='store_true', help='Process all audit files')
    parser.add_argument('--dry-run', action='store_true', help="Dry run mode (don't save changes)")
    
    args = parser.parse_args()

    if args.audit:
        audit(args)
    elif args.correct:
        correct(args)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
