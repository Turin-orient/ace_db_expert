"""
==============================================================================
ace_v5_1.py — ACE V5.1 Orchestrator (Adaptive Context & Scale-Ready)
==============================================================================

Khôi phục kiến trúc 3 Agents (Generator, Reflector, Curator) chuẩn:
- Generator: Sinh kết quả JSON từ Sandwich Prompt (Data + Adaptive Rules).
- Reflector Evaluator: Chấm điểm bằng log JSON + ground-truth offline.
- Curator Cronjob: Update rule metadata và prune định kì.
"""

import os
import json
import uuid
import re
from typing import Dict, List, Any
from dotenv import load_dotenv

# Re-use v4 infrastructure
from utils import initialize_clients, extract_answer
from llm import timed_llm_call
from eval.finance.data_processor import DataProcessor

# V5.1 Modules
from v5_1.database import get_engine_and_session
from v5_1.models import PlaybookRule, MemoryEmbedding, SystemConfig
from v5_1.retriever import AdaptiveRetriever, BiEncoderDB, CrossEncoderModel
from v5_1.prompt_assembler import PromptAssembler
from v5_1.lifecycle import AgenticLifecycleEngine

load_dotenv()


from sentence_transformers import SentenceTransformer, CrossEncoder

# =====================================================================
# Lớp Real DB và Reranker (Sử dụng PGVector & Model thật)
# =====================================================================

class PGVectorBiEncoder(BiEncoderDB):
    def __init__(self, db_session, embedder: SentenceTransformer):
        self.db = db_session
        self.embedder = embedder
    
    def search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        query_vector = self.embedder.encode(query).tolist()
        
        # Cosine similarity search via pgvector (<=>)
        # Exclude 'quarantine' rules from retrieval (graduated penalty system)
        search_results = self.db.query(MemoryEmbedding, PlaybookRule).join(
            PlaybookRule, MemoryEmbedding.rule_id == PlaybookRule.rule_id
        ).filter(
            PlaybookRule.lifecycle_status != 'quarantine'
        ).order_by(
            MemoryEmbedding.embedding.cosine_distance(query_vector)
        ).limit(top_k).all()
        
        results = []
        for mem, rule in search_results:
            results.append({
                "rule_id": str(rule.rule_id),
                "raw_content": rule.raw_content,
                "status": rule.lifecycle_status,
                "helpful_score": rule.helpful_score or 0,
                "harmful_score": rule.harmful_score or 0,
            })
        return results

class RealCrossEncoder(CrossEncoderModel):
    def __init__(self, model_name="cross-encoder/ms-marco-TinyBERT-L-2-v2"):
        self.cross_model = CrossEncoder(model_name, max_length=512)

    def predict(self, pairs: List[List[str]]) -> List[float]:
        # Trả về điểm Rerank thật (sigmoid đã tính bên trong model predict hoặc phải normalize tuỳ model)
        scores = self.cross_model.predict(pairs)
        
        # Normalize to 0-1 if scores are raw logits (TinyBERT usually outputs logits)
        import math
        def sigmoid(x):
            return 1 / (1 + math.exp(-x))
            
        return [sigmoid(s) for s in scores]


# =====================================================================
# BỘ ĐIỀU PHỐI CHÍNH ACE V5.1
# =====================================================================

class ACE_V5_1:
    def __init__(
        self,
        api_provider: str = "azure",
        model: str = None,
        reflector_model: str = None,
        max_token_budget: int = 1500,
        db_url: str = "postgresql://postgres:mysecretpassword@localhost:5432/ace_playbook_v5",
        prior_alpha: float = 2.0,
        prior_beta: float = 2.0,
    ):
        """Khởi tạo toàn bộ mô-đun V5.1"""
        self.api_provider = api_provider
        self.model = model or os.getenv("DEFAULT_AZURE_OPENAI_DEPLOYMENT", "gpt-5-mini")
        self.reflector_model = reflector_model or os.getenv("AZURE_OPENAI_REFLECTOR_DEPLOYMENT", self.model)
        
        # 1. Khởi tạo Database Session
        self.engine, self.db_session = get_engine_and_session(db_url)
        
        # 2. Khởi tạo 3 Agent Clients
        self.generator_client, self.reflector_client, self.curator_client = \
            initialize_clients(api_provider)
            
        # 3. Khởi tạo Models
        print("[INIT] Đang tải các mô hình Retrieval (Embedding & Reranker)...")
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self.bi_encoder = PGVectorBiEncoder(self.db_session, self.embedder)
        self.cross_encoder = RealCrossEncoder()
        
        # Module 2
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self.retriever = AdaptiveRetriever(
            bi_encoder_db=self.bi_encoder,
            cross_encoder_model=self.cross_encoder,
            prior_alpha=prior_alpha,
            prior_beta=prior_beta,
        )
        self.max_token_budget = max_token_budget
        
        # Module 3 (Prompt Assembler)
        self.assembler = PromptAssembler(
            core_instructions="You are an expert financial accountant and JSON extraction AI (Generator Agent).",
            standard_labels_definition="Labels to extract: [A, B, C...]", # Default placeholder
            truth_rules="Always adhere to core US GAAP accounting principles!"
        )
        
        # Module 4 (Lifecycle Evaluator)
        self.lifecycle_engine = AgenticLifecycleEngine(
            self.db_session,
            prior_alpha=prior_alpha,
            prior_beta=prior_beta,
            embedder=self.embedder, # Pass embedder for tombstone creation and checking
        )
        
        self.step_counter = 0

    def ingest_initial_rules(self, rules_text_list):
        """Khởi tạo luật ban đầu, tạo Vector và lưu vào DB"""
        for text in rules_text_list:
            r = PlaybookRule(
                raw_content=text,
                topic_category="general",
                lifecycle_status="incubation"
            )
            self.db_session.add(r)
            self.db_session.flush() # Lấy rule_id
            
            # Tạo Vector Encoding
            vector = self.embedder.encode(text).tolist()
            print(f"[DEBUG] Vector dimension: {len(vector)}")
            mem = MemoryEmbedding(
                rule_id=r.rule_id,
                granularity_level="raw",
                chunk_text=text,
                embedding=vector
            )
            self.db_session.add(mem)
            
        self.db_session.commit()

    def _is_duplicate_rule(self, text: str, threshold: float = 0.95) -> bool:
        """
        Semantic Deduplication: Kiểm tra xem luật mới có trùng lặp ngữ nghĩa với luật đã có không.
        Dùng cosine similarity > threshold thì coi là trùng.
        Threshold cao (0.95) để tránh lọc nhầm các luật tài chính gần giống nhưng khác biệt tinh tế.
        """
        new_vector = self.embedder.encode(text).tolist()
        
        # Tìm luật gần nhất trong DB
        closest = self.db_session.query(MemoryEmbedding).order_by(
            MemoryEmbedding.embedding.cosine_distance(new_vector)
        ).first()
        
        if closest is None:
            return False
        
        # cosine_distance = 1 - cosine_similarity
        # Nếu distance < (1 - threshold), tức similarity > threshold → trùng lặp
        from sqlalchemy import func
        distance_result = self.db_session.query(
            MemoryEmbedding.embedding.cosine_distance(new_vector).label('dist')
        ).order_by('dist').first()
        
        if distance_result and distance_result.dist < (1 - threshold):
            return True
        return False

    def _ingest_rule_with_dedup(self, new_rule: str) -> bool:
        """
        Ingest luật mới chỉ khi:
        1. KHÔNG trùng lặp ngữ nghĩa với các luật ĐANG CÓ (Duplicate)
        2. KHÔNG trùng lặp ngữ nghĩa với các luật ĐÃ XOÁ (Tombstone Anti-Regeneration)
        """
        # 1. Active Duplicate Check
        if self._is_duplicate_rule(new_rule):
            return False
            
        # 2. Tombstone Check (Anti-Regeneration Cache)
        if self.lifecycle_engine.is_tombstone_match(new_rule, threshold=0.90):
            print("    [Tombstone Alert] Blocked regeneration of a previously toxic/deleted rule pattern.")
            return False
            
        self.ingest_initial_rules([new_rule])
        return True

    def train_single_sample(
        self, 
        task_dict: Dict[str, Any], 
        data_processor: DataProcessor, 
        step_id: str, 
        log_dir: str,
        mode: str = "gt",
    ) -> Dict[str, Any]:
        """
        =======================================================================
        Luồng 1 Sample đúng chuẩn 3 Agents: Generator -> Reflector -> Curator
        =======================================================================

        mode:
            - "gt"    : WITH Ground Truth (offline training/eval). Sử dụng target để
                        chấm đúng/sai, cập nhật helpful/harmful, sinh luật mới, chạy curator.
            - "no_gt" : NO Ground Truth (online/inference). Không dùng target để chấm,
                        không cập nhật điểm số, không sinh luật mới từ Reflector.
        """
        question = task_dict.get("question", "")
        context = task_dict.get("context", "")
        target = task_dict.get("target", "")

        # HOTFIX: The finer dataset format does not match data_processor.py
        # resulting in an empty 'context' and placing everything in 'question'.
        if not context and question:
            context = question

        self.step_counter += 1
        
        # ----------------------------------------------------
        # BƯỚC 1: RETRIEVER (Adaptive K) & ASSEMBLER (Sandwich)
        # ----------------------------------------------------
        # Lọc ngữ cảnh linh hoạt TokenBudget
        retrieved_rules = self.retriever.adaptive_retrieve(context, self.max_token_budget)
        
        # Pack prompt kẹp thịt
        prompt = self.assembler.assemble_prompt(
            financial_report_text=context,
            retrieved_rules=retrieved_rules
        )

        # ----------------------------------------------------
        # BƯỚC 2: GENERATOR AGENT (JSON Generation)
        # ----------------------------------------------------
        response, call_info = timed_llm_call(
            self.generator_client, self.api_provider, self.model, prompt,
            role="generator_v5_1", call_id=f"train_{step_id}_gen",
            max_tokens=16384, log_dir=log_dir,
            use_json_mode=True, # Ép Pydantic Schema Format
            retries_on_timeout=3
        )
        
        # Tiền xử lý JSON output (Bóc tách used_rules và extracted_labels)
        try:
            generator_json = json.loads(response)
        except:
            # Fallback regex nếu model output lệch
            generator_json = {
                "reasoning_trace": "Fallback, no reasoning generated.",
                "extracted_labels": extract_answer(response).split(","), 
                "used_rules": []
            }
        
        reasoning_trace = generator_json.get("reasoning_trace", "No reasoning provided.")
        predicted_tags = generator_json.get("extracted_labels", [])

        # ----------------------------------------------------
        # BƯỚC 2.5: TÍNH ĐỘ CHÍNH XÁC (CHỈ KHI mode = 'gt')
        # ----------------------------------------------------
        is_correct = None
        if mode == "gt":
            is_correct = data_processor.answer_is_correct(",".join(predicted_tags), target)
            print(f"[{step_id}] Generator -> {'✅ Correct' if is_correct else '❌ Wrong'} | Rules Retrieved: {len(retrieved_rules)}")
        else:
            print(f"[{step_id}] Generator -> [NO_GT mode] | Rules Retrieved: {len(retrieved_rules)}")

        # ----------------------------------------------------
        # BƯỚC 3: SCORING FEEDBACK LOOP (Chấm điểm quy luật) — chỉ chạy khi có GT
        # ----------------------------------------------------
        if mode == "gt" and is_correct is not None:
            # Chấm điểm các luật đã THỰC SỰ được truy xuất và đưa vào prompt
            retrieved_rule_ids = [r['rule_id'] for r in retrieved_rules]
            self.lifecycle_engine.reflector_evaluator(
                is_correct=is_correct,
                retrieved_rule_ids=retrieved_rule_ids
            )
        else:
            retrieved_rule_ids = [r['rule_id'] for r in retrieved_rules]

        # [NEW] Trích xuất luật mới nếu sai (Tiến hoá Agentic) — chỉ khi mode = 'gt'
        if mode == "gt" and is_correct is False:
            print(f"[{step_id}] Reflector -> Analyzing mistake and extracting new rule...")
            reflection_prompt = f"""You are the Reflector Agent. The Generator Agent just made a mistake in extracting US GAAP labels.
Context: {context}
Target Labels (Ground Truth): {target}
Predicted Labels (Wrong): {','.join(predicted_tags)}
Generator's Reasoning Trace: {reasoning_trace}

Analyze the mistake. Why did the Generator fail based on its reasoning? 
Create ONE highly generalized, concise, and specific accounting rule (1-3 sentences) that explains the core pattern for this type of financial report, so the Generator won't make this mistake again. Do not mention specific numbers or company names, only abstract US GAAP accounting logic.
Return your answer in strictly JSON format with a single key "new_rule" containing your proposed rule string."""
            
            reflector_response, _ = timed_llm_call(
                self.reflector_client, self.api_provider, self.reflector_model, reflection_prompt,
                role="reflector_v5_1", call_id=f"train_{step_id}_reflect",
                max_tokens=16384, log_dir=log_dir,
                use_json_mode=True,
                retries_on_timeout=3
            )
            
            new_rule = ""
            if reflector_response and "INCORRECT" not in reflector_response:
                try:
                    reflector_json = json.loads(reflector_response)
                    new_rule = reflector_json.get("new_rule", "")
                except:
                    pass
            
            if new_rule and len(new_rule) > 10:
                print(f"[{step_id}] Validator -> Checking if the new rule is valid and not polluting context...")
                validator_prompt = f"""You are the Validator Agent.
The Reflector Agent has proposed a highly generalized accounting rule based on a recent extraction mistake.
Proposed Rule: {new_rule}

Your task is to review this rule to prevent context pollution in the RAG database.
Please verify:
1. Is it a valid, generalized principle under US GAAP rather than a specific fact? (Rules should describe HOW to tag things, e.g., "Use tag X when Y is mentioned")
2. Is it free of specific company names (e.g., 'Apple', 'Tesla'), specific dates (e.g., 'Dec 31, 2023'), or specific dollar values (e.g., '$1.2 billion')?
3. Is it concise (1-3 sentences) and helpful for future classification?

IMPORTANT: If the rule mentions a specific company, date, or number from the report, it is INVALID. 
General numbers like "3 years" or "50%" in a rule logic are acceptable, but report-specific values are not.

Return your answer in strictly JSON format with a single key "status" and its value MUST be either "VALID" or "INVALID"."""
                
                validator_response, _ = timed_llm_call(
                    self.curator_client, self.api_provider, self.model, validator_prompt,
                    role="validator_v5_1", call_id=f"train_{step_id}_validate",
                    max_tokens=4096, log_dir=log_dir,
                    use_json_mode=True,
                    retries_on_timeout=3
                )
                
                status_result = ""
                if validator_response and "INCORRECT" not in validator_response:
                    try:
                        val_json = json.loads(validator_response)
                        status_result = val_json.get("status", "")
                    except:
                        pass
                
                if status_result and status_result.upper() == "VALID":
                    was_ingested = self._ingest_rule_with_dedup(new_rule)
                    safe_rule = new_rule[:60].encode('ascii', 'ignore').decode('ascii')
                    if was_ingested:
                        print(f"[{step_id}] Validator -> APPROVED. New Rule Ingested: {safe_rule}...")
                    else:
                        print(f"[{step_id}] Validator -> SKIPPED (Duplicate detected): {safe_rule}...")
                else:
                    print(f"[{step_id}] Validator -> REJECTED. Proposed rule was deemed invalid or polluting.")
        
        # ----------------------------------------------------
        # BƯỚC 4: CURATOR AGENT (Cronjob Update) — chỉ chạy trong GT mode
        # ----------------------------------------------------
        # Quét dọn Rule Lifecycle sau mỗi 10 sample
        if mode == "gt" and self.step_counter % 10 == 0:
            self.lifecycle_engine.curator_cronjob()
            print(f"[{step_id}] Curator -> Da Quet & Cap Nhat Vong Doi Luat (Promote/Prune)!")

        return {
            "step_id": step_id,
            "is_correct": is_correct,
            "predicted_labels": predicted_tags,
            "target": target,
            "used_rules_count": len(generator_json.get("used_rules", [])),
            "retrieved_rules_count": len(retrieved_rules),
            "retrieved_rule_ids": retrieved_rule_ids,
            "used_rule_ids": generator_json.get("used_rules", []),
        }
