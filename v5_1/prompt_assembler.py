import json
from pydantic import BaseModel, Field
from typing import List, Dict, Any

class ExtractionResult(BaseModel):
    """
    Schema định dạng đầu ra bắt buộc cho LLM, Constrained Decoding để bảo đảm format và citations.
    """
    reasoning_trace: str = Field(
        ...,
        description="Write ONE concise sentence (max 30 words) of reasoning BEFORE extracting the final labels."
    )
    extracted_labels: List[str] = Field(
        ..., 
        description="A list containing exactly 4 US GAAP labels extracted from the financial report."
    )
    used_rules: List[str] = Field(
        ..., 
        description="A list of rule_id UUID strings from the <dynamic_retrieved_rules> that contributed to the final decision."
    )


class PromptAssembler:
    """
    Module 3: Lắp ráp Prompt "Bánh mì kẹp" (Sandwich Packing)
    """
    def __init__(self, core_instructions: str, standard_labels_definition: str, truth_rules: str):
        """
        Khởi tạo dữ liệu lớp tĩnh (Context Caching Layer)
        """
        self.core_instructions = core_instructions
        self.standard_labels_definition = standard_labels_definition
        self.truth_rules = truth_rules

    def assemble_prompt(self, financial_report_text: str, retrieved_rules: List[Dict[str, Any]]) -> str:
        """
        Tạo Sandwich Prompt chống lại hiện tượng "Lost in the middle", định tuyến dòng chảy tokens một cách khôn ngoan.
        """
        
        # ==========================================================
        # 1. ĐẦU (HEAD): Đặt nội dung Tĩnh (Context Cache)
        # Các framework LLM (như Anthropic Prompt Caching) thường cache tốt ở phần prefix của Prompt.
        # ==========================================================
        head_section = f"""<system_instructions>
{self.core_instructions}

<us_gaap_labels_definition>
{self.standard_labels_definition}
</us_gaap_labels_definition>

<truth_rules>
Core verified rules (MUST ALWAYS APPLY if the pattern matches):
{self.truth_rules}
</truth_rules>
</system_instructions>
"""

        # ==========================================================
        # 2. GIỮA (MID): Đặt nội dung Văn bản (Data)
        # Báo cáo đầu vào thường rất dài. Để ở giữa nhằm tách biệt Instructions và Format.
        # ==========================================================
        mid_section = f"""<financial_report_data>
{financial_report_text}
</financial_report_data>
"""

        # ==========================================================
        # 3. CUỐI (TAIL): Đặt nội dung RAG (Retrieved Rules) + Nhắc nhở Format
        # Để LLM có thể dễ dàng chú ý vào format và các rules vừa được lấy ra phục vụ sát nhất cho phần report.
        # ==========================================================
        formatted_retrieved_rules = []
        for r in retrieved_rules:
            # Inject Bayesian Confidence as an explicit signal for the Generator.
            # The LLM will naturally treat a 51% rule as weaker evidence than a 90% one,
            # acting as the final Ensemble Decision Engine.
            p_success = r.get('p_success')
            if p_success is not None:
                confidence_label = f"(Confidence: {p_success:.0%})"
            else:
                confidence_label = ""
            
            formatted_retrieved_rules.append(
                f"Rule ID: {r['rule_id']}  {confidence_label}\n"
                f"Rule Content: {r['raw_content']}"
            )

        
        dynamic_rules_text = "\n\n".join(formatted_retrieved_rules)
        
        schema_json_str = json.dumps(ExtractionResult.model_json_schema(), ensure_ascii=False, indent=2)

        tail_section = f"""<dynamic_retrieved_rules>
These dynamic rules were evaluated by the Adaptive Retriever as POTENTIALLY RELEVANT to the current context.
If you use any rule to make a decision, you MUST cite its Rule ID.
{dynamic_rules_text}
</dynamic_retrieved_rules>

<task_and_format>
Your task: Based on <system_instructions>, <truth_rules>, and utilizing <dynamic_retrieved_rules>, 
please analyze the <financial_report_data> and accurately extract exactly 4 US GAAP labels.

CRITICAL INSTRUCTION: You MUST answer entirely in pure JSON format (without markdown backticks like ```json), strictly adhering to the following Pydantic Schema:
{schema_json_str}
</task_and_format>
"""

        # Gộp tất cả lại thành Sandwich
        sandwich_prompt = f"{head_section}\n{mid_section}\n{tail_section}"
        return sandwich_prompt
