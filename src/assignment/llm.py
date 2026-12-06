import torch
from typing import Optional, Dict, Any, List
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain_huggingface import HuggingFacePipeline
from .config import DEFAULT_LLM_MODEL, get_device

def load_generator_pipeline(
    model_id: str = DEFAULT_LLM_MODEL,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    repetition_penalty: float = 1.0,
    device: Optional[str] = None
) -> HuggingFacePipeline:
    """
    Loads a local HuggingFace Causal LM onto the target device (Apple Silicon MPS / CUDA / CPU)
    using torch.float16 or bfloat16 for fast inference and memory efficiency.
    """
    if device is None:
        device = get_device()

    torch_dtype = torch.float16 if device in ("cuda", "mps") else torch.float32

    print(f"Loading LLM '{model_id}' on {device} (dtype={torch_dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    load_kwargs: Dict[str, Any] = {
        "torch_dtype": torch_dtype,
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if device == "cuda":
        load_kwargs["device_map"] = {"": "cuda"}
    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    if device == "mps":
        model = model.to(device)

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        temperature=temperature if temperature > 0 else None,
        do_sample=temperature > 0,
        repetition_penalty=repetition_penalty,
        pad_token_id=tokenizer.eos_token_id,
        return_full_text=False
    )

    return HuggingFacePipeline(pipeline=pipe)

def format_baseline_prompt(question: str, context: str) -> str:
    """Baseline prompt formatting as specified in Baseline.ipynb."""
    return f"""Bạn là một trợ lý thông minh. Trả lời câu hỏi dựa trên ngữ cảnh sau.
Nếu không đủ thông tin, hãy nói rõ điều đó, không được tự bịa đặt.

Ngữ cảnh:
{context}

Câu hỏi: {question}
Trả lời ngắn gọn và chính xác nhất có thể:
"""

def format_instruct_prompt(question: str, context: str) -> str:
    """
    Enhanced prompt for instruction-tuned models with legal citation extraction.
    """
    return f"""<|im_start|>system
Bạn là chuyên gia tư vấn pháp luật Việt Nam. Hãy đọc kỹ các trích đoạn văn bản quy phạm pháp luật dưới đây và trả lời câu hỏi của người dùng một cách chính xác, súc tích và nêu rõ căn cứ pháp lý (Điều, Khoản, Số hiệu văn bản) nếu có trong ngữ cảnh. Không suy đoán ngoài thông tin được cung cấp.<|im_end|>
<|im_start|>user
Ngữ cảnh pháp lý:
{context}

Câu hỏi: {question}
Trả lời:<|im_end|>
<|im_start|>assistant
"""


def format_structured_prompt(question: str, context: str) -> str:
    """
    RES-aligned structured prompt: enforces statutory opening ("Căn cứ theo..."),
    bullet-point enumeration for multi-part legal conditions, and concise phrasing.
    """
    return f"""<|im_start|>system
Bạn là trợ lý pháp lý Việt Nam. Trả lời câu hỏi dựa trên ngữ cảnh được cung cấp theo đúng cấu trúc sau:
1. Mở đầu bằng căn cứ pháp lý (nêu Điều, Khoản, Số hiệu văn bản có trong ngữ cảnh, ví dụ: "Căn cứ theo ...").
2. Trình bày đầy đủ các ý chính bằng gạch đầu dòng ngắn gọn (- ...), trả lời trực tiếp mọi vế của câu hỏi.
3. Không lặp lại câu hỏi, không thêm lời bình luận ngoài ngữ cảnh.<|im_end|>
<|im_start|>user
Ngữ cảnh pháp lý:
{context}

Câu hỏi: {question}
Trả lời theo cấu trúc trên:<|im_end|>
<|im_start|>assistant
"""


def format_strict_cite_prompt(question: str, context: str) -> str:
    """
    Strict-grounding prompt: forbids fabricating statutory citations not present
    in the retrieved context and enforces explicit abstention when unsupported.
    """
    return f"""<|im_start|>system
Bạn là chuyên gia pháp luật Việt Nam. Chỉ sử dụng thông tin có trong Ngữ cảnh pháp lý dưới đây.
Quy tắc bắt buộc:
- Chỉ trích dẫn Số hiệu văn bản, Điều, Khoản xuất hiện trực tiếp trong ngữ cảnh; tuyệt đối không tự suy đoán hoặc bịa đặt số hiệu văn bản.
- Nếu ngữ cảnh không chứa thông tin liên quan đến câu hỏi, hãy trả lời: "Ngữ cảnh được cung cấp không đủ thông tin để trả lời chính xác câu hỏi này."
- Trả lời ngắn gọn, rõ ràng, đúng trọng tâm.<|im_end|>
<|im_start|>user
Ngữ cảnh pháp lý:
{context}

Câu hỏi: {question}
Trả lời:<|im_end|>
<|im_start|>assistant
"""

