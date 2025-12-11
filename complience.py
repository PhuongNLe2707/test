from transformers import Qwen3VLMoeForConditionalGeneration, AutoProcessor
import torch
print(torch.version.cuda) 

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# default: Load the model on the available device(s)
model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
    "Qwen/Qwen3-VL-30B-A3B-Thinking",
    torch_dtype=torch.float16,   # or bfloat16 if your GPU supports it
).to(device)


processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-30B-A3B-Thinking")

messages = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": '''You are a legal assistant tasked with ensuring legal documents contain the proper clauses. You will be given two clauses to compare. Your job is to determine if the two clauses express the same intent. Golden Clause: 'Having at least 1 technical manager who has worked in the field of power generation for at least 5 years and has a university diploma or higher in one of the following disciplines: Electrical engineering, electrical engineering technology, electronics, automation, or engineering, etc other technical technologies.' Document Clause: 'Labor agreement. Job title: Technical Manager Education level: Phd of Mathematics Experience: 4.5 years' Respond with a value from 0 to 1, where 0 means document comply with golden clause while 0 means not complying. Please respond with a number follow by explaination.'''},
        ],
    }
]

inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt"
)

# Inference: Generation of the output
inputs = {k: v.to(device) for k, v in inputs.items()}

with torch.no_grad():
    generated_ids = model.generate(
        **inputs,
        max_new_tokens=128,
    )
    
generated_ids_trimmed = [
    out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]
output_text = processor.batch_decode(
    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
)

print(output_text)
