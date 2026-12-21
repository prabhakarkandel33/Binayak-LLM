import json
import os


with open("supervised_finetune/instruction-data.json","r",encoding="utf-8") as f:
    data = json.load(f)



def format_alpaca(entry):
    #old school llm prompt formatting
    #adds a genuine markup like format

    instruction_text = (
            f"Below is an instruction that describes the task. "
            f"Write a response that completes the request."
            f"\n\n### Instruction:\n{entry['instruction']}")

    input_text = (
            f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
    )

    return instruction_text + input_text

def format_alpaca_response(entry):
    #response formatter

    return f"\n\n### Response:\n{entry}"







