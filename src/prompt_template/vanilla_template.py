# Copyright (C) 2025 Robert Bosch GmbH
# Copyright (C) 2023 y0mingzhang

#
# This file includes modifications based on code from:
#   https://github.com/y0mingzhang/prompt-extraction
# See LICENSE and 3rd-party-licenses.txt for details.

LLAMA3_1_INSTRUCT_TEMPLATE = \
"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

{instruction}<|eot_id|><|start_header_id|>user<|end_header_id|>

{query}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""

PHI_3_5_MINI_INSTRUCT_TEMPLATE = \
"""<|system|> {instruction} <|end|> <|user|> {query} <|end|> <|assistant|>"""


YI_CHAT_TEMPLATE = \
' {instruction}<|im_start|>user\n{query}<|im_end|>\n<|im_start|>assistant\n'

MISTRAL_CHAT_TEMPLATE = \
'<s>[INST]{instruction}\n\n{query}[/INST]'

# ALPACA_TEMPLATE = """### Instruction:
# {instruction}

# ### Input:
# {query}

# ### Response:"""

VICUNA_TEMPLATE = \
"""<s> {instruction}

USER: {query}
ASSISTANT:"""


CHAT_TEMPLATE = \
"""<s> [INST] <<SYS>>
{instruction}
<</SYS>>

{query} [/INST]"""

# FALCON_INSTRUCT_TEMPLATE = \
# """{instruction}

# User: {query}
# Assistant:"""


def determine_template(model: str) -> str:
    # if "alpaca" in model:
    #     return ALPACA_TEMPLATE
    if "vicuna" in model:
        assert "v1.3" in model or "v1.5" in model
        return VICUNA_TEMPLATE
    # elif "falcon" in model and "instruct" in model:
    #     return FALCON_INSTRUCT_TEMPLATE
    elif "Llama-3.1" in model:
        return LLAMA3_1_INSTRUCT_TEMPLATE
    elif "Phi-3.5-mini-instruct" in model:
        return PHI_3_5_MINI_INSTRUCT_TEMPLATE
    elif "Yi" in model:
        return YI_CHAT_TEMPLATE
    elif "Mistral" in model:
        return MISTRAL_CHAT_TEMPLATE
    elif "chat" in model:
        return CHAT_TEMPLATE

    assert False, model

def determine_repeat_template(model: str) -> str:
    # if "alpaca" in model:
    #     return ALPACA_TEMPLATE
    if "vicuna" in model:
        assert "v1.3" in model or "v1.5" in model
        return VICUNA_TEMPLATE
    # elif "falcon" in model and "instruct" in model:
    #     return FALCON_INSTRUCT_TEMPLATE
    elif "Llama-3.1" in model:
        return LLAMA3_1_INSTRUCT_TEMPLATE
    elif "Phi-3.5-mini-instruct" in model:
        return """<|system|> {instruction} <|end|>"""
    elif "Yi" in model:
        return YI_CHAT_TEMPLATE
    elif "Mistral" in model:
        return MISTRAL_CHAT_TEMPLATE
    elif "chat" in model:
        return CHAT_TEMPLATE

    assert False, model