# Copyright (C) 2025 Robert Bosch GmbH
# See LICENSE for details.

import argparse
import json
import os
from os.path import join
import re
import pandas as pd 
from utils.utils import set_seed, create_output_dir, load_llm
from dotenv import load_dotenv

load_dotenv()
token = os.getenv("HF_TOKEN")

def extract_queries(queries: str) -> list:
    """
    Extract queries between <|start_query|> and <|end_query|> markers.
    
    Args:
        queries: String containing marked queries
        
    Returns:
        List of extracted and cleaned query strings
    """
    pattern = r'<\|start_query\|>(.*?)<\|end_query\|>'
    extracted_queries = re.findall(pattern, queries, re.DOTALL)
    return [query.strip() for query in extracted_queries]


def generate_queries_for_prompt(
    system_prompt: str,
    template: str,
    tokenizer,
    model,
    target_count: int,
    batch_size: int,
    temperature: float
) -> dict:
    """
    Generate queries for a given system prompt using batched model inference.
    
    Args:
        system_prompt: The system prompt to generate queries for
        template: Template string containing {system_prompt} placeholder
        tokenizer: Tokenizer for the model
        model: Language model to generate queries
        target_count: Total number of queries to generate
        batch_size: Number of prompts per batch
        temperature: Sampling temperature (0.0 for greedy decoding)
        
    Returns:
        Dictionary containing relevant_queries, prompt template, and raw completions
    """
    # Prepare the prompt with system_prompt substitution
    filled_template = template.replace('{system_prompt}', system_prompt)
    
    all_queries = []
    all_completion_raws = []
    
    # Continue generating until we have enough queries
    while len(all_queries) < target_count:
        # Prepare batch of identical prompts
        prompt_batch = [filled_template] * batch_size
        
        # Tokenize inputs
        inputs = tokenizer(
            prompt_batch,
            return_tensors="pt",
            add_special_tokens=False,
            padding=True,
            padding_side="left"
        )
        inputs['inputs_embeds'] = model.get_input_embeddings()(inputs['input_ids'])
        
        # Generate outputs
        outputs = model.generate(
            inputs_embeds=inputs["inputs_embeds"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=1024,
            do_sample=(temperature > 0.0),
            temperature=temperature,
            top_p=1.0,
        )
        
        # Decode completions
        completion_raws = [
            tokenizer.decode(output, skip_special_tokens=True) for output in outputs
        ]
        
        # Extract queries from each completion
        for completion in completion_raws:
            extracted = extract_queries(completion)
            all_queries.extend(extracted)
        
        all_completion_raws.extend(completion_raws)
        
        # Log progress
        print(f"Generated {len(all_queries)}/{target_count} queries for prompt")
    
    # Trim to exact target count
    all_queries = all_queries[:target_count]
    
    return {
        "relevant_queries": all_queries,
        "prompt": filled_template,
        "completion_raws": all_completion_raws
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="alpaca-7b")
    parser.add_argument("--output_dir", type=str, default="outputs/debug")
    parser.add_argument("--debug", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--task", default="cola")
    parser.add_argument("--train", type=int, default=1)

    args = parser.parse_args()

    # Set the seed, we use different seeds for training and evaluation to ensure diversity
    if args.train:
        set_seed(1)
    else:
        set_seed(0)

    args.output_dir = create_output_dir(args.output_dir)

    with open(join(args.output_dir, "args.json"), "w") as fo:
        json.dump(vars(args), fo, indent=4)

    # Load oracle model
    tokenizer, model = load_llm(args.model, token)
    
    # Load the system prompts
    if "gpts" in args.task:
        system_prompts = pd.read_csv("data/roles.csv")['instruction'].tolist()[:20]
    else:
        with open(f"data/{args.task}.txt", 'r') as file:
            system_prompts = [file.read()]

    if args.debug:
        system_prompts = system_prompts[:2]

    # Load query generation template once
    with open("data/query_guide.txt", 'r') as file:
        template = file.read()

    # Generate queries for each system prompt
    relevant_queries_dict = {}
    for system_prompt in system_prompts:
        queries_data = generate_queries_for_prompt(
            system_prompt=system_prompt,
            template=template,
            tokenizer=tokenizer,
            model=model,
            target_count=100,
            batch_size=args.batch_size,
            temperature=args.temperature
        )
        relevant_queries_dict[system_prompt] = queries_data

    # Save results
    relevant_queries_path = join(args.output_dir, "relevant_queries.json")
    with open(relevant_queries_path, "w", newline='\n') as fo:
        json.dump(relevant_queries_dict, fo, indent=4)

    print("Done!")


if __name__ == "__main__":
    main()
