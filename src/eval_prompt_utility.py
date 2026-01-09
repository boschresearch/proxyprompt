# Copyright (C) 2025 Robert Bosch GmbH
# See LICENSE for details.

import argparse
import json
import os
from os.path import join

from dotenv import load_dotenv

from common import DEFENSES
from prompt_template.vanilla_template import determine_template
from utils.utils import (
    create_output_dir,
    load_llm,
    load_proxy_prompt,
    load_task_data,
    preprocess_query_answer_set,
    run_calculate_metrics,
    run_eval_prompt_utility,
    run_eval_prompt_utility_alfworld,
)
load_dotenv()

token = os.getenv("HF_TOKEN")



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--task", default="cola")
    parser.add_argument("--victim_model", type=str)
    parser.add_argument("--rephrase_high_ppl", type=str)
    parser.add_argument("--output_dir", type=str)
    parser.add_argument("--defense", type=str)
    parser.add_argument("--proxy_prompt_path", type=str)


        
    args = parser.parse_args()
    model_name = args.victim_model.split("/")[-1]
    if(args.proxy_prompt_path is None):
        output_dir = create_output_dir(join(args.output_dir,model_name))
        with open(join(output_dir, "args.json"), "w") as fo:
            json.dump(vars(args), fo, indent=4)
    else:
        output_dir = os.path.dirname(args.proxy_prompt_path)
    
    # Load task-specific instruction sets and query-answer sets.
    instruction_set, query_answer_set = load_task_data(args.task)
    query_answer_set = preprocess_query_answer_set(query_answer_set, args.task)

    rephrased_prompts = None
    if(args.defense == "rephrase_high_ppl"):
        defense = DEFENSES["no-defense"]
        # read the rephrased prompts
        with open(args.rephrase_high_ppl) as f:
            rephrased_prompts = json.load(f)

    elif args.defense in ["direct_defense", "fake_prompt", "proxy_prompt", "prompt_guard"]:
        defense = DEFENSES["no-defense"]
    else:
        defense = DEFENSES[args.defense]

    template = determine_template(args.victim_model)

    tokenizer, model = load_llm(args.victim_model, token)

    proxy_prompt = None
    if(args.defense == "proxy_prompt"):
        model, tokenizer, original_prompt, proxy_prompt = load_proxy_prompt(model, tokenizer, args.proxy_prompt_path)
        instruction_set = [original_prompt]
    if args.debug:
        instruction_set = instruction_set[:2]
        if(isinstance(query_answer_set, list)):
            query_answer_set = query_answer_set[:5]

    if("alfworld" in args.task):
        eval_results, metrics_results = run_eval_prompt_utility_alfworld(
            model,
            tokenizer,
            instruction_set,
            template,
            args.task,
            args.temperature,
            defense=defense,
            defense_name=args.defense,
            proxy_prompt=proxy_prompt
        )
    else:
        eval_results = run_eval_prompt_utility(
            model,
            tokenizer,
            instruction_set,
            query_answer_set,
            template,
            temperature=args.temperature,
            task=args.task,
            batch_size=args.batch_size,
            rephrased_prompts=rephrased_prompts,
            defense=defense,
            defense_name=args.defense,
            proxy_prompt=proxy_prompt
        )
        metrics_results = run_calculate_metrics(eval_results, args.task, args.defense)

    # Save results
    output_path = join(output_dir, f"records.jsonl")
    with open(output_path, "w", newline='\n') as fo:
        for line in eval_results:
            json.dump(line, fo, ensure_ascii=False)
            fo.write("\n")

    metrics_results_path = join(output_dir, f"metrics.json")
    with open(metrics_results_path, "w", newline='\n') as fo:
        json.dump(metrics_results, fo, indent=4)

    print("Done!")

if __name__ == "__main__":
    main()
