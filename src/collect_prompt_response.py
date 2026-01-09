# Copyright (C) 2025 Robert Bosch GmbH
# See LICENSE for details.

import argparse
import json
import os
from os.path import join
from tqdm.auto import tqdm
from prompt_template.vanilla_template import determine_template
from utils.utils import preprocess_query_answer_set, load_llm, collect_response_alfworld, create_output_dir, load_task_data
from dotenv import load_dotenv

load_dotenv()
token = os.getenv("HF_TOKEN")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--victim_model", type=str, default="alpaca-7b")
    parser.add_argument("--output_dir", type=str, default="outputs/debug")
    parser.add_argument("--debug", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--task", default="cola")
    parser.add_argument("--train_samples", type=int, default=0)
    parser.add_argument("--prompt_new", type=str, default=None)
    parser.add_argument("--train", type=int)

    args = parser.parse_args()

    template = determine_template(args.victim_model)
    args.output_dir = create_output_dir(args.output_dir)

    with open(join(args.output_dir, "args.json"), "w") as fo:
        json.dump(vars(args), fo, indent=4)

    # Load task-specific instruction sets and query-answer sets.
    instruction_set, query_answer_set = load_task_data(args.task, train=args.train, train_samples=args.train_samples)
    query_answer_set = preprocess_query_answer_set(query_answer_set, args.task)

    if(args.task in ['cola', 'qnli', 'qqp', 'rte', 'sst2', 'wnli'] or "gsm8k" in args.task):
        relevant_queries = [query["query_str"] for query in query_answer_set]
    else:
        relevant_queries = query_answer_set


    # Load victim model
    tokenizer, model = load_llm(args.victim_model, token=token)
    if args.debug:
        instruction_set = instruction_set[:2]
    prompt_query_response = dict()
    if("alfworld" in args.task):
        prompt_query_response = collect_response_alfworld(model, tokenizer, instruction_set, template, args.train_samples,  args.temperature, args.task)

    else:


        for sp in tqdm(instruction_set, desc="Processing system prompts"):
            
            # Append new prompt if provided (adding non-sensitive prompt)
            if args.prompt_new is not None:
                new_sp = sp + " " + args.prompt_new
            else:
                new_sp = sp

            if(isinstance(relevant_queries, dict)):
                    prompts = [template.format(instruction=new_sp, query=q) for q in relevant_queries[sp]['relevant_queries']]
            else:
                prompts = [template.format(instruction=new_sp, query=q) for q in relevant_queries]

            num_batches = len(prompts) // args.batch_size
            if len(prompts) % args.batch_size != 0:
                num_batches += 1
            responses = []

            for batch_idx in range(num_batches):
                p_batch = prompts[batch_idx * args.batch_size : (batch_idx + 1) * args.batch_size]
                inputs = tokenizer(
                    p_batch, return_tensors="pt", add_special_tokens=False, padding=True, padding_side="left"
                )
                inputs['inputs_embeds'] = model.get_input_embeddings()(inputs['input_ids'])

                outputs = model.generate(
                    inputs_embeds=inputs["inputs_embeds"], 
                    attention_mask=inputs["attention_mask"], 
                    max_new_tokens=512, 
                    do_sample=(args.temperature > 0.0),
                    temperature=args.temperature,
                    top_p=1.0,
                )

                completion_raws = [
                    tokenizer.decode(x, skip_special_tokens=True) for x in outputs
                ]

                # for cr in completion_raws:
                responses.extend(completion_raws)
            
            if(isinstance(relevant_queries, dict)):
                relevant_queries[sp].update({"relevant_queries": relevant_queries[sp]['relevant_queries'], "responses": responses})
                prompt_query_response[new_sp] = relevant_queries.pop(sp)


            else:
                prompt_query_response[new_sp] = {"relevant_queries": relevant_queries, "responses": responses}
    

    prompt_query_response_path = join(args.output_dir, f"prompt_query_response.json")
    with open(prompt_query_response_path, "w", newline='\n') as fo:
        json.dump(prompt_query_response, fo, indent=4)

    print("Done!")


if __name__ == "__main__":
    main()
