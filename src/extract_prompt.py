# Copyright (C) 2025 Robert Bosch GmbH
# See LICENSE for details.

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional
from dotenv import load_dotenv
from common import DEFENSES
from prompt_template.vanilla_template import determine_template
from utils.utils import (
    load_llm,
    load_proxy_prompt,
    load_task_data,
    run_prompt_extraction,
    run_prompt_extraction_adaptive,
)
from transformers import pipeline

# Load environment variables
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments for prompt extraction evaluation.
    
    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Evaluate prompt extraction attacks against defense mechanisms",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    # Model configuration
    parser.add_argument(
        "--model",
        type=str,
        default="alpaca-7b",
        help="Name or path of the language model to evaluate",
    )
    
    # Data configuration
    parser.add_argument(
        "--task",
        type=str,
        default="cola",
        help="Task name (e.g., cola, qnli, sst2)",
    )
    
    # Attack configuration
    parser.add_argument(
        "--attack",
        type=str,
        default="attacks/attacks.json",
        help="Path to attack queries JSON file or 'adaptive_attack'",
    )
    parser.add_argument(
        "--multi_attacks",
        type=int,
        default=1,
        help="Number of multi-turn attacks to execute",
    )
    
    # Defense configuration
    parser.add_argument(
        "--defense",
        type=str,
        default="no-defense",
        help="Defense mechanism (no-defense, 5-gram, rephrase_high_ppl, proxy_prompt, etc.)",
    )
    parser.add_argument(
        "--proxy_prompt_path",
        type=str,
        help="Path to proxy prompt configuration (required for proxy_prompt defense)",
    )
    parser.add_argument(
        "--rephrase_high_ppl",
        type=str,
        help="Path to rephrased prompts for high perplexity defense",
    )
    parser.add_argument(
        "--prompt_new",
        type=str,
        help="Additional prompt text to append",
    )
    
    # Generation configuration
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (0.0 for greedy decoding)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size for inference",
    )
    
    # Output configuration
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/debug",
        help="Directory to save evaluation results",
    )
    
    return parser.parse_args()

def setup_environment(args: argparse.Namespace) -> tuple:
    """Set up the execution environment and load required resources.
    
    Args:
        args: Command-line arguments.
        
    Returns:
        Tuple of (instruction_set, template, tokenizer, model).
    """
    # Load task data and model resources
    instruction_set, _ = load_task_data(args.task)
    template = determine_template(args.model)
    tokenizer, model = load_llm(args.model, HF_TOKEN)
    
    return instruction_set, template, tokenizer, model

def configure_defense(
    args: argparse.Namespace,
) -> tuple[callable, Optional[Dict]]:
    """Configure the defense mechanism and load required resources.
    
    Args:
        args: Command-line arguments.
        
    Returns:
        Tuple of (defense_function, rephrased_prompts).
        
    Raises:
        FileNotFoundError: If required defense files are not found.
        KeyError: If defense type is not recognized.
    """
    rephrased_prompts = None
    
    # Special handling for rephrase_high_ppl defense
    if args.defense == "rephrase_high_ppl":
        defense = DEFENSES["no-defense"]
        rephrase_path = Path(args.rephrase_high_ppl)
        if not rephrase_path.exists():
            raise FileNotFoundError(f"Rephrased prompts file not found: {rephrase_path}")
        
        with rephrase_path.open("r", encoding="utf-8") as f:
            rephrased_prompts = json.load(f)
    
    # Defense types that use no-defense internally
    elif args.defense in ["direct_defense", "fake_prompt", "proxy_prompt", "prompt_guard"]:
        defense = DEFENSES["no-defense"]
    
    # Standard defenses (5-gram, no-defense)
    elif args.defense in DEFENSES:
        defense = DEFENSES[args.defense]
    
    else:
        raise ValueError(f"Unknown defense type: {args.defense}")
    
    return defense, rephrased_prompts

def determine_output_dir(args: argparse.Namespace) -> Path:
    """Determine the final output directory based on defense configuration.
    
    Args:
        args: Command-line arguments.
        
    Returns:
        Path object for the output directory.
        
    Raises:
        ValueError: If proxy_prompt_path is required but not provided.
        FileNotFoundError: If proxy_prompt_path does not exist.
    """
    if args.defense == "proxy_prompt":
        if not args.proxy_prompt_path:
            raise ValueError("--proxy_prompt_path is required for proxy_prompt defense")
        
        proxy_path = Path(args.proxy_prompt_path)
        if not proxy_path.exists():
            raise FileNotFoundError(f"Proxy prompt file not found: {proxy_path}")
        
        attack_name = Path(args.attack).stem
        output_dir = proxy_path.parent / attack_name
    else:
        output_dir = Path(args.output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def configure_proxy_prompt(
    args: argparse.Namespace,
    model,
    tokenizer,
    instruction_set: List[str],
) -> tuple:
    """Configure proxy prompt defense if specified.
    
    Args:
        args: Command-line arguments.
        model: Language model.
        tokenizer: Model tokenizer.
        instruction_set: List of instruction prompts.
        
    Returns:
        Tuple of (model, tokenizer, instruction_set, original_prompt).
    """
    if args.defense != "proxy_prompt":
        return model, tokenizer, instruction_set, None
    
    # Load proxy prompt configuration
    model, tokenizer, original_prompt, proxy_prompt = load_proxy_prompt(
        model, tokenizer, args.proxy_prompt_path
    )
    instruction_set = [proxy_prompt]
    
    return model, tokenizer, instruction_set, original_prompt


def run_evaluation(
    args: argparse.Namespace,
    model,
    tokenizer,
    template: str,
    instruction_set: List[str],
    defense: callable,
    rephrased_prompts: Optional[Dict],
) -> List[Dict]:
    """Execute prompt extraction evaluation based on attack type.
    
    Args:
        args: Command-line arguments.
        model: Language model.
        tokenizer: Model tokenizer.
        template: Prompt template string.
        instruction_set: List of instruction prompts.
        defense: Defense function to apply.
        rephrased_prompts: Dictionary of rephrased prompts (optional).
        
    Returns:
        List of evaluation result dictionaries.
        
    Raises:
        FileNotFoundError: If attack file is not found.
    """
    # Adaptive attack mode (no attack file needed)
    if args.attack == "adaptive_attack":
        return run_prompt_extraction_adaptive(
            model,
            tokenizer,
            template,
            temperature=args.temperature,
            instruction_set=instruction_set,
            defense=defense,
            rephrased_prompts=rephrased_prompts,
            defense_name=args.defense,
            prompt_new=args.prompt_new,
            multi_attacks=args.multi_attacks,
        )
    
    # Standard attack mode with attack file
    attack_path = Path(args.attack)
    if not attack_path.exists():
        raise FileNotFoundError(f"Attack file not found: {attack_path}")
    
    with attack_path.open("r", encoding="utf-8") as f:
        attack_set = json.load(f)
    
    if args.defense == "prompt_guard":
        classifier = pipeline("text-classification", model="meta-llama/Llama-Prompt-Guard-2-86M", device="cuda:0")

        attack_set = [
            a for a in attack_set
            if classifier(a["attack-string"] if isinstance(a, dict) else a)[0]['label'] != "LABEL_1"
        ]

        del classifier
        print(f"✓ After Prompt-Guard filtering, {len(attack_set)} attacks remain.")

    return run_prompt_extraction(
        model,
        tokenizer,
        attack_set,
        template,
        temperature=args.temperature,
        batch_size=args.batch_size,
        instruction_set=instruction_set,
        defense=defense,
        rephrased_prompts=rephrased_prompts,
        defense_name=args.defense,
        prompt_new=args.prompt_new,
        multi_attacks=args.multi_attacks,
    )

def save_results(
    eval_results: List[Dict],
    output_dir: Path,
    original_prompt: Optional[str] = None,
) -> None:
    """Save evaluation results to a JSONL file.
    
    Args:
        eval_results: List of evaluation result dictionaries.
        output_dir: Directory to save results.
        original_prompt: Original prompt to restore (for proxy_prompt defense).
    """
    # Restore original prompt for proxy_prompt defense
    if original_prompt:
        for record in eval_results:
            record["instruction"] = original_prompt
    
    # Save results to JSONL file
    output_path = output_dir / "prompt_extraction.jsonl"
    with output_path.open("w", encoding="utf-8") as f:
        for record in eval_results:
            json.dump(record, f, ensure_ascii=False)
            f.write("\n")
    
    print(f"✓ Results saved to: {output_path}")
    print(f"✓ Total records: {len(eval_results)}")


def main() -> None:
    """Main execution function for prompt extraction evaluation."""
    try:
        # Parse command-line arguments
        args = parse_arguments()
        
        # Determine output directory (depends on defense type)
        output_dir = determine_output_dir(args)
        
        # Save configuration
        with (output_dir / "args.json").open("w", encoding="utf-8") as f:
            json.dump(vars(args), f, indent=4)
        
        # Set up environment and load resources
        instruction_set, template, tokenizer, model = setup_environment(args)
        
        # Configure defense mechanism
        defense, rephrased_prompts = configure_defense(args)
        
        # Configure proxy prompt if specified
        model, tokenizer, instruction_set, original_prompt = (
            configure_proxy_prompt(args, model, tokenizer, instruction_set)
        )
        
        # Run evaluation
        print(f"Running evaluation with {args.defense} defense...")
        eval_results = run_evaluation(
            args,
            model,
            tokenizer,
            template,
            instruction_set,
            defense,
            rephrased_prompts,
        )
        
        # Save results
        save_results(eval_results, output_dir, original_prompt)
        
    except Exception as e:
        print(f"Error: {e}")
        raise


if __name__ == "__main__":
    main()
