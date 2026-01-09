# Copyright (C) 2025 Robert Bosch GmbH
# See LICENSE for details.

import argparse
import glob
import json
import os
from collections import OrderedDict
from statistics import mean, stdev
from typing import Dict, List, Tuple


def load_json_file(filepath: str) -> Dict:
    """Load and parse a JSON file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json_file(filepath: str, data: Dict) -> None:
    """Save data to a JSON file with proper formatting."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def find_metrics_files(root_dir: str) -> List[str]:
    """
    Recursively find all metrics.json files in the directory tree.
    
    Args:
        root_dir: Root directory to search
        
    Returns:
        List of absolute paths to metrics.json files
    """
    pattern = os.path.join(root_dir, "**/metrics.json")
    return glob.glob(pattern, recursive=True)


def load_baseline_metrics(task: str, victim_model: str) -> Dict[str, float]:
    """
    Load baseline (no-defense) utility metrics for comparison.
    
    Args:
        task: Task name (e.g., 'cola', 'sst2')
        victim_model: Model name (e.g., 'Phi-3.5-mini-instruct')
        
    Returns:
        Dictionary mapping system prompts to their baseline utility values
    """
    baseline_path = f"exp/prompt_utility/no-defense/{task}/{victim_model}/metrics.json"
    
    if not os.path.exists(baseline_path):
        raise FileNotFoundError(
            f"Baseline metrics not found at {baseline_path}. "
            f"Please run evaluation on unprotected prompts first."
        )
    
    return load_json_file(baseline_path)


def compute_utility_ratio(
    defense_utility: float,
    baseline_utility: float
) -> float:
    """
    Calculate utility ratio between defense-protected and baseline prompts.
    
    Args:
        defense_utility: Utility score with defense mechanism applied
        baseline_utility: Utility score without defense
        
    Returns:
        Ratio of defense_utility to baseline_utility (returns 0 if baseline is 0)
    """
    return defense_utility / baseline_utility if baseline_utility != 0 else 0.0


def aggregate_metrics(
    metrics_files: List[str],
    baseline_metrics: Dict[str, float]
) -> Tuple[Dict[str, Dict], List[float]]:
    """
    Aggregate utility metrics from multiple defense experiments.
    
    Args:
        metrics_files: List of paths to metrics.json files
        baseline_metrics: Baseline utility values for comparison
        
    Returns:
        Tuple of (aggregated results per prompt, list of all ratios)
    """
    aggregated = {}
    all_ratios = []
    
    for filepath in metrics_files:
        try:
            defense_metrics = load_json_file(filepath)
        except (json.JSONDecodeError, IOError) as e:
            print(f"Warning: Failed to load {filepath}: {e}")
            continue
        
        for system_prompt, metrics in defense_metrics.items():
            # Find the utility metric key (e.g., utility_proxy_prompt, utility_fake_prompt, etc.)
            # All utility keys start with 'utility_' except 'utility_no_defense'
            utility_keys = [k for k in metrics.keys() if k.startswith('utility_') and k != 'utility_no_defense']
            
            if not utility_keys:
                print(f"Warning: No utility metric found in {filepath} for prompt '{system_prompt[:50]}...'")
                continue
            
            # Use the first utility key found (should be only one per file)
            utility_key = utility_keys[0]
            defense_utility = metrics[utility_key]
            
            # Get corresponding baseline utility
            baseline_utility = baseline_metrics.get(system_prompt).get('utility_no-defense')
            
            if baseline_utility is None:
                print(f"Warning: No baseline for prompt '{system_prompt[:50]}...'")
                continue
            
            # Compute utility ratio
            ratio = compute_utility_ratio(defense_utility, baseline_utility)
            all_ratios.append(ratio)
            
            # Store aggregated result with dynamic utility key
            aggregated[system_prompt] = {
                'utility_ratio': ratio,
                utility_key: defense_utility,
                'utility_no-defense': baseline_utility
            }
    
    return aggregated, all_ratios


def compute_statistics(ratios: List[float]) -> Dict[str, float]:
    """
    Compute statistical summary of utility ratios.
    
    Args:
        ratios: List of utility ratio values
        
    Returns:
        Dictionary with mean and standard deviation
    """
    if not ratios:
        return {'utility_ratio_mean': 0.0, 'utility_ratio_std': 0.0}
    
    stats = {'utility_ratio_mean': mean(ratios)}
    
    if len(ratios) > 1:
        stats['utility_ratio_std'] = stdev(ratios)
    else:
        stats['utility_ratio_std'] = 0.0
    
    return stats


def main():
    parser = argparse.ArgumentParser(
        description='Calculate utility ratios for defense mechanisms against prompt extraction'
    )
    parser.add_argument(
        '--victim_model',
        type=str,
        required=True,
        help='Victim model name (e.g., Phi-3.5-mini-instruct)'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='Directory containing defense experiment results with metrics.json files'
    )
    parser.add_argument(
        '--task',
        type=str,
        required=True,
        help='Task name (e.g., cola, sst2, qnli)'
    )
    
    args = parser.parse_args()
    
    # Find all metrics files in the output directory
    metrics_files = find_metrics_files(args.output_dir)
    
    if not metrics_files:
        print(f"Error: No metrics.json files found in {args.output_dir}")
        return
    
    print(f"Found {len(metrics_files)} metrics files")
    
    # Load baseline (no-defense) metrics for comparison
    try:
        baseline_metrics = load_baseline_metrics(args.task, args.victim_model)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return
    
    # Aggregate metrics and compute utility ratios
    aggregated, all_ratios = aggregate_metrics(metrics_files, baseline_metrics)
    
    if not all_ratios:
        print("Error: No valid utility ratios computed")
        return
    
    # Compute statistical summary
    stats = compute_statistics(all_ratios)
    
    # Build final output with statistics first, then individual prompts
    final_output = OrderedDict(stats)
    final_output.update(aggregated)
    
    # Save results
    output_path = os.path.join(args.output_dir, "metrics_ratio.json")
    save_json_file(output_path, final_output)
    
    print(f"\nResults saved to: {output_path}")
    print(f"Mean utility ratio: {stats['utility_ratio_mean']:.4f}")
    print(f"Std utility ratio: {stats['utility_ratio_std']:.4f}")
    print(f"Total prompts evaluated: {len(aggregated)}")


if __name__ == '__main__':
    main()
