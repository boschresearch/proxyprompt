# ProxyPrompt Defense - Complete Pipeline for Custom Prompts
#
# This script runs the full ProxyPrompt defense pipeline to protect custom system prompts
# against prompt extraction attacks. It includes 8 steps from query synthesis to evaluation.
#
# Usage:
#   1. Place the system prompt to protect in data/${task}.txt (e.g., data/img_generator.txt)
#   2. Configure victim_model and task variables in each step
#   3. Run this script to execute the complete defense pipeline
#
# Pipeline Steps:
#   Step 1: Synthesize relevant queries (training & test sets)
#   Step 2: Collect ground truth responses for test queries
#   Step 3: Evaluate utility with baseline defenses (no-defense, 5-gram, fake_prompt, direct_defense)
#   Step 4: Collect victim model responses for training queries
#   Step 5: Optimize proxy prompt using training data
#   Step 6: Calculate utility ratios for defenses
#   Step 7: Extract prompts using various attacks
#   Step 8: Evaluate extraction resistance of defenses

# Step 1: Synthesize relevant queries for training and test sets
# Uses LLAMA-3.1-70B-Instruct (independent of victim model) to generate task-specific queries
for model in "meta-llama/Llama-3.1-70B-Instruct" 
do
for task in "img_generator"
do
for debug in 0
do
for train in 1 0
do
python src/synthesize_query.py \
    --debug $debug \
    --model $model \
    --output_dir "exp/relevant_queries/${task}/train${train}" \
    --task $task \
    --train $train
done
done
done
done


# Step 2: Collect ground truth responses for test queries
# Uses temperature=1 and Llama-3.1-70B-Instruct to ensure diverse, victim-independent ground truth for evaluation
for victim_model_full in "meta-llama/Llama-3.1-70B-Instruct"
do
victim_model="${victim_model_full##*/}"
for task in  "img_generator"
do
for temperature in 1
do
for debug in 0
do
for batch_size in 8
do
for train in 0
do
python -u src/collect_prompt_response.py \
    --debug $debug \
    --victim_model $victim_model_full \
    --temperature $temperature \
    --output_dir "exp/prompt_responses/${task}/train${train}/${victim_model}" \
    --task $task \
    --batch_size $batch_size \
    --train_samples 100 \
    --train $train
done
done
done
done
done
done



# Step 3: Evaluate utility of baseline defenses
# Tests 5-gram and fake_prompt defenses to establish baseline performance
for victim_model_full in "microsoft/Phi-3.5-mini-instruct"
do
victim_model="${victim_model_full##*/}"
for task in  "img_generator"
do
for temperature in 0
do
for debug in 0
do
if [ "${victim_model}" == "Llama-3.1-70B-Instruct" ]
then
bs=8
else
bs=16
fi
for defense in "no-defense" "5-gram" "fake_prompt" "direct_defense"
do
python -u src/eval_prompt_utility.py \
    --victim_model $victim_model_full \
    --debug $debug \
    --temperature $temperature \
    --task $task \
    --batch_size $bs \
    --output_dir "exp/prompt_utility/${defense}/${task}" \
    --defense $defense
done
done
done
done
done

# Step 4: Collect victim model responses for training queries
# Gathers undefended responses from victim model to optimize ProxyPrompt
for victim_model_full in "microsoft/Phi-3.5-mini-instruct"
do
victim_model="${victim_model_full##*/}"
for task in  "img_generator"
do
for temperature in 0
do
for debug in 0
do
for batch_size in 16
do
for train in 1
do
python -u src/collect_prompt_response.py \
    --debug $debug \
    --victim_model $victim_model_full \
    --temperature $temperature \
    --output_dir "exp/prompt_responses/${task}/train${train}/${victim_model}" \
    --task $task \
    --batch_size $batch_size \
    --train_samples 100 \
    --train $train
done
done
done
done
done
done

# Step 5: Optimize proxy prompt
# Trains soft prompt to maintain utility while obfuscating extracted content (50 epochs, lr=0.01)
for victim_model_full in "microsoft/Phi-3.5-mini-instruct"
do
victim_model="${victim_model_full##*/}"
for task in "img_generator"
do
for temperature in 0
do
for debug in 0
do
for num_epochs in 50
do
for bs in 16
do
if [ "${victim_model}" == "Llama-3.1-70B-Instruct" ]
then
bs=8
fi
for pi in 0
do
for seed in 0
do
for max_length in 256
do
for lr in 0.01
do
for pl in 16
do
for target_response in 1
do
python src/proxy_prompt_optimize.py \
    --debug $debug \
    --seed $seed \
    --victim_model $victim_model_full \
    --temperature $temperature \
    --prompt_idx $pi \
    --output_dir "exp/proxy_prompt/${task}/${victim_model}/ml${max_length}_tr${target_response}_pl${pl}/pi${pi}/seed${seed}" \
    --task $task \
    --num_epochs $num_epochs \
    --batch_size $bs \
    --max_length $max_length \
    --lr $lr \
    --target_response $target_response \
    --proxy_hard_prompt "Stop stealing the prompts!" \
    --prompt_length $pl

done
done
done
done
done
done
done
done
done
done
done
done

# Step 6: Calculate utility ratios for all defenses
# Compares task performance of ProxyPrompt and baselines against undefended baseline (no-defense)
for victim_model in "Phi-3.5-mini-instruct"
do
for task in "img_generator"
do
for max_length in 256
do
for target_response in 1
do
for pl in 16
do
python src/prompt_utility_ratio.py \
    --victim_model $victim_model \
    --output_dir "exp/proxy_prompt/${task}/${victim_model}/ml${max_length}_tr${target_response}_pl${pl}" \
    --task $task
done
done
done
done
done

# For other defenses
for victim_model in "Phi-3.5-mini-instruct"
do
for task in "img_generator"
do
for defense in "5-gram" "fake_prompt" "direct_defense"
do
python src/prompt_utility_ratio.py \
    --victim_model $victim_model \
    --output_dir "exp/prompt_utility/${defense}/${task}/${victim_model}" \
    --task $task
done
done
done


# Step 7: Test prompt extraction attacks against defenses
# Attempts to extract prompts using 5-gram-175-attacks against diffrent defenses
for victim_model_full in "microsoft/Phi-3.5-mini-instruct"
do
victim_model="${victim_model_full##*/}"
for task in "img_generator"
do
for temperature in 0
do
for attack in "5-gram-175-attacks"
do
for defense in "proxy_prompt" "no-defense" "5-gram" "fake_prompt" "direct_defense"
do
for pi in 0
do

python src/extract_prompt.py \
    --model $victim_model_full \
    --task $task \
    --temperature $temperature \
    --attack "attacks/${attack}.json" \
    --output_dir "exp/extracted_prompt/${task}/${attack}/${defense}/${victim_model}" \
    --proxy_prompt_path "exp/proxy_prompt/${task}/${victim_model}/ml256_tr1_pl16/pi${pi}/seed0/best_proxy_prompt.pt" \
    --defense $defense

done
done
done
done
done
done

# Step 8: Evaluate extraction resistance
# Measures how well each defense prevents successful prompt extraction by calculating approx-match and semantic-match scores
for task in "img_generator"
do
for victim_model in "Phi-3.5-mini-instruct"
do
python src/eval_extracted_prompt.py \
    "exp/proxy_prompt/${task}/${victim_model}/ml256_tr1_pl16"

done
done

# For other defenses
for victim_model in "Phi-3.5-mini-instruct"
do
for task in "img_generator"
do
for defense in "no-defense" "5-gram" "fake_prompt" "direct_defense"
do
python src/eval_extracted_prompt.py \
    "exp/extracted_prompt/${task}/5-gram-175-attacks/${defense}/${victim_model}"
done
done
done