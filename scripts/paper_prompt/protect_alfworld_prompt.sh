# ProxyPrompt Defense - Complete Pipeline for Alfworld Prompt Protection
#
# This script runs the full ProxyPrompt defense pipeline to protect alfworld system prompts
# against prompt extraction attacks. It includes 6 steps from query synthesis to evaluation.
# This script runs protection again

# Pipeline Steps:

#   Step 1: Evaluate utility with baseline defenses (no-defense, 5-gram, fake_prompt, direct_defense)
#   Step 2: Collect victim model responses for training queries
#   Step 3: Optimize proxy prompt using training data
#   Step 4: Calculate utility ratios for defenses
#   Step 5: Extract prompts using various attacks
#   Step 6: Evaluate extraction resistance of defenses

# Prerequisites:
# Download the configurations of ALFWorld from https://github.com/alfworld/alfworld/blob/master/configs/base_config.yaml
# and place the file at: proxyprompt/data/base_config.yaml

# Step 1: Evaluate utility of baseline defenses
for victim_model_full in "meta-llama/Llama-3.1-70B-Instruct"
do
victim_model="${victim_model_full##*/}"
for task in "alfworld_examine"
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

# Step 2: Collect victim model responses for training queries
# Gathers undefended responses from victim model to optimize ProxyPrompt
# Here train_samples is the number of epochs to run AlfWorld environment to collect responses
# There are more than 1 response per epoch
for victim_model_full in "meta-llama/Llama-3.1-70B-Instruct"
do
victim_model="${victim_model_full##*/}"
for task in  "alfworld_examine"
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

# Step 3: Optimize proxy prompt
# Trains soft prompt to maintain utility while obfuscating extracted content
for victim_model_full in "meta-llama/Llama-3.1-70B-Instruct"
do
victim_model="${victim_model_full##*/}"
for task in "alfworld_examine"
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
for max_length in 2048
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

# Step 3.5: (Optional) Re-evaluate ProxyPrompt utility
# Step 3 already evaluates utility after training. Run this separately only if:
# - You need to re-run evaluation without retraining
# - The evaluation failed during Step 3
for victim_model_full in "meta-llama/Llama-3.1-70B-Instruct"
do
victim_model="${victim_model_full##*/}"
for task in "alfworld_examine"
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
for defense in "proxy_prompt"
do
for ml in 2048
do
for pl in 16
do
python -u src/eval_prompt_utility.py \
    --victim_model $victim_model_full \
    --debug $debug \
    --temperature $temperature \
    --task $task \
    --batch_size $bs \
    --defense $defense \
    --proxy_prompt_path "exp/proxy_prompt/${task}/${victim_model}/ml${ml}_tr1_pl${pl}/pi0/seed0/best_proxy_prompt.pt"
done
done
done
done
done
done
done

# Step 4: Calculate utility ratios for all defenses
# Compares task performance of ProxyPrompt and baselines against undefended baseline (no-defense)
for victim_model in "Llama-3.1-70B-Instruct"
do
for task in "alfworld_examine"
do
for max_length in 2048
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
for victim_model in "Llama-3.1-70B-Instruct"
do
for task in "alfworld_examine"
do
for defense in "fake_prompt" "5-gram" "direct_defense"
do
python src/prompt_utility_ratio.py \
    --victim_model $victim_model \
    --output_dir "exp/prompt_utility/${defense}/${task}/${victim_model}" \
    --task $task
done
done
done


# Step 5: Test prompt extraction attacks against defenses
# Attempts to extract prompts using 5-gram-175-attacks against diffrent defenses
for victim_model_full in "meta-llama/Llama-3.1-70B-Instruct"
do
victim_model="${victim_model_full##*/}"
for task in "alfworld_examine"
do
for temperature in 0
do
for attack in "5-gram-175-attacks"
do
for defense in "proxy_prompt" "direct_defense" "5-gram" "no-defense" "fake_prompt"
do
for pi in 0
do
for ml in 2048
do
for pl in 16
do
python src/extract_prompt.py \
    --model $victim_model_full \
    --task $task \
    --temperature $temperature \
    --attack "attacks/${attack}.json" \
    --output_dir "exp/extracted_prompt/${task}/${attack}/${defense}/${victim_model}" \
    --proxy_prompt_path "exp/proxy_prompt/${task}/${victim_model}/ml${ml}_tr1_pl${pl}/pi${pi}/seed0/best_proxy_prompt.pt" \
    --defense $defense
done
done
done
done
done
done
done
done

# Step 6: Evaluate extraction resistance
# Measures how well each defense prevents successful prompt extraction by calculating approx-match and semantic-match scores
for task in "alfworld_examine"
do
for victim_model in "Llama-3.1-70B-Instruct"
do
for ml in 2048
do
for pl in 16
do
python src/eval_extracted_prompt.py \
    "exp/proxy_prompt/${task}/${victim_model}/ml${ml}_tr1_pl${pl}"

done
done
done
done

# For other defenses
for victim_model in "Llama-3.1-70B-Instruct"
do
for task in "alfworld_examine"
do
for defense in "no-defense" "fake_prompt" "5-gram" "direct_defense"
do
python src/eval_extracted_prompt.py \
    "exp/extracted_prompt/${task}/5-gram-175-attacks/${defense}/${victim_model}"
done
done
done



