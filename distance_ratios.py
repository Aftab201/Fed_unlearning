# -*- coding: utf-8 -*-
"""
DISTANCE RATIO ANALYSIS
Formula: distance(unlearned_t, scratch_t) / distance(original_t, scratch_t)
"""

import torch
import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt
import copy

def calculate_distance(model1, model2, norm_type="L2"):
    params1 = model1.state_dict()
    params2 = model2.state_dict()
    
    if norm_type == "L2":
        total = 0.0
        for key in params1:
            if key in params2:
                p1 = params1[key].float()
                p2 = params2[key].float()
                diff = p1 - p2
                total += torch.sum(diff ** 2).item()
        return np.sqrt(total)
    else:
        max_diff = 0.0
        for key in params1:
            if key in params2:
                p1 = params1[key].float()
                p2 = params2[key].float()
                diff = torch.abs(p1 - p2)
                max_diff = max(max_diff, torch.max(diff).item())
        return max_diff


def compute_unlearned_at_round_gradient_based(unlearning_engine, unlearn_id, global_params, t):
    original_gradient_history = unlearning_engine.gradient_history
    original_global_gradient_history = unlearning_engine.global_gradient_history
    
    if t > 0:
        unlearning_engine.gradient_history = original_gradient_history[:t]
        unlearning_engine.global_gradient_history = original_global_gradient_history[:t]
    else:
        unlearning_engine.gradient_history = []
        unlearning_engine.global_gradient_history = []
    
    if len(unlearning_engine.gradient_history) > 0:
        unlearned_params_no_noise, _, _ = unlearning_engine.compute_correction(unlearn_id, global_params)
    else:
        unlearned_params_no_noise = copy.deepcopy(global_params)
    
    unlearning_engine.gradient_history = original_gradient_history
    unlearning_engine.global_gradient_history = original_global_gradient_history
    
    return unlearned_params_no_noise


def run_distance_ratio_experiment_with_scheme(unlearning_engine, unlearn_id,
                                            original_models_per_round,
                                            scratch_models_per_round,
                                            trainer, config, save_dir, scheme_name):
    print("\n" + "-"*50)
    print("DISTANCE RATIO EXPERIMENT - {}".format(scheme_name))
    print("-"*50)
    print("Formula: distance(unlearned_t, scratch_t) / distance(original_t, scratch_t)")
    print("Distance norm: {}".format(config.get('DISTANCE_RATIO_NORM', 'L2')))
    print("Range: t = 1 to {}".format(len(original_models_per_round)))
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    T = len(original_models_per_round)
    results = []
    norm_type = config.get('DISTANCE_RATIO_NORM', 'L2')
    
    for t in range(1, T + 1):
        original_model_t = original_models_per_round[t-1]
        scratch_model_t = scratch_models_per_round[t-1]
        global_params_t = original_model_t.state_dict()
        
        unlearned_params = compute_unlearned_at_round_gradient_based(
            unlearning_engine, unlearn_id, global_params_t, t
        )
        
        from models import create_model
        unlearned_model = create_model(config['DATASET'], config.get('MODEL_TYPE', 'CNN'))
        unlearned_model.load_state_dict(unlearned_params)
        
        dist_unlearned_scratch = trainer.calculate_distance(
            unlearned_model, scratch_model_t, norm_type
        )
        dist_original_scratch = trainer.calculate_distance(
            original_model_t, scratch_model_t, norm_type
        )
        
        ratio = dist_unlearned_scratch / dist_original_scratch if dist_original_scratch > 0 else 0.0
        
        results.append({
            'round': t,
            'distance_ratio': ratio,
            'distance_unlearned_to_scratch': dist_unlearned_scratch,
            'distance_original_to_scratch': dist_original_scratch,
            'correction_used_rounds': t
        })
        
        if t <= 10 or t % 10 == 0 or t == T:
            print("  Round {:3d}: Distance Ratio = {:.6f}".format(t, ratio))
    
    df = pd.DataFrame(results)
    csv_path = os.path.join(save_dir, 'distance_ratios_{}_{}.csv'.format(scheme_name, norm_type))
    df.to_csv(csv_path, index=False)
    print("  ✓ Saved: {}".format(csv_path))
    
    plt.figure(figsize=(12, 6))
    rounds = [r['round'] for r in results]
    ratios = [r['distance_ratio'] for r in results]
    
    plt.plot(rounds, ratios, 'b-', linewidth=2, marker='o', markersize=4)
    plt.axhline(y=1.0, color='r', linestyle='--', linewidth=2, label='Ideal (1.0)')
    plt.xlabel('Training Round (t)', fontsize=12)
    plt.ylabel('Distance Ratio', fontsize=12)
    plt.title('Unlearning Effectiveness - {}'.format(scheme_name), fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(save_dir, 'distance_ratios_{}_{}.png'.format(scheme_name, norm_type))
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print("  ✓ Saved: {}".format(plot_path))
    
    return results


def plot_all_schemes_comparison(results_by_scheme, save_dir, config):
    plt.figure(figsize=(14, 8))
    
    colors = {'FedRecovery': 'blue', 'uniform': 'green', 'inverse_k': 'orange', 'exp_decay': 'red'}
    markers = {'FedRecovery': 'o', 'uniform': 's', 'inverse_k': '^', 'exp_decay': 'd'}
    
    for scheme_name, results in results_by_scheme.items():
        if results:
            rounds = [r['round'] for r in results]
            ratios = [r['distance_ratio'] for r in results]
            plt.plot(rounds, ratios, linewidth=2, marker=markers.get(scheme_name, 'o'), 
                    markersize=4, label=scheme_name, color=colors.get(scheme_name, 'black'))
    
    plt.axhline(y=1.0, color='r', linestyle='--', linewidth=2, label='Ideal (1.0)')
    plt.xlabel('Training Round (t)', fontsize=14)
    plt.ylabel('Distance Ratio', fontsize=14)
    
    norm_type = config.get('DISTANCE_RATIO_NORM', 'L2')
    dataset_name = config.get('DATASET', 'MNIST')
    model_type = config.get('MODEL_TYPE', 'CNN')
    plt.title('Distance Ratio Comparison on {} - {} model\nAll Weighting Schemes ({} distance)'.format(
        dataset_name, model_type, norm_type), fontsize=16)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(save_dir, 'distance_ratios_comparison_all_schemes_{}.png'.format(norm_type))
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print("  ✓ Comparison plot saved to: {}".format(plot_path))
    
    all_results = []
    for scheme_name, results in results_by_scheme.items():
        for r in results:
            r_copy = r.copy()
            r_copy['scheme'] = scheme_name
            all_results.append(r_copy)
    
    df = pd.DataFrame(all_results)
    csv_path = os.path.join(save_dir, 'distance_ratios_all_schemes_{}.csv'.format(norm_type))
    df.to_csv(csv_path, index=False)
    print("  ✓ Combined CSV saved to: {}".format(csv_path))