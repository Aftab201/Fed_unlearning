#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MIA ATTACK - PRECISION ONLY 
Evaluates unlearned models (each epsilon) and retrained models

Supports:
    - USPS dataset
    - MNIST dataset
    - CIFAR10 dataset
    
Supports experiments with different number of training rounds:
    - 25 rounds: Evaluates retrained models at rounds 12, 25
    - 50 rounds: Evaluates retrained models at rounds 25, 50
    - 100 rounds: Evaluates retrained models at rounds 25, 50, 100
    - 200 rounds: Evaluates retrained models at rounds 50, 100, 200

Usage:
    # For CIFAR10 200-round experiment
    python run_mia_attack.py --dataset CIFAR10 --rounds 200 --latest
    
    # For MNIST 25-round experiment
    python run_mia_attack.py --dataset MNIST --rounds 25 --latest
    
    # For USPS 25-round experiment
    python run_mia_attack.py --dataset USPS --rounds 25 --latest
"""

import torch
import numpy as np
import os
import sys
import glob
import argparse
import re
import pandas as pd
from torch.utils.data import DataLoader

sys.path.append('.')
from config import *
from models import create_model
from data_loader import prepare_data
from membership_inference_attack import MembershipInferenceAttack, run_attack_on_model


def get_eval_rounds(num_rounds):
    """
    Get evaluation rounds based on total training rounds
    
    Args:
        num_rounds: Total training rounds (25, 50, 100, or 200)
    
    Returns:
        list: Rounds at which to evaluate retrained models
    """
    if num_rounds == 25:
        return [12, 25]
    elif num_rounds == 50:
        return [25, 50]
    elif num_rounds == 100:
        return [25, 50, 100]
    elif num_rounds == 200:
        return [50, 100, 200]
    else:
        mid_round = num_rounds // 2
        return [mid_round, num_rounds]


def get_base_dir_for_rounds(dataset, num_rounds):
    """Get the base directory name for a specific dataset and number of rounds"""
    dataset_lower = dataset.lower()
    if num_rounds == 25:
        return f"experiment_{dataset_lower}_25_rounds"
    elif num_rounds == 50:
        return f"experiment_{dataset_lower}_50_rounds"
    elif num_rounds == 100:
        return f"experiment_{dataset_lower}_100_rounds"
    elif num_rounds == 200:
        return f"experiment_{dataset_lower}_200_rounds"
    else:
        return f"experiment_{dataset_lower}_{num_rounds}_rounds"


def find_experiment_dirs(base_dir):
    """Find all experiment directories in base_dir"""
    if not os.path.exists(base_dir):
        return []
    
    pattern = os.path.join(base_dir, "*_CNN_*")
    exp_dirs = glob.glob(pattern)
    
    if not exp_dirs:
        if os.path.isdir(base_dir) and ('CNN' in base_dir or 'USPS' in base_dir or 'MNIST' in base_dir or 'CIFAR10' in base_dir):
            exp_dirs = [base_dir]
    
    return exp_dirs


def find_latest_experiment(dataset, num_rounds):
    """Find the most recent experiment directory"""
    base_dir = get_base_dir_for_rounds(dataset, num_rounds)
    
    if not os.path.exists(base_dir):
        print(f"  Directory not found: {base_dir}")
        return None
    
    exp_dirs = find_experiment_dirs(base_dir)
    
    if not exp_dirs:
        print(f"  No experiment directories found in {base_dir}")
        return None
    
    exp_dirs.sort(key=os.path.getmtime, reverse=True)
    return exp_dirs[0]


def find_all_experiments(dataset=None, num_rounds=None):
    """Find all experiment directories"""
    exp_dirs = []
    
    if dataset:
        datasets_to_check = [dataset]
    else:
        datasets_to_check = ["USPS", "MNIST", "CIFAR10"]
    
    for ds in datasets_to_check:
        if num_rounds:
            base_dir = get_base_dir_for_rounds(ds, num_rounds)
            if os.path.exists(base_dir):
                exp_dirs.extend(find_experiment_dirs(base_dir))
        else:
            for rounds in [25, 50, 100, 200]:
                base_dir = get_base_dir_for_rounds(ds, rounds)
                if os.path.exists(base_dir):
                    exp_dirs.extend(find_experiment_dirs(base_dir))
    
    exp_dirs = list(set(exp_dirs))
    exp_dirs.sort()
    return exp_dirs


def detect_dataset_from_dir(exp_dir):
    """Detect dataset from experiment directory name"""
    if 'CIFAR10' in exp_dir:
        return "CIFAR10"
    elif 'USPS' in exp_dir:
        return "USPS"
    elif 'MNIST' in exp_dir:
        return "MNIST"
    else:
        return "CIFAR10"  # Default to CIFAR10


def detect_rounds_from_dir(exp_dir):
    """Detect number of training rounds from experiment directory name"""
    match = re.search(r'rounds_(\d+)', exp_dir)
    if match:
        return int(match.group(1))
    
    if '25_rounds' in exp_dir or '_rounds_25' in exp_dir or '_25_' in exp_dir:
        return 25
    elif '50_rounds' in exp_dir or '_rounds_50' in exp_dir or '_50_' in exp_dir:
        return 50
    elif '100_rounds' in exp_dir or '_rounds_100' in exp_dir or '_100_' in exp_dir:
        return 100
    elif '200_rounds' in exp_dir or '_rounds_200' in exp_dir or '_200_' in exp_dir:
        return 200
    
    match = re.search(r'_(\d+)(?:_|$)', exp_dir)
    if match:
        rounds = int(match.group(1))
        if rounds in [25, 50, 100, 200]:
            return rounds
    
    return 25


def load_model(model_path, dataset_name, model_type, device):
    """Load a saved model from file"""
    if not os.path.exists(model_path):
        return None
    
    try:
        model = create_model(dataset_name, model_type)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model = model.to(device)
        model.eval()
        return model
    except Exception as e:
        print(f"  Warning: Could not load {model_path}: {e}")
        return None


def load_models_from_experiment(save_dir, dataset_name, model_type, device, num_rounds=None):
    """Load all models from experiment directory"""
    
    print(f"\n  Loading models from: {save_dir}")
    
    if dataset_name is None:
        dataset_name = detect_dataset_from_dir(save_dir)
    
    if num_rounds is None:
        num_rounds = detect_rounds_from_dir(save_dir)
    
    eval_rounds = get_eval_rounds(num_rounds)
    print(f"  Detected dataset: {dataset_name}")
    print(f"  Detected training rounds: {num_rounds}")
    print(f"  Will evaluate retrained models at rounds: {eval_rounds}")
    
    models = {}
    
    if not os.path.exists(save_dir):
        print(f"  ERROR: Directory not found")
        return None, None, None, None
    
    all_files = os.listdir(save_dir)
    
    # Load Original Model
    original_path = os.path.join(save_dir, "original_T.pt")
    if os.path.exists(original_path):
        models['original'] = load_model(original_path, dataset_name, model_type, device)
        if models['original']:
            print(f"  ✓ Loaded original_T.pt")
    else:
        print(f"  ✗ original_T.pt not found")
        models['original'] = None
    
    # Load Scratch Model
    scratch_path = os.path.join(save_dir, "scratch_T.pt")
    if os.path.exists(scratch_path):
        models['scratch'] = load_model(scratch_path, dataset_name, model_type, device)
        if models['scratch']:
            print(f"  ✓ Loaded scratch_T.pt")
    
    # Load Unlearned Models
    models['unlearned'] = {}
    for file in all_files:
        if file.startswith("unlearned_eps_") and file.endswith(".pt"):
            parts = file.split('_')
            epsilon = None
            for part in parts:
                if part.isdigit():
                    epsilon = int(part)
                    break
            
            if epsilon is not None and epsilon not in models['unlearned']:
                unlearned_path = os.path.join(save_dir, file)
                model = load_model(unlearned_path, dataset_name, model_type, device)
                if model is not None:
                    models['unlearned'][epsilon] = model
                    print(f"  ✓ Loaded unlearned_eps_{epsilon}.pt")
    
    # Load Retrained Models - ONLY for eval_rounds (no duplicate final)
    models['retrained'] = {}
    for file in all_files:
        if file.startswith("retrained_eps_") and file.endswith(".pt"):
            parts = file.replace('.pt', '').split('_')
            epsilon = None
            round_num = None
            
            for i, part in enumerate(parts):
                if part == 'eps' and i+1 < len(parts):
                    try:
                        epsilon = int(parts[i+1])
                    except ValueError:
                        pass
                if part == 'round' and i+1 < len(parts):
                    try:
                        round_num = int(parts[i+1])
                    except ValueError:
                        pass
            
            if epsilon is None:
                for part in parts:
                    if part.isdigit():
                        if epsilon is None:
                            epsilon = int(part)
                        else:
                            round_num = int(part)
                        break
            
            # Only load models for the evaluation rounds (skip duplicate "final")
            if epsilon is not None and round_num is not None and round_num in eval_rounds:
                retrained_path = os.path.join(save_dir, file)
                model = load_model(retrained_path, dataset_name, model_type, device)
                if model is not None:
                    if epsilon not in models['retrained']:
                        models['retrained'][epsilon] = {}
                    
                    models['retrained'][epsilon][round_num] = model
                    print(f"  ✓ Loaded retrained model: ε={epsilon}, round={round_num}")
    
    return models, dataset_name, num_rounds, eval_rounds


def run_attack_on_experiment(save_dir, client_datasets, test_dataset, device, 
                            force_retrain=False, num_rounds=None, dataset_name=None, 
                            unlearn_id=UNLEARN_ID):
    """Run MIA attack - Precision only"""
    
    print("\n" + "="*60)
    print(f"PROCESSING EXPERIMENT: {os.path.basename(save_dir)}")
    print("="*60)
    
    models, detected_dataset, detected_rounds, eval_rounds = load_models_from_experiment(
        save_dir, dataset_name, MODEL_TYPE, device, num_rounds
    )
    
    if models is None or models.get('original') is None:
        print("  ERROR: Original model not found! Needed as shadow model.")
        return None
    
    print(f"\n  Experiment Details:")
    print(f"    Dataset: {detected_dataset}")
    print(f"    Training rounds: {detected_rounds}")
    print(f"    Evaluation rounds for retrained models: {eval_rounds}")
    
    # Create MIA attacker
    mia_cache_dir = os.path.join(save_dir, f"mia_cache_precision_{detected_dataset}_{detected_rounds}rounds")
    mia = MembershipInferenceAttack(
        num_classes=10,
        device=device,
        random_state=42,
        cache_dir=mia_cache_dir
    )
    
    all_results = []
    
    # ========== 1. ORIGINAL MODEL ==========
    print("\n" + "="*60)
    print("1. ORIGINAL MODEL (Baseline - should have high precision)")
    print("="*60)
    
    precision_original = run_attack_on_model(
        mia=mia,
        original_model=models['original'],
        target_model=models['original'],
        client_datasets=client_datasets,
        unlearn_id=unlearn_id,
        test_dataset=test_dataset,
        model_name="Original_Model",
        include_client9_in_shadow=True,
        force_retrain=force_retrain,
        use_regular_client=True
    )
    
    all_results.append({
        'dataset': detected_dataset,
        'model_type': 'original',
        'epsilon': None,
        'round': None,
        'precision': precision_original,
        'training_rounds': detected_rounds
    })
    
    # ========== 2. SCRATCH MODEL ==========
    if 'scratch' in models and models['scratch'] is not None:
        print("\n" + "="*60)
        print("2. SCRATCH MODEL (Trained without client 9)")
        print("="*60)
        
        mia.attack_model = None
        
        precision_scratch = run_attack_on_model(
            mia=mia,
            original_model=models['original'],
            target_model=models['scratch'],
            client_datasets=client_datasets,
            unlearn_id=unlearn_id,
            test_dataset=test_dataset,
            model_name="Scratch_Model",
            include_client9_in_shadow=False,
            force_retrain=False,
            use_regular_client=False
        )
        
        all_results.append({
            'dataset': detected_dataset,
            'model_type': 'scratch',
            'epsilon': None,
            'round': None,
            'precision': precision_scratch,
            'training_rounds': detected_rounds
        })
    
    # ========== 3. UNLEARNED MODELS ==========
    print("\n" + "="*60)
    print("3. UNLEARNED MODELS (Each Epsilon)")
    print("   Expected precision ~0.50 if unlearning successful")
    print("="*60)
    
    for epsilon in sorted(models['unlearned'].keys()):
        print(f"\n  --- Unlearned Model ε={epsilon} ---")
        
        mia.attack_model = None
        
        precision = run_attack_on_model(
            mia=mia,
            original_model=models['original'],
            target_model=models['unlearned'][epsilon],
            client_datasets=client_datasets,
            unlearn_id=unlearn_id,
            test_dataset=test_dataset,
            model_name=f"Unlearned_ε={epsilon}",
            include_client9_in_shadow=False,
            force_retrain=False,
            use_regular_client=False
        )
        
        all_results.append({
            'dataset': detected_dataset,
            'model_type': 'unlearned',
            'epsilon': epsilon,
            'round': None,
            'precision': precision,
            'training_rounds': detected_rounds
        })
    
    # ========== 4. RETRAINED MODELS ==========
    if models.get('retrained'):
        print("\n" + "="*60)
        print(f"4. RETRAINED MODELS")
        print(f"   Evaluation rounds: {eval_rounds}")
        print("="*60)
        
        for epsilon in sorted(models['retrained'].keys()):
            print(f"\n  --- Retrained Models ε={epsilon} ---")
            
            # Process rounds in sorted order
            for round_num in sorted(models['retrained'][epsilon].keys()):
                retrained_model = models['retrained'][epsilon][round_num]
                print(f"\n    Evaluating model after {round_num} rounds...")
                
                mia.attack_model = None
                
                precision = run_attack_on_model(
                    mia=mia,
                    original_model=models['original'],
                    target_model=retrained_model,
                    client_datasets=client_datasets,
                    unlearn_id=unlearn_id,
                    test_dataset=test_dataset,
                    model_name=f"Retrained_ε={epsilon}_round_{round_num}",
                    include_client9_in_shadow=False,
                    force_retrain=False,
                    use_regular_client=False
                )
                
                all_results.append({
                    'dataset': detected_dataset,
                    'model_type': 'retrained',
                    'epsilon': epsilon,
                    'round': round_num,
                    'precision': precision,
                    'training_rounds': detected_rounds
                })
                
                print(f"      Precision: {precision:.4f}")
    else:
        print("\n" + "="*60)
        print("4. RETRAINED MODELS - None found")
        print("="*60)
    
    # ========== SUMMARY ==========
    print("\n" + "="*60)
    print(f"PRECISION RESULTS SUMMARY ({detected_dataset} Dataset - {detected_rounds} Rounds)")
    print("="*60)
    print("\n  According to the paper:")
    print("    - Precision ~0.50 = Successful unlearning")
    print("    - Precision >0.70 = Data still identifiable")
    print("-"*80)
    
    print("\n  Model Type              | ε | Round | Precision")
    print("  ─────────────────────────────────────────────────")
    
    # Sort results: original first, then scratch, then unlearned by epsilon, then retrained by epsilon and round
    def sort_key(result):
        order = {'original': 0, 'scratch': 1, 'unlearned': 2, 'retrained': 3}
        round_val = result['round'] if result['round'] is not None else 0
        epsilon_val = result['epsilon'] if result['epsilon'] is not None else 0
        return (order[result['model_type']], epsilon_val, round_val)
    
    sorted_results = sorted(all_results, key=sort_key)
    
    for result in sorted_results:
        model_type = result['model_type']
        epsilon = result['epsilon'] if result['epsilon'] is not None else '-'
        round_num = result['round'] if result['round'] is not None else '-'
        precision = result['precision']
        
        if model_type == 'original':
            display = f"Original (FedAvg)"
        elif model_type == 'scratch':
            display = f"Scratch"
        elif model_type == 'unlearned':
            display = f"Unlearned"
        elif model_type == 'retrained':
            display = f"Retrained"
        else:
            display = model_type
        
        row = f"  {display:20} | {str(epsilon):3} | {str(round_num):5} | {precision:.4f}"
        print(row)
    
    # Save results to CSV
    results_filename = f'mia_precision_results_{detected_dataset}_{detected_rounds}rounds.csv'
    results_path = os.path.join(save_dir, results_filename)
    df_results = pd.DataFrame(all_results)
    df_results.to_csv(results_path, index=False)
    print(f"\n  ✓ Saved results to: {results_path}")
    
    # Print interpretation
    print("\n" + "="*60)
    print("INTERPRETATION")
    print("="*60)
    
    orig_prec = next((r['precision'] for r in all_results if r['model_type'] == 'original'), 0)
    if orig_prec > 0.7:
        print(f"  ✅ Original Model: Precision={orig_prec:.4f} → Attack works (expected)")
    else:
        print(f"  ⚠️ Original Model: Precision={orig_prec:.4f} → Attack may be weak")
    
    for result in all_results:
        if result['model_type'] == 'unlearned':
            eps = result['epsilon']
            prec = result['precision']
            if prec < 0.55:
                print(f"  ✅ Unlearned ε={eps}: Precision={prec:.4f} → SUCCESSFUL UNLEARNING")
            elif prec < 0.65:
                print(f"  ⚠️ Unlearned ε={eps}: Precision={prec:.4f} → PARTIAL UNLEARNING")
            else:
                print(f"  ❌ Unlearned ε={eps}: Precision={prec:.4f} → UNLEARNING FAILED")
    
    for result in all_results:
        if result['model_type'] == 'retrained':
            eps = result['epsilon']
            round_num = result['round']
            prec = result['precision']
            if prec < 0.55:
                print(f"  ✅ Retrained ε={eps} (round {round_num}): Precision={prec:.4f} → SUCCESSFUL")
            elif prec < 0.65:
                print(f"  ⚠️ Retrained ε={eps} (round {round_num}): Precision={prec:.4f} → PARTIAL")
            else:
                print(f"  ❌ Retrained ε={eps} (round {round_num}): Precision={prec:.4f} → FAILED")
    
    return all_results


def main():
    parser = argparse.ArgumentParser(description='MIA Attack - Precision Only')
    parser.add_argument('experiment', nargs='?', default=None, help='Path to experiment directory')
    parser.add_argument('--list', action='store_true', help='List all available experiments')
    parser.add_argument('--latest', action='store_true', help='Run on the latest experiment')
    parser.add_argument('--all', action='store_true', help='Run on all experiments')
    parser.add_argument('--force-retrain', action='store_true', help='Force retraining of attack model')
    parser.add_argument('--rounds', type=int, choices=[25, 50, 100, 200], default=None,
                       help='Number of training rounds (25, 50, 100, or 200)')
    parser.add_argument('--dataset', type=str, choices=['USPS', 'MNIST', 'CIFAR10'], default='CIFAR10',
                       help='Dataset to use (USPS, MNIST, or CIFAR10)')
    
    args = parser.parse_args()
    
    print("="*60)
    print(f"MIA ATTACK - PRECISION ONLY ({args.dataset} DATASET)")
    if args.rounds:
        print(f"Target rounds: {args.rounds}")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n  Using device: {device}")
    print(f"  Dataset: {args.dataset}")
    print(f"  Model type: {MODEL_TYPE}")
    print(f"  Unlearn client ID: {UNLEARN_ID}")
    
    # Handle list mode
    if args.list:
        if args.rounds:
            exp_dirs = find_all_experiments(args.dataset, args.rounds)
            print(f"\n  Available {args.dataset} {args.rounds}-round experiments:")
        else:
            exp_dirs = find_all_experiments(args.dataset)
            print(f"\n  Available {args.dataset} experiments:")
        
        if not exp_dirs:
            print("  No experiments found!")
            return
        
        for i, exp_dir in enumerate(exp_dirs):
            rounds = detect_rounds_from_dir(exp_dir)
            print(f"    {i+1}. {os.path.basename(exp_dir)} ({rounds} rounds)")
        return
    
    # Determine which experiments to process
    experiments_to_process = []
    
    if args.all:
        experiments_to_process = find_all_experiments(args.dataset, args.rounds)
        if experiments_to_process:
            print(f"\n  Processing ALL {len(experiments_to_process)} experiments...")
        else:
            print(f"\n  No experiments found!")
            return
    
    elif args.latest or args.experiment is None:
        if args.rounds is None:
            print("\n  Error: Please specify --rounds (25, 50, 100, or 200) when using --latest")
            return
        
        latest = find_latest_experiment(args.dataset, args.rounds)
        if latest:
            experiments_to_process = [latest]
            rounds = detect_rounds_from_dir(latest)
            print(f"\n  Processing LATEST {args.dataset} {rounds}-round experiment: {os.path.basename(latest)}")
        else:
            print(f"\n  No {args.dataset} {args.rounds}-round experiments found!")
            return
    
    elif args.experiment:
        if os.path.exists(args.experiment):
            experiments_to_process = [args.experiment]
        else:
            if args.rounds:
                base_dir = get_base_dir_for_rounds(args.dataset, args.rounds)
                full_path = os.path.join(base_dir, args.experiment)
                if os.path.exists(full_path):
                    experiments_to_process = [full_path]
                else:
                    print(f"\n  Experiment not found: {args.experiment}")
                    return
            else:
                print(f"\n  Experiment not found: {args.experiment}")
                return
    
    if not experiments_to_process:
        print("\n  No experiments to process!")
        return
    
    # Prepare data
    print("\n" + "="*50)
    print(f"Loading {args.dataset} Data")
    print("="*50)
    
    client_datasets, test_dataset = prepare_data(
        NUM_CLIENTS, DIRICHLET_ALPHA, args.dataset, MODEL_TYPE, 
        print_distribution=False
    )
    
    print(f"  Loaded {len(client_datasets)} clients")
    print(f"  Test dataset size: {len(test_dataset)}")
    
    # Process each experiment
    for exp_dir in experiments_to_process:
        exp_dataset = detect_dataset_from_dir(exp_dir)
        exp_rounds = detect_rounds_from_dir(exp_dir)
        run_attack_on_experiment(
            save_dir=exp_dir,
            client_datasets=client_datasets,
            test_dataset=test_dataset,
            device=device,
            force_retrain=args.force_retrain,
            num_rounds=exp_rounds,
            dataset_name=exp_dataset,
            unlearn_id=UNLEARN_ID
        )
    
    print("\n  ✅ MIA Attack (Precision Only) completed!")


if __name__ == "__main__":
    main()