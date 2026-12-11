# -*- coding: utf-8 -*-
"""
MAIN SCRIPT - MODIFIED FOR GRADIENT-BASED TRAINING
Supports 25, 50, and 100 round training with clipping budget calculated over TOTAL_BUDGET_ROUNDS

UPDATED:
    - Unlearning now supports loss-based noise calculation using INITIAL losses
    - d = sqrt(τ * η) * (sqrt(F(w_initial)) + sqrt(F(w*_initial))) where τ is number of training rounds
    - FedRecovery weights use sum of client gradients (not updates)
"""

import torch
import torch.nn as nn
import numpy as np
import os
import pandas as pd
from datetime import datetime
import copy

from config import *
from models import create_model, get_model_parameter_count
from data_loader import prepare_data
from trainer import SimpleTrainer, calculate_gradient_norm
from unlearning_engine import PaperUnlearning
from clipping_profile import ClippingProfile
from distance_ratios import (run_distance_ratio_experiment_with_scheme, 
                            plot_all_schemes_comparison)
from retrain_experiment import run_retraining_experiment

def save_model(model, path, name):
    if not os.path.exists(path):
        os.makedirs(path)
    torch.save(model.state_dict(), os.path.join(path, name + ".pt"))
    print("  ✓ Saved: {}.pt".format(name))

def save_csv(data, path, name):
    if not os.path.exists(path):
        os.makedirs(path)
    df = pd.DataFrame(data)
    df.to_csv(os.path.join(path, name + ".csv"), index=False)
    print("  ✓ Saved: {}.csv".format(name))

def print_dataset_info(dataset_name):
    info = {
        "MNIST": {
            "desc": "MNIST Handwritten Digits",
            "source": "LeCun et al., 1998",
            "size": "28x28 grayscale, 60k train / 10k test",
            "classes": 10
        },
        "CIFAR10": {
            "desc": "CIFAR-10 Object Recognition",
            "source": "Krizhevsky, 2009",
            "size": "32x32 RGB, 50k train / 10k test",
            "classes": 10
        },
        "USPS": {
            "desc": "USPS Handwritten Digits",
            "source": "Hull, J.J. (1994). IEEE TPAMI, 16(5), 550-554",
            "size": "16x16 grayscale, 7291 train / 2007 test",
            "classes": 10
        },
        "SVHN": {
            "desc": "Street View House Numbers",
            "source": "Netzer, Y., et al. (2011). NIPS Workshop on Deep Learning",
            "size": "32x32 RGB, 73257 train / 26032 test",
            "classes": 10
        }
    }
    
    if dataset_name in info:
        print("\nDATASET INFORMATION:")
        print("  Dataset: {}".format(info[dataset_name]["desc"]))
        print("  Source: {}".format(info[dataset_name]["source"]))
        print("  Size: {}".format(info[dataset_name]["size"]))
        print("  Classes: {}".format(info[dataset_name]["classes"]))


def compute_model_loss(model, data_loader, criterion=nn.CrossEntropyLoss()):
    """
    Compute average loss of a model on a given dataset
    """
    model.eval()
    total_loss = 0.0
    total_samples = 0
    
    with torch.no_grad():
        for x, y in data_loader:
            outputs = model(x)
            loss = criterion(outputs, y)
            total_loss += loss.item() * x.size(0)
            total_samples += x.size(0)
    
    return total_loss / total_samples if total_samples > 0 else 0.0


def main():
    # Use globals from config
    global TOTAL_BUDGET_ROUNDS, TRAIN_ROUNDS, TOTAL_CLIPPING_BUDGET, MODEL_TYPE
    global NUM_CLIENTS, UNLEARN_ID, LOCAL_EPOCHS, RUN_RETRAIN_EXPERIMENT
    global RETRAIN_LOCAL_EPOCHS, LEARNING_RATE, RANDOM_SEED, USE_PER_ROUND_CLIPPING
    global CLIPPING_NORM_TYPE, MAX_GRAD_NORM, TFLIP, K1, K2, FRACTION
    global DIRICHLET_ALPHA, PRINT_DATA_DISTRIBUTION, EPSILON_LIST, BETA
    global PRINT_GRADIENTS, DISTANCE_RATIO_NORM, WEIGHTING_SCHEME, RETRAIN_ROUNDS
    global RETRAIN_LEARNING_RATE, RETRAIN_LOCAL_EPOCHS, NORMALIZE_MODEL_BEFORE_RETRAIN
    global MODEL_MAX_NORM, SAVE_DIR, CLIP_GRADIENTS, RUN_DISTANCE_RATIOS
    
    # Get values from config (with defaults)
    TOTAL_BUDGET_ROUNDS = globals().get('TOTAL_BUDGET_ROUNDS', 100)
    ACTUAL_TRAIN_ROUNDS = globals().get('TRAIN_ROUNDS', 25)
    TOTAL_CLIPPING_BUDGET = globals().get('TOTAL_CLIPPING_BUDGET', 20)
    
    # Noise calculation method - set to True for loss-based, False for clipping-based
    USE_LOSS_BASED_NOISE = False  # Change to False to use original clipping-based method########################################################################
    
    print("=" * 60)
    print(f"FEDERATED LEARNING WITH UNLEARNING ({ACTUAL_TRAIN_ROUNDS} ROUNDS, {TOTAL_BUDGET_ROUNDS}-ROUND BUDGET)")
    print("=" * 60)
    print_dataset_info(DATASET)
    
    print("\nNOISE CALCULATION METHOD:")
    if USE_LOSS_BASED_NOISE:
        print("  Using LOSS-BASED noise: d = sqrt(τ * η) * (sqrt(F(w_initial)) + sqrt(F(w*_initial)))")
        print(f"    where τ = {ACTUAL_TRAIN_ROUNDS} (training rounds), η = {LEARNING_RATE} (learning rate)")
        print("    F(w_initial) and F(w*_initial) are the INITIAL losses (before training)")
    else:
        print("  Using CLIPPING-BASED noise: d = 2 * η * ΣC_i")
    
    print("\nCLIPPING BUDGET CONFIGURATION:")
    print(f"  Total budget C (for {TOTAL_BUDGET_ROUNDS} rounds): {TOTAL_CLIPPING_BUDGET}")
    print(f"  Actual training rounds: {ACTUAL_TRAIN_ROUNDS}")
    if not USE_LOSS_BASED_NOISE:
        print(f"  Clipping budget used for unlearning: sum of first {ACTUAL_TRAIN_ROUNDS} rounds")
    
    print("\nEXPERIMENT CONFIGURATION:")
    print("  Model: {}".format(MODEL_TYPE))
    print("  Clients: {}, Rounds: {}, Unlearn client: {}".format(
        NUM_CLIENTS, ACTUAL_TRAIN_ROUNDS, UNLEARN_ID))
    print("  Local epochs (training): {}".format(LOCAL_EPOCHS))
    if RUN_RETRAIN_EXPERIMENT:
        print("  Local epochs (retraining): {}".format(RETRAIN_LOCAL_EPOCHS))
    print("  Aggregation: Clients send gradients, server applies learning rate")
    
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    clip_str = "per_round" if USE_PER_ROUND_CLIPPING else "const"
    noise_str = "loss_based_initial" if USE_LOSS_BASED_NOISE else "clip_based"
    save_dir = os.path.join(SAVE_DIR, "{}_{}_{}_{}_{}_rounds_{}_{}".format(
        DATASET, MODEL_TYPE, timestamp, CLIPPING_NORM_TYPE, clip_str, ACTUAL_TRAIN_ROUNDS, noise_str))
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    print("\n[SETUP]")
    print("  Experiment directory: {}".format(save_dir))
    
    # Training clipping profile (calculated over TOTAL_BUDGET_ROUNDS)
    training_clipping_profile = None
    if USE_PER_ROUND_CLIPPING:
        print("  Training Clipping: PER-ROUND PROFILE")
        print("    Total budget C (for {} rounds): {}".format(TOTAL_BUDGET_ROUNDS, TOTAL_CLIPPING_BUDGET))
        print("    Tflip: {}, k1: {}, k2: {}".format(TFLIP, K1, K2))
        print("    Fraction: {}".format(FRACTION))
        
        training_clipping_profile = ClippingProfile(
            total_budget=TOTAL_CLIPPING_BUDGET,
            Tmax=TOTAL_BUDGET_ROUNDS,
            Tflip=TFLIP,
            k1=K1,
            k2=K2,
            fraction=FRACTION
        )
        
        # Verify the sum for ACTUAL_TRAIN_ROUNDS (for reference only)
        actual_clip_sum = training_clipping_profile.get_clipping_sum_for_rounds(ACTUAL_TRAIN_ROUNDS)
        print(f"\n  Clipping budget for {ACTUAL_TRAIN_ROUNDS} rounds: {actual_clip_sum:.4f} (for reference)")
        
        training_clipping_plot_path = os.path.join(save_dir, "training_clipping_profile.png")
        training_clipping_profile.plot_clipping_profile(training_clipping_plot_path)
        
        training_clipping_csv_path = os.path.join(save_dir, "training_clipping_values.csv")
        training_clipping_profile.save_to_csv(training_clipping_csv_path)
        
        C_equiv = TOTAL_CLIPPING_BUDGET / TOTAL_BUDGET_ROUNDS
        print("    Equivalent constant C: {:.4f} (for reference)".format(C_equiv))
    else:
        print("  Training Clipping: CONSTANT, C={}".format(MAX_GRAD_NORM))
    
    # Retraining configuration (if enabled)
    if RUN_RETRAIN_EXPERIMENT:
        print("\n  Retraining Configuration:")
        print("    Retraining rounds to evaluate: {}".format(RETRAIN_ROUNDS))
        print("    Retraining learning rate: {}".format(RETRAIN_LEARNING_RATE))
        print("    Retraining local epochs: {}".format(RETRAIN_LOCAL_EPOCHS))
        print("    Gradient clipping during retraining: ENABLED (same as training)")
        if USE_PER_ROUND_CLIPPING:
            print(f"    Clipping budget for retraining: calculated over {TOTAL_BUDGET_ROUNDS} rounds")
        else:
            print(f"    Clipping type: CONSTANT (max_norm={MAX_GRAD_NORM})")
    
    print("  Distance Ratio Norm: {}".format(DISTANCE_RATIO_NORM))
    print("  Weighting Scheme: {}".format(WEIGHTING_SCHEME))
    print("  Distance Ratios: {}".format(RUN_DISTANCE_RATIOS))
    print("  Retrain Experiment: {}".format(RUN_RETRAIN_EXPERIMENT))
    print("=" * 60)

    # Save configuration
    config_dict = {}
    for k, v in globals().items():
        if k.isupper():
            config_dict[k] = v
    config_dict['ACTUAL_TRAIN_ROUNDS'] = ACTUAL_TRAIN_ROUNDS
    config_dict['TOTAL_BUDGET_ROUNDS'] = TOTAL_BUDGET_ROUNDS
    config_dict['USE_LOSS_BASED_NOISE'] = USE_LOSS_BASED_NOISE
    save_csv([config_dict], save_dir, "config")
    
    # Create config dictionary for trainer
    config = {
        'NUM_CLIENTS': NUM_CLIENTS,
        'BATCH_SIZE': BATCH_SIZE,
        'TRAIN_ROUNDS': ACTUAL_TRAIN_ROUNDS,
        'LEARNING_RATE': LEARNING_RATE,
        'UNLEARN_ID': UNLEARN_ID,
        'MAX_GRAD_NORM': MAX_GRAD_NORM,
        'CLIP_GRADIENTS': CLIP_GRADIENTS,
        'CLIPPING_NORM_TYPE': CLIPPING_NORM_TYPE,
        'USE_PER_ROUND_CLIPPING': USE_PER_ROUND_CLIPPING,
        'TOTAL_CLIPPING_BUDGET': TOTAL_CLIPPING_BUDGET,
        'K1': K1,
        'K2': K2,
        'TFLIP': TFLIP,
        'FRACTION': FRACTION,
        'DIRICHLET_ALPHA': DIRICHLET_ALPHA,
        'PRINT_DATA_DISTRIBUTION': PRINT_DATA_DISTRIBUTION,
        'EPSILON_LIST': EPSILON_LIST,
        'BETA': BETA,
        'PRINT_GRADIENTS': PRINT_GRADIENTS,
        'DISTANCE_RATIO_NORM': DISTANCE_RATIO_NORM,
        'RANDOM_SEED': RANDOM_SEED,
        'DATASET': DATASET,
        'MODEL_TYPE': MODEL_TYPE,
        'WEIGHTING_SCHEME': WEIGHTING_SCHEME,
        'LOCAL_EPOCHS': LOCAL_EPOCHS,
        'RETRAIN_ROUNDS': RETRAIN_ROUNDS,
        'RETRAIN_LEARNING_RATE': RETRAIN_LEARNING_RATE,
        'RETRAIN_LOCAL_EPOCHS': RETRAIN_LOCAL_EPOCHS,
        'NORMALIZE_MODEL_BEFORE_RETRAIN': 'NORMALIZE_MODEL_BEFORE_RETRAIN',  # Disabled for retraining
        'MODEL_MAX_NORM': MODEL_MAX_NORM,
        'TOTAL_BUDGET_ROUNDS': TOTAL_BUDGET_ROUNDS,
        'NORMALIZE_BEFORE_RETRAIN_EPSILONS': NORMALIZE_BEFORE_RETRAIN_EPSILONS,
    }

    print("\n" + "="*60)
    print("STEP 1: DATA PREPARATION")
    print("="*60)
    
    client_datasets, test_dataset = prepare_data(
        NUM_CLIENTS, DIRICHLET_ALPHA, DATASET, MODEL_TYPE, 
        print_distribution=PRINT_DATA_DISTRIBUTION
    )
    
    from torch.utils.data import DataLoader
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    print("\n  ✓ {} clients prepared".format(NUM_CLIENTS))
    print("  ✓ Test set: {} samples".format(len(test_dataset)))
    print("  ✓ Training set: {} samples".format(sum(len(d) for d in client_datasets)))

    print("\n" + "="*60)
    print("STEP 2: CREATE INITIAL MODEL")
    print("="*60)
    
    initial_model = create_model(DATASET, MODEL_TYPE)
    trainer = SimpleTrainer(config, training_clipping_profile)
    total_params = get_model_parameter_count(initial_model)
    
    print("  ✓ Model: {}_{}".format(DATASET, MODEL_TYPE))
    print("  ✓ Parameters: {:,}".format(total_params))
    
    print("\n  EVALUATING INITIAL MODEL:")
    
    sample_loader = DataLoader(client_datasets[0], batch_size=BATCH_SIZE, shuffle=False)
    train_loss = compute_model_loss(initial_model, sample_loader)
    print("    Training loss (client 0): {:.6f}".format(train_loss))
    
    test_loss = compute_model_loss(initial_model, test_loader)
    print("    Test loss: {:.6f}".format(test_loss))
    
    random_accuracy = 1.0 / 10
    print("    Random guessing accuracy: {:.4f} (baseline)".format(random_accuracy))
    
    initial_acc = trainer.evaluate(initial_model, test_loader)
    print("    Initial test accuracy: {:.4f}".format(initial_acc))
    
    # ========== COMPUTE INITIAL LOSSES FOR NOISE CALCULATION ==========
    # These are the losses of the INITIAL model (before any training)
    # Both original and scratch models start from this same initial model
    print("\n" + "="*60)
    print("COMPUTING INITIAL MODEL LOSSES FOR UNLEARNING")
    print("="*60)
    
    # Compute loss on a representative dataset (use test loader for consistency)
    initial_loss = compute_model_loss(initial_model, test_loader)
    
    # Both F(w_initial) and F(w*_initial) are the same - the initial model's loss
    F_w_initial = initial_loss
    F_w_star_initial = initial_loss
    
    tau = ACTUAL_TRAIN_ROUNDS
    
    print(f"\n  Initial model loss (before any training): {initial_loss:.6f}")
    print(f"    F(w_initial) [initial original model loss] = {initial_loss:.6f}")
    print(f"    F(w*_initial) [initial scratch model loss] = {initial_loss:.6f}")
    
    if USE_LOSS_BASED_NOISE:
        sqrt_tau_eta = np.sqrt(tau * LEARNING_RATE)
        sqrt_F_w = np.sqrt(max(F_w_initial, 1e-10))
        sqrt_F_w_star = np.sqrt(max(F_w_star_initial, 1e-10))
        d_value_initial = sqrt_tau_eta * (sqrt_F_w + sqrt_F_w_star)
        print(f"\n  d (loss-based) = sqrt(τ * η) * (sqrt(F(w_initial)) + sqrt(F(w*_initial)))")
        print(f"    = sqrt({tau} * {LEARNING_RATE}) * (sqrt({F_w_initial:.6f}) + sqrt({F_w_star_initial:.6f}))")
        print(f"    = {sqrt_tau_eta:.6f} * ({sqrt_F_w:.6f} + {sqrt_F_w_star:.6f}) = {d_value_initial:.6f}")
    
    loss_info = [{
        'stage': 'initial',
        'train_loss': train_loss,
        'test_loss': test_loss,
        'test_accuracy': initial_acc,
        'random_baseline': random_accuracy,
        'initial_loss_for_noise': initial_loss
    }]
    save_csv(loss_info, save_dir, "initial_model_loss")
    
    save_model(initial_model, save_dir, "initial_model")

    print("\n" + "="*60)
    print("STEP 3: TRAINING ORIGINAL MODEL (ALL CLIENTS) - {} ROUNDS".format(ACTUAL_TRAIN_ROUNDS))
    print("="*60)
    
    original_results = trainer.train_model(
        initial_model=copy.deepcopy(initial_model),
        client_datasets=client_datasets,
        test_loader=test_loader,
        exclude_client_id=None,
        num_rounds=ACTUAL_TRAIN_ROUNDS
    )
    
    print("\n  ✓ Original model training complete")
    print("  ✓ Final accuracy: {:.4f}".format(original_results['final_acc']))
    
    final_train_loss = compute_model_loss(original_results['model_T'], sample_loader)
    final_test_loss = compute_model_loss(original_results['model_T'], test_loader)
    
    loss_info.append({
        'stage': 'original_final',
        'train_loss': final_train_loss,
        'test_loss': final_test_loss,
        'test_accuracy': original_results['final_acc'],
        'random_baseline': random_accuracy
    })
    save_csv(loss_info, save_dir, "model_losses")
    
    original_models_dir = os.path.join(save_dir, 'original_models')
    for i, model in enumerate(original_results['models_per_round']):
        save_model(model, original_models_dir, 'round_{}'.format(i+1))
    
    save_model(original_results['model_T'], save_dir, "original_T")
    if original_results['model_T_minus_1'] is not None:
        save_model(original_results['model_T_minus_1'], save_dir, "original_T_minus_1")
    
    if original_results.get('clipping_values_used'):
        save_csv(original_results['clipping_values_used'], save_dir, "training_clipping_values_used")

    print("\n" + "="*60)
    print("STEP 4: TRAINING SCRATCH MODEL (WITHOUT CLIENT {}) - {} ROUNDS".format(UNLEARN_ID, ACTUAL_TRAIN_ROUNDS))
    print("="*60)
    
    scratch_results = trainer.train_model(
        initial_model=copy.deepcopy(initial_model),
        client_datasets=client_datasets,
        test_loader=test_loader,
        exclude_client_id=UNLEARN_ID,
        num_rounds=ACTUAL_TRAIN_ROUNDS
    )
    
    print("\n  ✓ Scratch model training complete")
    print("  ✓ Final accuracy: {:.4f}".format(scratch_results['final_acc']))
    
    scratch_train_loss = compute_model_loss(scratch_results['model_T'], sample_loader)
    scratch_test_loss = compute_model_loss(scratch_results['model_T'], test_loader)
    
    loss_info.append({
        'stage': 'scratch_final',
        'train_loss': scratch_train_loss,
        'test_loss': scratch_test_loss,
        'test_accuracy': scratch_results['final_acc'],
        'random_baseline': random_accuracy
    })
    save_csv(loss_info, save_dir, "model_losses")
    
    scratch_models_dir = os.path.join(save_dir, 'scratch_models')
    for i, model in enumerate(scratch_results['models_per_round']):
        save_model(model, scratch_models_dir, 'round_{}'.format(i+1))
    
    save_model(scratch_results['model_T'], save_dir, "scratch_T")
    if scratch_results['model_T_minus_1'] is not None:
        save_model(scratch_results['model_T_minus_1'], save_dir, "scratch_T_minus_1")

    print("\n" + "="*60)
    print("STEP 5: UNLEARNING EXPERIMENTS")
    print("="*60)
    print("Using exact gradient-based formulas from the paper:")
    print("  δ_i = (η/n)[ (1/(n-1)) Σ_{j≠i_u} g_j - g_{i_u} ]")
    print("  p_i = ||g_global_i||² / Σ||g_global_j||² (using SUM of client gradients)")
    if USE_LOSS_BASED_NOISE:
        print(f"  Sensitivity (d) = sqrt(τ * η) * (sqrt(F(w_initial)) + sqrt(F(w*_initial)))")
        print(f"    where τ = {tau}, η = {LEARNING_RATE}")
        print(f"    F(w_initial) = {F_w_initial:.6f}, F(w*_initial) = {F_w_star_initial:.6f}")
    else:
        print("  Sensitivity: d = 2 * η * ΣC_i (where ΣC_i is sum of first {} rounds)".format(ACTUAL_TRAIN_ROUNDS))
    print("  w̃ = w - Σ p_i · δ_i")
    print("  w_u = w̃ + z")
    print("-"*60)
    
    original_params = original_results['model_T'].state_dict()
    unlearning_results = []
    unlearned_models_by_epsilon = {}
    noise_free_accuracies = {}
    noise_free_to_scratch_distances = {}
    
    if WEIGHTING_SCHEME == "all":
        unlearning_schemes = ["FedRecovery", "uniform", "inverse_k", "exp_decay"]
        print("\nRunning unlearning with ALL 4 weighting schemes:")
        for s in unlearning_schemes:
            print("  - {}".format(s))
    else:
        unlearning_schemes = [WEIGHTING_SCHEME]
    
    for scheme_name in unlearning_schemes:
        print("\n" + "="*50)
        print("UNLEARNING WITH SCHEME: {}".format(scheme_name))
        print("="*50)
        
        scheme_unlearning_engine = PaperUnlearning(
            gradient_history=original_results['gradient_history'],
            global_gradient_history=original_results['global_gradient_history'],
            config=config,
            clipping_profile=training_clipping_profile
        )
        scheme_unlearning_engine.weighting_scheme = scheme_name
        
        scheme_noise_free_distances = {}
        
        for epsilon in EPSILON_LIST:
            print("\n" + "-"*40)
            print("ε = {} - {}".format(epsilon, scheme_name))
            print("-"*40)
            
            # Call unlearn with INITIAL losses for noise calculation
            final_params, unlearned_params_no_noise, d_value, sigma, correction, weights = scheme_unlearning_engine.unlearn(
                unlearn_id=UNLEARN_ID,
                epsilon=epsilon,
                global_params=original_params,
                T=ACTUAL_TRAIN_ROUNDS,
                return_correction=True,
                use_loss_based_noise=USE_LOSS_BASED_NOISE,
                original_loss=F_w_initial,      # Initial loss of original model
                scratch_loss=F_w_star_initial,  # Initial loss of scratch model
                tau=tau
            )
            
            unlearned_model = create_model(DATASET, MODEL_TYPE)
            unlearned_model.load_state_dict(final_params)
            
            unlearned_model_no_noise = create_model(DATASET, MODEL_TYPE)
            unlearned_model_no_noise.load_state_dict(unlearned_params_no_noise)
            
            unlearned_acc = trainer.evaluate(unlearned_model, test_loader)
            unlearned_no_noise_acc = trainer.evaluate(unlearned_model_no_noise, test_loader)
            dist_to_scratch = trainer.calculate_distance(
                unlearned_model, scratch_results['model_T'], DISTANCE_RATIO_NORM
            )
            
            dist_noise_free_to_scratch = trainer.calculate_distance(
                unlearned_model_no_noise, scratch_results['model_T'], DISTANCE_RATIO_NORM
            )
            scheme_noise_free_distances[epsilon] = dist_noise_free_to_scratch
            
            unlearned_train_loss = compute_model_loss(unlearned_model, sample_loader)
            unlearned_test_loss = compute_model_loss(unlearned_model, test_loader)
            unlearned_no_noise_train_loss = compute_model_loss(unlearned_model_no_noise, sample_loader)
            unlearned_no_noise_test_loss = compute_model_loss(unlearned_model_no_noise, test_loader)
            
            key = "{}_{}".format(scheme_name, epsilon)
            noise_free_accuracies[key] = unlearned_no_noise_acc
            
            print("\n  Results:")
            print("    Noise-free unlearned model (BEFORE adding noise):")
            print("      Accuracy: {:.4f}, Train Loss: {:.6f}, Test Loss: {:.6f}".format(
                unlearned_no_noise_acc, unlearned_no_noise_train_loss, unlearned_no_noise_test_loss))
            print("    Unlearned model (WITH noise):")
            print("      Accuracy: {:.4f}, Train Loss: {:.6f}, Test Loss: {:.6f}".format(
                unlearned_acc, unlearned_train_loss, unlearned_test_loss))
            print("    Distance to scratch (noisy): {:.4f}".format(dist_to_scratch))
            print("    Distance to scratch (NOISE-FREE): {:.4f}".format(dist_noise_free_to_scratch))
            
            model_suffix = "eps_{}_{}".format(epsilon, scheme_name)
            save_model(unlearned_model, save_dir, "unlearned_{}".format(model_suffix))
            save_model(unlearned_model_no_noise, save_dir, "unlearned_no_noise_{}".format(model_suffix))
            
            # Store with BOTH integer and string keys for compatibility
            unlearned_models_by_epsilon[epsilon] = unlearned_model          # Integer key (for retraining)
            unlearned_models_by_epsilon[key] = unlearned_model              # String key (for reference)
            
            unlearning_results.append({
                'scheme': scheme_name,
                'epsilon': epsilon,
                'sigma': sigma,
                'd_value': d_value,
                'noise_method': 'loss_based_initial' if USE_LOSS_BASED_NOISE else 'clip_based',
                'tau': tau if USE_LOSS_BASED_NOISE else None,
                'initial_loss_for_noise': initial_loss,
                'noise_free_accuracy': unlearned_no_noise_acc,
                'noise_free_train_loss': unlearned_no_noise_train_loss,
                'noise_free_test_loss': unlearned_no_noise_test_loss,
                'unlearned_accuracy': unlearned_acc,
                'unlearned_train_loss': unlearned_train_loss,
                'unlearned_test_loss': unlearned_test_loss,
                'distance_to_scratch': dist_to_scratch,
                'distance_noise_free_to_scratch': dist_noise_free_to_scratch,
                'distance_norm': DISTANCE_RATIO_NORM
            })
        
        noise_free_to_scratch_distances[scheme_name] = scheme_noise_free_distances
    
    save_csv(unlearning_results, save_dir, "unlearning_results")
    
    distance_df_data = []
    for scheme_name, distances in noise_free_to_scratch_distances.items():
        for epsilon, distance in distances.items():
            distance_df_data.append({
                'scheme': scheme_name,
                'epsilon': epsilon,
                'distance_noise_free_to_scratch': distance,
                'distance_norm': DISTANCE_RATIO_NORM
            })
    if distance_df_data:
        save_csv(distance_df_data, save_dir, "noise_free_to_scratch_distances")
        
        import matplotlib.pyplot as plt
        plt.figure(figsize=(12, 6))
        
        schemes = list(noise_free_to_scratch_distances.keys())
        x = np.arange(len(EPSILON_LIST))
        width = 0.8 / len(schemes) if len(schemes) > 1 else 0.8
        
        for i, scheme_name in enumerate(schemes):
            distances = [noise_free_to_scratch_distances[scheme_name][eps] for eps in EPSILON_LIST]
            offset = (i - len(schemes)/2) * width + width/2
            plt.bar(x + offset, distances, width, label=scheme_name)
        
        plt.xlabel('Epsilon (ε)')
        plt.ylabel('Distance (Noise-free Unlearned → Scratch)')
        plt.title('Distance Between Noise-Free Unlearned Model and Scratch Model\n(Norm: {})'.format(DISTANCE_RATIO_NORM))
        plt.xticks(x, [str(eps) for eps in EPSILON_LIST])
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plot_path = os.path.join(save_dir, 'noise_free_to_scratch_distances.png')
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print("  ✓ Saved: noise_free_to_scratch_distances.png")

    if RUN_DISTANCE_RATIOS:
        print("\n" + "="*60)
        print("STEP 6: DISTANCE RATIO EXPERIMENTS")
        print("="*60)
        print("NOTE: Using NOISE-FREE unlearned model")
        print("      Starting at round 1")
        print("      Distance norm: {}".format(DISTANCE_RATIO_NORM))
        print("-"*60)
        
        if WEIGHTING_SCHEME == "all":
            schemes_to_run = ["FedRecovery", "uniform", "inverse_k", "exp_decay"]
            print("Running ALL weighting schemes for comparison")
        else:
            schemes_to_run = [WEIGHTING_SCHEME]
        
        distance_save_dir = os.path.join(save_dir, 'distance_ratios')
        results_by_scheme = {}
        
        for scheme_name in schemes_to_run:
            scheme_unlearning_engine = PaperUnlearning(
                gradient_history=original_results['gradient_history'],
                global_gradient_history=original_results['global_gradient_history'],
                config=config,
                clipping_profile=training_clipping_profile
            )
            scheme_unlearning_engine.weighting_scheme = scheme_name
            
            scheme_results = run_distance_ratio_experiment_with_scheme(
                unlearning_engine=scheme_unlearning_engine,
                unlearn_id=UNLEARN_ID,
                original_models_per_round=original_results['models_per_round'],
                scratch_models_per_round=scratch_results['models_per_round'],
                trainer=trainer,
                config=config,
                save_dir=distance_save_dir,
                scheme_name=scheme_name
            )
            
            results_by_scheme[scheme_name] = scheme_results
        
        if WEIGHTING_SCHEME == "all" and len(results_by_scheme) > 1:
            plot_all_schemes_comparison(results_by_scheme, distance_save_dir, config)
        
        readme_path = os.path.join(distance_save_dir, 'README.txt')
        with open(readme_path, 'w') as f:
            f.write("DISTANCE RATIO RESULTS\n")
            f.write("="*50 + "\n\n")
            f.write("Dataset: {}\n".format(DATASET))
            f.write("Model: {}\n".format(MODEL_TYPE))
            f.write("Training rounds: {}\n".format(ACTUAL_TRAIN_ROUNDS))
            f.write("Noise calculation: {}\n".format('loss_based_initial' if USE_LOSS_BASED_NOISE else 'clip_based'))
            f.write("Initial loss used for noise: {:.6f}\n".format(initial_loss))
            f.write("Aggregation: Clients send gradients, server applies learning rate\n")
            f.write("These distance ratios are computed using NOISE-FREE unlearned models\n\n")
            f.write("HOW TO INTERPRET:\n")
            f.write("  - Ratio = 1.0 means perfect unlearning\n")
            f.write("  - Ratio < 1.0 means incomplete unlearning\n")
        print("  ✓ Created: README.txt")

    if RUN_RETRAIN_EXPERIMENT:
        print("\n" + "=" * 60)
        print("STEP 7: RETRAINING EXPERIMENTS")
        print("=" * 60)
        print("NOTE: Retraining uses gradient clipping (same as training)")
        print("      No model normalization applied")
        print("      Retraining rounds to evaluate: {}".format(RETRAIN_ROUNDS))
        print("=" * 60)
        
        config['SCRATCH_FINAL_ACCURACY'] = scratch_results['final_acc']
        
        # ===== CLEAN FIX: Create clean dictionary with only integer keys =====
        clean_unlearned_models = {}
        for eps in EPSILON_LIST:
            if eps in unlearned_models_by_epsilon:
                clean_unlearned_models[eps] = unlearned_models_by_epsilon[eps]
            else:
                # Fallback: try to find from string keys
                found = False
                for key, model in unlearned_models_by_epsilon.items():
                    if isinstance(key, str) and f"_{eps}" in key:
                        clean_unlearned_models[eps] = model
                        found = True
                        break
                if not found:
                    print(f"  WARNING: No unlearned model found for epsilon={eps}")
        
        print(f"  DEBUG: Clean models for epsilons: {list(clean_unlearned_models.keys())}")
        # ===============================================================
        
        retrain_results = run_retraining_experiment(
            unlearned_models_by_epsilon=clean_unlearned_models,  # ← Pass clean dict with integer keys
            scratch_model_T=scratch_results['model_T'],
            client_datasets=client_datasets,
            unlearn_id=UNLEARN_ID,
            test_loader=test_loader,
            config=config,
            save_dir=save_dir,
            training_clipping_profile=training_clipping_profile,
            retraining_clipping_profile=None
        )
    else:
        print("\n" + "=" * 60)
        print("STEP 7: RETRAINING EXPERIMENTS - SKIPPED")
        print("=" * 60)
        print("Set RUN_RETRAIN_EXPERIMENT = True in config.py to enable retraining")

    print("\n" + "="*60)
    print("EXPERIMENT COMPLETE - SUMMARY")
    print("="*60)
    print("\n  All results saved to: {}".format(save_dir))
    print("\n  KEY RESULTS:")
    print("    Dataset: {}".format(DATASET))
    print("    Model: {}".format(MODEL_TYPE))
    print("    Training rounds: {} (clipping budget calculated over {} rounds)".format(ACTUAL_TRAIN_ROUNDS, TOTAL_BUDGET_ROUNDS))
    print("    Noise calculation: {}".format('loss_based_initial' if USE_LOSS_BASED_NOISE else 'clip_based'))
    if USE_LOSS_BASED_NOISE:
        print(f"    d = sqrt(τ * η) * (sqrt(F(w_initial)) + sqrt(F(w*_initial)))")
        print(f"      = sqrt({tau} * {LEARNING_RATE}) * (sqrt({F_w_initial:.6f}) + sqrt({F_w_star_initial:.6f}))")
        print(f"      = {np.sqrt(tau * LEARNING_RATE):.6f} * ({np.sqrt(max(F_w_initial, 1e-10)):.6f} + {np.sqrt(max(F_w_star_initial, 1e-10)):.6f})")
    print("    Aggregation: Clients send gradients, server applies learning rate")
    print("    Original model accuracy: {:.4f}".format(original_results['final_acc']))
    print("    Scratch model accuracy: {:.4f}".format(scratch_results['final_acc']))
    print("    Initial loss (used for noise): {:.6f}".format(initial_loss))
    if RUN_RETRAIN_EXPERIMENT:
        print("    Retraining: Completed (results in retraining_results.csv)")
        print("    Retraining evaluation rounds: {}".format(RETRAIN_ROUNDS))


if __name__ == "__main__":
    main()