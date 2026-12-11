# -*- coding: utf-8 -*-
"""
RETRAINING EXPERIMENTS - FEDERATED LEARNING WAY WITH WEIGHTED AVERAGE
================================================================================

This script measures how well unlearned models recover when retrained using
federated learning with WEIGHTED AVERAGE aggregation (by client dataset size).

UPDATED:
    - Weighted average aggregation based on client dataset sizes
    - One-time model normalization for specified epsilon values
    - Uses L-infinity norm normalization
    - Simplified integer key handling (expects clean dict from main2.py)
"""

import torch
import torch.nn as nn
import torch.optim as optim
import copy
import numpy as np
import os
import pandas as pd
from torch.utils.data import DataLoader


def compute_gradient_norm_from_dict(grad_dict, norm_type="Linf"):
    """
    Compute the norm of a gradient/update dictionary
    """
    if not grad_dict:
        return 0.0
    
    if norm_type == "L2":
        flat_list = []
        for key in grad_dict:
            if grad_dict[key] is not None:
                flat_list.append(grad_dict[key].flatten())
        if flat_list:
            flat = torch.cat(flat_list)
            return torch.norm(flat, p=2).item()
        return 0.0
    else:
        max_val = 0.0
        for key in grad_dict:
            if grad_dict[key] is not None:
                val = torch.max(torch.abs(grad_dict[key])).item()
                max_val = max(max_val, val)
        return max_val


def compute_model_linf_norm(model):
    """
    Compute the L-infinity norm (maximum absolute value) of all model parameters
    """
    max_abs_value = 0.0
    for param in model.parameters():
        param_max = torch.max(torch.abs(param.data)).item()
        max_abs_value = max(max_abs_value, param_max)
    return max_abs_value


def normalize_model_parameters_linf(model, max_norm=1.0):
    """
    Normalize model parameters using L-infinity norm: w_clipped = min(1, max_norm/||w||∞) * w
    
    Args:
        model: PyTorch model
        max_norm: Maximum allowed L-infinity norm (default 1.0)
    
    Returns:
        normalized_model: Model with normalized parameters
        original_norm: Original L-infinity norm before normalization
        was_normalized: Boolean indicating if normalization was applied
    """
    total_norm = compute_model_linf_norm(model)
    
    if total_norm > max_norm:
        scale = max_norm / total_norm
        with torch.no_grad():
            for param in model.parameters():
                param.data *= scale
        print(f"        ✓ Model normalized: Linf norm {total_norm:.6f} → {max_norm:.6f} (scale={scale:.6f})")
        return model, total_norm, True
    else:
        print(f"        ✓ Model within norm limit: Linf norm {total_norm:.6f} <= {max_norm:.6f} (no normalization needed)")
        return model, total_norm, False


def clip_gradients_dict(gradients, max_norm, norm_type="Linf"):
    """
    Clip the norm of a gradient dictionary (same as trainer.py)
    """
    if max_norm <= 0 or not gradients:
        return gradients, 0.0, 1.0, False
    
    if norm_type == "L2":
        flat_grad = []
        for key in gradients:
            if gradients[key] is not None:
                flat_grad.append(gradients[key].flatten())
        
        if not flat_grad:
            return gradients, 0.0, 1.0, False
            
        flat_grad = torch.cat(flat_grad)
        total_norm = torch.norm(flat_grad, p=2).item()
        
        if total_norm > max_norm:
            clip_coef = max_norm / (total_norm + 1e-6)
            clipped_gradients = {}
            for key in gradients:
                if gradients[key] is not None:
                    clipped_gradients[key] = gradients[key] * clip_coef
            return clipped_gradients, total_norm, clip_coef, True
        else:
            return gradients, total_norm, 1.0, False
            
    else:  # Linf
        max_abs_value = 0.0
        for key in gradients:
            if gradients[key] is not None:
                param_max = torch.max(torch.abs(gradients[key])).item()
                max_abs_value = max(max_abs_value, param_max)
        
        if max_abs_value > max_norm:
            clip_coef = max_norm / (max_abs_value + 1e-6)
            clipped_gradients = {}
            for key in gradients:
                if gradients[key] is not None:
                    clipped_gradients[key] = gradients[key] * clip_coef
            return clipped_gradients, max_abs_value, clip_coef, True
        else:
            return gradients, max_abs_value, 1.0, False


def get_client_weights(client_datasets, unlearn_id):
    """
    Compute weights for each client based on dataset size (excluding unlearned client)
    
    Returns:
        dict: {client_id: weight} where weight = samples_i / total_samples
    """
    # Get number of samples per active client
    client_sizes = []
    client_ids = []
    for cid, dataset in enumerate(client_datasets):
        if cid != unlearn_id:
            client_sizes.append(len(dataset))
            client_ids.append(cid)
    
    total_samples = sum(client_sizes)
    
    # Compute weights
    weights = {}
    for cid, size in zip(client_ids, client_sizes):
        weights[cid] = size / total_samples if total_samples > 0 else 1.0 / len(client_ids)
    
    return weights


def retrain_client_with_clipping(model, dataloader, learning_rate, local_epochs, 
                                  max_norm, norm_type, momentum=0.9, weight_decay=5e-4):
    """
    Client retraining WITH gradient clipping (using SGD with Momentum)
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    
    # Store initial model parameters
    initial_params = {}
    for name, param in model.named_parameters():
        initial_params[name] = param.data.clone()
    
    # Create optimizer with momentum
    optimizer = optim.SGD(
        model.parameters(),
        lr=learning_rate,
        momentum=momentum,
        weight_decay=weight_decay
    )
    
    # Local training for multiple epochs
    for epoch in range(local_epochs):
        # Reset accumulated gradients
        accumulated_gradients = {}
        for name, param in model.named_parameters():
            accumulated_gradients[name] = torch.zeros_like(param.data)
        
        epoch_batch_count = 0
        
        # Accumulate gradients over all batches
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            preds = model(x)
            loss = criterion(preds, y)
            loss.backward()
            
            for name, param in model.named_parameters():
                if param.grad is not None:
                    accumulated_gradients[name] += param.grad.data.clone()
            
            epoch_batch_count += 1
        
        # Average the accumulated gradients
        for name in accumulated_gradients:
            if epoch_batch_count > 0:
                accumulated_gradients[name] /= epoch_batch_count
        
        # Clip gradients if enabled
        if max_norm > 0:
            clipped_gradients, _, _, _ = clip_gradients_dict(
                accumulated_gradients, max_norm, norm_type
            )
        else:
            clipped_gradients = accumulated_gradients
        
        # Update model with clipped gradients
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in clipped_gradients and clipped_gradients[name] is not None:
                    grad = clipped_gradients[name].to(param.device)
                    param.data -= learning_rate * grad
    
    # Compute total update (final - initial)
    total_update = {}
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in initial_params:
                total_update[name] = (param.data - initial_params[name]).cpu().clone()
    
    return total_update


def retrain_client_no_clipping(model, dataloader, learning_rate, local_epochs, momentum=0.9, weight_decay=5e-4):
    """
    Client retraining WITH Mini-Batch SGD + Momentum (NO CLIPPING)
    Matches the updated train_client method
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    
    # Store initial model parameters
    initial_params = {}
    for name, param in model.named_parameters():
        initial_params[name] = param.data.clone()
    
    # Create optimizer ONCE (with momentum)
    optimizer = optim.SGD(
        model.parameters(),
        lr=learning_rate,
        momentum=momentum,
        weight_decay=weight_decay
    )
    
    # Standard mini-batch training (update after each batch)
    for epoch in range(local_epochs):
        model.train()
        
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            preds = model(x)
            loss = criterion(preds, y)
            loss.backward()
            
            # NO CLIPPING
            optimizer.step()  # UPDATE AFTER EACH BATCH!
    
    # Compute total update (final - initial)
    total_update = {}
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in initial_params:
                total_update[name] = (param.data - initial_params[name]).cpu().clone()
    
    return total_update


def retrain_model_federated(unlearned_model, client_datasets, unlearn_id, test_loader, 
                           num_rounds, learning_rate, batch_size, 
                           local_epochs, print_gradients=False,
                           clipping_profile=None, use_per_round_clipping=False,
                           max_grad_norm=10, clipping_norm_type="Linf",
                           clip_gradients=True, save_dir=None, epsilon=None,
                           normalize_before_retrain=False, model_max_norm=1.0):
    """
    Retrain an unlearned model using federated learning with WEIGHTED AVERAGE aggregation
    
    Weighted average: Clients with more data have more influence on the global model.
    weight_i = samples_i / total_samples
    
    Args:
        normalize_before_retrain: Apply one-time L-infinity normalization before retraining
            (useful for epsilon=1 where noise damages the model)
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    global_model = copy.deepcopy(unlearned_model).to(device)
    
    # ========== ONE-TIME MODEL NORMALIZATION BEFORE RETRAINING ==========
    if normalize_before_retrain:
        print(f"\n    ONE-TIME MODEL NORMALIZATION BEFORE RETRAINING (L-infinity norm):")
        linf_norm_before = compute_model_linf_norm(global_model)
        print(f"        Model Linf norm before normalization: {linf_norm_before:.6f}")
        
        global_model, original_norm, was_normalized = normalize_model_parameters_linf(
            global_model, max_norm=model_max_norm
        )
        
        # Evaluate after normalization to see the effect
        global_model_cpu = global_model.cpu()
        acc_after_norm = evaluate_model(global_model_cpu, test_loader)
        global_model = global_model.to(device)
        print(f"        Accuracy after normalization: {acc_after_norm:.4f}")
        
        # Save normalized model
        if save_dir and epsilon is not None:
            normalized_path = os.path.join(save_dir, f"retrained_eps_{epsilon}_normalized_before.pt")
            torch.save(global_model.cpu().state_dict(), normalized_path)
            print(f"        ✓ Saved normalized model: {normalized_path}")
            global_model = global_model.to(device)
    else:
        # Check if normalization is needed (warn if model is damaged)
        linf_norm = compute_model_linf_norm(global_model)
        if linf_norm > 10.0:
            print(f"    WARNING: Model Linf norm = {linf_norm:.6f} (very large! Consider enabling normalize_before_retrain for epsilon={epsilon})")
    
    # Get client weights based on dataset size
    client_weights = get_client_weights(client_datasets, unlearn_id)
    
    # Print retraining configuration
    active_clients = [cid for cid in range(len(client_datasets)) if cid != unlearn_id]
    num_active_clients = len(active_clients)
    
    print("\n    RETRAINING WITH FEDERATED LEARNING (WEIGHTED AVERAGE):")
    print("      Rounds: {}, Local epochs: {}, Clients: {}/{}".format(
        num_rounds, local_epochs, num_active_clients, len(client_datasets)))
    print("      Aggregation: WEIGHTED AVERAGE (by client dataset size)")
    print("      Method: Clients send total parameter updates, server applies updates")
    print(f"      Gradient clipping: {'ENABLED' if clip_gradients else 'DISABLED'}")
    
    if clip_gradients:
        if use_per_round_clipping and clipping_profile is not None:
            print(f"      Clipping type: PER-ROUND (using profile)")
        else:
            print(f"      Clipping type: CONSTANT (max_norm={max_grad_norm})")
        print(f"      Clipping norm: {clipping_norm_type}")
    
    # Print client weights
    print("\n      Client weights (by dataset size):")
    for cid in sorted(client_weights.keys()):
        print(f"        Client {cid}: {client_weights[cid]:.4f}")
    
    # Store initial parameters for verification
    initial_params = {}
    for name, param in global_model.named_parameters():
        initial_params[name] = param.data.clone()
    
    accuracies = {}
    
    # Get clipping value for a specific round (only used if clip_gradients=True)
    def get_clipping_value(round_num):
        if use_per_round_clipping and clipping_profile is not None:
            if round_num <= clipping_profile.Tmax:
                return clipping_profile.get_clipping_value(round_num)
            else:
                return clipping_profile.get_clipping_value(clipping_profile.Tmax)
        else:
            return max_grad_norm
    
    # Main retraining loop
    for round_idx in range(1, num_rounds + 1):
        if print_gradients or round_idx == 1 or round_idx % 10 == 0:
            if clip_gradients:
                current_clip = get_clipping_value(round_idx)
                print(f"      Round {round_idx:3d}: lr={learning_rate}, C={current_clip:.6f}")
            else:
                print(f"      Round {round_idx:3d}: lr={learning_rate}, CLIPPING=DISABLED")
        
        all_client_updates = []
        all_client_ids = []
        
        # Client loop
        for cid, dataset in enumerate(client_datasets):
            if cid == unlearn_id:
                continue
            
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
            local_model = copy.deepcopy(global_model)
            
            # Choose client retraining method based on clip_gradients flag
            if clip_gradients:
                current_clip = get_clipping_value(round_idx)
                client_update = retrain_client_with_clipping(
                    model=local_model,
                    dataloader=dataloader,
                    learning_rate=learning_rate,
                    local_epochs=local_epochs,
                    max_norm=current_clip,
                    norm_type=clipping_norm_type
                )
            else:
                client_update = retrain_client_no_clipping(
                    model=local_model,
                    dataloader=dataloader,
                    learning_rate=learning_rate,
                    local_epochs=local_epochs
                )
            
            if client_update:
                all_client_updates.append(client_update)
                all_client_ids.append(cid)
        
        # Server aggregation: WEIGHTED AVERAGE
        if not all_client_updates:
            if print_gradients:
                print(f"      Round {round_idx}: No updates received!")
            continue
        
        # Initialize average update
        avg_update = {}
        for key in all_client_updates[0].keys():
            avg_update[key] = torch.zeros_like(all_client_updates[0][key])
        
        # ===== WEIGHTED AVERAGE: Apply weights to each client's update =====
        total_weight = 0.0
        for client_update, cid in zip(all_client_updates, all_client_ids):
            weight = client_weights.get(cid, 1.0 / len(all_client_updates))
            total_weight += weight
            
            for key in client_update.keys():
                if key in avg_update:
                    # Weighted contribution
                    avg_update[key] += weight * client_update[key]
        
        # Normalize by total weight (should be 1.0, but safe)
        if total_weight > 0:
            for key in avg_update.keys():
                avg_update[key] /= total_weight
        
        # Calculate and print average update norm
        if print_gradients and (round_idx == 1 or round_idx % 10 == 0):
            avg_norm_linf = compute_gradient_norm_from_dict(avg_update, 'Linf')
            avg_norm_l2 = compute_gradient_norm_from_dict(avg_update, 'L2')
            print(f"        Avg update (WEIGHTED) sent to server: Linf norm = {avg_norm_linf:.6f}, L2 norm = {avg_norm_l2:.6f}")
        
        # Update global model
        with torch.no_grad():
            for name, param in global_model.named_parameters():
                if name in avg_update:
                    update = avg_update[name].to(param.device)
                    param.data += update
        
        # Verify update worked
        if round_idx == 1 and print_gradients:
            total_change = 0.0
            for name, param in global_model.named_parameters():
                if name in initial_params:
                    diff = torch.norm(param.data - initial_params[name]).item()
                    total_change += diff
            print(f"        Total parameter change after round 1: {total_change:.6f}")
            
            if total_change < 1e-6:
                print("        ❌ WARNING: Model parameters did NOT change!")
            else:
                print("        ✓ Model parameters updated successfully")
        
        # Evaluate and save at specified rounds
        if round_idx in [1, 12, 25, 50, 100, 200]:
            global_model_cpu = global_model.cpu()
            acc = evaluate_model(global_model_cpu, test_loader)
            global_model = global_model.to(device)
            accuracies[round_idx] = acc
            print("      Round {:3d}: Accuracy = {:.4f}".format(round_idx, acc))
            
            # Save intermediate models for MIA attacks
            if save_dir and epsilon is not None:
                if round_idx in [12, 25, 50, 100, 200]:
                    save_path = os.path.join(save_dir, f"retrained_eps_{epsilon}_round_{round_idx}.pt")
                    torch.save(global_model.cpu().state_dict(), save_path)
                    print(f"        ✓ Saved model at round {round_idx}: {save_path}")
                    global_model = global_model.to(device)
    
    return global_model.cpu(), accuracies


def evaluate_model(model, test_loader):
    """
    Evaluate model accuracy on test dataset
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            preds = outputs.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    
    model = model.cpu()
    return float(correct) / float(total) if total > 0 else 0.0


def save_model(model, path, name):
    """Save PyTorch model to disk"""
    if not os.path.exists(path):
        os.makedirs(path)
    torch.save(model.state_dict(), os.path.join(path, name + ".pt"))
    print("  ✓ Saved: {}.pt".format(name))


def run_retraining_experiment(unlearned_models_by_epsilon, scratch_model_T,
                             client_datasets, unlearn_id, test_loader, config, save_dir,
                             training_clipping_profile=None,
                             retraining_clipping_profile=None):
    """
    Run retraining experiments with WEIGHTED AVERAGE aggregation
    
    Clipping controlled by RETRAIN_CLIP_GRADIENTS in config
    Automatically applies one-time normalization for epsilon values specified in config
    EXPECTS: unlearned_models_by_epsilon dictionary with INTEGER keys (e.g., {1: model, 2: model, ...})
    """
    print("\n" + "=" * 60)
    print("RETRAINING EXPERIMENTS (FEDERATED LEARNING WITH WEIGHTED AVERAGE)")
    print("=" * 60)
    print("Retraining rounds to evaluate: {}".format(config['RETRAIN_ROUNDS']))
    print("Learning rate: {}".format(config['RETRAIN_LEARNING_RATE']))
    print("Local epochs per round: {}".format(config['RETRAIN_LOCAL_EPOCHS']))
    print("Aggregation: WEIGHTED AVERAGE (by client dataset size)")
    print("IMPORTANT: Excluding client {} from retraining".format(unlearn_id))
    
    # Get retraining configuration
    local_epochs = config.get('RETRAIN_LOCAL_EPOCHS', 1)
    
    # Read clipping setting from config (default to False for no clipping)
    clip_gradients = config.get('RETRAIN_CLIP_GRADIENTS', False)
    
    # Model normalization parameters
    model_max_norm = config.get('MODEL_MAX_NORM', 1.0)
    
    # Only get clipping parameters if clipping is enabled
    if clip_gradients:
        clipping_norm_type = config.get('CLIPPING_NORM_TYPE', 'Linf')
        max_grad_norm = config.get('MAX_GRAD_NORM', 10)
        use_per_round_clipping = config.get('USE_PER_ROUND_CLIPPING', True)
        retraining_clipping_profile = training_clipping_profile
        
        print(f"\nRetraining clipping: ENABLED (from RETRAIN_CLIP_GRADIENTS=True)")
        if use_per_round_clipping and retraining_clipping_profile is not None:
            print(f"  Clipping type: PER-ROUND (using same profile as training)")
            print(f"  Total budget C (for {config.get('TOTAL_BUDGET_ROUNDS', 100)} rounds): {config.get('TOTAL_CLIPPING_BUDGET', 20)}")
        else:
            print(f"  Clipping type: CONSTANT (max_norm={max_grad_norm})")
        print(f"  Clipping norm: {clipping_norm_type}")
    else:
        print(f"\nRetraining clipping: DISABLED (from RETRAIN_CLIP_GRADIENTS=False)")
        retraining_clipping_profile = None
        use_per_round_clipping = False
        max_grad_norm = 0
        clipping_norm_type = "Linf"
    
    print_gradients = config.get('PRINT_GRADIENTS', True)
    
    # Scratch model baseline
    print("\nNOTE: Scratch model is NOT retrained - used as fixed baseline: {:.4f}".format(
        config['SCRATCH_FINAL_ACCURACY']))
    
    # Create directory for results
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    results = []
    
    # ===== SIMPLIFIED: Dictionary should already have integer keys from main2.py =====
    # Just verify all epsilons are present
    filtered_models = {}
    for eps in config['EPSILON_LIST']:
        if eps in unlearned_models_by_epsilon:
            filtered_models[eps] = unlearned_models_by_epsilon[eps]
        else:
            print(f"  ERROR: No model found for epsilon={eps}")
            print(f"  Available keys: {list(unlearned_models_by_epsilon.keys())}")
    
    print(f"\n  DEBUG: filtered_models keys: {list(filtered_models.keys())}")
    # =============================================================================
    
    if not filtered_models:
        print("ERROR: No models found for epsilons: {}".format(config['EPSILON_LIST']))
        return []
    
    # Run retraining for each epsilon value
    for epsilon in config['EPSILON_LIST']:
        if epsilon not in filtered_models:
            print(f"  Warning: No unlearned model found for epsilon={epsilon}")
            continue
            
        unlearned_model = filtered_models[epsilon]
        
        # ===== NOW THIS WORKS CORRECTLY with integer keys =====
        # Use the config list to check if this epsilon should be normalized
        normalize_epsilon_list = config.get('NORMALIZE_BEFORE_RETRAIN_EPSILONS', [1])
        normalize_before_retrain = (epsilon in normalize_epsilon_list)
        # =====================================================
        
        clip_status = "WITH CLIPPING" if clip_gradients else "NO CLIPPING"
        norm_status = "WITH NORMALIZATION" if normalize_before_retrain else "NO NORMALIZATION"
        print("\n" + "-" * 50)
        print("Retraining ε = {} model ({}, {})".format(epsilon, clip_status, norm_status))
        print("-" * 50)
        
        # Perform federated retraining with WEIGHTED AVERAGE
        retrained_model, accuracies = retrain_model_federated(
            unlearned_model=unlearned_model,
            client_datasets=client_datasets,
            unlearn_id=unlearn_id,
            test_loader=test_loader,
            num_rounds=max(config['RETRAIN_ROUNDS']),
            learning_rate=config['RETRAIN_LEARNING_RATE'],
            batch_size=config['BATCH_SIZE'],
            local_epochs=local_epochs,
            print_gradients=print_gradients,
            clipping_profile=retraining_clipping_profile,
            use_per_round_clipping=use_per_round_clipping,
            max_grad_norm=max_grad_norm,
            clipping_norm_type=clipping_norm_type,
            clip_gradients=clip_gradients,
            save_dir=save_dir,
            epsilon=epsilon,
            normalize_before_retrain=normalize_before_retrain,
            model_max_norm=model_max_norm
        )
        
        # Save the final retrained model
        save_model(retrained_model, save_dir, "retrained_eps_{}".format(epsilon))
        
        # Store results
        for retrain_round, accuracy in accuracies.items():
            result = {
                'epsilon': epsilon,
                'retrain_rounds': retrain_round,
                'local_epochs': local_epochs,
                'normalized_before_retrain': normalize_before_retrain,
                'unlearned_accuracy': accuracy,
                'scratch_accuracy': config['SCRATCH_FINAL_ACCURACY'],
                'accuracy_gap': config['SCRATCH_FINAL_ACCURACY'] - accuracy
            }
            results.append(result)
            
            print("    ✓ ε={}, rounds={}: acc={:.4f}, scratch={:.4f}, gap={:.4f}".format(
                epsilon, retrain_round, accuracy, 
                config['SCRATCH_FINAL_ACCURACY'], 
                config['SCRATCH_FINAL_ACCURACY'] - accuracy))
    
    # Save results to CSV
    if results:
        df = pd.DataFrame(results)
        df.to_csv(os.path.join(save_dir, 'retraining_results.csv'), index=False)
        print("\n  ✓ Saved: retraining_results.csv")
    
    print("\n✓ Retraining experiments complete")
    
    return results