# -*- coding: utf-8 -*-
"""
UNLEARNING ENGINE - OPTIMIZED FOR GRADIENT STORAGE
Uses optimized gradient storage from trainer:
- gradient_data['unlearn_grads'] = g_{i_u}
- gradient_data['avg_others'] = (1/(n-1)) Σ_{j≠i_u} g_j

This matches the paper's formula directly without needing to compute averages.
"""

import torch
import copy
import numpy as np

def calculate_gradient_norm(gradient_dict):
    """
    Calculate L2 norm of a gradient dictionary
    """
    if not gradient_dict:
        return 0.0
    total = 0.0
    for key in gradient_dict:
        grad = gradient_dict[key].float()
        total += torch.sum(grad ** 2).item()
    return np.sqrt(total)


class PaperUnlearning:
    """
    Federated Unlearning via Gradient Residuals
    
    Uses OPTIMIZED gradient storage from trainer:
    - unlearn_grads: g_{i_u} (gradients of unlearned client)
    - avg_others: (1/(n-1)) Σ_{j≠i_u} g_j (average of other clients)
    
    This allows direct computation of δ_i without iterating over all clients.
    """
    
    def __init__(self, gradient_history, global_gradient_history, config, clipping_profile=None):
        """
        Initialize unlearning engine with OPTIMIZED gradient histories
        
        Args:
            gradient_history: List of optimized gradient data per round
                Each entry is a dict with:
                - 'unlearn_grads': gradients of unlearned client (g_i_u)
                - 'avg_others': average of other clients (1/(n-1)) Σ_{j≠i_u} g_j
            global_gradient_history: List of global updates (avg_update)
            config: Configuration dictionary
            clipping_profile: Profile for per-round clipping
        """
        self.gradient_history = gradient_history  # Optimized gradient data per round
        self.global_gradient_history = global_gradient_history
        self.config = config
        self.clipping_profile = clipping_profile
        self.eta = config['LEARNING_RATE']
        self.n = config['NUM_CLIENTS']
        self.weighting_scheme = config.get('WEIGHTING_SCHEME', 'FedRecovery')
        self.use_per_round_clipping = config.get('USE_PER_ROUND_CLIPPING', False)
        
        # Store losses for noise calculation (to be set externally)
        self.original_model_loss = None  # F(w_initial) - INITIAL loss of original model
        self.scratch_model_loss = None   # F(w*_initial) - INITIAL loss of scratch model
        self.tau = None                   # Number of training rounds
        
        # Get parameter keys from first gradient
        if gradient_history and len(gradient_history) > 0:
            first_entry = gradient_history[0]
            if first_entry is not None and 'unlearn_grads' in first_entry and first_entry['unlearn_grads'] is not None:
                self.param_keys = list(first_entry['unlearn_grads'].keys())
            elif first_entry is not None and 'avg_others' in first_entry and first_entry['avg_others'] is not None:
                self.param_keys = list(first_entry['avg_others'].keys())
            else:
                self.param_keys = []
        else:
            self.param_keys = []
    
    def set_losses(self, original_loss, scratch_loss, tau):
        """
        Set initial losses and number of rounds for noise calculation
        d = sqrt(τ * η) * (sqrt(F(w_initial)) + sqrt(F(w*_initial)))
        
        Args:
            original_loss: INITIAL loss of original model F(w_initial) (before training)
            scratch_loss: INITIAL loss of scratch model F(w*_initial) (before training)
            tau: Number of training rounds (τ)
        """
        self.original_model_loss = original_loss
        self.scratch_model_loss = scratch_loss
        self.tau = tau
    
    def get_total_clipping_sum(self, T):
        """
        Get sum of clipping values for first T rounds
        
        Sensitivity: d = 2 * η * ΣC_i (original method)
        """
        if self.use_per_round_clipping and self.clipping_profile is not None:
            clip_values = self.clipping_profile.get_all_clipping_values()[:T]
            return sum(clip_values)
        else:
            return T * self.config['MAX_GRAD_NORM']
    
    def get_noise_scale_from_losses(self):
        """
        Calculate noise scale using loss-based method:
        d = sqrt(τ * η) * (sqrt(F(w_initial)) + sqrt(F(w*_initial)))
        
        Returns:
            d_value: Sensitivity value for noise calculation
        """
        if self.original_model_loss is None or self.scratch_model_loss is None or self.tau is None:
            print("    WARNING: Losses or tau not set, using default clipping-based method")
            return None
        
        sqrt_tau_eta = np.sqrt(self.tau * self.eta)
        sqrt_orig_loss = np.sqrt(max(self.original_model_loss, 1e-10))
        sqrt_scratch_loss = np.sqrt(max(self.scratch_model_loss, 1e-10))
        
        d_value = sqrt_tau_eta * (sqrt_orig_loss + sqrt_scratch_loss)
        return d_value
    
    def get_clipping_summary(self, T):
        """
        Get detailed summary of clipping values for first T rounds
        
        Returns:
            dict: Summary with sum, min, max, average, and per-round values
        """
        if self.use_per_round_clipping and self.clipping_profile is not None:
            clip_values = self.clipping_profile.get_all_clipping_values()[:T]
            return {
                'sum': sum(clip_values),
                'min': min(clip_values),
                'max': max(clip_values),
                'avg': sum(clip_values) / len(clip_values) if clip_values else 0,
                'values': clip_values
            }
        else:
            constant_val = self.config['MAX_GRAD_NORM']
            return {
                'sum': T * constant_val,
                'min': constant_val,
                'max': constant_val,
                'avg': constant_val,
                'values': [constant_val] * T
            }

    def compute_delta_i(self, round_idx, unlearn_id):
        """
        Compute δ_i = (η/n)[ avg_others - g_i_u ]
        
        Uses OPTIMIZED storage where:
        - avg_others = (1/(n-1)) Σ_{j≠i_u} g_j (pre-computed during training)
        - unlearn_grads = g_{i_u} (stored during training)
        """
        if round_idx >= len(self.gradient_history):
            return None
        
        gradient_data = self.gradient_history[round_idx]
        
        if gradient_data is None:
            return None
        
        # Get pre-computed values from optimized storage
        avg_grads_others = gradient_data.get('avg_others')
        unlearn_grads = gradient_data.get('unlearn_grads')
        
        if avg_grads_others is None or unlearn_grads is None:
            return None
        
        # Compute δ_i = (η/n)[ avg_others - unlearn_grads ]
        delta_i = {}
        eta_over_n = self.eta / self.n
        
        for k in avg_grads_others.keys():
            if k in unlearn_grads:
                avg_term = avg_grads_others[k].float()
                unlearn_term = unlearn_grads[k].float()
                delta_i[k] = eta_over_n * (avg_term - unlearn_term)
        
        return delta_i

    def compute_all_deltas(self, unlearn_id, max_rounds=None):
        """
        Compute δ_i for all rounds up to max_rounds
        """
        deltas = []
        num_rounds = min(max_rounds, len(self.gradient_history)) if max_rounds else len(self.gradient_history)
        
        for round_idx in range(num_rounds):
            delta = self.compute_delta_i(round_idx, unlearn_id)
            if delta is not None:
                deltas.append(delta)
        return deltas

    def compute_weights_fedrecovery(self, max_rounds=None):
        """
        Compute weights p_i = ||g_global_i||² / Σ||g_global_j||²
        where g_global_i is the AVERAGE of client gradients (global gradient)
        
        Uses the global_gradient_history from training (avg_update).
        This matches the paper's FedRecovery weighting scheme.
        """
        num_rounds = min(max_rounds, len(self.global_gradient_history)) if max_rounds else len(self.global_gradient_history)
        t = num_rounds
        
        if t <= 1:
            return [] if t == 0 else [1.0]
        
        # Calculate squared norms of global gradients (from global_gradient_history)
        squared_norms = []
        for round_idx in range(t):
            global_grad = self.global_gradient_history[round_idx]
            if global_grad is not None:
                # Calculate L2 norm of the global gradient
                grad_norm = calculate_gradient_norm(global_grad)
                squared_norms.append(grad_norm ** 2)
            else:
                squared_norms.append(0.0)
        
        # Sum of all squared norms (excluding the last round for correction)
        total_sq_norm = sum(squared_norms[:-1]) if t > 1 else squared_norms[0]
        
        if total_sq_norm < 1e-12:
            # If all norms are zero, use uniform weights
            return [1.0 / (t-1) for _ in range(t-1)] if t > 1 else [1.0]
        
        # Normalize to get weights
        weights = []
        for i in range(t-1):
            weights.append(squared_norms[i] / total_sq_norm)
        
        return weights

    def compute_weights_uniform(self, max_rounds=None):
        """Uniform weights"""
        num_rounds = min(max_rounds, len(self.gradient_history)) if max_rounds else len(self.gradient_history)
        t = num_rounds
        if t <= 1:
            return [] if t == 0 else [1.0]
        return [1.0 / (t-1)] * (t-1)

    def compute_weights_inverse_k(self, max_rounds=None):
        """Inverse round number weights"""
        num_rounds = min(max_rounds, len(self.gradient_history)) if max_rounds else len(self.gradient_history)
        t = num_rounds
        if t <= 1:
            return [] if t == 0 else [1.0]
        raw_weights = [1.0 / (i + 1) for i in range(t-1)]
        total = sum(raw_weights)
        return [w / total for w in raw_weights]

    def compute_weights_exp_decay(self, max_rounds=None):
        """Exponential decay weights"""
        num_rounds = min(max_rounds, len(self.gradient_history)) if max_rounds else len(self.gradient_history)
        t = num_rounds
        if t <= 1:
            return [] if t == 0 else [1.0]
        raw_weights = [np.exp(-(i + 1) / (t-1)) for i in range(t-1)]
        total = sum(raw_weights)
        return [w / total for w in raw_weights]

    def compute_weights(self, max_rounds=None):
        """Compute importance weights based on selected weighting scheme"""
        scheme = self.weighting_scheme
        
        if scheme == "FedRecovery":
            return self.compute_weights_fedrecovery(max_rounds)
        elif scheme == "uniform":
            return self.compute_weights_uniform(max_rounds)
        elif scheme == "inverse_k":
            return self.compute_weights_inverse_k(max_rounds)
        elif scheme == "exp_decay":
            return self.compute_weights_exp_decay(max_rounds)
        else:
            raise ValueError("Unknown weighting scheme: {}".format(scheme))

    def compute_correction(self, unlearn_id, global_params, max_rounds=None):
        """
        Compute correction term: w̃ = w - Σ p_i · δ_i
        
        Args:
            max_rounds: Maximum number of rounds to consider (for unlearning at specific round)
        """
        deltas = self.compute_all_deltas(unlearn_id, max_rounds)
        weights = self.compute_weights(max_rounds)
        
        if not deltas or not weights:
            return copy.deepcopy(global_params), {}, weights
        
        # Use deltas up to T-1 (exclude the last round's delta)
        min_len = min(len(deltas) - 1, len(weights)) if len(deltas) > 1 else 0
        if min_len == 0:
            return copy.deepcopy(global_params), {}, weights
        
        deltas_to_use = deltas[:min_len]
        weights_to_use = weights[:min_len]
        
        correction = {}
        if deltas_to_use:
            for key in self.param_keys:
                if key in deltas_to_use[0]:
                    correction[key] = torch.zeros_like(deltas_to_use[0][key].float())
                elif key in global_params:
                    global_val = global_params[key]
                    if global_val.dtype in [torch.float32, torch.float64]:
                        correction[key] = torch.zeros_like(global_val)
                    else:
                        correction[key] = torch.zeros_like(global_val.float())
        
        for i, delta in enumerate(deltas_to_use):
            for key in self.param_keys:
                if key in delta and key in correction:
                    delta_val = delta[key].float()
                    correction[key] += weights_to_use[i] * delta_val
        
        unlearned_params_no_noise = copy.deepcopy(global_params)
        for key in unlearned_params_no_noise:
            if key in correction:
                param_val = unlearned_params_no_noise[key]
                if param_val.dtype in [torch.float32, torch.float64]:
                    correction_val = correction[key].to(param_val.dtype)
                    unlearned_params_no_noise[key] = param_val - correction_val
        
        return unlearned_params_no_noise, correction, weights_to_use

    def unlearn(self, unlearn_id, epsilon, global_params, T, return_correction=False,
                use_loss_based_noise=True, original_loss=None, scratch_loss=None, tau=None):
        """
        Perform unlearning with differential privacy
        
        Args:
            unlearn_id: ID of client to unlearn
            epsilon: Privacy budget
            global_params: Model parameters after training (at round T)
            T: Number of rounds to consider for unlearning (unlearn at round T)
            return_correction: Whether to return correction details
            use_loss_based_noise: If True, use loss-based noise calculation
            original_loss: INITIAL loss of original model F(w_initial) (required if use_loss_based_noise=True)
            scratch_loss: INITIAL loss of scratch model F(w*_initial) (required if use_loss_based_noise=True)
            tau: Number of training rounds (τ) for loss-based noise calculation
        """
        # Set losses and tau if provided
        if original_loss is not None and scratch_loss is not None and tau is not None:
            self.set_losses(original_loss, scratch_loss, tau)
        
        # Calculate sensitivity d_value
        if use_loss_based_noise and self.original_model_loss is not None and self.scratch_model_loss is not None and self.tau is not None:
            # Method 1: Loss-based noise (new method) using INITIAL losses
            d_value = self.get_noise_scale_from_losses()
            noise_method = f"LOSS-BASED: d = sqrt(τ * η) * (sqrt(F(w_initial)) + sqrt(F(w*_initial))) = sqrt({self.tau} * {self.eta}) * (sqrt({self.original_model_loss:.6f}) + sqrt({self.scratch_model_loss:.6f}))"
        else:
            # Method 2: Clipping-based noise (original method)
            total_clipping_budget = self.get_total_clipping_sum(T)
            d_value = 2 * self.eta * total_clipping_budget
            noise_method = f"CLIPPING-BASED: d = 2 * η * ΣC_i = 2 * {self.eta} * {total_clipping_budget:.4f}"
        
        # Calculate sigma for DP noise
        log_term = np.log(1 / max(self.config['BETA'], 1e-10))
        if epsilon > 0 and d_value > 0:
            sigma = (d_value / np.sqrt(2)) / (np.sqrt(log_term + epsilon) - np.sqrt(log_term))
        else:
            sigma = 0.0
        
        # Get clipping summary for this T (for reference)
        clipping_summary = self.get_clipping_summary(T)
        
        print("\n  Unlearning with ε = {}, at round T = {}:".format(epsilon, T))
        print("    Rounds considered: {}".format(T))
        print("    Noise calculation method: {}".format(noise_method))
        if use_loss_based_noise and self.original_model_loss is not None:
            print("    τ (training rounds) = {}".format(self.tau))
            print("    η (learning rate) = {}".format(self.eta))
            print("    sqrt(τ * η) = {:.6f}".format(np.sqrt(self.tau * self.eta)))
            print("    F(w_initial) [INITIAL original loss] = {:.6f}, sqrt = {:.6f}".format(
                self.original_model_loss, np.sqrt(max(self.original_model_loss, 1e-10))))
            print("    F(w*_initial) [INITIAL scratch loss] = {:.6f}, sqrt = {:.6f}".format(
                self.scratch_model_loss, np.sqrt(max(self.scratch_model_loss, 1e-10))))
        else:
            print("    Clipping stats (C_i): min={:.6f}, max={:.6f}, avg={:.6f}".format(
                clipping_summary['min'], clipping_summary['max'], clipping_summary['avg']))
            print("    Total clipping budget ΣC_i = {:.6f}".format(clipping_summary['sum']))
        
        print("    d (sensitivity) = {:.6f}".format(d_value))
        print("    Weighting scheme: {}".format(self.weighting_scheme))
        print("    σ = {:.6f}".format(sigma))
        
        # Compute correction using only first T rounds
        unlearned_params_no_noise, correction, weights = self.compute_correction(
            unlearn_id, global_params, max_rounds=T
        )
        
        final_params = copy.deepcopy(unlearned_params_no_noise)
        for key in final_params:
            if sigma > 0 and key in final_params:
                param = final_params[key]
                if param.dtype in [torch.float32, torch.float64]:
                    noise = torch.normal(0, sigma, size=param.shape).to(param.dtype)
                    final_params[key] = param + noise
        
        if return_correction:
            return final_params, unlearned_params_no_noise, d_value, sigma, correction, weights
        return final_params