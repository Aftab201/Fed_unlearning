# unlearning.py
"""Unlearning management with essential timing measurements and communication tracking"""

import torch
import numpy as np
from collections import defaultdict
import sys
import time
import pickle
from utils import quantize_vector, dequantize_vector
from config import CLIPPING_RANGE, TARGET_RANGE, EPSILON, BETA, ETA


class UnlearningManager:
    """Manages unlearning operations for federated learning"""
    
    def __init__(self, num_clients, dimension, device, clipping_profile=None, eta=ETA):
        self.num_clients = num_clients
        self.dimension = dimension
        self.device = device
        self.clipping_profile = clipping_profile
        self.eta = eta
        self.client_ciphertexts = defaultdict(list)
        self.client_plaintext_updates = defaultdict(list)
        self.global_models_history = []
        self.unlearned_clients = set()
        self.round_accuracies = []
        self.unlearned_accuracies = []
    
    def save_client_ciphertext(self, client_id, round_num, encrypted_data, encrypted_shares):
        """Save client's encrypted data and shares for a specific round"""
        if client_id not in self.unlearned_clients:
            self.client_ciphertexts[client_id].append({
                'round': round_num,
                'encrypted_data': encrypted_data,
                'encrypted_shares': encrypted_shares
            })
    
    def save_client_plaintext_update(self, client_id, round_num, update_vector):
        """Save client's plaintext update for unlearning (avoids decryption issues)"""
        if client_id not in self.unlearned_clients:
            self.client_plaintext_updates[client_id].append({
                'round': round_num,
                'update': update_vector.copy()
            })
    
    def save_global_model(self, round_num, model_vector):
        """Save global model vector for a specific round"""
        if len(self.global_models_history) >= 20:
            self.global_models_history.pop(0)
        self.global_models_history.append((round_num, model_vector.clone()))
    
    def save_accuracy(self, round_num, accuracy, is_unlearned=False):
        """Save accuracy for tracking"""
        if is_unlearned:
            self.unlearned_accuracies.append((round_num, accuracy))
        else:
            self.round_accuracies.append((round_num, accuracy))
    
    def request_unlearning(self, client_id):
        """Client requests to unlearn their data"""
        print(f"Client {client_id} requested unlearning")
        self.unlearned_clients.add(client_id)
        return True
    
    def get_client_plaintext_sum(self, client_id):
        """Get sum of client's plaintext updates (fast, no decryption needed)"""
        updates = self.client_plaintext_updates.get(client_id, [])
        if not updates:
            return None
        
        total_sum = None
        for update_data in updates:
            update = update_data['update']
            if total_sum is None:
                total_sum = update.copy()
            else:
                total_sum = total_sum + update
        
        return total_sum
    
    def remove_client_data(self, client_id):
        """Remove all stored data for a client"""
        if client_id in self.client_ciphertexts:
            del self.client_ciphertexts[client_id]
        if client_id in self.client_plaintext_updates:
            del self.client_plaintext_updates[client_id]
        if client_id in self.unlearned_clients:
            self.unlearned_clients.remove(client_id)
    
    def compute_aggregate_correction_term(self, current_round):
        """Compute x̃_agg = (1/(n-1)) * Σ (w_k - w_{k+1} + w_{k-1})"""
        if len(self.global_models_history) < 3:
            return None
        
        x_agg_sum = np.zeros(self.dimension)
        
        for i in range(1, len(self.global_models_history) - 1):
            w_prev = self.global_models_history[i-1][1].cpu().numpy()
            w_curr = self.global_models_history[i][1].cpu().numpy()
            w_next = self.global_models_history[i+1][1].cpu().numpy()
            term = w_curr - w_next + w_prev
            x_agg_sum += term
        
        n = len(self.global_models_history)
        x_agg = x_agg_sum / (n - 1) if n > 1 else x_agg_sum
        
        return x_agg
    
    def calculate_dp_noise_scale(self, current_round):
        """Calculate Differential Privacy noise scale"""
        if self.clipping_profile is None:
            return 0.01
        
        total_clipping_budget = self.clipping_profile.get_total_clipping_sum(current_round)
        d_value = 2 * self.eta * total_clipping_budget
        log_term = np.log(1 / max(BETA, 1e-10))
        
        if EPSILON > 0 and d_value > 0:
            sigma = (d_value / np.sqrt(2)) / (np.sqrt(log_term + EPSILON) - np.sqrt(log_term))
        else:
            sigma = 0.01
        
        return sigma


class UnlearningProtocol:
    """Implements the secure unlearning protocol with timing and communication measurements"""
    
    def __init__(self, secure_agg_manager, unlearning_manager, device, threshold):
        self.secure_agg_manager = secure_agg_manager
        self.unlearning_manager = unlearning_manager
        self.device = device
        self.threshold = threshold
    
    def prepare_unlearning_masks(self, x_agg, active_clients, threshold, sigma, metrics_collector=None, round_num=None):
        """Prepare and encrypt unlearning masks with communication tracking"""
        if x_agg is None:
            return {}, {}
        
        encrypted_data = {}
        encrypted_shares = {}
        
        x_agg_scaled = x_agg / threshold
        
        for user_id in active_clients:
            start_time = time.time()
            
            try:
                # Generate DP noise
                noise = np.random.normal(0, sigma, self.unlearning_manager.dimension).astype(np.float32)
                noise_scaled = noise / threshold
                
                # Combine: mask = x_agg_scaled + noise_scaled
                mask = x_agg_scaled + noise_scaled
                
                # Quantize the mask
                quantized_mask = quantize_vector(mask, CLIPPING_RANGE, TARGET_RANGE)
                
                secure_client = self.secure_agg_manager.secure_clients.get(user_id)
                if secure_client is None:
                    continue
                
                original_X = getattr(secure_client, 'X', None)
                
                try:
                    secure_client.X = quantized_mask.tolist()
                    _, enc_shares, enc_data = secure_client.online_encrypt()
                    encrypted_data[user_id] = enc_data
                    encrypted_shares[user_id] = enc_shares
                    
                    mask_time = time.time() - start_time
                    
                    if metrics_collector and round_num:
                        metrics_collector.metrics[f"unlearning_round_{round_num}_client_{user_id}_mask_time"] = mask_time
                        
                        # Record communication for unlearning masks
                        enc_data_size = sys.getsizeof(pickle.dumps(enc_data))
                        enc_shares_size = sys.getsizeof(pickle.dumps(enc_shares))
                        metrics_collector.record_client_encryption_communication(
                            user_id, round_num, enc_data_size, enc_shares_size
                        )
                    
                finally:
                    if original_X is not None:
                        secure_client.X = original_X
                        
            except Exception as e:
                print(f"Client {user_id} failed to prepare mask: {e}")
                continue
        
        return encrypted_data, encrypted_shares
    
    def aggregate_unlearning_masks(self, encrypted_data, encrypted_shares, metrics_collector=None, round_num=None):
        """Aggregate encrypted unlearning masks with timing and communication tracking"""
        if not encrypted_shares:
            return None
        
        total_unlearning_agg_time = 0
        
        # 1. Server Unlearning Encrypt Time
        start_time = time.time()
        srv_shares = self.secure_agg_manager.secure_server.online_encrypt(encrypted_shares, encrypted_data)
        server_encrypt_time = time.time() - start_time
        total_unlearning_agg_time += server_encrypt_time
        
        if metrics_collector and round_num:
            metrics_collector.metrics[f"unlearning_round_{round_num}_server_encrypt_time"] = server_encrypt_time
        print(f"  Server unlearning encrypt: {server_encrypt_time:.6f}s")
        
        # 2. Client Construct Time with communication tracking
        client_shares = {}
        zero_shares = {}
        
        for user_id in encrypted_shares.keys():
            if user_id in srv_shares:
                start_time = time.time()
                try:
                    _, shares, zero_share = self.secure_agg_manager.secure_clients[user_id].online_construct(srv_shares[user_id])
                    client_shares[user_id] = shares
                    if zero_share is not None:
                        zero_shares[user_id] = zero_share
                    
                    construct_time = time.time() - start_time
                    total_unlearning_agg_time += construct_time
                    
                    if metrics_collector and round_num:
                        metrics_collector.metrics[f"unlearning_round_{round_num}_client_{user_id}_construct_time"] = construct_time
                        
                        # Record construct communication
                        shares_size = sys.getsizeof(pickle.dumps(shares))
                        metrics_collector.record_client_construct_communication(
                            user_id, round_num, shares_size
                        )
                    
                except Exception as e:
                    print(f"Client {user_id} construct failed: {e}")
                    continue
        
        if len(client_shares) < self.threshold:
            return None
        
        # 3. Server Unlearning Construct Time
        start_time = time.time()
        zero_shares_list = list(zero_shares.values())
        aggregated_mask_quantized = self.secure_agg_manager.secure_server.online_construct(client_shares, zero_shares_list)
        server_construct_time = time.time() - start_time
        total_unlearning_agg_time += server_construct_time
        
        if metrics_collector and round_num:
            metrics_collector.metrics[f"unlearning_round_{round_num}_server_construct_time"] = server_construct_time
        print(f"  Server unlearning construct: {server_construct_time:.6f}s")
        
        if aggregated_mask_quantized is None:
            return None
        
        # 4. Dequantization Time
        start_time = time.time()
        aggregated_mask = dequantize_vector(aggregated_mask_quantized, CLIPPING_RANGE, TARGET_RANGE)
        aggregated_mask -= (len(client_shares) - 1) * CLIPPING_RANGE
        dequant_time = time.time() - start_time
        total_unlearning_agg_time += dequant_time
        
        if metrics_collector and round_num:
            metrics_collector.metrics[f"unlearning_round_{round_num}_dequantize_time"] = dequant_time
        
        print(f"  Total Unlearning Aggregation: {total_unlearning_agg_time:.2f}s")
        
        return aggregated_mask
    
    def compute_homomorphic_sum(self, unlearn_client_id, metrics_collector=None, round_num=None):
        """Compute sum of unlearn client's updates using plaintext storage"""
        start_time = time.time()
        
        client_sum = self.unlearning_manager.get_client_plaintext_sum(unlearn_client_id)
        
        homomorphic_sum_time = time.time() - start_time
        
        if metrics_collector and round_num:
            metrics_collector.metrics[f"unlearning_round_{round_num}_homomorphic_sum_time"] = homomorphic_sum_time
        print(f"  Homomorphic sum (plaintext): {homomorphic_sum_time:.6f}s")
        
        return client_sum
    
    def execute_unlearning(self, unlearn_client_id, online_clients, current_round, metrics_collector=None):
        """Execute the complete unlearning protocol with timing"""
        print(f"\n{'='*60}")
        print(f"EXECUTING UNLEARNING PROTOCOL FOR CLIENT {unlearn_client_id}")
        print(f"{'='*60}")
        
        total_unlearning_time = 0
        
        # Step 1: Compute aggregate correction term
        step_start = time.time()
        print("\n[Step 1] Computing aggregate correction term x̃_agg...")
        x_agg = self.unlearning_manager.compute_aggregate_correction_term(current_round)
        if x_agg is None:
            return None
        total_unlearning_time += time.time() - step_start
        
        # Step 2: Calculate DP noise scale
        step_start = time.time()
        print("\n[Step 2] Calculating DP noise scale...")
        sigma = self.unlearning_manager.calculate_dp_noise_scale(current_round)
        print(f"  Sigma: {sigma:.6f}")
        total_unlearning_time += time.time() - step_start
        
        # Step 3: Prepare and encrypt unlearning masks
        step_start = time.time()
        print("\n[Step 3] Preparing unlearning masks...")
        encrypted_masks, encrypted_mask_shares = self.prepare_unlearning_masks(
            x_agg, online_clients, self.threshold, sigma, metrics_collector, current_round
        )
        total_unlearning_time += time.time() - step_start
        
        if len(encrypted_masks) < self.threshold:
            print(f"Error: Only {len(encrypted_masks)} clients prepared masks")
            return None
        
        # Step 4: Aggregate encrypted masks
        print("\n[Step 4] Aggregating unlearning masks...")
        aggregated_mask = self.aggregate_unlearning_masks(
            encrypted_masks, encrypted_mask_shares, metrics_collector, current_round
        )
        
        if aggregated_mask is None:
            return None
        
        # Step 5: Compute homomorphic sum
        step_start = time.time()
        print("\n[Step 5] Computing sum of unlearn client's updates...")
        unlearn_client_sum = self.compute_homomorphic_sum(
            unlearn_client_id, metrics_collector, current_round
        )
        total_unlearning_time += time.time() - step_start
        
        # Step 6: Compute correction
        step_start = time.time()
        print("\n[Step 6] Computing unlearning correction δ_i...")
        if unlearn_client_sum is None:
            print("Warning: No client sum found, using aggregated mask only")
            correction = -aggregated_mask
        else:
            correction = aggregated_mask - unlearn_client_sum
        
        print(f"  Correction δ_i norm: {np.linalg.norm(correction):.6f}")
        total_unlearning_time += time.time() - step_start
        
        # Record total unlearning time
        if metrics_collector and current_round:
            metrics_collector.record_unlearning_time(current_round, total_unlearning_time)
        
        print(f"\n  Total Unlearning Protocol Time: {total_unlearning_time:.2f}s")
        
        return correction
    
    def apply_unlearning_correction(self, global_model, correction, model_to_vector_func, vector_to_model_func):
        """Apply unlearning correction to global model"""
        correction_tensor = torch.tensor(correction, device=self.device, dtype=torch.float32)
        current_vector = model_to_vector_func(global_model)
        updated_vector = current_vector - correction_tensor
        updated_model = vector_to_model_func(updated_vector, global_model)
        return updated_model