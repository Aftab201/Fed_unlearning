# secure_aggregation.py
"""Secure aggregation setup and operations with essential timings and communication costs"""

import sys
import os
import numpy as np
import time
import pickle

# Add the ftsa folder to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'ftsa'))

# Import the secure aggregation library components
try:
    from ftsa.protocols.ourftsa22.client import Client as FTSA_Client
    from ftsa.protocols.ourftsa22.server import Server as FTSA_Server
    from ftsa.protocols.buildingblocks.JoyeLibert import PublicParam, TJLS
    print("Successfully imported FTSA library components")
except ImportError as e:
    print(f"Import error: {e}")
    print("Make sure the ftsa folder is in the same directory as this script")
    sys.exit(1)

from utils import quantize_vector, dequantize_vector
from config import CLIPPING_RANGE, TARGET_RANGE


class SecureAggregationManager:
    """Manages secure aggregation setup and operations"""
    
    def __init__(self, num_clients, dimension, valuesize, keysize, threshold):
        self.num_clients = num_clients
        self.dimension = dimension
        self.valuesize = valuesize
        self.keysize = keysize
        self.threshold = threshold
        
        self.secure_clients = {}
        self.secure_server = None
        self.pp = None
        self.server_key = None
        self.user_keys = None
        
        # For tracking setup communication
        self._pending_setup_communication = {}
    
    def setup(self):
        """Initialize secure aggregation protocol"""
        print("Initializing secure aggregation protocol...")
        
        TJL = TJLS(self.num_clients, self.threshold)
        self.pp, self.server_key, self.user_keys = TJL.Setup(self.keysize)
        
        FTSA_Client.set_scenario(self.dimension, self.valuesize, self.keysize, 
                                  self.threshold, self.num_clients, self.pp)
        FTSA_Server.set_scenario(self.dimension, self.valuesize, self.keysize, 
                                  self.threshold, self.num_clients, self.pp)
        
        for i in range(self.num_clients):
            self.secure_clients[i+1] = FTSA_Client(i+1)
        self.secure_server = FTSA_Server(self.server_key)
        
        return self.secure_clients, self.secure_server
    
    def register_client(self, user_id, metrics_collector=None):
        """Register a single client and measure individual setup time and communication"""
        start_time = time.time()
        
        try:
            # Get client's public key
            _, pk_c = self.secure_clients[user_id].setup_register(self.user_keys[user_id-1])
            setup_time = time.time() - start_time
            
            # Calculate communication costs
            if metrics_collector:
                # 1. Public key size (pk_c)
                pk_size = sys.getsizeof(pickle.dumps(pk_c))
                
                # Store pk_size for later combination with encrypted shares
                self._pending_setup_communication[user_id] = {'pk_size': pk_size}
                
                metrics_collector.record_client_setup_time(user_id, setup_time)
            
            return pk_c, setup_time
        except Exception as e:
            print(f"Client {user_id} setup_register failed: {e}")
            return None, None
    
    def server_register(self, client_pks):
        """Server registration"""
        try:
            server_pks = self.secure_server.setup_register(client_pks)
            return server_pks
        except Exception as e:
            print(f"Server setup_register failed: {e}")
            return None
    
    def key_setup(self, server_pks, metrics_collector=None):
        """Execute key setup phase and measure communication costs"""
        # Key setup part 1 (clients)
        client_encrypted_shares = {}
        encrypted_shares_sizes = {}
        
        for user_id, client in self.secure_clients.items():
            try:
                _, encrypted_shares = client.setup_keysetup(server_pks)
                client_encrypted_shares[user_id] = encrypted_shares
                
                # Calculate encrypted shares size
                shares_size = sys.getsizeof(pickle.dumps(encrypted_shares))
                encrypted_shares_sizes[user_id] = shares_size
                
                # Record setup communication if metrics_collector available
                if metrics_collector:
                    if user_id in self._pending_setup_communication:
                        pk_size = self._pending_setup_communication[user_id]['pk_size']
                        metrics_collector.record_client_setup_communication(
                            user_id, pk_size, shares_size
                        )
                
            except Exception as e:
                print(f"Client {user_id} setup_keysetup failed: {e}")
                continue
        
        # Clean up pending communication
        self._pending_setup_communication = {}
        
        # Server forwards key shares
        try:
            server_encrypted_shares = self.secure_server.setup_keysetup(client_encrypted_shares)
        except Exception as e:
            print(f"Server setup_keysetup failed: {e}")
            return None
        
        # Key setup part 2 (clients)
        for user_id, client in self.secure_clients.items():
            if user_id in server_encrypted_shares:
                try:
                    client.setup_keysetup2(server_encrypted_shares[user_id])
                except Exception as e:
                    print(f"Client {user_id} setup_keysetup2 failed: {e}")
                    continue
        
        return True
    
    def encrypt_client_updates(self, client_updates, active_clients, metrics_collector=None, round_num=None):
        """
        Encrypt client updates and measure individual encryption time and communication
        """
        client_encrypted_data = {}
        client_encrypted_shares = {}
        
        for user_id in active_clients:
            if user_id not in self.secure_clients:
                continue
            
            start_time = time.time()
            
            try:
                # Quantize the model update
                quantized_update = quantize_vector(
                    client_updates[user_id], 
                    CLIPPING_RANGE, 
                    TARGET_RANGE
                )
                
                # Set quantized update as client's input
                self.secure_clients[user_id].X = quantized_update.tolist()
                
                # Encrypt (produces encrypted shares and data)
                _, encrypted_shares, encrypted_data = self.secure_clients[user_id].online_encrypt()
                
                client_encrypted_data[user_id] = encrypted_data
                client_encrypted_shares[user_id] = encrypted_shares
                
                encryption_time = time.time() - start_time
                
                # RECORD encryption time and communication
                if metrics_collector and round_num:
                    metrics_collector.record_client_encryption_time(user_id, round_num, encryption_time)
                    
                    # Calculate communication sizes
                    enc_data_size = sys.getsizeof(pickle.dumps(encrypted_data))
                    enc_shares_size = sys.getsizeof(pickle.dumps(encrypted_shares))
                    metrics_collector.record_client_encryption_communication(
                        user_id, round_num, enc_data_size, enc_shares_size
                    )
                
                print(f"  Client {user_id} encryption: {encryption_time:.6f}s")
                    
            except Exception as e:
                print(f"Client {user_id} encryption failed: {e}")
                continue
        
        return client_encrypted_data, client_encrypted_shares
    
    def aggregate_encrypted_updates(self, encrypted_data, encrypted_shares, metrics_collector=None, round_num=None):
        """
        Aggregate encrypted client updates with timing for each operation
        """
        if not encrypted_shares:
            return None
        
        total_server_agg_time = 0
        
        # 1. Server FL Encrypt Time
        start_time = time.time()
        srv_shares = self.secure_server.online_encrypt(encrypted_shares, encrypted_data)
        server_encrypt_time = time.time() - start_time
        total_server_agg_time += server_encrypt_time
        
        if metrics_collector and round_num:
            metrics_collector.metrics[f"round_{round_num}_server_fl_encrypt_time"] = server_encrypt_time
        print(f"  Server FL encrypt: {server_encrypt_time:.6f}s")
        
        # 2. Client Construct Time (individual) and Communication
        client_shares = {}
        zero_shares = {}
        
        for user_id in encrypted_shares.keys():
            if user_id in srv_shares:
                start_time = time.time()
                try:
                    # Client constructs its shares
                    _, shares, zero_share = self.secure_clients[user_id].online_construct(srv_shares[user_id])
                    client_shares[user_id] = shares
                    if zero_share is not None:
                        zero_shares[user_id] = zero_share
                    
                    construct_time = time.time() - start_time
                    total_server_agg_time += construct_time
                    
                    if metrics_collector and round_num:
                        metrics_collector.metrics[f"round_{round_num}_client_{user_id}_construct_time"] = construct_time
                        
                        # Calculate construct communication (shares size)
                        shares_size = sys.getsizeof(pickle.dumps(shares))
                        metrics_collector.record_client_construct_communication(
                            user_id, round_num, shares_size
                        )
                    
                    print(f"    Client {user_id} construct: {construct_time:.6f}s (communication: {shares_size/1024:.2f} KB)")
                    
                except Exception as e:
                    print(f"Client {user_id} construct failed: {e}")
                    continue
        
        if len(client_shares) < self.threshold:
            print(f"Need at least {self.threshold} shares, got {len(client_shares)}")
            return None
        
        # 3. Server FL Construct Time (MOST EXPENSIVE)
        start_time = time.time()
        zero_shares_list = list(zero_shares.values())
        aggregated_update_quantized = self.secure_server.online_construct(client_shares, zero_shares_list)
        server_construct_time = time.time() - start_time
        total_server_agg_time += server_construct_time
        
        if metrics_collector and round_num:
            metrics_collector.metrics[f"round_{round_num}_server_fl_construct_time"] = server_construct_time
        print(f"  Server FL construct: {server_construct_time:.6f}s")
        
        if aggregated_update_quantized is None:
            return None
        
        # 4. Dequantization Time
        start_time = time.time()
        aggregated_update = dequantize_vector(aggregated_update_quantized, CLIPPING_RANGE, TARGET_RANGE)
        aggregated_update -= (len(client_shares) - 1) * CLIPPING_RANGE
        dequant_time = time.time() - start_time
        total_server_agg_time += dequant_time
        
        if metrics_collector and round_num:
            metrics_collector.metrics[f"round_{round_num}_fl_dequantize_time"] = dequant_time
            metrics_collector.record_server_aggregation_time(round_num, total_server_agg_time)
        print(f"  Dequantization: {dequant_time:.6f}s")
        print(f"  Total Server Aggregation: {total_server_agg_time:.2f}s")
        
        return aggregated_update
    
    def new_round(self, round_num):
        """Start a new federated learning round"""
        self.secure_server.new_fl_step(round_num)
        for client in self.secure_clients.values():
            client.new_fl_step([], round_num)