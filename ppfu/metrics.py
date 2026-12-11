# metrics.py
"""Simplified metrics collection for essential timings and communication costs"""

import time
from collections import defaultdict


class MetricsCollector:
    """Collects essential timing metrics and communication costs"""
    
    def __init__(self):
        self.metrics = defaultdict(float)
        self.client_setup_times = {}  # Individual client setup times
        self.client_encryption_times = {}  # Per-round per-client encryption times
        self.client_training_times = {}  # Per-round per-client training times
        
        # Per-round timing accumulation
        self.round_training_total = defaultdict(float)  # Total training time per round
        self.round_encryption_total = defaultdict(float)  # Total encryption time per round
        self.round_server_aggregation = defaultdict(float)  # Server aggregation time per round
        self.round_unlearning_time = defaultdict(float)  # Unlearning time per round
        
        # COMMUNICATION COSTS
        self.client_setup_communication = {}  # Per-client setup communication (pk_c + encrypted shares)
        self.client_encryption_communication = {}  # Per-round per-client encryption communication
        self.client_construct_communication = {}  # Per-round per-client construct communication
        
    def start_timer(self, key):
        """Start timing an operation"""
        self.metrics[f"{key}_start"] = time.time()
        
    def end_timer(self, key):
        """End timing an operation and return elapsed time"""
        if f"{key}_start" in self.metrics:
            elapsed = time.time() - self.metrics[f"{key}_start"]
            self.metrics[f"{key}_time"] = elapsed
            return elapsed
        return 0
    
    def record_client_setup_time(self, client_id, time_taken):
        """Record individual client setup time"""
        self.client_setup_times[client_id] = time_taken
    
    def record_client_setup_communication(self, client_id, pk_size, encrypted_shares_size):
        """Record client setup communication costs (pk_c + encrypted shares)"""
        if client_id not in self.client_setup_communication:
            self.client_setup_communication[client_id] = {
                'pk_size': 0,
                'encrypted_shares_size': 0,
                'total': 0
            }
        self.client_setup_communication[client_id]['pk_size'] = pk_size
        self.client_setup_communication[client_id]['encrypted_shares_size'] = encrypted_shares_size
        self.client_setup_communication[client_id]['total'] = pk_size + encrypted_shares_size
    
    def record_client_encryption_communication(self, client_id, round_num, encrypted_data_size, encrypted_shares_size):
        """Record client encryption communication costs for a specific round"""
        if client_id not in self.client_encryption_communication:
            self.client_encryption_communication[client_id] = {}
        self.client_encryption_communication[client_id][round_num] = {
            'encrypted_data_size': encrypted_data_size,
            'encrypted_shares_size': encrypted_shares_size,
            'total': encrypted_data_size + encrypted_shares_size
        }
    
    def record_client_construct_communication(self, client_id, round_num, share_size):
        """Record client construct communication costs for a specific round"""
        if client_id not in self.client_construct_communication:
            self.client_construct_communication[client_id] = {}
        self.client_construct_communication[client_id][round_num] = share_size
    
    def record_client_encryption_time(self, client_id, round_num, time_taken):
        """Record client encryption time for a specific round"""
        if client_id not in self.client_encryption_times:
            self.client_encryption_times[client_id] = {}
        self.client_encryption_times[client_id][round_num] = time_taken
        # Accumulate total encryption time for this round
        self.round_encryption_total[round_num] += time_taken
    
    def record_client_training_time(self, client_id, round_num, time_taken):
        """Record client training time for a specific round"""
        if client_id not in self.client_training_times:
            self.client_training_times[client_id] = {}
        self.client_training_times[client_id][round_num] = time_taken
        # Accumulate total training time for this round
        self.round_training_total[round_num] += time_taken
    
    def record_server_aggregation_time(self, round_num, time_taken):
        """Record server aggregation time for a round"""
        self.round_server_aggregation[round_num] = time_taken
    
    def record_unlearning_time(self, round_num, time_taken):
        """Record unlearning time for a round"""
        self.round_unlearning_time[round_num] = time_taken
    
    def get_metrics(self):
        """Get all collected metrics"""
        return dict(self.metrics)
    
    def print_round_breakdown(self, round_num):
        """Print detailed breakdown for a specific round"""
        training_total = self.round_training_total.get(round_num, 0)
        encryption_total = self.round_encryption_total.get(round_num, 0)
        server_agg = self.round_server_aggregation.get(round_num, 0)
        unlearning = self.round_unlearning_time.get(round_num, 0)
        
        round_total = training_total + encryption_total + server_agg + unlearning
        
        print(f"\n{'='*60}")
        print(f"ROUND {round_num} TIME BREAKDOWN")
        print(f"{'='*60}")
        print(f"  Client Training ({self._get_client_count_for_round(round_num)} clients):  {training_total:.2f}s")
        print(f"  Client Encryption ({self._get_client_count_for_round(round_num)} clients): {encryption_total:.2f}s")
        print(f"  Server Aggregation:                                  {server_agg:.2f}s")
        if unlearning > 0:
            print(f"  Unlearning:                                          {unlearning:.2f}s")
        print(f"{'='*60}")
        print(f"  TOTAL:                                                {round_total:.2f}s")
        print(f"{'='*60}")
        
        return round_total
    
    def _get_client_count_for_round(self, round_num):
        """Get number of clients that participated in a round"""
        count = 0
        for client_id, rounds in self.client_training_times.items():
            if round_num in rounds:
                count += 1
        return count
    
    def print_communication_summary(self):
        """Print communication cost summary"""
        print("\n" + "="*70)
        print("COMMUNICATION COST SUMMARY")
        print("="*70)
        
        # 1. Setup Communication
        print("\n1. SETUP PHASE COMMUNICATION (Per Client):")
        print("-" * 50)
        if self.client_setup_communication:
            total_setup_pk = 0
            total_setup_shares = 0
            total_setup_overall = 0
            for client_id, comm in sorted(self.client_setup_communication.items()):
                pk_size = comm['pk_size']
                shares_size = comm['encrypted_shares_size']
                total = comm['total']
                print(f"   Client {client_id}:")
                print(f"      Public Key (pk_c): {pk_size/1024:.2f} KB ({pk_size} bytes)")
                print(f"      Encrypted Shares: {shares_size/1024:.2f} KB ({shares_size} bytes)")
                print(f"      Total: {total/1024:.2f} KB ({total} bytes)")
                total_setup_pk += pk_size
                total_setup_shares += shares_size
                total_setup_overall += total
            
            print(f"\n   AVERAGE PER CLIENT:")
            n = len(self.client_setup_communication)
            print(f"      Public Key: {total_setup_pk/n/1024:.2f} KB")
            print(f"      Encrypted Shares: {total_setup_shares/n/1024:.2f} KB")
            print(f"      Total: {total_setup_overall/n/1024:.2f} KB")
            
            print(f"\n   TOTAL FOR ALL CLIENTS:")
            print(f"      Public Key: {total_setup_pk/1024:.2f} KB")
            print(f"      Encrypted Shares: {total_setup_shares/1024:.2f} KB")
            print(f"      Total: {total_setup_overall/1024:.2f} KB")
        else:
            print("   No setup communication recorded")
        
        # 2. Encryption Communication (Protection Phase)
        print("\n2. PROTECTION PHASE COMMUNICATION (Per Client, Per Round):")
        print("-" * 50)
        if self.client_encryption_communication:
            all_enc_totals = []
            total_encryption = 0
            for client_id, rounds in sorted(self.client_encryption_communication.items()):
                print(f"   Client {client_id}:")
                for round_num, comm in sorted(rounds.items()):
                    enc_data = comm['encrypted_data_size']
                    enc_shares = comm['encrypted_shares_size']
                    total = comm['total']
                    print(f"      Round {round_num}:")
                    print(f"         Encrypted Data: {enc_data/1024:.2f} KB ({enc_data} bytes)")
                    print(f"         Encrypted Shares: {enc_shares/1024:.2f} KB ({enc_shares} bytes)")
                    print(f"         Total: {total/1024:.2f} KB ({total} bytes)")
                    all_enc_totals.append(total)
                    total_encryption += total
            
            if all_enc_totals:
                avg_enc = sum(all_enc_totals) / len(all_enc_totals)
                print(f"\n   AVERAGE PER CLIENT PER ROUND: {avg_enc/1024:.2f} KB")
                print(f"   TOTAL ENCRYPTION COMMUNICATION: {total_encryption/1024:.2f} KB")
        else:
            print("   No encryption communication recorded")
            total_encryption = 0
        
        # 3. Client Construct Communication (Aggregation Phase)
        print("\n3. CLIENT CONSTRUCT COMMUNICATION (Per Client, Per Round):")
        print("-" * 50)
        if self.client_construct_communication:
            all_construct_sizes = []
            total_construct = 0
            for client_id, rounds in sorted(self.client_construct_communication.items()):
                print(f"   Client {client_id}:")
                for round_num, share_size in sorted(rounds.items()):
                    print(f"      Round {round_num}: {share_size/1024:.2f} KB ({share_size} bytes)")
                    all_construct_sizes.append(share_size)
                    total_construct += share_size
            
            if all_construct_sizes:
                avg_construct = sum(all_construct_sizes) / len(all_construct_sizes)
                print(f"\n   AVERAGE PER CLIENT PER ROUND: {avg_construct/1024:.2f} KB")
                print(f"   TOTAL CONSTRUCT COMMUNICATION: {total_construct/1024:.2f} KB")
        else:
            print("   No client construct communication recorded")
            total_construct = 0
        
        # 4. Grand Total Communication Summary
        print("\n4. GRAND TOTAL COMMUNICATION SUMMARY:")
        print("-" * 50)
        
        total_setup = sum(comm['total'] for comm in self.client_setup_communication.values()) if self.client_setup_communication else 0
        
        # Recalculate total_encryption if it wasn't set above
        if self.client_encryption_communication:
            total_encryption = sum(comm['total'] for rounds in self.client_encryption_communication.values() for comm in rounds.values())
        
        # Recalculate total_construct if it wasn't set above
        if self.client_construct_communication:
            total_construct = sum(share_size for rounds in self.client_construct_communication.values() for share_size in rounds.values())
        
        grand_total = total_setup + total_encryption + total_construct
        
        print(f"  Total Setup Communication: {total_setup/1024:.2f} KB")
        print(f"  Total Encryption Communication: {total_encryption/1024:.2f} KB")
        print(f"  Total Construct Communication: {total_construct/1024:.2f} KB")
        print(f"  {'='*40}")
        print(f"  GRAND TOTAL: {grand_total/1024:.2f} KB")
        print(f"  GRAND TOTAL: {grand_total/(1024*1024):.2f} MB")
        print("="*70)
    
    def print_summary(self):
        """Print summary of all essential metrics"""
        print("\n" + "="*70)
        print("ESSENTIAL TIMING METRICS SUMMARY")
        print("="*70)
        
        # 1. Client Setup Times
        print("\n1. CLIENT SETUP TIMES (Registration + Key Setup):")
        print("-" * 50)
        if self.client_setup_times:
            for client_id, setup_time in sorted(self.client_setup_times.items()):
                print(f"   Client {client_id}: {setup_time:.6f}s")
            avg_setup = sum(self.client_setup_times.values()) / len(self.client_setup_times)
            print(f"   Average setup time: {avg_setup:.6f}s")
            print(f"   Total setup time: {sum(self.client_setup_times.values()):.6f}s")
        else:
            print("   No setup times recorded")
        
        # 2. Client Training Times
        print("\n2. CLIENT TRAINING TIMES (Local training per round):")
        print("-" * 50)
        if self.client_training_times:
            for client_id, rounds in sorted(self.client_training_times.items()):
                print(f"   Client {client_id}:")
                for round_num, train_time in sorted(rounds.items()):
                    print(f"      Round {round_num}: {train_time:.6f}s")
        else:
            print("   No training times recorded")
        
        # 3. Client Protection Times (Encryption)
        print("\n3. CLIENT PROTECTION TIMES (Encryption per round):")
        print("-" * 50)
        if self.client_encryption_times:
            for client_id, rounds in sorted(self.client_encryption_times.items()):
                print(f"   Client {client_id}:")
                for round_num, enc_time in sorted(rounds.items()):
                    print(f"      Round {round_num}: {enc_time:.6f}s")
            # Calculate average encryption time
            all_enc_times = [t for rounds in self.client_encryption_times.values() for t in rounds.values()]
            if all_enc_times:
                avg_enc = sum(all_enc_times) / len(all_enc_times)
                print(f"   Average encryption time: {avg_enc:.6f}s")
        else:
            print("   No encryption times recorded")
        
        # 4. Server Aggregation Metrics
        print("\n4. SERVER AGGREGATION METRICS:")
        print("-" * 50)
        
        # Training aggregation metrics
        train_metrics = {k: v for k, v in self.metrics.items() if 'server_fl_encrypt' in k or 'server_fl_construct' in k or 'fl_dequantize' in k}
        if train_metrics:
            print("   Training Rounds:")
            for key, value in sorted(train_metrics.items()):
                print(f"      {key}: {value:.6f}s")
        
        # Unlearning metrics
        unlearn_metrics = {k: v for k, v in self.metrics.items() if 'unlearning' in k}
        if unlearn_metrics:
            print("\n   Unlearning Protocol:")
            for key, value in sorted(unlearn_metrics.items()):
                print(f"      {key}: {value:.6f}s")
        
        # 5. Per-Round Total Breakdown
        print("\n5. PER-ROUND TOTAL TIME BREAKDOWN:")
        print("-" * 50)
        print(f"{'Round':<8} {'Training':<12} {'Encryption':<12} {'Server Agg':<12} {'Unlearning':<12} {'Total':<12}")
        print("-" * 70)
        
        all_rounds = set(self.round_training_total.keys()) | set(self.round_encryption_total.keys()) | \
                     set(self.round_server_aggregation.keys()) | set(self.round_unlearning_time.keys())
        
        for round_num in sorted(all_rounds):
            training = self.round_training_total.get(round_num, 0)
            encryption = self.round_encryption_total.get(round_num, 0)
            server_agg = self.round_server_aggregation.get(round_num, 0)
            unlearning = self.round_unlearning_time.get(round_num, 0)
            total = training + encryption + server_agg + unlearning
            
            print(f"{round_num:<8} {training:<12.2f} {encryption:<12.2f} {server_agg:<12.2f} {unlearning:<12.2f} {total:<12.2f}")
        
        print("="*70)
        
        # Calculate and print totals
        total_training = sum(self.round_training_total.values())
        total_encryption_time = sum(self.round_encryption_total.values())
        total_server_agg = sum(self.round_server_aggregation.values())
        total_unlearning = sum(self.round_unlearning_time.values())
        grand_total = total_training + total_encryption_time + total_server_agg + total_unlearning
        
        print("\n6. GRAND TOTAL:")
        print("-" * 50)
        print(f"  Total Client Training:     {total_training:.2f}s")
        print(f"  Total Client Encryption:   {total_encryption_time:.2f}s")
        print(f"  Total Server Aggregation:  {total_server_agg:.2f}s")
        print(f"  Total Unlearning:          {total_unlearning:.2f}s")
        print(f"  {'='*40}")
        print(f"  GRAND TOTAL:               {grand_total:.2f}s ({grand_total/60:.2f} minutes)")
        print("="*70)
        
        # Print communication summary
        self.print_communication_summary()
    
    def reset_round_metrics(self):
        """Reset round-specific metrics"""
        for key in list(self.metrics.keys()):
            if any(x in key for x in ['server_fl_encrypt', 'server_fl_construct', 'fl_dequantize',
                                        'client_construct']):
                del self.metrics[key]