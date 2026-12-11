# main.py
"""Main execution script with essential timing measurements and communication tracking"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
import copy
import random
import sys
import time
import matplotlib.pyplot as plt

from config import *
from models import MNIST_CNN, count_parameters
from client import FederatedClient
from unlearning import UnlearningManager, UnlearningProtocol
from secure_aggregation import SecureAggregationManager
from metrics import MetricsCollector
from utils import split_iid, model_to_vector, vector_to_model
from clipping_profile import ClippingProfile

# Set random seeds
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

print(f"Using device: {DEVICE}")

# Initialize clipping profile
clipping_profile = ClippingProfile(
    total_budget=TOTAL_BUDGET,
    Tmax=NUM_ROUNDS,
    Tflip=TFLIP,
    k1=K1,
    k2=K2,
    fraction=FRACTION
)

print(f"\n=== Dynamic Clipping Profile Configuration ===")
for i in range(1, NUM_ROUNDS + 1):
    print(f"  Round {i}: {clipping_profile.get_clipping_value(i):.4f}")

clipping_profile.plot_clipping_profile(save_path=CLIPPING_PLOT_PATH)

# Load datasets
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_dataset = datasets.MNIST(DATA_DIR, train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(DATA_DIR, train=False, transform=transform)

client_datasets = split_iid(train_dataset, NUM_CLIENTS, SEED)
client_loaders = [DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True) for ds in client_datasets]
test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

# Initialize global model
global_model = MNIST_CNN().to(DEVICE)
dimension = count_parameters(global_model)
print(f"\nModel parameter dimension: {dimension}")

criterion = nn.CrossEntropyLoss()

# Initialize secure aggregation manager
secure_agg_manager = SecureAggregationManager(
    num_clients=NUM_CLIENTS,
    dimension=dimension,
    valuesize=VALUESIZE,
    keysize=KEYSIZE,
    threshold=THRESHOLD
)

# Setup secure aggregation
secure_clients, secure_server = secure_agg_manager.setup()

# Metrics collector
metrics = MetricsCollector()

print("\n" + "="*60)
print("CLIENT REGISTRATION & SETUP (Individual Times)")
print("="*60)

# Register each client individually to measure setup time
client_pks = {}
for user_id in range(1, NUM_CLIENTS + 1):
    pk_c, setup_time = secure_agg_manager.register_client(user_id, metrics)
    if pk_c is not None:
        client_pks[user_id] = pk_c
        print(f"Client {user_id}: {setup_time:.6f}s")

# Server registration
server_pks = secure_agg_manager.server_register(client_pks)
if server_pks is None:
    print("Registration failed!")
    sys.exit(1)

# Key setup - NOW MEASURES COMMUNICATION COSTS
key_setup_success = secure_agg_manager.key_setup(server_pks, metrics_collector=metrics)
if not key_setup_success:
    print("Key setup failed!")
    sys.exit(1)

print("\nSecure aggregation setup completed!")

# Initialize unlearning manager
unlearning_manager = UnlearningManager(
    NUM_CLIENTS, dimension, DEVICE, 
    clipping_profile=clipping_profile, 
    eta=LEARNING_RATE
)

# Initialize unlearning protocol
unlearning_protocol = UnlearningProtocol(
    secure_agg_manager=secure_agg_manager,
    unlearning_manager=unlearning_manager,
    device=DEVICE,
    threshold=THRESHOLD
)

# Initialize federated client handler
federated_client = FederatedClient(None, DEVICE, criterion, clipping_profile)

def evaluate_model(model, test_loader, criterion, device):
    """Evaluate model accuracy"""
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += target.size(0)
    
    return 100. * correct / total

print("\n" + "="*60)
print("STARTING FEDERATED TRAINING")
print("="*60)

# Store accuracy progression
round_accuracies = []

# Federated training loop
for round_num in range(1, NUM_ROUNDS + 1):
    print(f"\n{'='*60}")
    print(f"ROUND {round_num}/{NUM_ROUNDS}")
    print(f"{'='*60}")
    print(f"Clipping value: {clipping_profile.get_clipping_value(round_num):.4f}")
    
    # Save current global model
    current_global_vector = model_to_vector(global_model)
    unlearning_manager.save_global_model(round_num, current_global_vector)
    
    # Start new FL round
    secure_agg_manager.new_round(round_num)
    
    # Client Local Training
    client_updates = {}
    active_clients = list(secure_clients.keys())
    
    print("\n--- Client Training & Encryption ---")
    
    for user_id in active_clients:
        if user_id in unlearning_manager.unlearned_clients:
            print(f"Client {user_id}: SKIPPED (unlearned)")
            continue
        
        print(f"\nClient {user_id}:")
        
        # Create local model copy
        local_model = copy.deepcopy(global_model)
        local_model.load_state_dict(global_model.state_dict())
        
        # Train locally and measure training time
        federated_client.client_id = user_id
        trained_model, gradients, clipping_info, training_time = federated_client.train_local_model(
            model=local_model,
            dataloader=client_loaders[user_id-1],
            round_num=round_num,
            learning_rate=LEARNING_RATE,
            local_epochs=LOCAL_EPOCHS,
            clip_gradients=True,
            norm_type='L2'
        )
        
        # Record training time
        metrics.record_client_training_time(user_id, round_num, training_time)
        print(f"  Training time: {training_time:.6f}s")
        
        # Compute model update
        update_vector = federated_client.compute_model_update(trained_model, global_model)
        client_updates[user_id] = update_vector
        
        # Store plaintext update for unlearning (avoids decryption issues)
        unlearning_manager.save_client_plaintext_update(user_id, round_num, update_vector)
        
        if clipping_info['was_clipped']:
            print(f"  Update norm: {np.linalg.norm(update_vector):.6f} (clipped from {clipping_info['total_norm']:.4f})")
        else:
            print(f"  Update norm: {np.linalg.norm(update_vector):.6f}")
    
    active_clients_list = [c for c in active_clients if c not in unlearning_manager.unlearned_clients]
    print(f"\nActive clients this round: {active_clients_list}")
    
    # Encrypt Client Updates (Protection Time)
    if client_updates:
        print("\n--- Encryption (Protection Time) ---")
        encrypted_data, encrypted_shares = secure_agg_manager.encrypt_client_updates(
            client_updates, active_clients_list, metrics, round_num
        )
        
        # Aggregate Encrypted Updates (with timing)
        print("\n--- Secure Aggregation ---")
        aggregated_update = secure_agg_manager.aggregate_encrypted_updates(
            encrypted_data, encrypted_shares, metrics, round_num
        )
        
        # Update Global Model
        if aggregated_update is not None:
            aggregated_update_tensor = torch.tensor(aggregated_update, device=DEVICE, dtype=torch.float32)
            updated_vector = model_to_vector(global_model) + aggregated_update_tensor
            global_model = vector_to_model(updated_vector, global_model)
            
            # Save ciphertexts for potential unlearning
            for user_id in active_clients_list:
                if user_id in encrypted_data and user_id in encrypted_shares:
                    unlearning_manager.save_client_ciphertext(
                        user_id, round_num, 
                        encrypted_data[user_id], 
                        encrypted_shares[user_id]
                    )
    
    # Evaluate Model
    accuracy = evaluate_model(global_model, test_loader, criterion, DEVICE)
    round_accuracies.append(accuracy)
    unlearning_manager.save_accuracy(round_num, accuracy)
    print(f"\n--- Round {round_num} Accuracy: {accuracy:.2f}% ---")
    
    # Print round time breakdown
    metrics.print_round_breakdown(round_num)
    
    # Unlearning Request AFTER Round 2 (so before Round 3 starts)
    if round_num == 2:
        unlearn_client_id = 3
        
        if unlearn_client_id not in unlearning_manager.unlearned_clients:
            print(f"\n{'='*60}")
            print(f"UNLEARNING REQUEST FROM CLIENT {unlearn_client_id} (After Round 2)")
            print(f"{'='*60}")
            
            unlearning_manager.request_unlearning(unlearn_client_id)
            
            # Get online clients (excluding unlearn client)
            online_clients = [c for c in active_clients_list if c != unlearn_client_id]
            
            # Get accuracy before unlearning
            accuracy_before = accuracy
            
            # Execute unlearning protocol
            print("\n--- Executing Unlearning Protocol ---")
            correction = unlearning_protocol.execute_unlearning(
                unlearn_client_id=unlearn_client_id,
                online_clients=online_clients,
                current_round=round_num,
                metrics_collector=metrics
            )
            
            # Apply correction if successful
            if correction is not None:
                # Scale down the correction to prevent model destruction
                scaling_factor = 1.0 / len(online_clients)
                correction = correction * scaling_factor
                print(f"  Applied scaling factor {scaling_factor:.6f} to correction")
                
                global_model = unlearning_protocol.apply_unlearning_correction(
                    global_model=global_model,
                    correction=correction,
                    model_to_vector_func=model_to_vector,
                    vector_to_model_func=vector_to_model
                )
                
                # Evaluate after unlearning
                accuracy_after = evaluate_model(global_model, test_loader, criterion, DEVICE)
                unlearning_manager.save_accuracy(round_num, accuracy_after, is_unlearned=True)
                
                print(f"\n--- Unlearning Results ---")
                print(f"Accuracy before unlearning: {accuracy_before:.2f}%")
                print(f"Accuracy after unlearning: {accuracy_after:.2f}%")
                print(f"Change: {accuracy_after - accuracy_before:.2f}%")
                
                # Remove client data
                unlearning_manager.remove_client_data(unlearn_client_id)
            else:
                print("Unlearning failed!")

# Final Summary
print("\n" + "="*70)
print("FINAL SUMMARY")
print("="*70)

metrics.print_summary()

# Plot accuracy progression
plt.figure(figsize=(12, 6))
rounds = list(range(1, len(round_accuracies) + 1))
plt.plot(rounds, round_accuracies, 'b-o', label='Model Accuracy', linewidth=2, markersize=8)

# Mark unlearning point if it happened
if len(unlearning_manager.unlearned_accuracies) > 0:
    unlearn_round = unlearning_manager.unlearned_accuracies[0][0]
    unlearn_acc = unlearning_manager.unlearned_accuracies[0][1]
    plt.axvline(x=unlearn_round + 0.5, color='red', linestyle='--', linewidth=2, label='Unlearning Applied')
    # Plot the after-unlearning accuracy at the same round
    plt.plot(unlearn_round, unlearn_acc, 'r-s', label='After Unlearning', linewidth=2, markersize=10)

plt.xlabel('Round', fontsize=14)
plt.ylabel('Accuracy (%)', fontsize=14)
plt.title('Model Accuracy Progression with Unlearning After Round 2', fontsize=16)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('accuracy_progression.png', dpi=300)
print("\n✓ Accuracy plot saved as 'accuracy_progression.png'")
plt.show()

# Save final model
torch.save(global_model.state_dict(), MODEL_SAVE_PATH)
print(f"\n✓ Model saved as '{MODEL_SAVE_PATH}'")

# Final evaluation
final_accuracy = evaluate_model(global_model, test_loader, criterion, DEVICE)
print(f"\n=== Final Accuracy: {final_accuracy:.2f}% ===")

# Print accuracy summary
print("\n=== Accuracy Summary ===")
for i, acc in enumerate(round_accuracies, 1):
    print(f"Round {i}: {acc:.2f}%")
if len(unlearning_manager.unlearned_accuracies) > 0:
    print(f"After Unlearning: {unlearning_manager.unlearned_accuracies[0][1]:.2f}%")