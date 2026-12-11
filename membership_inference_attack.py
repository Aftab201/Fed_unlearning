# -*- coding: utf-8 -*-
"""
MEMBERSHIP INFERENCE ATTACK FOR UNLEARNING VERIFICATION
SIMPLIFIED VERSION - PRECISION ONLY

Based on Shokri et al. 2017 - IEEE S&P

This version:
- Uses ORIGINAL FedAvg model as shadow model
- Only calculates PRECISION (not recall)
- Evaluates unlearned models for each epsilon
- Evaluates retrained models at round 50 and 100
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Subset
import numpy as np
import os
import pickle
import random
import warnings
from sklearn.metrics import precision_score
from sklearn.model_selection import train_test_split
import xgboost as xgb
from xgboost import XGBClassifier
warnings.filterwarnings('ignore')


class MembershipInferenceAttack:
    """
    Membership Inference Attack - Precision Only
    Uses original FedAvg model as shadow model
    """
    
    def __init__(self, num_classes=10, device='cpu', 
                 random_state=42, cache_dir="mia_cache"):
        
        self.num_classes = num_classes
        self.device = device
        self.random_state = random_state
        self.cache_dir = cache_dir
        
        os.makedirs(cache_dir, exist_ok=True)
        
        self.shadow_model = None
        self.attack_model = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scale_pos_weight = None
        
        random.seed(random_state)
        np.random.seed(random_state)
        torch.manual_seed(random_state)
        
        print(f"\n   MIA Configuration (Precision Only):")
        print(f"    Shadow model: ORIGINAL FedAvg model")
        print(f"    Device: {device}")
    
    def prepare_shadow_data_from_original_model(self, original_model, client_datasets, 
                                                 test_dataset, unlearn_id=9,
                                                 include_all_clients=True):
        """
        Prepare attack dataset using ORIGINAL FedAvg model as shadow model
        """
        
        print("\n" + "="*50)
        print("Preparing Attack Dataset using ORIGINAL FedAvg Model")
        print("="*50)
        
        self.shadow_model = original_model
        self.shadow_model = self.shadow_model.to(self.device)
        self.shadow_model.eval()
        
        # Get MEMBER examples (from client training data)
        pred_4_mem = []
        
        for client_id, client_dataset in enumerate(client_datasets):
            if not include_all_clients and client_id == unlearn_id:
                continue
                
            dataloader = DataLoader(client_dataset, batch_size=128, shuffle=False)
            
            with torch.no_grad():
                for data, target in dataloader:
                    data = data.to(self.device)
                    out = self.shadow_model(data)
                    pred_4_mem.append(out.cpu().numpy())
        
        pred_4_mem = np.vstack(pred_4_mem)
        pred_4_mem = np.exp(pred_4_mem) / np.sum(np.exp(pred_4_mem), axis=1, keepdims=True)
        
        print(f"    MEMBER samples: {pred_4_mem.shape[0]}")
        
        # Get NON-MEMBER examples (from test data)
        pred_4_nonmem = []
        dataloader = DataLoader(test_dataset, batch_size=128, shuffle=False)
        
        with torch.no_grad():
            for data, target in dataloader:
                data = data.to(self.device)
                out = self.shadow_model(data)
                pred_4_nonmem.append(out.cpu().numpy())
        
        pred_4_nonmem = np.vstack(pred_4_nonmem)
        pred_4_nonmem = np.exp(pred_4_nonmem) / np.sum(np.exp(pred_4_nonmem), axis=1, keepdims=True)
        
        print(f"    NON-MEMBER samples: {pred_4_nonmem.shape[0]}")
        
        # Sort probabilities
        pred_4_mem.sort(axis=1)
        pred_4_nonmem.sort(axis=1)
        
        # Create attack dataset
        att_y = np.hstack((np.ones(pred_4_mem.shape[0]), np.zeros(pred_4_nonmem.shape[0])))
        att_y = att_y.astype(np.int16)
        att_X = np.vstack((pred_4_mem, pred_4_nonmem))
        
        # Split into train and test
        X_train, X_test, y_train, y_test = train_test_split(
            att_X, att_y, test_size=0.2, random_state=self.random_state
        )
        
        scale_pos_weight = pred_4_nonmem.shape[0] / pred_4_mem.shape[0]
        
        print(f"    Scale pos weight: {scale_pos_weight:.4f}")
        print(f"    Train samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")
        
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.scale_pos_weight = scale_pos_weight
        
        return X_train, X_test, y_train, y_test
    
    def train_attack_model(self, force_retrain=False, cache_key=None):
        """Train XGBoost attack model"""
        
        if cache_key and not force_retrain:
            cached_model = self._load_attack_model(cache_key)
            if cached_model is not None:
                self.attack_model = cached_model
                print("\n  ✓ Loaded attack model from cache")
                return
        
        print("\n" + "="*50)
        print("Training XGBoost Attack Model")
        print("="*50)
        
        self.attack_model = XGBClassifier(
            n_estimators=300,
            n_jobs=-1,
            max_depth=30,
            objective='binary:logistic',
            booster='gbtree',
            scale_pos_weight=self.scale_pos_weight,
            random_state=self.random_state
        )
        
        self.attack_model.fit(self.X_train, self.y_train)
        
        train_acc = self.attack_model.score(self.X_train, self.y_train)
        test_acc = self.attack_model.score(self.X_test, self.y_test)
        print(f"    Train accuracy: {train_acc:.4f}, Test accuracy: {test_acc:.4f}")
        
        if cache_key:
            self._save_attack_model(cache_key)
    
    def _save_attack_model(self, cache_key):
        save_path = os.path.join(self.cache_dir, f"attack_{cache_key}.pkl")
        with open(save_path, 'wb') as f:
            pickle.dump(self.attack_model, f)
    
    def _load_attack_model(self, cache_key):
        load_path = os.path.join(self.cache_dir, f"attack_{cache_key}.pkl")
        if not os.path.exists(load_path):
            return None
        with open(load_path, 'rb') as f:
            return pickle.load(f)
    
    def evaluate_precision(self, target_model, data_for_positive, test_dataset):
        """
        Calculate precision only
        positive_samples: Unlearned client data or Regular client data
        negative_samples: Test data
        """
        
        target_model = target_model.to(self.device)
        target_model.eval()
        
        # Get predictions on positive samples (should be MEMBER)
        positive_X = []
        dataloader = DataLoader(data_for_positive, batch_size=128, shuffle=False)
        
        with torch.no_grad():
            for data, target in dataloader:
                data = data.to(self.device)
                out = target_model(data)
                positive_X.append(out.cpu().numpy())
        
        positive_X = np.vstack(positive_X)
        positive_X = np.exp(positive_X) / np.sum(np.exp(positive_X), axis=1, keepdims=True)
        positive_X.sort(axis=1)
        
        positive_y = np.ones(positive_X.shape[0]).astype(np.int16)
        N_positive = len(positive_y)
        
        # Get predictions on test data (should be NON-MEMBER)
        test_X = []
        dataloader = DataLoader(test_dataset, batch_size=128, shuffle=False)
        
        with torch.no_grad():
            for data, target in dataloader:
                data = data.to(self.device)
                out = target_model(data)
                test_X.append(out.cpu().numpy())
                
                if len(test_X) * 128 >= N_positive:
                    break
        
        test_X = np.vstack(test_X)[:N_positive]
        test_X = np.exp(test_X) / np.sum(np.exp(test_X), axis=1, keepdims=True)
        test_X.sort(axis=1)
        
        test_y = np.zeros(test_X.shape[0]).astype(np.int16)
        
        # Combine and predict
        XX = np.vstack((positive_X, test_X))
        YY = np.hstack((positive_y, test_y))
        
        pred_YY = self.attack_model.predict(XX)
        
        # Calculate ONLY precision
        precision = precision_score(YY, pred_YY, pos_label=1, zero_division=0)
        
        return precision
    
    def run_attack(self, original_model, target_model, client_datasets, unlearn_id, 
                   test_dataset, model_name="Model", include_client9_in_shadow=True,
                   force_retrain=False, use_regular_client=False):
        """
        Run attack and return precision only
        """
        
        print(f"\n  Evaluating {model_name}...")
        
        # Use original model as shadow model
        cache_key = "attack_model"
        
        # Prepare attack dataset
        self.prepare_shadow_data_from_original_model(
            original_model=original_model,
            client_datasets=client_datasets,
            test_dataset=test_dataset,
            unlearn_id=unlearn_id,
            include_all_clients=include_client9_in_shadow
        )
        
        # Train attack model
        self.train_attack_model(force_retrain=force_retrain, cache_key=cache_key)
        
        # Determine positive samples
        if use_regular_client:
            # For original model: use regular client data
            positive_data = client_datasets[0]
        else:
            # For unlearned/scratch/retrained: use unlearned client data
            positive_data = client_datasets[unlearn_id]
        
        # Calculate precision
        precision = self.evaluate_precision(target_model, positive_data, test_dataset)
        
        print(f"    Precision: {precision:.4f}")
        
        return precision


def run_attack_on_model(mia, original_model, target_model, client_datasets, unlearn_id, 
                        test_dataset, model_name, include_client9_in_shadow,
                        force_retrain=False, use_regular_client=False):
    """Run attack on a single model"""
    
    precision = mia.run_attack(
        original_model=original_model,
        target_model=target_model,
        client_datasets=client_datasets,
        unlearn_id=unlearn_id,
        test_dataset=test_dataset,
        model_name=model_name,
        include_client9_in_shadow=include_client9_in_shadow,
        force_retrain=force_retrain,
        use_regular_client=use_regular_client
    )
    
    return precision