# -*- coding: utf-8 -*-
"""
CLIPPING PROFILE CALCULATOR
"""

import sys
import numpy as np
import matplotlib.pyplot as plt

class ClippingProfile:
    def __init__(self, total_budget, Tmax, Tflip, k1, k2, fraction):
        self.C = total_budget
        self.Tmax = Tmax
        self.Tflip = Tflip
        self.k1 = k1
        self.k2 = k2
        self.fraction = fraction
        
        self._validate_params()
        self._calculate_params()
        self.clipping_values = self._calculate_all_clipping_values()
        self.sum_clipping = sum(self.clipping_values)
        self.difference = self.sum_clipping - self.C
        
        self._print_summary()
    
    def _validate_params(self):
        if not (0 < self.Tflip < self.Tmax):
            sys.exit("Non-valid Tflip: must be between 0 and Tmax")
        
        self.C_per_round_mean = self.C / self.Tmax
        self.Cmin = self.C_per_round_mean * self.fraction
        
        if not (0 < self.Cmin <= self.C_per_round_mean):
            sys.exit("Non-valid Cmin: must be between 0 and C/Tmax")
    
    def _calculate_params(self):
        self.a1 = (self.C_per_round_mean - self.Cmin) / np.power(abs(self.Tmax - self.Tflip), 1/self.k1)
        
        self.sum1 = 0.0
        self.sum2 = 0.0
        
        for i in range(self.Tmax):
            round_num = i + 1
            if round_num < self.Tflip:
                self.sum2 += np.power(abs(round_num - self.Tflip), 1/self.k2)
            elif round_num > self.Tflip:
                self.sum1 += np.power(abs(round_num - self.Tflip), 1/self.k1)
        
        if self.sum2 > 0:
            self.a2 = self.a1 * (self.sum1 / self.sum2)
        else:
            self.a2 = 0.0
    
    def _round_clipping(self, round_num):
        if round_num < self.Tflip:
            return self.a2 * (np.power(abs(round_num - self.Tflip), 1/self.k2)) + self.C_per_round_mean
        elif round_num == self.Tflip:
            return self.C_per_round_mean
        else:
            return (-self.a1) * (np.power(abs(round_num - self.Tflip), 1/self.k1)) + self.C_per_round_mean
    
    def _calculate_all_clipping_values(self):
        values = []
        for i in range(self.Tmax):
            round_num = i + 1
            values.append(self._round_clipping(round_num))
        return values
    
    def get_clipping_value(self, round_num):
        if 1 <= round_num <= self.Tmax:
            return self.clipping_values[round_num - 1]
        else:
            raise ValueError("Round number {} out of range [1, {}]".format(round_num, self.Tmax))
    
    def get_all_clipping_values(self):
        return self.clipping_values
    
    def get_clipping_sum_for_rounds(self, num_rounds):
        """
        Get the sum of clipping values for the first num_rounds rounds
        
        Args:
            num_rounds: Number of rounds to sum (must be <= Tmax)
        
        Returns:
            float: Sum of clipping values for rounds 1 to num_rounds
        """
        if num_rounds > self.Tmax:
            raise ValueError(f"num_rounds {num_rounds} exceeds Tmax {self.Tmax}")
        
        return sum(self.clipping_values[:num_rounds])
    
    def get_sum_clipping(self):
        return self.sum_clipping
    
    def get_difference(self):
        return self.difference
    
    def _print_summary(self):
        print("\n" + "="*60)
        print("CLIPPING PROFILE SUMMARY")
        print("="*60)
        print("  Total budget C: {:.4f}".format(self.C))
        print("  Rounds: {}".format(self.Tmax))
        print("  Flip round: {}".format(self.Tflip))
        print("  k1: {}, k2: {}".format(self.k1, self.k2))
        print("  Fraction: {}".format(self.fraction))
        print("  C/Tmax: {:.6f}".format(self.C_per_round_mean))
        print("  Cmin: {:.6f}".format(self.Cmin))
        print("  a1: {:.6f}".format(self.a1))
        print("  a2: {:.6f}".format(self.a2))
        print("  Sum of clipping values: {:.6f}".format(self.sum_clipping))
        print("  Difference from budget: {:.6e}".format(self.difference))
        print("="*60)
    
    def plot_clipping_profile(self, save_path=None):
        plt.figure(figsize=(12, 6))
        rounds = list(range(1, self.Tmax + 1))
        
        plt.bar(rounds, self.clipping_values, alpha=0.7, color='skyblue', edgecolor='navy')
        plt.axhline(y=self.C_per_round_mean, color='red', linestyle='--', 
                   label='C/Tmax = {:.4f}'.format(self.C_per_round_mean))
        plt.axvline(x=self.Tflip, color='green', linestyle='--', 
                   label='Tflip = {}'.format(self.Tflip))
        
        plt.xlabel('Round', fontsize=12)
        plt.ylabel('Clipping Value C_i', fontsize=12)
        plt.title('Per-Round Clipping Profile\nTotal Budget C = {:.2f}, Sum = {:.4f}'.format(
            self.C, self.sum_clipping), fontsize=14)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300)
            print("  ✓ Clipping profile plot saved to: {}".format(save_path))
        plt.close()
    
    def save_to_csv(self, save_path):
        import pandas as pd
        data = []
        for i in range(self.Tmax):
            round_num = i + 1
            data.append({
                'round': round_num,
                'clipping_value': self.clipping_values[i],
                'is_flip_round': (round_num == self.Tflip),
                'phase': 'before' if round_num < self.Tflip else ('after' if round_num > self.Tflip else 'flip')
            })
        df = pd.DataFrame(data)
        df.to_csv(save_path, index=False)
        print("  ✓ Clipping profile saved to: {}".format(save_path))