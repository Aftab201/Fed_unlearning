# -*- coding: utf-8 -*-
"""
CLIPPING PROFILE CALCULATOR - For per-round dynamic clipping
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
        raise ValueError(f"Round number {round_num} out of range [1, {self.Tmax}]")
    
    def get_all_clipping_values(self):
        return self.clipping_values
    
    def get_total_clipping_sum(self, num_rounds):
        """Get sum of clipping values for first num_rounds rounds"""
        if num_rounds > self.Tmax:
            raise ValueError(f"num_rounds {num_rounds} exceeds Tmax {self.Tmax}")
        return sum(self.clipping_values[:num_rounds])
    
    def get_clipping_sum_for_rounds(self, num_rounds):
        if num_rounds > self.Tmax:
            raise ValueError(f"num_rounds {num_rounds} exceeds Tmax {self.Tmax}")
        return sum(self.clipping_values[:num_rounds])
    
    def plot_clipping_profile(self, save_path=None):
        plt.figure(figsize=(12, 6))
        rounds = list(range(1, self.Tmax + 1))
        
        plt.bar(rounds, self.clipping_values, alpha=0.7, color='skyblue', edgecolor='navy')
        plt.axhline(y=self.C_per_round_mean, color='red', linestyle='--', 
                   label=f'C/Tmax = {self.C_per_round_mean:.4f}')
        plt.axvline(x=self.Tflip, color='green', linestyle='--', 
                   label=f'Tflip = {self.Tflip}')
        
        plt.xlabel('Round', fontsize=12)
        plt.ylabel('Clipping Value C_i', fontsize=12)
        plt.title(f'Per-Round Clipping Profile\nTotal Budget C = {self.C:.2f}, Sum = {self.sum_clipping:.4f}', fontsize=14)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300)
            print(f"  ✓ Clipping profile plot saved to: {save_path}")
        plt.close()