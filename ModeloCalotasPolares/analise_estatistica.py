#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
MÓDULO DE ANÁLISE ESTATÍSTICA
================================================================================
Autor: Luiz Tiago Wilcke
Descrição: Realiza análises estatísticas avançadas nas saídas do modelo,
           incluindo detecção de tendências, análise espectral e tipping points.
================================================================================
"""

import numpy as np
from typing import Tuple
from scipy import stats, signal

class AnaliseClimatica:
    """Ferramentas estatísticas para climatologia."""
    
    @staticmethod
    def tendencia_linear(tempo: np.ndarray, dados: np.ndarray) -> Tuple[float, float, float]:
        """
        Calcula tendência linear (slope) e R-squared.
        Retorna: slope, intercept, r_value
        """
        slope, intercept, r_value, p_value, std_err = stats.linregress(tempo, dados)
        return slope, intercept, r_value**2
    
    @staticmethod
    def analise_espectral(dados: np.ndarray, dt: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calcula Densidade Espectral de Potência (PSD) via Welch.
        Para detectar ciclos (ex: variabilidade decadal).
        """
        freqs, psd = signal.welch(dados, fs=1.0/dt, nperseg=len(dados)//2)
        return freqs, psd

    @staticmethod
    def detectar_tipping_point(dados: np.ndarray, janela: int = 50) -> bool:
        """
        Detecta aumento de autocorrelação (sinal de perda de resiliência - slowing down).
        AR(1) coefficient crescente.
        """
        n = len(dados)
        if n < 2 * janela: return False
        
        ar1_series = []
        for i in range(0, n - janela, 5):
            segmento = dados[i : i+janela]
            # Lag-1 autocorrelation
            ac = np.corrcoef(segmento[:-1], segmento[1:])[0, 1]
            ar1_series.append(ac)
            
        # Verificar se AR1 está crescendo (Mann-Kendall ou slope simples)
        slope, _, _ = AnaliseClimatica.tendencia_linear(np.arange(len(ar1_series)), np.array(ar1_series))
        
        return slope > 0.05 # Limiar arbitrário de exemplo

if __name__ == "__main__":
    t = np.linspace(0, 100, 1000)
    y = 0.01 * t + np.random.normal(0, 0.1, 1000)
    s, i, r2 = AnaliseClimatica.tendencia_linear(t, y)
    print(f"Tendência detectada: {s:.4f} (R2={r2:.2f})")
