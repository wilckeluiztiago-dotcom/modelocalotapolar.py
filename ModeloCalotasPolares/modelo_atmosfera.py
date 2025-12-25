#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
MÓDULO DE MODELAGEM ATMOSFÉRICA E ALBEDO
================================================================================
Autor: Luiz Tiago Wilcke
Descrição: Forçamento atmosférico, variabilidade estocástica (NAO) e
           feedback de albedo superficial.
================================================================================
"""

import numpy as np
from typing import Tuple
from constantes_fisicas import PropriedadesAtmosfera, PropriedadesGelo

class AtmosferaForcamento:
    """
    Gera campos atmosféricos para forçar o modelo oceano-gelo.
    Inclui ciclo sazonal e variabilidade da NAO (North Atlantic Oscillation).
    """
    
    def __init__(self):
        self.nao_index = 0.0
        self.ruido_vermelho = 0.0
        
    def atualizar_nao(self, dt: float):
        """
        Evolui o índice NAO com um processo de ruído vermelho (AR1).
        tau * dNAO/dt = -NAO + ruido_branco
        """
        tau = 10.0 * 86400 # 10 dias
        sigma = 0.5 # Desvio padrão
        
        ruido = np.random.normal(0, 1)
        # Euler-Maruyama
        # NAO_new = NAO + dt/tau * (-NAO) + sigma * sqrt(dt) * ruido ??
        # Or discrete AR1: x_t = alpha * x_{t-1} + eps
        
        alpha = np.exp(-dt/tau)
        self.nao_index = alpha * self.nao_index + sigma * np.sqrt(1 - alpha**2) * ruido

    def temperatura_ar_sazonal(self, latitude: float, dia_ano: int) -> float:
        """
        Temperatura climatológica com ciclo sazonal e anomalia NAO.
        T = T_mean - dT_lat * (lat - lat0) - dT_seas * cos(...) + NAO_effect
        """
        T_mean = 5.0 # Média anual
        dT_lat = 0.8 # Queda por grau de latitude
        dT_seas = 10.0 # Amplitude sazonal
        
        lat_ref = 60.0
        T_base = T_mean - dT_lat * (latitude - lat_ref)
        
        # Pico frio em Jan (dia 0 ou 30), Pico quente em Jul (dia 200)
        # cos((d - 200)/365 * 2pi) -> Max em 200 = 1 => Verão
        season = -dT_seas * np.cos(2 * np.pi * (dia_ano - 20) / 365.0)
        
        # Efeito NAO: NAO+ -> Mais quente na Europa/Norte, Mais frio no Labrador
        # Simplificação: NAO+ aquece Atlântico Nordeste
        nao_effect = 1.5 * self.nao_index
        
        return T_base + season + nao_effect

    def vento_superficial(self, latitude: float) -> Tuple[float, float]:
        """
        Ventos de oeste (Westerlies) modulados pela NAO.
        """
        u_mean = 5.0 + 2.0 * self.nao_index # NAO+ intensifica westerlies
        v_mean = 0.0
        
        # Ruído de tempestades de alta frequência
        u_noise = np.random.normal(0, 3.0)
        v_noise = np.random.normal(0, 3.0)
        
        return u_mean + u_noise, v_mean + v_noise

class ModeloAlbedoFeedback:
    """
    Gerencia o albedo da superfície e feedback gelo-albedo.
    """
    
    @staticmethod
    def calcular_albedo_grade(H_gelo: np.ndarray, 
                              A_gelo: np.ndarray, 
                              T_surf: np.ndarray,
                              idade_gelo: np.ndarray) -> np.ndarray:
        """
        Calcula o campo de albedo.
        alpha = A_gelo * alpha_ice + (1 - A_gelo) * alpha_ocean
        """
        alpha_ocean = 0.06
        
        # Albedo do gelo (vetorizado simplificado)
        # Se H > 0.1 considera gelo, senão oceano
        mask_ice = H_gelo > 0.05
        
        albedo = np.ones_like(H_gelo) * alpha_ocean
        
        # Para células com gelo, calcular albedo do gelo
        # Simplificação: Usar valor fixo ou linear com T
        # alpha_i = 0.7 - 0.2 * frequencia_melt
        
        # Baseado em T_surf
        alpha_i_base = np.where(T_surf > -2.0, 
                                PropriedadesGelo.ALBEDO_MELT_POND, 
                                PropriedadesGelo.ALBEDO_NEVE_FRESCA)
        
        # Composição ponderada pela concentração A
        albedo[mask_ice] = (A_gelo[mask_ice] * alpha_i_base[mask_ice] + 
                            (1 - A_gelo[mask_ice]) * alpha_ocean)
        
        return albedo

if __name__ == "__main__":
    print("TESTE ATMOSFERA E ALBEDO")
    atm = AtmosferaForcamento()
    atm.atualizar_nao(86400)
    print(f"NAO Index: {atm.nao_index:.2f}")
    T = atm.temperatura_ar_sazonal(70.0, 15) # Jan
    print(f"Temp 70N Jan: {T:.2f} C")
    
