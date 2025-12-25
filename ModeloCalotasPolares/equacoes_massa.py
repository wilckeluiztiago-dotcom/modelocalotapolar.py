#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
MÓDULO DE EQUAÇÕES DE MASSA E DINÂMICA GLACIAL
================================================================================
Autor: Luiz Tiago Wilcke
Descrição: Implementa as equações de conservação de massa para calotas polares
           e gelo marinho, incluindo a Shallow Ice Approximation (SIA) e
           balanço de massa superficial (SMB).
================================================================================
"""

import numpy as np
from typing import Tuple
from constantes_fisicas import PropriedadesGelo, ConstantesUniversais

class DinamicaGlacial:
    """
    Equações para fluxo de gelo e conservação de massa.
    """
    
    @staticmethod
    def fluxo_sia(H: np.ndarray, 
                  S: np.ndarray, 
                  dx: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calcula o fluxo de gelo usando a Shallow Ice Approximation (SIA).
        q = - Gamma * H^(n+2) * |grad S|^(n-1) * grad S
        
        Parâmetros:
        -----------
        H : ndarray - Espessura do gelo [m]
        S : ndarray - Elevação da superfície (H + leito) [m]
        dx : float - Espaçamento da grade [m]
        
        Retorna:
        --------
        qx, qy : ndarray - Fluxo de volume de gelo [m²/s]
        """
        n = PropriedadesGelo.EXPOENTE_GLEN_N
        rho = PropriedadesGelo.DENSIDADE
        g = ConstantesUniversais.GRAVIDADE
        A = PropriedadesGelo.PARAMETRO_GLEN_A_0 # Assumindo isotérmico para simplificação inicial
        
        # Gradientes de superfície
        dS_dx = np.gradient(S, dx, axis=1)
        dS_dy = np.gradient(S, dx, axis=0) # assumindo dy=dx
        
        norm_grad_S_sq = dS_dx**2 + dS_dy**2
        norm_grad_S = np.sqrt(norm_grad_S_sq)
        
        # Coeficiente Gamma SIA
        # D = 2 * A * (rho * g)^n / (n+2) * H^(n+2) * |grad S|^(n-1)
        # q = -D * grad S
        
        fator = 2.0 * A * (rho * g)**n / (n + 2)
        
        D = fator * (H**(n + 2)) * (norm_grad_S**(n - 1))
        
        qx = -D * dS_dx
        qy = -D * dS_dy
        
        return qx, qy

    @staticmethod
    def evolucao_espessura(H: np.ndarray, 
                           qx: np.ndarray, 
                           qy: np.ndarray, 
                           smb: np.ndarray, 
                           dx: float) -> np.ndarray:
        """
        Calcula dH/dt = -div(q) + SMB
        Sendo SMB = Acumulação - Ablação
        """
        dqx_dx = np.gradient(qx, dx, axis=1)
        dqy_dy = np.gradient(qy, dx, axis=0) 
        
        div_q = dqx_dx + dqy_dy
        
        dH_dt = -div_q + smb
        
        return dH_dt

class BalancoMassa:
    """
    Cálculo do Balanço de Massa Superficial (SMB).
    """
    
    @staticmethod
    def modelo_pdd(temperatura_ar: np.ndarray, 
                   precipitacao: np.ndarray) -> np.ndarray:
        """
        Modelo de Dias de Grau Positivo (Positive Degree Day - PDD).
        Calcula o derretimento superficial baseado na temperatura acumulada > 0°C.
        
        Derretimento = DDF_neve * PDD_neve + DDF_gelo * PDD_gelo
        """
        # Simplificação: Taxa instantânea
        # Se T > 0, derrete proporcionalmente a T
        ddf_gelo = 0.008 # m/°C/dia (exemplo)
        ddf_neve = 0.004 # m/°C/dia
        
        derretimento = np.zeros_like(temperatura_ar)
        mask_derrete = temperatura_ar > 0
        
        # Assumindo gelo exposto por simplicidade nesta função pura.
        # No modelo completo, checaríamos cobertura de neve.
        derretimento[mask_derrete] = temperatura_ar[mask_derrete] * ddf_gelo
        
        smb = precipitacao - derretimento
        
        return smb

if __name__ == "__main__":
    print("-" * 50)
    print("MÓDULO EQUAÇÕES DE MASSA - TESTE")
    
    nx = 20
    H = np.ones((nx, nx)) * 1000.0
    # Montanha gaussiana
    x = np.linspace(-50000, 50000, nx)
    y = np.linspace(-50000, 50000, nx)
    X, Y = np.meshgrid(x, y)
    S = H + 1000 * np.exp(-(X**2 + Y**2)/(2*10000**2))
    
    qx, qy = DinamicaGlacial.fluxo_sia(H, S, 5000.0)
    print(f"Fluxo SIA max: {np.max(np.abs(qx)):.2e} m²/s")
    
    smb = BalancoMassa.modelo_pdd(np.array([5.0, -2.0]), np.array([0.0, 0.01]))
    print(f"SMB (T=5°C, P=0): {smb[0]:.4f} m/dia (Ablação)")
    print(f"SMB (T=-2°C, P=1cm): {smb[1]:.4f} m/dia (Acumulação)")
    
    print("-" * 50)
