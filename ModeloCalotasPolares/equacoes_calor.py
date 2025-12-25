#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
MÓDULO DE EQUAÇÕES DE CALOR E DIFUSÃO TÉRMICA
================================================================================
Autor: Luiz Tiago Wilcke
Descrição: Implementa as equações diferenciais parciais de conservação de energia
           térmica, incluindo advecção, difusão turbulenta e condução no gelo.
================================================================================
"""

import numpy as np
from typing import Tuple, Optional
from constantes_fisicas import PropriedadesAgua, PropriedadesGelo, ParametrosNumericos, ParametrosAtlanticoNorte

class DifusaoTermica:
    """
    Solver para a equação de calor: dT/dt + div(uT) = div(k grad T) + Q
    """
    
    @staticmethod
    def termo_difusao_3d(T: np.ndarray, 
                         kappa_h: float, 
                         kappa_v: float, 
                         dx: float, 
                         dy: float, 
                         dz: float) -> np.ndarray:
        """
        Calcula o termo laplaciano anisotrópico: k_h(d2T/dx2 + d2T/dy2) + d/dz(k_v dT/dz).
        Usando diferenças finitas centradas de segunda ordem.
        
        Parâmetros:
        -----------
        T : ndarray [nz, ny, nx] - Campo de temperatura.
        kappa_h : float - Difusividade horizontal.
        kappa_v : float - Difusividade vertical.
        
        Retorna:
        --------
        diff_T : ndarray - Tendência temporal devido à difusão [K/s].
        """
        # Difusão Horizontal (assumindo kappa_h constante por enquanto)
        d2T_dx2 = np.zeros_like(T)
        d2T_dy2 = np.zeros_like(T)
        
        # Interior points x
        d2T_dx2[:, :, 1:-1] = (T[:, :, 2:] - 2*T[:, :, 1:-1] + T[:, :, :-2]) / dx**2
        # Boundary x (Neumann zero flux assumption for simplified example)
        d2T_dx2[:, :, 0] = d2T_dx2[:, :, 1]
        d2T_dx2[:, :, -1] = d2T_dx2[:, :, -2]
        
        # Interior points y
        d2T_dy2[:, 1:-1, :] = (T[:, 2:, :] - 2*T[:, 1:-1, :] + T[:, :-2, :]) / dy**2
        # Boundary y
        d2T_dy2[:, 0, :] = d2T_dy2[:, 1, :]
        d2T_dy2[:, -1, :] = d2T_dy2[:, -2, :]
        
        termo_h = kappa_h * (d2T_dx2 + d2T_dy2)
        
        # Difusão Vertical (kappa_v pode variar com z no modelo completo, mass aqui é cte para teste)
        d2T_dz2 = np.zeros_like(T)
        d2T_dz2[1:-1, :, :] = (T[2:, :, :] - 2*T[1:-1, :, :] + T[:-2, :, :]) / dz**2
        # Boundary z
        d2T_dz2[0, :, :] = d2T_dz2[1, :, :] # Topo
        d2T_dz2[-1, :, :] = d2T_dz2[-2, :, :] # Fundo
        
        termo_v = kappa_v * d2T_dz2
        
        return termo_h + termo_v

    @staticmethod
    def conducao_gelo_1d(T_perfil: np.ndarray, 
                         dz_gelo: float, 
                         dt: float, 
                         T_surf: float, 
                         T_base: float) -> np.ndarray:
        """
        Resolve a equação de condução de calor 1D no gelo verticalmente.
        Usando método Crank-Nicolson implicito ou explicito se dt pequeno.
        Aqui: Explícito para simplicidade didática, mas com verificação CFL.
        
        rho*cp*dT/dt = k * d2T/dz2
        """
        alpha = PropriedadesGelo.DIFUSIVIDADE_TERMICA
        sigma = alpha * dt / dz_gelo**2
        
        if sigma > 0.5:
            # Aviso: Instabilidade numérica possível com método explícito
            pass # Em produção, usar solver implícito tridiagonal
            
        T_new = T_perfil.copy()
        
        # Diferenças finitas 1D
        # T_new[i] = T[i] + sigma * (T[i+1] - 2T[i] + T[i-1])
        T_new[1:-1] = T_perfil[1:-1] + sigma * (T_perfil[2:] - 2*T_perfil[1:-1] + T_perfil[:-2])
        
        # Condições de contorno de Dirichlet
        T_new[0] = T_surf # Topo
        T_new[-1] = T_base # Interface gelo-oceano
        
        return T_new

class TermosFonteCalor:
    """Termos de fonte/sumidouro de calor Q."""
    
    @staticmethod
    def relaxamento_atmosferico(T_superficie: np.ndarray, 
                                T_atmosfera: float, 
                                escala_tempo: float = 30.0*86400.0) -> np.ndarray:
        """
        Termo de restauração para temperatura atmosférica (Haney BC).
        Q = lambda * (T_atm - T_sup)
        """
        # Escala de tempo converte para coeficiente de troca
        # lambda approx rho*cp*h / tau
        # Aqui retornamos a tendência dT/dt = (T_atm - T) / tau
        return (T_atmosfera - T_superficie) / escala_tempo


if __name__ == "__main__":
    print("-" * 50)
    print("MÓDULO EQUAÇÕES DE CALOR - TESTE")
    
    # Teste Difusão 3D simples
    nx, ny, nz = 10, 10, 5
    T = np.zeros((nz, ny, nx))
    T[:, 5, 5] = 10.0 # Pico de calor no centro
    
    diff = DifusaoTermica.termo_difusao_3d(T, 100.0, 1e-4, 1000.0, 1000.0, 10.0)
    print(f"Tendência difusiva max: {np.max(np.abs(diff)):.2e} K/s")
    
    # Teste Condução Gelo
    dz = 0.1 # 10 cm
    T_perfil = np.linspace(-10, -2, 20) # 2 metros de gelo
    T_novo = DifusaoTermica.conducao_gelo_1d(T_perfil, dz, 60.0, -15.0, -1.9)
    print(f"Temp superfície gelo antiga: {T_perfil[0]:.2f}, Nova: {T_novo[0]:.2f} (BC imposta)")
    print(f"Temp interior gelo antiga: {T_perfil[10]:.4f}, Nova: {T_novo[10]:.4f}")
    
    print("-" * 50)
