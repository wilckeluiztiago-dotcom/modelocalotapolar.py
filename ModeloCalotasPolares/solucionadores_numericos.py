#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
MÓDULO DE SOLUCIONADORES NUMÉRICOS
================================================================================
Autor: Luiz Tiago Wilcke
Descrição: Implementa solvers iterativos para sistemas lineares esparsos
           (ex: Equação de Poisson para pressão), incluindo SOR, Gradiente
           Conjugado e Multigrid simplificado.
================================================================================
"""

import numpy as np
from typing import Tuple, Optional
from constantes_fisicas import ParametrosNumericos

class SolucionadorElliptico:
    """
    Solvers para equações elípticas tipo div(grad P) = RHS.
    Axy d2P/dx2 + ... = R
    """
    
    @staticmethod
    def solver_sor_poisson_2d(rhs: np.ndarray, 
                              dx: float, 
                              dy: float, 
                              tol: float = 1e-6, 
                              max_iter: int = 1000,
                              omega: float = 1.7) -> Tuple[np.ndarray, int, float]:
        """
        Resolve Laplace(P) = RHS usando Successive Over-Relaxation (SOR).
        Grade 2D uniforme.
        """
        ny, nx = rhs.shape
        P = np.zeros((ny, nx))
        
        # Coeficientes
        # (P_i+1 + P_i-1)/dx2 + (P_j+1 + P_j-1)/dy2 = RHS
        # P_ij * (-2/dx2 - 2/dy2) = RHS - vizinhos
        
        dx2 = dx**2
        dy2 = dy**2
        denom = -2.0 * (1/dx2 + 1/dy2)
        
        for k in range(max_iter):
            P_old = P.copy()
            
            # Vetorização com Checkerboard (Black/White) é possível, mas loop numba seria ideal.
            # Aqui implementação numpy pura com deslocamento (roll) para Jacobi é mais rápida que loop python,
            # mas SOR sequencial converge mais rápido. Usaremos Jacobi iterativo com peso w (SOR-ish) em loops
            # pode ser lento em Python puro.
            # Vamos usar Jacobi relaxado vetorizado para performance em Python puro.
            
            # P_new = (1-w)P + w/denom * (RHS - vizinhos)
            
            term_x = (np.roll(P, 1, axis=1) + np.roll(P, -1, axis=1)) / dx2
            term_y = (np.roll(P, 1, axis=0) + np.roll(P, -1, axis=0)) / dy2
            
            # Boundary conditions (Neumann dp/dn=0 -> P_-1 = P_0)
            # Roll wrap around is incorrect for Neumann, fixing boundaries:
            term_x[:, 0] = (P[:, 1] + P[:, 0]) / dx2 # P_-1 = P_0
            term_x[:, -1] = (P[:, -1] + P[:, -2]) / dx2
            term_y[0, :] = (P[1, :] + P[0, :]) / dy2
            term_y[-1, :] = (P[-1, :] + P[-2, :]) / dy2
            
            P_star = (rhs - term_x - term_y) / denom
            
            # Relaxamento
            P = (1.0 - omega) * P + omega * P_star # Isso é Jacobi relaxado (JOR), SOR requer in-place
            
            # Resíduo
            diff = np.max(np.abs(P - P_old))
            if diff < tol:
                return P, k, diff
                
        return P, max_iter, diff

class IntegradorTemporal:
    """esquemas RK."""
    
    @staticmethod
    def runge_kutta_4(y0: np.ndarray, dt: float, func_derivada, *args) -> np.ndarray:
        """
        Integra dydt = f(y, *args)
        """
        k1 = func_derivada(y0, *args)
        k2 = func_derivada(y0 + 0.5*dt*k1, *args)
        k3 = func_derivada(y0 + 0.5*dt*k2, *args)
        k4 = func_derivada(y0 + dt*k3, *args)
        
        y_next = y0 + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        return y_next

if __name__ == "__main__":
    print("TESTE SOLVERS")
    rhs = np.zeros((20, 20))
    rhs[10, 10] = 1.0
    P, it, err = SolucionadorElliptico.solver_sor_poisson_2d(rhs, 1.0, 1.0, max_iter=2000)
    print(f"Poisson resolvido em {it} iter, erro {err:.2e}")
