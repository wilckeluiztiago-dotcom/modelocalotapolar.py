#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
MÓDULO DE EQUAÇÕES DE MOMENTUM OCEÂNICO
================================================================================
Autor: Luiz Tiago Wilcke
Descrição: Implementa as equações primitivas de momentum para o oceano,
           incluindo Coriolis, gradiente de pressão e viscosidade turbulenta.
================================================================================
"""

import numpy as np
from typing import Tuple
from constantes_fisicas import ParametrosAtlanticoNorte, PropriedadesAgua

class MomentumOceanico:
    """
    Equações de Navier-Stokes para fluxo geofísico (Equações Primitivas).
    du/dt + adv = -1/rho dp/dx + fv + diff
    dv/dt + adv = -1/rho dp/dy - fu + diff
    """
    
    @staticmethod
    def termo_coriolis(u: np.ndarray, 
                       v: np.ndarray, 
                       latitude: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calcula a força de Coriolis aceleradora.
        F_cor_x = +f*v
        F_cor_y = -f*u
        
        Parâmetros:
        -----------
        u, v : ndarray - Componentes de velocidade [m/s]
        latitude : float - Latitude em graus (assumida cte ou grade)
        
        Retorna:
        --------
        fv, -fu : ndarray - Acelerações de Coriolis [m/s²]
        """
        f = ParametrosAtlanticoNorte.calcular_coriolis(latitude)
        return (f * v, -f * u)
        
    @staticmethod
    def gradiente_pressao(P: np.ndarray, 
                          dx: float, 
                          dy: float, 
                          rho_ref: float = 1025.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calcula o termo de gradiente de pressão: -1/rho0 * grad(P).
        """
        # Gradiente centralizado
        dP_dx = np.gradient(P, dx, axis=2) # axis=2 is X in [z,y,x]
        dP_dy = np.gradient(P, dy, axis=1) # axis=1 is Y in [z,y,x]
        
        term_x = -1.0 / rho_ref * dP_dx
        term_y = -1.0 / rho_ref * dP_dy
        
        return term_x, term_y

    @staticmethod
    def passo_temporal_momentum(u_old: np.ndarray, v_old: np.ndarray,
                                advec_u: np.ndarray, advec_v: np.ndarray,
                                pressao_x: np.ndarray, pressao_y: np.ndarray,
                                coriolis_x: np.ndarray, coriolis_y: np.ndarray,
                                diff_u: np.ndarray, diff_v: np.ndarray,
                                dt: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Integração temporal explícita (Euler Foward ou AB2).
        u_new = u_old + dt * (terms)
        """
        du_dt = advec_u + pressao_x + coriolis_x + diff_u
        dv_dt = advec_v + pressao_y + coriolis_y + diff_v
        
        u_new = u_old + dt * du_dt
        v_new = v_old + dt * dv_dt
        
        return u_new, v_new

class TransporteMassa3D:
    """Cálculo de velocidades verticais por continuidade."""
    
    @staticmethod
    def continuidade_w(u: np.ndarray, 
                       v: np.ndarray, 
                       dx: float, 
                       dy: float, 
                       dz: np.ndarray) -> np.ndarray:
        """
        Calcula velocidade vertical w integrando a equação da continuidade.
        dw/dz = -(du/dx + dv/dy)
        w(z) = w(bottom) - int_bottom^z div(u_h) dz'
        
        Parâmetros:
        -----------
        dz : ndarray ou float - Espessura das camadas
        """
        div_h = np.gradient(u, dx, axis=2) + np.gradient(v, dy, axis=1)
        
        # Integração de baixo para cima (assumindo w_bottom = 0)
        # Se dz for array 1D de espessuras verticais
        
        w = np.zeros_like(div_h)
        # Integração cumulativa (aproximada)
        # w_k = w_{k-1} - div_h_k * dz_k
        # Assumindo k=0 é superfície e k=N é fundo. Integração do fundo para cima.
        
        nz = u.shape[0]
        w_accum = np.zeros_like(u[0]) # w no fundo = 0
        
        # Iterar do fundo para cima
        for k in range(nz-1, -1, -1):
            dz_k = dz if isinstance(dz, float) else dz[k]
            w_accum = w_accum - div_h[k] * dz_k
            w[k] = w_accum
            
        return w


if __name__ == "__main__":
    print("-" * 50)
    print("MÓDULO EQUAÇÕES MOMENTUM - TESTE")
    
    nz, ny, nx = 5, 10, 10
    u = np.ones((nz, ny, nx)) * 0.1 # 10 cm/s
    v = np.zeros((nz, ny, nx))
    
    cor_x, cor_y = MomentumOceanico.termo_coriolis(u, v, 70.0)
    print(f"Coriolis Y (u=0.1): {np.mean(cor_y):.2e} m/s²")
    
    w = TransporteMassa3D.continuidade_w(u, v, 1000.0, 1000.0, 10.0)
    print(f"Velocidade vertical w (div=0 esperada): {np.max(np.abs(w)):.2e} m/s")
    
    # Teste com divergência
    u_div = np.zeros_like(u)
    # Fluxo divergente do centro
    u_div[:, :, 5:] = 0.1
    u_div[:, :, :5] = -0.1
    w_div = TransporteMassa3D.continuidade_w(u_div, v, 1000.0, 1000.0, 10.0)
    print(f"Max w com divergência: {np.max(np.abs(w_div)):.2e} m/s")

    print("-" * 50)
