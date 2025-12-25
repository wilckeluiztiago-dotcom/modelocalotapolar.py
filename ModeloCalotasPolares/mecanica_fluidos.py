#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
MÓDULO DE MECÂNICA DOS FLUIDOS E DINÂMICA OCEÂNICA
================================================================================
Autor: Luiz Tiago Wilcke
Descrição: Implementa as equações fundamentais de dinâmica de fluidos geofísicos,
           incluindo Navier-Stokes com aproximação de Boussinesq, balanço
           geostrófico, transporte de Ekman e parametrizações de turbulência.
================================================================================
"""

import numpy as np
from typing import Tuple, Dict
from constantes_fisicas import ConstantesUniversais, PropriedadesAgua, ParametrosAtlanticoNorte
from termodinamica import TermodinamicaOceano

class DinamicaFluidos:
    """
    Classe contendo as equações dinâmicas do oceano.
    """
    
    @staticmethod
    def tensao_cisalhamento_vento(u_vento: float, v_vento: float) -> Tuple[float, float]:
        """
        Calcula a tensão de cisalhamento do vento na superfície do mar (Wind Stress).
        tau = rho_air * Cd * |U| * U
        
        Parâmetros:
        -----------
        u_vento, v_vento : float - Componentes da velocidade do vento [m/s]
        
        Retorna:
        --------
        tau_x, tau_y : float - Tensão superficial [N/m²]
        """
        rho_ar = 1.225
        Cd = 1.2e-3 # Coeficiente de arrasto neutro
        
        velocidade = np.sqrt(u_vento**2 + v_vento**2)
        
        # Fórmula de Large & Pond (1981) para Cd variável
        if velocidade > 11.0:
            Cd = (0.49 + 0.065 * velocidade) * 1e-3
        
        tau_x = rho_ar * Cd * velocidade * u_vento
        tau_y = rho_ar * Cd * velocidade * v_vento
        
        return tau_x, tau_y

    @staticmethod
    def transporte_ekman(tau_x: float, tau_y: float, latitude: float) -> Tuple[float, float]:
        """
        Calcula o transporte de massa de Ekman integrado na camada limite.
        M_Ek = (-tau_y/f, tau_x/f)
        
        Retorna:
        --------
        M_x, M_y : float - Transporte de massa [kg/(m·s)]
        """
        f = ParametrosAtlanticoNorte.calcular_coriolis(latitude)
        
        # Evitar divisão por zero no equador (modelo não válido lá)
        if abs(f) < 1e-10:
            f = 1e-10 * np.sign(f) if f != 0 else 1e-10
            
        M_x = tau_y / f
        M_y = -tau_x / f
        
        return M_x, M_y

    @staticmethod
    def velocidade_ekman_superficie(tau_x: float, tau_y: float, latitude: float, 
                                     viscosidade_eddy: float = 1e-2) -> Tuple[float, float]:
        """
        Calcula a velocidade teórica de Ekman na superfície.
        V0 = tau / (rho * sqrt(2*Az*|f|)) * exp(i*pi/4) [rotacionado 45 graus]
        """
        f = ParametrosAtlanticoNorte.calcular_coriolis(latitude)
        rho = PropriedadesAgua.DENSIDADE_REFERENCIA
        Az = viscosidade_eddy
        
        profundidade_ekman = np.pi * np.sqrt(2 * Az / abs(f))
        
        # Magnitude total da velocidade superficial
        # V0_mag = tau_total / (rho * sqrt(Az * |f|)) ??
        # A solução clássica complexa: u + iv = (Tx + iTy) / (rho * sqrt(f*Az)) * exp(-i*pi/4) / sqrt(2)?
        # Mais simples: transporte é 90 deg à direita (Hemisfério N).
        # Velocidade superficial é 45 deg à direita do vento.
        
        tau_mag = np.sqrt(tau_x**2 + tau_y**2)
        if tau_mag == 0: return 0.0, 0.0
        
        # Angulo do vento
        theta_vento = np.arctan2(tau_y, tau_x)
        
        # Rotação de 45 graus (pi/4) à direita para f > 0
        rotacao = -np.pi/4 if f > 0 else np.pi/4
        
        V0_mag = tau_mag / (rho * np.sqrt(abs(f) * Az))
        
        u_s = V0_mag * np.cos(theta_vento + rotacao)
        v_s = V0_mag * np.sin(theta_vento + rotacao)
        
        return u_s, v_s
    
    @staticmethod
    def bombeamento_ekman(curl_tau: float, latitude: float) -> float:
        """
        Calcula a velocidade vertical induzida pelo bombeamento de Ekman (Ekman Pumping).
        w_Ek = curl(tau) / (rho * f)  [aproximadamente, desconsiderando beta]
        
        Parâmetros:
        -----------
        curl_tau : float - Rotacional da tensão do vento [N/m³]
        
        Retorna:
        --------
        w_Ek : float - Velocidade vertical [m/s] (+ é upwelling)
        """
        f = ParametrosAtlanticoNorte.calcular_coriolis(latitude)
        rho = PropriedadesAgua.DENSIDADE_REFERENCIA
        
        w_ek = curl_tau / (rho * f)
        
        return w_ek

class Turbulencia:
    """
    Modelos de fechamento turbulento para viscosidade e difusividade Eddy.
    """
    
    @staticmethod
    def esquema_kpp(profundidade: float, h_camada_mistura: float) -> float:
        """
        Esquema simplificado K-Profile Parameterization (KPP) para viscosidade vertical.
        K(z) = K_max * (z/h) * (1 - z/h)^2
        """
        z = -abs(profundidade) # z é negativo para baixo
        h = -abs(h_camada_mistura) # h é negativo
        
        if z < h: # Abaixo da camada de mistura
            return 1.0e-4 # Valor de fundo
            
        sigma = z / h
        K_max = 0.1 # m2/s
        
        # Polinômio de forma
        G = sigma * (1 - sigma)**2
        
        return K_max * G + 1.0e-4

    @staticmethod
    def esquema_smagorinsky(u: np.ndarray, v: np.ndarray, dx: float, dy: float) -> np.ndarray:
        """
        Calcula viscosidade horizontal usando esquema de Smagorinsky (LES).
        nu = (C_s * Delta)^2 * |S|
        |S| = sqrt(2*Sij*Sij)
        """
        # Simplificação para 2D grade
        du_dx = np.gradient(u, dx, axis=1)
        dv_dy = np.gradient(v, dy, axis=0)
        du_dy = np.gradient(u, dy, axis=0)
        dv_dx = np.gradient(v, dx, axis=1)
        
        Deformacao = np.sqrt((du_dx - dv_dy)**2 + (du_dy + dv_dx)**2)
        
        Cs = 0.15 # Constante Smagorinsky
        Delta = np.sqrt(dx * dy)
        
        nu_h = (Cs * Delta)**2 * Deformacao
        
        return nu_h

class NavierStokes:
    """
    Solvers e termos da equação de momentum.
    """
    
    @staticmethod
    def termo_advectivo(u: np.ndarray, v: np.ndarray, dx: float, dy: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calcula -(u.grad)u
        """
        du_dx = np.gradient(u, dx, axis=1)
        du_dy = np.gradient(u, dy, axis=0)
        dv_dx = np.gradient(v, dx, axis=1)
        dv_dy = np.gradient(v, dy, axis=0)
        
        adv_u = -(u * du_dx + v * du_dy)
        adv_v = -(u * dv_dx + v * dv_dy)
        
        return adv_u, adv_v

    @staticmethod
    def pressao_hidrostatica(rho_field: np.ndarray, dz: float) -> np.ndarray:
        """
        Calcula pressão hidrostática integrando densidade.
        P(z) = P_atm + int_z^0 rho*g dz'
        """
        g = ConstantesUniversais.GRAVIDADE
        # Integração cumulativa de cima para baixo
        # Assumindo rho_field indexado [z, y, x] onde 0 é superfície
        
        P = np.cumsum(rho_field * g * dz, axis=0)
        
        return P


if __name__ == "__main__":
    print("-" * 50)
    print("MÓDULO MECÂNICA DOS FLUIDOS - TESTE")
    
    tau_x, tau_y = DinamicaFluidos.tensao_cisalhamento_vento(10.0, 0.0)
    print(f"Tensão vento (10 m/s leste): {tau_x:.3f} Pa")
    
    M_x, M_y = DinamicaFluidos.transporte_ekman(tau_x, tau_y, 70.0)
    print(f"Transporte Ekman (70°N): Mx={M_x:.1f}, My={M_y:.1f} kg/m/s")
    
    u_s, v_s = DinamicaFluidos.velocidade_ekman_superficie(tau_x, tau_y, 70.0)
    print(f"Velocidade Ekman Superfície: u={u_s:.3f}, v={v_s:.3f} m/s")
    
    visc_kpp = Turbulencia.esquema_kpp(-20.0, -50.0)
    print(f"Viscosidade KPP (z=-20, h=-50): {visc_kpp:.2e} m²/s")
    
    print("-" * 50)
