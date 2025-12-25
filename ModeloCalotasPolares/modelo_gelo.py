#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
MÓDULO DE MODELAGEM DE GELO MARINHO (SEA ICE)
================================================================================
Autor: Luiz Tiago Wilcke
Descrição: Implementa a dinâmica e termodinâmica do gelo marinho.
           Dinâmica: Reologia Viscoso-Plástica (VP) de Hibler (1979).
           Termodinâmica: Crescimento vertical por eq. de Stefan e balanço.
================================================================================
"""

import numpy as np
from typing import Tuple
from constantes_fisicas import PropriedadesGelo, ParametrosNumericos, ParametrosAtlanticoNorte
from termodinamica import TermodinamicaGelo
from mecanica_fluidos import DinamicaFluidos

class ReologiaHibler:
    """
    Implementação da Reologia Viscoso-Plástica (VP) padrão para gelo marinho.
    Relaciona tensão interna (sigma) com taxas de deformação (epsilon_dot).
    """
    
    @staticmethod
    def calcular_deformacao(u: np.ndarray, 
                             v: np.ndarray, 
                             dx: float, 
                             dy: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Calcula o tensor de taxa de deformação.
        e_11 = du/dx
        e_22 = dv/dy
        e_12 = 0.5 * (du/dy + dv/dx)
        """
        e11 = np.gradient(u, dx, axis=1)
        e22 = np.gradient(v, dy, axis=0)
        
        du_dy = np.gradient(u, dy, axis=0)
        dv_dx = np.gradient(v, dx, axis=1)
        e12 = 0.5 * (du_dy + dv_dx)
        
        return e11, e22, e12

    @staticmethod
    def pressoes_viscosidades(e11: np.ndarray, 
                              e22: np.ndarray, 
                              e12: np.ndarray,
                              H_gelo: np.ndarray,
                              A_gelo: np.ndarray,
                              P_star: float = 2.75e4,
                              C: float = 20.0,
                              e_min: float = 2e-9) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Calcula as viscosidades não-lineares zeta (bulk) e eta (shear), e Pressão P.
        
        Delta^2 = (e11^2 + e22^2) * (1 + 1/e^2) + 4/e^2 * e12^2 * ???
        Forma padrão Hibler:
        Delta = sqrt((e11^2 + e22^2)(1+1/e^2) + 4/e^2 * e12^2 + 2(1-1/e^2)e11e22) -> Elliptic yield curve
        
        P = P* * H * exp(-C(1-A))
        zeta = P / (2*Delta)
        eta = zeta / e^2
        """
        e_eccentricity = 2.0 # Excentricidade da elipse de fluência
        
        # Invariante da taxa de deformação (Delta)
        # Delta^2 = (e11+e22)^2 + (e11-e22)^2/e^2 + 4e12^2/e^2
        term1 = (e11 + e22)**2
        term2 = ((e11 - e22)**2 + 4 * e12**2) / (e_eccentricity**2)
        Delta = np.sqrt(term1 + term2)
        
        # Limiter para evitar divisão por zero (plastic to viscous transition)
        Delta = np.maximum(Delta, e_min)
        
        # Pressão de resistência do gelo
        # P depende da espessura H e concentração A
        P = P_star * H_gelo * np.exp(-C * (1.0 - A_gelo))
        # Remover pressão onde não tem gelo
        P[A_gelo < 0.15] = 0.0
        
        # Viscosidades
        # zeta_max = P / (2 * e_min)
        zeta = P / (2.0 * Delta)
        # Limitar viscosidade máxima (regime linear viscoso para deformação muito pequena)
        zeta_max = 2.5e12 # Pa s ? Ajustável.
        zeta = np.minimum(zeta, zeta_max)
        
        eta = zeta / (e_eccentricity**2)
        
        return P, zeta, eta

    @staticmethod
    def forca_interna(u: np.ndarray, v: np.ndarray, 
                      H: np.ndarray, A: np.ndarray, 
                      dx: float, dy: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calcula divergência do tensor de tensão: div(sigma).
        F = div(sigma)
        sigma_ij = 2*eta*e_ij + (zeta - eta)(e_kk)delta_ij - P/2 delta_ij
        """
        e11, e22, e12 = ReologiaHibler.calcular_deformacao(u, v, dx, dy)
        P, zeta, eta = ReologiaHibler.pressoes_viscosidades(e11, e22, e12, H, A)
        
        ekk = e11 + e22
        
        # Tenseores de tensão
        s11 = 2*eta*e11 + (zeta - eta)*ekk - P/2.0
        s22 = 2*eta*e22 + (zeta - eta)*ekk - P/2.0
        s12 = 2*eta*e12
        
        # Divergência
        ds11_dx = np.gradient(s11, dx, axis=1)
        ds12_dy = np.gradient(s12, dy, axis=0)
        Fx = ds11_dx + ds12_dy
        
        ds12_dx = np.gradient(s12, dx, axis=1)
        ds22_dy = np.gradient(s22, dy, axis=0)
        Fy = ds12_dx + ds22_dy
        
        return Fx, Fy


class ModeloGelo:
    """Modelo acoplado dinâmico-termodinâmico."""
    
    def __init__(self, nx: int, ny: int):
        self.H_gelo = np.zeros((ny, nx)) # Espessura efetiva (Volume/Área)
        self.A_gelo = np.zeros((ny, nx)) # Concentração (0-1)
        self.u_gelo = np.zeros((ny, nx))
        self.v_gelo = np.zeros((ny, nx))
        
    def passo_dinamica(self, 
                       tau_ar_x: np.ndarray, tau_ar_y: np.ndarray,
                       tau_agua_x: np.ndarray, tau_agua_y: np.ndarray,
                       incl_superficie_x: np.ndarray, incl_superficie_y: np.ndarray,
                       dt: float, dx: float):
        """
        Resolve equação de momentum do gelo.
        m du/dt = tau_ar + tau_agua + F_coriolis + F_tilt + F_int
        m = rho_ice * H_ice
        """
        rho_i = PropriedadesGelo.DENSIDADE
        m = rho_i * self.H_gelo
        m[m < 1.0] = 1.0 # Massa mínima numérica
        
        # Coriolis
        f_cor = 1.4e-4 # Valor médio aproximado
        F_cor_x = m * f_cor * self.v_gelo
        F_cor_y = -m * f_cor * self.u_gelo
        
        # Sea surface tilt Force = -m * g * grad(eta)
        g = ConstantesUniversais.GRAVIDADE
        F_tilt_x = -m * g * incl_superficie_x
        F_tilt_y = -m * g * incl_superficie_y
        
        # Força Interna (Rheology)
        F_int_x, F_int_y = ReologiaHibler.forca_interna(self.u_gelo, self.v_gelo, 
                                                        self.H_gelo, self.A_gelo, dx, dx)
        
        # Soma de forças
        Fx_tot = tau_ar_x + tau_agua_x + F_cor_x + F_tilt_x + F_int_x
        Fy_tot = tau_ar_y + tau_agua_y + F_cor_y + F_tilt_y + F_int_y
        
        # Avanço temporal (Euler)
        self.u_gelo += dt * (Fx_tot / m)
        self.v_gelo += dt * (Fy_tot / m)
        
        # Advecção de massa e concentração
        # dH/dt + div(uH) = Thermo
        # dA/dt + div(uA) = Thermo (limited A <= 1)
        # Implementar advecção (ex: Upwind) se necessário. Aqui simplificado.

    def passo_termodinamica(self, 
                            Q_net_atmos: np.ndarray, 
                            Q_ocean: np.ndarray,
                            dt: float):
        """
        Crescimento/Derretimento vertical (Winton 0-layer ou Semtner).
        """
        L = PropriedadesGelo.CALOR_LATENTE_FUSAO
        rho = PropriedadesGelo.DENSIDADE
        
        # Balanço de energia -> Taxa de congelamento f (m/s)
        # f = (Q_net_atm - Q_ocean) / (rho * L)
        # Se f > 0: Congela (aumenta H)
        # Se f < 0: Derrete (diminui H)
        
        f_growth = (Q_net_atmos - Q_ocean) / (rho * L)
        
        dH = f_growth * dt
        self.H_gelo += dH
        
        # Remover gelo negativo
        self.H_gelo[self.H_gelo < 0] = 0
        self.u_gelo[self.H_gelo == 0] = 0
        self.v_gelo[self.H_gelo == 0] = 0


if __name__ == "__main__":
    print("-" * 50)
    print("MÓDULO MODELO DE GELO - TESTE")
    
    modelo = ModeloGelo(10, 10)
    modelo.H_gelo[:, :] = 2.0 # 2 metros
    modelo.A_gelo[:, :] = 0.9 # 90%
    
    # Campo de velocidade de deformação teste
    modelo.u_gelo[:, :] = np.linspace(0, 0.1, 10) # Gradiente em x
    
    print(f"H inicial médio: {np.mean(modelo.H_gelo):.2f} m")
    
    # Passo termodinâmico (resfriamento forte)
    Q_atm = 100.0 # W/m2 perda (frio) -> Q_net positivo para resfriar?
    # Convenção anterior: Q_net > 0 -> energia disponivel para derreter?
    # TermodinamicaGelo.condicao_stefan: dh_dt = (F_gelo - F_oceano)/rho L
    # Se F_gelo (fluxo condutivo pra cima) é grande, congela.
    # Q_net_atmos (calor liquido recebido). Se negativo (perda), congela?
    
    # Vamos assumir Q_net_atmos negativo = perda de calor = congelamento.
    modelo.passo_termodinamica(-50.0, 10.0, 3600.0)
    
    print(f"H após resfriamento: {np.mean(modelo.H_gelo):.4f} m (Esperado aumento)")
    
    print("-" * 50)
