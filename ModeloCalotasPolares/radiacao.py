#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
MÓDULO DE FÍSICA DE RADIAÇÃO E ALBEDO
================================================================================
Autor: Luiz Tiago Wilcke
Descrição: Implementa cálculos de transferência radiativa, incluindo radiação
           de onda curta (solar) com geometria orbital, radiação de onda longa,
           e física básica de albedo.
================================================================================
"""

import numpy as np
from typing import Tuple, Optional
from constantes_fisicas import ConstantesUniversais, PropriedadesAtmosfera

class RadiacaoSolar:
    """Calcula a insolação e geometria solar."""
    
    @staticmethod
    def declinacao_solar(dia_do_ano: int) -> float:
        """
        Calcula a declinação solar (delta) em radianos.
        Aprox. de Cooper (1969).
        """
        delta = 23.45 * np.sin(np.radians(360.0 * (dia_do_ano + 284.0) / 365.0))
        return np.radians(delta)
    
    @staticmethod
    def angulo_horario_por_do_sol(latitude_rad: float, declinacao_rad: float) -> float:
        """Calcula o ângulo horário do pôr do sol (omega_s)."""
        # cos(omega_s) = -tan(phi) * tan(delta)
        argumento = -np.tan(latitude_rad) * np.tan(declinacao_rad)
        
        # Sol da meia-noite ou noite polar
        if argumento >= 1.0: return 0.0 # Noite polar
        if argumento <= -1.0: return np.pi # Sol da meia-noite
        
        return np.arccos(argumento)
    
    @staticmethod
    def insolacao_diaria_topo_atmosfera(latitude_graus: float, dia_do_ano: int) -> float:
        """
        Calcula a radiação solar média diária no topo da atmosfera (H0) [W/m²].
        """
        phi = np.radians(latitude_graus)
        delta = RadiacaoSolar.declinacao_solar(dia_do_ano)
        ws = RadiacaoSolar.angulo_horario_por_do_sol(phi, delta)
        
        S0 = ConstantesUniversais.CONSTANTE_SOLAR
        # Fator de excentricidade (dr)
        dr = 1 + 0.033 * np.cos(np.radians(360.0 * dia_do_ano / 365.0))
        
        # Integral da irradiância
        H0 = (S0 * dr / np.pi) * (ws * np.sin(phi) * np.sin(delta) + 
                                  np.cos(phi) * np.cos(delta) * np.sin(ws))
        
        return max(0.0, H0)
    
    @staticmethod
    def transmissividade_atmosferica(nuvens_fracao: float) -> float:
        """
        Estima a transmissividade global da atmosfera (tau).
        Modelo simples linear com cobertura de nuvens.
        """
        tau_limpo = 0.7
        tau_nuvens = 0.3
        
        tau = tau_limpo * (1 - nuvens_fracao) + tau_nuvens * nuvens_fracao
        return tau

class RadiacaoOndaLonga:
    """Calcula fluxos de onda longa (térmicos)."""
    
    @staticmethod
    def lei_stefan_boltzmann(temperatura_kelvin: float, emissividade: float = 1.0) -> float:
        """E = epsilon * sigma * T^4"""
        sigma = ConstantesUniversais.STEFAN_BOLTZMANN
        return emissividade * sigma * temperatura_kelvin**4
    
    @staticmethod
    def fluxo_liquido_onda_longa(T_superficie: float, 
                                 T_ar: float, 
                                 emissividade_sup: float,
                                 nuvens_fracao: float) -> float:
        """
        Calcula o fluxo líquido de onda longa (LW_net = LW_out - LW_in).
        LW_in (atmosfera) parametrizado por Brunt/Swinbank + efeito nuvens.
        
        Retorna:
        --------
        LW_net : float (positivo saindo da superfície)
        """
        sigma = ConstantesUniversais.STEFAN_BOLTZMANN
        
        # Radiação emitida pela superfície
        LW_out = emissividade_sup * sigma * T_superficie**4
        
        # Emissividade efetiva da atmosfera (céu claro) - Fórmula de Idso/Jackson
        # e_clr = 1 - 0.261 * exp(-7.77e-4 * (T_ar - 273.15)^2) 
        # Simplificação comum:
        e_clr = 0.92e-5 * T_ar**2 # Swinbank (1963)
        if e_clr > 1.0: e_clr = 1.0
        
        # Efeito de nuvens
        # e_sky = e_clr * (1 + C * N^2)
        C_nuvens = 0.2
        e_sky = e_clr * (1 + C_nuvens * nuvens_fracao**2)
        
        LW_in = e_sky * sigma * T_ar**4
        
        return LW_out - LW_in


if __name__ == "__main__":
    print("-" * 50)
    print("MÓDULO RADIAÇÃO - TESTE")
    
    # Teste de insolação no solstício de verão (dia 172) a 70°N
    Q_toa = RadiacaoSolar.insolacao_diaria_topo_atmosfera(70.0, 172)
    print(f"Insolação TOA (70°N, Solstício Verão): {Q_toa:.2f} W/m²")
    
    # Teste de insolação no solstício de inverno (dia 355) a 70°N
    Q_toa_inv = RadiacaoSolar.insolacao_diaria_topo_atmosfera(70.0, 355)
    print(f"Insolação TOA (70°N, Solstício Inverno): {Q_toa_inv:.2f} W/m²")
    
    # Teste de onda longa
    lw_net = RadiacaoOndaLonga.fluxo_liquido_onda_longa(273.15, 263.15, 0.97, 0.5)
    print(f"Fluxo Onda Longa Líquido (Ts=0°C, Ta=-10°C): {lw_net:.2f} W/m² (perda)")
    
    print("-" * 50)
