#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
MÓDULO DE EQUAÇÕES DE SALINIDADE E TRANSPORTE DE SAL
================================================================================
Autor: Luiz Tiago Wilcke
Descrição: Implementa as equações diferenciais para conservação de salinidade,
           incluindo advecção, difusão, fluxos superficiais de água doce e
           rejeição de salmoura na formação de gelo.
================================================================================
"""

import numpy as np
from typing import Tuple, Optional
from constantes_fisicas import PropriedadesAgua, ParametrosCalotaPolar, ParametrosAtlanticoNorte
from equacoes_calor import DifusaoTermica

class TransporteSalinidade:
    """
    Equação de transporte de sal: dS/dt + u.grad(S) = div(Ks grad S) + Qs
    """
    
    @staticmethod
    def adveccao_salinidade(S: np.ndarray, 
                            u: np.ndarray, 
                            v: np.ndarray, 
                            w: np.ndarray, 
                            dx: float, 
                            dy: float, 
                            dz: float) -> np.ndarray:
        """
        Calcula o termo advectivo -(u dS/dx + v dS/dy + w dS/dz).
        Usando esquema Upwind de primeira ordem para estabilidade (monotonia).
        Ou centrado se difusão for suficiente. Usaremos centrado aqui por simplicidade
        com aviso de estabilidade numérica.
        """
        dS_dx = np.gradient(S, dx, axis=2)
        dS_dy = np.gradient(S, dy, axis=1)
        dS_dz = np.gradient(S, dz, axis=0)
        
        adv = -(u * dS_dx + v * dS_dy + w * dS_dz)
        
        return adv

    @staticmethod
    def difusao_salinidade(S: np.ndarray, 
                           k_h: float, 
                           k_v: float, 
                           dx: float, 
                           dy: float, 
                           dz: float) -> np.ndarray:
        """
        Calcula difusão de sal. Reutiliza kernel de difusão térmica.
        """
        return DifusaoTermica.termo_difusao_3d(S, k_h, k_v, dx, dy, dz)

class FluxosSalinidade:
    """Termos de fonte e sumidouro de salinidade."""
    
    @staticmethod
    def fluxo_superficial_virtual(S_surf: np.ndarray, 
                                  E_minus_P: np.ndarray, 
                                  taxa_congelamento: np.ndarray, 
                                  taxa_derretimento: np.ndarray) -> np.ndarray:
        """
        Calcula o fluxo virtual de sal devido a fluxos de água doce.
        Em modelos de superfície rígida oceânica ("Rigid Lid" ou volume constante aprox.),
        água doce é tratada como fluxo de sal negativo.
        
        Q_S = S_ref * (E - P - Runoff - Melting + Freezing) / h_mix ??
        Normalmente: Fluxo de Sal Fs = S * (E - P)
        Mas se congelamento ocorre, rejeita sal.
        
        Parâmetros:
        -----------
        E_minus_P : ndarray - (Evaporação - Precipitação) [m/s]
        taxa_congelamento : ndarray - Taxa de formação de gelo [m/s] (cria salmoura)
        taxa_derretimento : ndarray - Taxa de derretimento de gelo [m/s] (adiciona água doce)
        
        Retorna:
        --------
        Tendencia_S : ndarray - Taxa de variação de salinidade [PSU/s]
        """
        # Salinidade de referência ou local
        # Melhor usar S local para conservação
        
        S = S_surf
        beta_sal = ParametrosCalotaPolar.FRACAO_SAL_REJEITADO # 0.85
        S_gelo = S * (1 - beta_sal) # S do gelo é muito menor (~5 PSU)
        
        # Fluxo de sal ao CONGELAR: Água vira gelo (S_gelo), sobra sal.
        # Massa de sal conservada:
        # Fs_reject = d/dt(m_ice) * (S_water - S_ice)
        fluxo_rejeicao = taxa_congelamento * (S - S_gelo)
        
        # Fluxo de sal ao DERRETER: Gelo (S_gelo) vira água.
        # Dilui a água do mar (S_water).
        # Fs_melt = d/dt(m_melt) * (S_ice - S_water)
        fluxo_derretimento = taxa_derretimento * (S_gelo - S)
        
        # Fluxo Atmosférico (E-P): Água pura sai/entra.
        # Fs_atmos = (E - P) * S_water
        fluxo_atmos = E_minus_P * S
        
        fluxo_total_sal = fluxo_rejeicao + fluxo_derretimento + fluxo_atmos
        
        # Converter fluxo de massa [PSU * m/s] para tendência [PSU/s]
        # Dividir pela espessura da camada superficial (dx*dy*dz, mas aqui fluxo é por área, então /dz)
        # Assumindo cálculo fora desta função ou retornando fluxo [PSU m/s]
        
        return fluxo_total_sal

    @staticmethod
    def injecao_agua_doce_calota(S_local: np.ndarray, 
                                 fluxo_agua_doce_m3s: float, 
                                 area_celula: float,
                                 profundidade_camada: float) -> float:
        """
        Simula a injeção pontual de água doce de um glaciar.
        Diluição da salinidade.
        
        dS/dt = - Volume_flux * S / Volume_celula
        """
        vol_celula = area_celula * profundidade_camada
        tendencia = - fluxo_agua_doce_m3s * S_local / vol_celula
        return tendencia


if __name__ == "__main__":
    print("-" * 50)
    print("MÓDULO EQUAÇÕES SALINIDADE - TESTE")
    
    nz, ny, nx = 5, 10, 10
    S = np.ones((nz, ny, nx)) * 35.0
    u = np.ones_like(S) * 0.1
    
    adv = TransporteSalinidade.adveccao_salinidade(S, u, u*0, u*0, 50000.0, 50000.0, 100.0)
    print(f"Advecção S (grad=0): {np.max(np.abs(adv))}")
    
    fluxo_virt = FluxosSalinidade.fluxo_superficial_virtual(35.0, 1e-8, 1e-7, 0.0)
    print(f"Fluxo virtual de sal (Congelamento): {fluxo_virt:.2e} PSU m/s")
    # Rejeição de sal deve ser positiva (aumenta salinidade da agua -> fluxo positivo de sal entrando na agua)
    # taxa_congelamento > 0. (S - S_gelo) > 0. -> Fluxo > 0. Correto.
    
    print("-" * 50)
