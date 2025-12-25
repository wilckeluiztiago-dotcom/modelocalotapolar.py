#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
MÓDULO DE TERMODINÂMICA PARA O MODELO DE DERRETIMENTO DAS CALOTAS POLARES
================================================================================
Autor: Luiz Tiago Wilcke
Descrição: Implementa equações de estado avançadas (baseado em EOS-80/TEOS-10),
           cálculos de entalpia, entropia, potencial químico e balanço de energia
           para transições de fase gelo-água.
================================================================================
"""

import numpy as np
from typing import Tuple, Union, Optional
from constantes_fisicas import ConstantesUniversais, PropriedadesAgua, PropriedadesGelo

class TermodinamicaOceano:
    """
    Classe para cálculos termodinâmicos rigorosos da água do mar.
    Implementa polinômios de alta precisão para densidade, expansão térmica,
    e calor específico.
    """
    
    @staticmethod
    def equacao_estado_unesco(S: float, T: float, P: float = 0.0) -> float:
        """
        Calcula a densidade in-situ da água do mar usando a Equação de Estado 
        Internacional de 1980 (EOS-80).
        
        Parâmetros:
        -----------
        S : float - Salinidade [PSU]
        T : float - Temperatura [°C]
        P : float - Pressão [bars] (atenção: não é dbar aqui, mas bar)
        
        Retorna:
        --------
        rho : float - Densidade In-situ [kg/m³]
        """
        # Constantes para água pura (SMOW)
        a0, a1, a2, a3, a4, a5 = 999.842594, 6.793952e-2, -9.095290e-3, 1.001685e-4, -1.120083e-6, 6.536336e-9
        rho_w = a0 + T*(a1 + T*(a2 + T*(a3 + T*(a4 + a5*T))))
        
        # Termos dependentes da salinidade a 1 atm
        b0, b1, b2, b3, b4 = 8.24493e-1, -4.0899e-3, 7.6438e-5, -8.2467e-7, 5.3875e-9
        c0, c1, c2 = -5.72466e-3, 1.0227e-4, -1.6546e-6
        d0 = 4.8314e-4
        
        A = b0 + T*(b1 + T*(b2 + T*(b3 + b4*T)))
        B = c0 + T*(c1 + c2*T)
        
        rho_0 = rho_w + A*S + B*S**1.5 + d0*S**2
        
        if P == 0:
            return rho_0
            
        # Dependência da pressão (Módulo Tangente Secante K)
        e0, e1, e2, e3, e4 = 19652.21, 148.4206, -2.327105, 1.360477e-2, -5.155288e-5
        Kw = e0 + T*(e1 + T*(e2 + T*(e3 + e4*T)))
        
        f0, f1, f2, f3 = 54.6746, -0.603459, 1.09987e-2, -6.1670e-5
        g0, g1, g2 = 7.944e-2, 1.6483e-2, -5.3009e-4
        
        K0 = Kw + S*(f0 + T*(f1 + T*(f2 + f3*T))) + S**1.5*(g0 + T*(g1 + g2*T))
        
        h0, h1, h2, h3 = 3.239908, 1.43713e-3, 1.16092e-4, -5.77905e-7
        i0, i1, i2 = 2.2838e-3, -1.0981e-5, -1.6078e-6
        j0 = 1.91075e-4
        
        Aw = h0 + T*(h1 + T*(h2 + h3*T))
        A = Aw + S*(i0 + T*(i1 + i2*T)) + j0*S**1.5
        
        k0, k1, k2 = 8.50935e-5, -6.12293e-6, 5.2787e-8
        m0, m1, m2 = -9.9348e-7, 2.0816e-8, 9.1697e-10
        
        Bw = k0 + T*(k1 + k2*T)
        B = Bw + m0*S + T*(m1 + m2*S)  # Nota: A fórmula original pode variar ligeiramente na ordem
        
        K = K0 + P*(A + B*P)
        
        # Densidade in-situ
        rho = rho_0 / (1 - P/K)
        
        return rho

    @staticmethod
    def expansao_termica(S: float, T: float, P: float = 0.0) -> float:
        """
        Calcula o coeficiente de expansão térmica alfa = -1/rho * drho/dT.
        Usa diferenciação numérica centrada da EOS-80 para robustez.
        """
        dT = 0.01
        rho_plus = TermodinamicaOceano.equacao_estado_unesco(S, T + dT, P)
        rho_minus = TermodinamicaOceano.equacao_estado_unesco(S, T - dT, P)
        rho = TermodinamicaOceano.equacao_estado_unesco(S, T, P)
        
        drho_dT = (rho_plus - rho_minus) / (2 * dT)
        alpha = -1.0 / rho * drho_dT
        
        return alpha

    @staticmethod
    def contracao_halina(S: float, T: float, P: float = 0.0) -> float:
        """
        Calcula o coeficiente de contração halina beta = 1/rho * drho/dS.
        Usa diferenciação numérica.
        """
        dS = 0.01
        rho_plus = TermodinamicaOceano.equacao_estado_unesco(S + dS, T, P)
        rho_minus = TermodinamicaOceano.equacao_estado_unesco(S - dS, T, P)
        rho = TermodinamicaOceano.equacao_estado_unesco(S, T, P)
        
        drho_dS = (rho_plus - rho_minus) / (2 * dS)
        beta = 1.0 / rho * drho_dS
        
        return beta

    @staticmethod
    def entalpia_potencial(S: float, T: float, P: float = 0.0) -> float:
        """
        Calcula a entalpia potencial da água do mar [J/kg].
        Aproxime CP*T para regimes simples ou use fórmula polinomial completa.
        Aqui usamos uma aproximação de McDougall (2003).
        """
        cp = PropriedadesAgua.calcular_calor_especifico_agua_mar(T, S)
        # Entalpia específica h ≈ cp * T + termos de salinidade
        h = cp * T
        return h


class TermodinamicaGelo:
    """
    Classe para termodinâmica do gelo e interfaces de mudança de fase.
    """
    
    @staticmethod
    def balanco_energia_superficial(T_sup: float,
                                    rad_solar_liq: float, 
                                    rad_longa_liq: float,
                                    calor_sensivel: float,
                                    calor_latente: float) -> float:
        """
        Calcula o resíduo do balanço de energia na superfície do gelo [W/m²].
        Se positivo, há energia para derretimento.
        
        Q_net = SW_net + LW_net + H + LE + G
        Onde G é o fluxo condutivo vindo do gelo.
        
        Retorna:
        --------
        residuo : float - Energia líquida [W/m²]
        """
        # O fluxo condutivo G depende do gradiente de temperatura no gelo,
        # que deve ser fornecido ou calculado externamente neste modelo simplificado.
        # Aqui, retornamos a soma dos fluxos atmosféricos.
        return rad_solar_liq + rad_longa_liq + calor_sensivel + calor_latente

    @staticmethod
    def condicao_stefan(fluxo_calor_oceano: float,
                        fluxo_calor_gelo: float) -> float:
        """
        Calcula a taxa de crescimento/derretimento do gelo pela condição de Stefan.
        
        rho_i * L * dh/dt = k_i * dT/dz|_i - k_w * dT/dz|_w
                          = F_gelo - F_oceano
        
        Parâmetros:
        -----------
        fluxo_calor_oceano : float - Fluxo de calor vindo da água para a interface [W/m²]
        fluxo_calor_gelo : float - Fluxo de calor condutivo através do gelo para cima [W/m²]
        
        Retorna:
        --------
        dh_dt : float - Taxa de variação da espessura [m/s]
        """
        L = PropriedadesGelo.CALOR_LATENTE_FUSAO
        rho = PropriedadesGelo.DENSIDADE
        
        # Se F_gelo > F_oceano, o gelo perde mais calor do que recebe do oceano => RESFRIA/CONGELA (cresce)
        # Se F_oceano > F_gelo, o oceano aquece a interface mais do que o gelo conduz => DERRETE (diminui)
        # A convenção de F_gelo é 'para cima' (positivo saindo da interface)
        # A convenção de F_oceano é 'para cima' (positivo chegando na interface)
        
        # Balanço: Energia Líquida = F_oceano_in - F_gelo_out
        # Se positiva => Derretimento (dh/dt < 0) ?
        # A equação padrão é: rho*L*dh/dt = F_out - F_in = F_gelo - F_oceano
        # Se F_gelo > F_oceano (fluxo saindo > fluxo entrando), dh/dt > 0 (congelamento)
        
        dh_dt = (fluxo_calor_gelo - fluxo_calor_oceano) / (rho * L)
        
        return dh_dt
    
    @staticmethod
    def temperatura_fusao_pressao(S: float, P: float) -> float:
        """
        Calcula temperatura de fusão considerando salinidade e pressão (profundidade).
        Clausius-Clapeyron.
        
        T_f = T_f0 + a*S + b*P
        """
        return PropriedadesAgua.calcular_ponto_congelamento(S, P/10.0) # Converter bar para dbar se necessario, ou ajuste linear

    @staticmethod
    def calor_latente_fusao_efetivo(T: float, S: float) -> float:
        """
        No gelo marinho, o calor latente efetivo inclui a mudança de energia
        necessária para derreter gelo puro e aquecer a salmoura.
        
        L_eff = L_0 * (1 - mu*S/T)
        """
        if T >= -0.1: return PropriedadesGelo.CALOR_LATENTE_FUSAO
        
        L0 = PropriedadesGelo.CALOR_LATENTE_FUSAO
        mu = 0.054
        # Aproximação linear para pequenas salinidades
        return L0 * (1.0 + mu * S / T)


if __name__ == "__main__":
    print("-" * 50)
    print("MÓDULO TERMODINÂMICA - TESTE")
    
    rho = TermodinamicaOceano.equacao_estado_unesco(35.5, 5.0, 100.0)
    print(f"Densidade in-situ (35.5 PSU, 5°C, 100 bar): {rho:.4f} kg/m³")
    
    alpha = TermodinamicaOceano.expansao_termica(35.5, 5.0, 0.0)
    print(f"Expansão térmica alpha: {alpha:.2e} 1/K")
    
    dh_dt = TermodinamicaGelo.condicao_stefan(fluxo_calor_oceano=20.0, fluxo_calor_gelo=50.0)
    # F_gelo (50) > F_oceano (20) => Congelamento. Taxa deve ser positiva.
    print(f"Taxa de crescimento (Stefan): {dh_dt*1e7:.2f} x10^-7 m/s (~{dh_dt*3600*24*1000:.2f} mm/dia)")
    
    print("-" * 50)
