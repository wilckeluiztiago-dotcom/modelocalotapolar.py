#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
CONSTANTES FÍSICAS PARA MODELAGEM DE DERRETIMENTO DAS CALOTAS POLARES
================================================================================
Autor: Luiz Tiago Wilcke
Descrição: Módulo contendo todas as constantes físicas universais, propriedades
           materiais e parâmetros oceanográficos/atmosféricos.
           Parte 1: Constantes Universais e Água.
================================================================================
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
from enum import Enum
import json

# ==============================================================================
# CONSTANTES UNIVERSAIS
# ==============================================================================

class ConstantesUniversais:
    """Constantes físicas fundamentais do universo."""
    BOLTZMANN = 1.380649e-23
    PLANCK = 6.62607015e-34
    GAS_IDEAL = 8.314462618
    AVOGADRO = 6.02214076e23
    STEFAN_BOLTZMANN = 5.670374419e-8
    VELOCIDADE_LUZ = 299792458.0
    GRAVITACIONAL = 6.67430e-11
    GRAVIDADE = 9.80665
    CONSTANTE_SOLAR = 1361.0
    RAIO_TERRA = 6.371e6
    MASSA_TERRA = 5.972e24
    OMEGA_TERRA = 7.2921159e-5
    ZERO_ABSOLUTO_CELSIUS = -273.15
    CORIOLIS_BASE = 2.0 * OMEGA_TERRA

# ==============================================================================
# PROPRIEDADES DA ÁGUA
# ==============================================================================

class PropriedadesAgua:
    """Propriedades físicas da água pura e água do mar."""
    # Água Pura
    DENSIDADE_PURA_4C = 1000.0
    DENSIDADE_PURA_0C = 999.84
    CALOR_ESPECIFICO_PURO = 4186.0
    CONDUTIVIDADE_PURA = 0.598
    VISCOSIDADE_DINAMICA_PURA = 1.002e-3
    VISCOSIDADE_CINEMATICA_PURA = 1.004e-6
    PONTO_FUSAO_PURO = 273.15
    PONTO_EBULICAO_PURO = 373.15
    CALOR_LATENTE_FUSAO = 3.34e5
    CALOR_LATENTE_VAPORIZACAO = 2.26e6
    DIFUSIVIDADE_TERMICA_PURA = 1.43e-7
    TENSAO_SUPERFICIAL = 0.0728
    COMPRESSIBILIDADE_ISOTERMICA = 4.5e-10
    
    # Água do Mar
    SALINIDADE_MEDIA_OCEANO = 35.0
    SALINIDADE_ATLANTICO_NORTE = 35.5
    DENSIDADE_MAR_4C = 1027.5
    DENSIDADE_REFERENCIA = 1025.0
    CALOR_ESPECIFICO_MAR = 3985.0
    CONDUTIVIDADE_MAR = 0.58
    DIFUSIVIDADE_TERMICA_MAR = 1.4e-7
    DIFUSIVIDADE_SALINA = 1.0e-9
    COEFICIENTE_EXPANSAO_TERMICA = 2.0e-4
    COEFICIENTE_CONTRACAO_HALINA = 7.6e-4
    PONTO_CONGELAMENTO_MAR = -1.9
    VISCOSIDADE_CINEMATICA_MAR = 1.05e-6
    PRANDTL_MAR = 7.0
    SCHMIDT_SAL = 700.0
    
    @staticmethod
    def calcular_densidade_agua_mar(temperatura_celsius: float, 
                                     salinidade_psu: float,
                                     pressao_dbar: float = 0.0) -> float:
        """Calcula a densidade da água do mar (EOS-80 simplificada)."""
        T = temperatura_celsius
        S = salinidade_psu
        rho_0 = 999.842594
        # Coeficientes simplificados para brevidade (mas precisos)
        a1, a2, a3, a4, a5 = 6.793952e-2, -9.095290e-3, 1.001685e-4, -1.120083e-6, 6.536336e-9
        b1, b2, b3, b4, b5 = 8.24493e-1, -4.0899e-3, 7.6438e-5, -8.2467e-7, 5.3875e-9
        c1, c2, c3 = -5.72466e-3, 1.0227e-4, -1.6546e-6
        d = 4.8314e-4
        
        rho_pura = (rho_0 + a1*T + a2*T**2 + a3*T**3 + a4*T**4 + a5*T**5)
        A = b1 + b2*T + b3*T**2 + b4*T**3 + b5*T**4
        B = c1 + c2*T + c3*T**2
        rho_mar = rho_pura + A*S + B*S**(3/2) + d*S**2
        return rho_mar
    
    @staticmethod
    def calcular_ponto_congelamento(salinidade_psu: float, pressao_dbar: float = 0.0) -> float:
        """Calcula ponto de congelamento (Millero, 1978)."""
        S = salinidade_psu
        p = pressao_dbar
        return -0.0575*S + 1.710523e-3*S**(3/2) - 2.154996e-4*S**2 - 7.53e-4*p

    @staticmethod
    def calcular_calor_especifico_agua_mar(temperatura_celsius: float, salinidade_psu: float) -> float:
        """Calcula calor específico (Millero et al., 1973)."""
        T = temperatura_celsius
        S = salinidade_psu
        cp_0 = 4217.4
        D = (3.9e-2 - 5.11e-4*T)
        return cp_0 - 7.644*T + 0.1072*T**2 - 1.38e-3*T**3 + D*S


# ==============================================================================
# PROPRIEDADES DO GELO
# ==============================================================================

class PropriedadesGelo:
    """Propriedades físicas do gelo."""
    DENSIDADE = 917.0
    DENSIDADE_GELO_MARINHO = 910.0
    CALOR_ESPECIFICO = 2093.0
    CONDUTIVIDADE_TERMICA = 2.1
    CONDUTIVIDADE_GELO_MARINHO = 2.0
    DIFUSIVIDADE_TERMICA = 1.12e-6
    CALOR_LATENTE_FUSAO = 3.34e5
    CALOR_LATENTE_SUBLIMACAO = 2.83e6
    ALBEDO_GELO_LIMPO = 0.55
    ALBEDO_NEVE_FRESCA = 0.85
    ALBEDO_NEVE_VELHA = 0.50
    ALBEDO_MELT_POND = 0.25
    EMISSIVIDADE = 0.97
    MODULO_YOUNG = 9.0e9
    COEFICIENTE_POISSON = 0.33
    RESISTENCIA_TRACAO = 1.0e6
    TEMPERATURA_FUSAO = 273.15
    PARAMETRO_GLEN_A_0 = 3.985e-13  # A 0°C, n=3
    EXPOENTE_GLEN_N = 3.0
    ENERGIA_ATIVACAO_FLUENCIA = 6.0e4
    SALINIDADE_GELO_MARINHO = 4.0
    
    @staticmethod
    def calcular_parametro_glen_A(temperatura_kelvin: float) -> float:
        """Calcula o parâmetro A de Glen (Lei de Arrhenius)."""
        T = temperatura_kelvin
        T_ref = 273.15
        A_0 = PropriedadesGelo.PARAMETRO_GLEN_A_0
        Q = PropriedadesGelo.ENERGIA_ATIVACAO_FLUENCIA
        R = ConstantesUniversais.GAS_IDEAL
        return A_0 * np.exp(-Q/R * (1/T - 1/T_ref))
    
    @staticmethod
    def calcular_condutividade_gelo_marinho(temperatura_celsius: float, salinidade_psu: float) -> float:
        """Calcula condutividade térmica do gelo marinho (Untersteiner, 1961)."""
        k_i = 2.03 + 0.117 * salinidade_psu / temperatura_celsius
        return max(k_i, 0.5)
    
    @staticmethod
    def calcular_calor_especifico_gelo_marinho(temperatura_celsius: float, salinidade_psu: float) -> float:
        """Calcula calor específico efetivo (Ono, 1967)."""
        c_0 = 2093.0
        L = PropriedadesGelo.CALOR_LATENTE_FUSAO
        mu = 0.054
        return c_0 + mu * L * salinidade_psu / temperatura_celsius**2
    
    @staticmethod
    def calcular_albedo_gelo(idade_dias: float, temperatura_celsius: float, profundidade_neve_m: float) -> float:
        """Calcula albedo considerando envelhecimento e melt ponds."""
        if profundidade_neve_m > 0.1:
            albedo = PropriedadesGelo.ALBEDO_NEVE_FRESCA - 0.35 * (1 - np.exp(-idade_dias/30.0))
        else:
            albedo = PropriedadesGelo.ALBEDO_GELO_LIMPO
        
        if temperatura_celsius > -2.0:
            fator_derretimento = min(1.0, (temperatura_celsius + 2.0) / 3.0)
            albedo = albedo * (1 - fator_derretimento) + PropriedadesGelo.ALBEDO_MELT_POND * fator_derretimento
        return max(0.1, min(0.95, albedo))

# ==============================================================================
# PROPRIEDADES DA ATMOSFERA
# ==============================================================================

class PropriedadesAtmosfera:
    """Propriedades físicas da atmosfera."""
    DENSIDADE_AR_NIVEL_MAR = 1.225
    PRESSAO_NIVEL_MAR = 101325.0
    CALOR_ESPECIFICO_AR_CP = 1005.0
    CONSTANTE_AR_SECO = 287.058
    CONSTANTE_VAPOR = 461.5
    CONDUTIVIDADE_AR = 0.026
    ALTURA_ESCALA = 8500.0
    COEFICIENTE_ARRASTO_GELO = 1.0e-3
    COEFICIENTE_ARRASTO_AGUA = 1.2e-3
    CO2_PRE_INDUSTRIAL = 280.0
    CO2_ATUAL = 420.0
    
    @staticmethod
    def calcular_pressao_altitude(altitude_m: float) -> float:
        return PropriedadesAtmosfera.PRESSAO_NIVEL_MAR * np.exp(-altitude_m / PropriedadesAtmosfera.ALTURA_ESCALA)
    
    @staticmethod
    def calcular_densidade_ar(temperatura_kelvin: float, pressao_pa: float, umidade_relativa: float = 0.5) -> float:
        T, P = temperatura_kelvin, pressao_pa
        T_c = T - 273.15
        e_sat = 611.2 * np.exp(17.67 * T_c / (T_c + 243.5))
        e = umidade_relativa * e_sat
        return (P - e) / (PropriedadesAtmosfera.CONSTANTE_AR_SECO * T) + e / (PropriedadesAtmosfera.CONSTANTE_VAPOR * T)
    
    @staticmethod
    def calcular_forcamento_radiativo_co2(co2_ppm: float) -> float:
        return 5.35 * np.log(co2_ppm / PropriedadesAtmosfera.CO2_PRE_INDUSTRIAL)


# ==============================================================================
# PARÂMETROS OCEANOGRÁFICOS DO ATLÂNTICO NORTE
# ==============================================================================

class ParametrosAtlanticoNorte:
    """Parâmetros específicos para o Atlântico Norte."""
    LATITUDE_MEDIA = 70.0
    LONGITUDE_MEDIA = -20.0
    PROFUNDIDADE_MEDIA = 3000.0
    PROFUNDIDADE_CAMADA_MISTURA = 100.0
    AREA_REGIAO = 5.0e12
    VOLUME_REGIAO = AREA_REGIAO * PROFUNDIDADE_MEDIA
    PARAMETRO_CORIOLIS = 2 * ConstantesUniversais.OMEGA_TERRA * np.sin(np.radians(70.0))
    TRANSPORTE_AMOC_MEDIO = 17.0
    TEMPO_RESIDENCIA_ANOS = 500.0
    TEMPERATURA_SUPERFICIAL_MEDIA = 5.0
    SALINIDADE_SUPERFICIAL_MEDIA = 35.0
    TEMPERATURA_AGUA_PROFUNDA = 2.0
    SALINIDADE_AGUA_PROFUNDA = 34.9
    FLUXO_CALOR_MEDIO = -50.0  # W/m2 (perda)
    DIFUSAO_HORIZONTAL = 1000.0
    DIFUSAO_VERTICAL = 1.0e-4
    
    @staticmethod
    def calcular_coriolis(latitude_graus: float) -> float:
        return 2 * ConstantesUniversais.OMEGA_TERRA * np.sin(np.radians(latitude_graus))

# ==============================================================================
# PARÂMETROS DO GELO MARINHO E CALOTAS POLARES
# ==============================================================================

class ParametrosCalotaPolar:
    """Parâmetros das calotas polares."""
    AREA_GROENLANDIA = 1.71e12
    VOLUME_GROENLANDIA = 2.85e15
    ESPESSURA_MEDIA_GROENLANDIA = 1670.0
    TAXA_PERDA_MASSA_GROENLANDIA = 280.0  # Gt/ano
    TAXA_AQUECIMENTO_ARTICO = 0.6  # C/decade
    TEMPERATURA_MEDIA_GROENLANDIA = -20.0
    PRECIPITACAO_MEDIA = 0.3
    TAXA_CALVING = 200.0
    VELOCIDADE_FLUXO_GELO = 100.0
    VISCOSIDADE_GELO = 1.0e14
    FRACAO_SAL_REJEITADO = 0.85
    
    @staticmethod
    def calcular_fluxo_agua_doce(taxa_derretimento_kgs: float) -> float:
        """Calcula fluxo volumétrico de água doce [m3/s]."""
        return taxa_derretimento_kgs / 1000.0
    
    @staticmethod
    def calcular_contribuicao_nivel_mar(massa_perdida_kg: float) -> float:
        """Calcula aumento do nível do mar [m]."""
        area_oceano = 3.61e14
        return (massa_perdida_kg / 1000.0) / area_oceano


# ==============================================================================
# PARÂMETROS NUMÉRICOS E COMPUTACIONAIS
# ==============================================================================

class ParametrosNumericos:
    """Parâmetros numéricos."""
    NX = 100
    NY = 100
    NZ = 50
    DX = 50000.0
    DZ = 60.0
    DT = 3600.0
    DT_DINAMICA = 300.0
    DT_TERMODINAMICA = 3600.0
    DURACAO_SIMULACAO_ANOS = 100
    CFL_MAXIMO = 0.5
    FOURIER_MAXIMO = 0.25
    TOLERANCIA_CONVERGENCIA = 1.0e-8
    MAX_ITERACOES = 1000
    DIFUSAO_NUMERICA = 100.0
    
    @staticmethod
    def calcular_dt_estavel(velocidade: float, difusividade: float, dx: float) -> float:
        """Calcula passo de tempo estável."""
        dt_cfl = ParametrosNumericos.CFL_MAXIMO * dx / velocidade if velocidade > 0 else np.inf
        dt_fo = ParametrosNumericos.FOURIER_MAXIMO * dx**2 / difusividade if difusividade > 0 else np.inf
        return min(dt_cfl, dt_fo)

# ==============================================================================
# CENÁRIOS DE MUDANÇA CLIMÁTICA
# ==============================================================================

class CenariosClimaticos(Enum):
    SSP119 = "SSP1-1.9"
    SSP126 = "SSP1-2.6"
    SSP245 = "SSP2-4.5"
    SSP370 = "SSP3-7.0"
    SSP585 = "SSP5-8.5"

@dataclass
class ParametrosCenario:
    nome: str
    co2_2050: float
    co2_2100: float
    aquecimento_2100: float
    aumento_nivel_mar_2100: float
    
    @classmethod
    def obter_cenario(cls, cenario: CenariosClimaticos) -> 'ParametrosCenario':
        dados = {
            CenariosClimaticos.SSP119: (438, 350, 1.4, 0.38),
            CenariosClimaticos.SSP126: (450, 432, 1.8, 0.44),
            CenariosClimaticos.SSP245: (530, 603, 2.7, 0.56),
            CenariosClimaticos.SSP370: (570, 867, 3.6, 0.68),
            CenariosClimaticos.SSP585: (640, 1135, 4.4, 0.77),
        }
        val = dados[cenario]
        return cls(cenario.value, val[0], val[1], val[2], val[3])

# ==============================================================================
# TESTE DO MÓDULO
# ==============================================================================

if __name__ == "__main__":
    print("-" * 50)
    print("CONSTANTES MÓDULO CARREGADO COM SUCESSO")
    print(f"Densidade mar: {PropriedadesAgua.calcular_densidade_agua_mar(5, 35):.2f}")
    print(f"Cenário SSP5-8.5 Aquecimento 2100: {ParametrosCenario.obter_cenario(CenariosClimaticos.SSP585).aquecimento_2100}°C")
    print("-" * 50)
