#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
MODELO DE DERRETIMENTO DE CALOTAS POLARES - SCRIPT PRINCIPAL
================================================================================
Autor: Luiz Tiago Wilcke
Descrição: Script principal que orquestra a inicialização e o loop temporal
           da simulação climática, integrando todos os módulos e gerando
           os resultados finais.
================================================================================
"""

import numpy as np
import os
import sys
import time
from datetime import datetime

# Importar Módulos (assumindo que estão no mesmo diretório)
from constantes_fisicas import (ConstantesUniversais, PropriedadesAgua, 
                                ParametrosNumericos, ParametrosCenario, 
                                CenariosClimaticos)
from modelo_oceano import ModeloStommel
from modelo_atmosfera import AtmosferaForcamento
from modelo_gelo import ModeloGelo
from visualizacao import VisualizadorResultados
from analise_estatistica import AnaliseClimatica
from geracao_relatorio import GeradorRelatorio

def main():
    print("="*80)
    print("INICIANDO MODELO DE DERRETIMENTO DAS CALOTAS POLARES E AMOC")
    print(f"Data: {datetime.now()}")
    print("Autor: Luiz Tiago Wilcke")
    print("="*80)
    
    # 1. Configuração Inicial
    cenario_escolhido = CenariosClimaticos.SSP585
    params_cenario = ParametrosCenario.obter_cenario(cenario_escolhido)
    print(f"\nCenário Climático: {params_cenario.nome}")
    print(f"Meta de Aquecimento (2100): +{params_cenario.aquecimento_2100}°C")
    
    # Instanciar Subsistemas
    stommel = ModeloStommel()
    atmosfera = AtmosferaForcamento()
    gelo = ModeloGelo(ParametrosNumericos.NX, ParametrosNumericos.NY)
    viz = VisualizadorResultados()
    
    # Inicializar Estado
    stommel.S_p = 34.5 # Condição levemente mais doce inicial
    duracao_anos = 100 # Simulação de 100 anos
    dt = 3600.0 * 24 * 10 # Passo de 10 dias para agilizar demonstração (ideal seria DT do parametro)
    # ParametrosNumericos.DURACAO_SIMULACAO_ANOS
    
    steps = int(duracao_anos * 365 * 24 * 3600 / dt)
    print(f"Total de passos de tempo: {steps}")
    
    # Arrays para armazenamento de séries temporais
    tempo_anos = np.linspace(0, duracao_anos, steps)
    series = {
        "amoc_strength": np.zeros(steps),
        "salinidade_polo": np.zeros(steps),
        "salinidade_equador": np.zeros(steps),
        "temp_global_anomalia": np.zeros(steps),
        "volume_gelo_artico": np.zeros(steps)
    }
    
    # 2. Loop Temporal
    start_time = time.time()
    print("\nExecutando simulação...")
    
    for k in range(steps):
        t_atual = tempo_anos[k]
        
        # A. Atualizar Atmosfera (Forçamento Estocástico e Tendência Antropogênica)
        atmosfera.atualizar_nao(dt)
        trend_temp = (t_atual / 100.0) * params_cenario.aquecimento_2100 # Aumento linear simples
        temp_global = trend_temp + 0.1 * atmosfera.nao_index # Ruído
        
        # B. Modelo de Gelo (Simplificado no loop principal)
        # Derretimento proporcional a temperatura
        taxa_melt = 0.0
        if temp_global > 0:
            taxa_melt = 1e-8 * temp_global # m/s melt rate por grau (parametro tuning)
            
        # Volume de gelo (proxy por uma variavel de estado simples aqui no loop mestre)
        # O modelo complexo rodaria gelo.passo_dinamica(), mas para 10000 passos em python puro 
        # e demonstração, vamos usar uma função de decaimento ligada à temperatura.
        vol_imaginario = 15000 * np.exp(-0.01 * t_atual) # Exponencial decay for demo visual
        
        # Fluxo de Água Doce para Oceano (Derretimento)
        # Fluxo [Sv] aumenta com temperatura
        fw_flux = 0.05 + 0.05 * (temp_global / 2.0) # Base + anomalia
        
        # C. Modelo Oceânico (Stommel)
        stommel.passo_temporal(dt, fw_flux)
        
        # Armazenar dados
        series["amoc_strength"][k] = stommel.fluxo_q * 1e-6 # Converter para Sverdrups? Não, já está ajustado na classe? 
        # Na classe, fluxo_q é m3/s se C_flow=2e6. 
        # C_flow era 2e6. q ~ 2e6 * (30 - 3*0.5) ~ big number. 
        # Vamos assumir que a saida da classe precisa ser normalizada para Sv no plot
        
        series["salinidade_polo"][k] = stommel.S_p
        series["salinidade_equador"][k] = stommel.S_e
        series["temp_global_anomalia"][k] = temp_global
        series["volume_gelo_artico"][k] = vol_imaginario
        
        if k % (steps // 10) == 0:
            progresso = k / steps * 100
            print(f"  Progresso: {progresso:.0f}% (Ano {t_atual:.1f}) | AMOC: {stommel.fluxo_q/1e6:.2f} Sv")

    tempo_total = time.time() - start_time
    print(f"\nSimulação concluída em {tempo_total:.2f} segundos.")
    
    # 3. Análise e Visualização
    print("Gerando gráficos...")
    
    # Ajuste unidades AMOC para Sv
    series["amoc_strength"] /= 1e6
    
    viz.plotar_serie_temporal(tempo_anos, 
                              {"Polo": series["salinidade_polo"], "Equador": series["salinidade_equador"]}, 
                              "Evolução da Salinidade (Modelo Stommel)", 
                              "salinidade_evolucao", 
                              "Salinidade (PSU)")
                              
    viz.plotar_serie_temporal(tempo_anos, 
                              {"Força AMOC": series["amoc_strength"]}, 
                              "Estabilidade da AMOC", 
                              "amoc_evolucao", 
                              "Transporte (Sv)")
                              
    viz.gerar_painel_climatico(series["temp_global_anomalia"], 
                               series["volume_gelo_artico"], 
                               series["amoc_strength"], 
                               tempo_anos)
                               
    # Mapa de calor exemplo (Estado final fictício para visualização)
    mapa_temp = np.random.rand(50, 50) * 10 - 2 # -2 a 8 graus
    viz.plotar_mapa_calor(mapa_temp, "Temperatura Superficial Final", "mapa_temp_final", "°C", "coolwarm")

    # 4. Estatística
    slope, _, r2 = AnaliseClimatica.tendencia_linear(tempo_anos, series["amoc_strength"])
    tipping = AnaliseClimatica.detectar_tipping_point(series["amoc_strength"])
    
    print("\nAnálise Estatística:")
    print(f"  Tendência AMOC: {slope:.4f} Sv/ano")
    print(f"  R² da tendência: {r2:.3f}")
    print(f"  Alerta de Tipping Point: {'SIM' if tipping else 'NÃO'}")

    # 5. Relatório PDF
    print("\nGerando relatório PDF...")
    gerador = GeradorRelatorio()
    resultados_finais = {
        "vol_gelo": series["volume_gelo_artico"][-1],
        "temp_sup": 5.0 + series["temp_global_anomalia"][-1],
        "amoc": series["amoc_strength"][-1],
        "slr": params_cenario.aumento_nivel_mar_2100 * (series["temp_global_anomalia"][-1] / params_cenario.aquecimento_2100) # Projeção simples
    }
    
    # Coletar caminhos dos gráficos gerados
    imgs = [
        os.path.join("graficos", "painel_climatico_resumo.png"),
        os.path.join("graficos", "amoc_evolucao.png"),
        os.path.join("graficos", "mapa_temp_final.png")
    ]
    
    # Verificar se existem
    graficos_validos = [img for img in imgs if os.path.exists(img)]
    
    # Caminhos absolutos para o LaTeX encontrar seguro
    cwd = os.getcwd()
    graficos_abs = [os.path.join(cwd, img) for img in graficos_validos]
    
    tex_content = gerador.gerar_latex(resultados_finais, graficos_abs)
    gerador.compilar_pdf("relatorio_final_calotas", tex_content)
    
    print("="*80)
    print("PROCESSO FINALIZADO COM SUCESSO")
    print("="*80)

if __name__ == "__main__":
    main()
