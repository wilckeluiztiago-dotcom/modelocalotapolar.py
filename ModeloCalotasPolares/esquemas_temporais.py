#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
MÓDULO DE ESQUEMAS TEMPORAIS
================================================================================
Autor: Luiz Tiago Wilcke
Descrição: Define estratégias de integração temporal e controle de loops.
================================================================================
"""
from solucionadores_numericos import IntegradorTemporal

class ControleTempo:
    def __init__(self, dt_base: float, t_max: float):
        self.dt = dt_base
        self.t_max = t_max
        self.tempo_atual = 0.0
        self.passo = 0
        
    def avancar(self):
        self.tempo_atual += self.dt
        self.passo += 1
        
    def finalizado(self):
        return self.tempo_atual >= self.t_max
