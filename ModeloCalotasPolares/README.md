# Modelo Matemático Avançado de Derretimento das Calotas Polares - Atlântico Norte

**Autor:** Luiz Tiago Wilcke
**Versão:** 1.0.0
**Status:** Em Desenvolvimento

## Descrição do Projeto

Este projeto implementa um modelo matemático computacional de alta complexidade para simular a dinâmica de derretimento das calotas polares (com foco na Groenlândia) e seu impacto subsequente na circulação termohalina do Atlântico Norte (AMOC).

O sistema é construído inteiramente em Python e utiliza métodos numéricos avançados para resolver sistemas acoplados de equações diferenciais parciais (EDPs) que governam a termodinâmica do gelo, a mecânica dos fluidos geofísicos e o balanço radiativo global.

## Características Principais

*   **Física Fundamental Rigorosa:** Implementação baseada em constantes físicas de alta precisão e equações de estado oceanográficas (EOS-80/TEOS-10).
*   **Dinâmica de Fluidos Geofísicos:** Resolução das equações de Navier-Stokes com aproximação de Boussinesq, incluindo força de Coriolis, transporte de Ekman e turbulência parametrizada.
*   **Termodinâmica de Mudança de Fase:** Modelagem detalhada da interface gelo-oceano usando a condição de Stefan e transporte de calor latente.
*   **Cenários Climáticos Integrados:** Suporte para simulação de cenários SSP/RCP (IPCC) para projeções futuras de aquecimento e nível do mar.
*   **Arquitetura Modular:** Sistema dividido em ~20 módulos especializados para extensibilidade e manutenção.

## Estrutura do Código

O projeto está organizado nos seguintes domínios:

1.  **Física Base:** `constantes_fisicas.py`, `termodinamica.py`, `mecanica_fluidos.py`, `radiacao.py`
2.  **Equações Diferenciais:** `equacoes_calor.py`, `equacoes_massa.py`, `equacoes_momentum.py`, `equacoes_salinidade.py`
3.  **Modelos Climáticos:** `modelo_gelo.py`, `modelo_oceano.py`, `modelo_atmosfera.py`, `modelo_albedo.py`
4.  **Núcleo Numérico:** `solucionadores_numericos.py`, `malha_computacional.py`
5.  **Análise:** `visualizacao.py`, `analise_estatistica.py`, `geracao_relatorio.py`

## Requisitos do Sistema

*   Python 3.8+
*   NumPy
*   SciPy
*   Matplotlib
*   Pandas

## Instalação e Execução

1.  Clone o repositório:
    ```bash
    git clone https://github.com/luiztiagowilcke/modelo-calotas-polares.git
    ```
2.  Instale as dependências:
    ```bash
    pip install numpy scipy matplotlib pandas
    ```
3.  Execute a simulação principal:
    ```bash
    python principal.py
    ```

## Metodologia Matemática

O modelo resolve o seguinte sistema acoplado simplificado:

1.  **Conservação de Momento (Navier-Stokes):**
    $$ \frac{\partial \mathbf{u}}{\partial t} + (\mathbf{u} \cdot \nabla)\mathbf{u} + f\mathbf{k} \times \mathbf{u} = -\frac{1}{\rho_0}\nabla p + \nu \nabla^2 \mathbf{u} + \mathbf{F} $$

2.  **Conservação de Energia (Advecção-Difusão):**
    $$ \frac{\partial T}{\partial t} + \mathbf{u} \cdot \nabla T = \kappa_T \nabla^2 T + \frac{Q}{\rho c_p} $$

3.  **Dinâmica do Gelo (Reologia VP):**
    $$ m \frac{\partial \mathbf{u}_i}{\partial t} = \mathbf{\tau}_a + \mathbf{\tau}_w - m f \mathbf{k} \times \mathbf{u}_i - m g \nabla H + \nabla \cdot \sigma $$

## Licença

Este projeto é proprietário e desenvolvido por Luiz Tiago Wilcke. Todos os direitos reservados.
