# Identificação de sistemas por vibração

[Visão geral em inglês](../README.md) · [Dados](../data/README.md) · [Todos os comandos](../scripts/README.md)

O experimento mede a vibração de uma régua de aço presa por uma extremidade.
Um Arduino Uno registra o sinal de um sensor óptico TCRT5000. A análise em
Python estima a frequência natural e, com as dimensões da régua e a massa do
alvo de papel, calcula o módulo de Young pelo modelo de Euler–Bernoulli.

**Para explorar sem instalar nada**, baixe o arquivo
[do gêmeo digital](../interactive/digital_twin.html) e abra-o no navegador.
Varie a espessura e observe como o pico do espectro se desloca.

## Reproduzir o experimento no Windows

Baixe e extraia o repositório ou faça um clone. Abra o PowerShell na pasta
que contém `pyproject.toml`. Use Python 3.10 ou superior. Os comandos abaixo
chamam o Python do ambiente virtual diretamente.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe scripts/classify_material_euler_bernoulli.py
```

Procure `frequency_hz` próximo de **4,9821** e `estimated_young_gpa` próximo
de **205,3**. Esse valor é compatível com aço carbono e aço inoxidável. A
frequência sozinha não distingue os dois materiais.

## Ver o espectro e comparar os ensaios

```powershell
.\.venv\Scripts\python.exe scripts/run_basic_analysis.py --csv data/sample/sample_inox_raw_calibrated.csv
.\.venv\Scripts\python.exe scripts/run_material_study.py
```

- Abra `figures/generated/fft.png` para localizar o pico da régua.
- Compare `reports/material_classification_summary.csv` com a
  [tabela publicada](../data/results/material_classification_summary.csv).
- Sem `--csv`, a análise básica usa o sinal de **18,737 Hz**. Como faltam as
  dimensões e a densidade dessa amostra, a tabela deixa o módulo de Young em branco.

## Por que a espessura mudou o resultado?

Com a espessura anotada de 1,5 mm, o cálculo indicava cerca de 27 GPa.
O micrômetro mostrou que a lâmina tinha 0,55 mm. Como o módulo estimado varia
aproximadamente com o inverso do quadrado da espessura, essa diferença explica
o fator de 7,6 entre as duas estimativas.

![Efeito da espessura da régua sobre a estimativa do módulo de Young](../figures/story/03_verdict.png)

A [ficha dos ensaios](../data/metadata/material_trials.csv) registra os
parâmetros usados. Consulte também as [fotos da montagem](../figures/setup/),
o [código do Arduino](../hardware/arduino/AMM.ino) e a
[descrição do experimento](EXPERIMENTAL_NARRATIVE.md).
